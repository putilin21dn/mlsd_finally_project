"""Shadow -> canary -> full rollout with automatic rollback, rehearsed on the replay stream.

Run: python -m src.release --profile full --scenario healthy
     python -m src.release --profile full --scenario fault
Writes reports/<profile>/release/<scenario>/{journal.jsonl,windows.csv,registry.json}.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from src.bundle import Bundle, Registry
from src.common import artifacts_dir, load_config, reports_dir
from src.dataset import load_dataset
from src.features import FeatureSnapshot
from src.replay import ReplayStream, payload, record, serve, simulate_feedback
from src.service import FeatureClient, Ranker


def p95(x: np.ndarray) -> float:
    """Rank ceil(0.95 n), so the value is an observed latency."""
    if len(x) == 0:
        return float("nan")
    s = np.sort(np.asarray(x))
    return float(s[int(np.ceil(0.95 * len(s))) - 1])


def bucket(user_id: int, salt: str) -> float:
    digest = hashlib.sha256(f"{salt}:{user_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def version_stats(df: pd.DataFrame) -> dict[str, Any]:
    n = len(df)
    errors = int((df["status"] >= 500).sum()) if n else 0
    fallback = int((df["degraded"] == True).sum()) if n else 0  # noqa: E712
    return {"n": n, "errors_5xx": errors, "fallback": fallback,
            "error_rate": (errors + fallback) / n if n else float("nan"), "p95_ms": p95(df["latency_ms"].to_numpy())}


@dataclass
class Controller:
    cfg: dict[str, Any]
    state: str = "shadow"
    share: float = 0.0
    clean: int = 0
    bad_errors: int = 0
    bad_latency: int = 0
    recovery: int = 0
    log: list[dict[str, Any]] = field(default_factory=list)

    def _bad(self, s: dict[str, Any]) -> tuple[bool, bool]:
        return s["error_rate"] > self.cfg["max_error_rate"], s["p95_ms"] > self.cfg["max_p95_ms"]

    def decide(self, total: int, cand: dict[str, Any] | None, stable: dict[str, Any]) -> tuple[str, list[str]]:
        c = self.cfg
        if self.state == "rolled_back":
            enough = total >= c["min_window_requests"] and stable["n"] >= c["min_version_requests"]
            if not enough:
                return "hold", ["insufficient_data"]
            if any(self._bad(stable)):
                self.recovery = 0
                return "page_oncall", ["stable_unhealthy_after_rollback"]
            self.recovery += 1
            if self.recovery >= c["recovery_windows"]:
                self.state = "recovered"
                return "recovered", ["stable_within_limits"]
            return "hold", ["recovery_check"]
        if self.state in ("complete", "recovered"):
            return "observe", []
        assert cand is not None
        if total < c["min_window_requests"] or cand["n"] < c["min_version_requests"]:
            return "hold", ["insufficient_data"]
        bad_err, bad_lat = self._bad(cand)
        self.bad_errors = self.bad_errors + 1 if bad_err else 0
        self.bad_latency = self.bad_latency + 1 if bad_lat else 0
        reasons = [r for r, b in (("error_rate", self.bad_errors >= c["consecutive_windows"]),
                                  ("latency_p95", self.bad_latency >= c["consecutive_windows"])) if b]
        if reasons:
            action = "stop_shadow" if self.state == "shadow" else "rollback"
            self.state, self.share, self.clean = "rolled_back", 0.0, 0
            return action, reasons
        if bad_err or bad_lat:
            self.clean = 0
            return "hold", [r for r, b in (("watch_error_rate", bad_err), ("watch_latency_p95", bad_lat)) if b]
        self.clean += 1
        shares = c["canary_shares"]
        if self.state == "shadow":
            if self.clean >= c["shadow_windows"]:
                self.state, self.share, self.clean = "canary", shares[0], 0
                return "start_canary", ["shadow_clean"]
            return "hold", ["shadow_need_more_windows"]
        needed = 1 if self.share >= 1.0 else c["clean_windows_per_step"]
        if self.clean < needed:
            return "hold", ["need_more_clean_windows"]
        self.clean = 0
        if self.share >= 1.0:
            self.state = "complete"
            return "promote", ["full_share_clean"]
        self.share = shares[shares.index(self.share) + 1]
        return "increase_share", ["clean_windows"]


def rehearse(profile: str, scenario: str) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    cfg = load_config("release")
    rc, sc = cfg["release"], cfg["scenario"][scenario]
    ds = load_dataset(profile)
    art = artifacts_dir(profile)
    out_dir = reports_dir(profile) / "release" / scenario
    out_dir.mkdir(parents=True, exist_ok=True)
    reg_path = out_dir / "registry.json"
    reg_path.unlink(missing_ok=True)
    registry = Registry(art, reg_path)
    snapshot = FeatureSnapshot.load(art / "features" / "snapshot_replay_start.npz")
    features = FeatureClient(snapshot)
    stream = ReplayStream.load(ds, end_minute=rc["replay_end_minute"])
    t0 = stream.start_ts

    stable: Bundle = registry.set_active(rc["stable"], "production before rehearsal", at=0)
    cand: Bundle | None = registry.start_candidate(rc["candidate"], "shadow start", at=0)
    for b in (stable, cand):
        b.check_snapshot(snapshot)
    ctl = Controller(rc)
    rng_fault = np.random.default_rng(np.random.SeedSequence([ds.data_cfg["seed"], 11]))
    rng_click = np.random.default_rng(np.random.SeedSequence([ds.data_cfg["seed"], 12]))
    fault_from = t0 + sc.get("start_minute", 10**9) * 60
    fault_rate = sc.get("candidate_error_rate", 0.0)

    journal: list[dict[str, Any]] = [{"window": -1, "at_s": 0, "action": "begin", "state": ctl.state, "share": 0.0,
                                      "stable": stable.manifest["version"], "candidate": cand.manifest["version"]}]
    rows: list[dict[str, Any]] = []
    window_rows: list[dict[str, Any]] = []
    items = list(stream)
    w_idx, w_end = 0, t0 + rc["window_s"]
    i = 0
    while i <= len(items):
        item = items[i] if i < len(items) else None
        if item is None or item.ts >= w_end:
            w = pd.DataFrame(window_rows)
            served = w[w["role"] == "serve"] if len(w) else w
            st = version_stats(served[served["version"] == stable.version]) if len(w) else version_stats(pd.DataFrame(columns=["status", "degraded", "latency_ms"]))
            cand_rows = w[(w["version"] == cand.version)] if (cand is not None and len(w)) else None
            cs = version_stats(cand_rows) if cand_rows is not None else None
            state_before, share_before = ctl.state, ctl.share
            action, reasons = ctl.decide(len(served), cs, st)
            entry = {"window": w_idx, "from_s": int(w_end - t0 - rc["window_s"]), "to_s": int(w_end - t0),
                     "state": state_before, "share": share_before, "requests": int(len(served)),
                     "stable": stable.version, "stable_stats": st,
                     "candidate": None if cand is None else cand.version, "candidate_stats": cs,
                     "action": action, "reasons": reasons, "next_state": ctl.state, "next_share": ctl.share}
            if cand is not None and len(w):
                shadow = w[w["role"] == "shadow"]
                if len(shadow):
                    base = served.set_index("query_id").loc[shadow["query_id"]]
                    overlap = [len(set(a) & set(b)) / 10 for a, b in zip(shadow["top10"], base["top10"]) if a is not None and b is not None]
                    entry["shadow_top10_overlap"] = float(np.mean(overlap)) if overlap else None
                entry["hidden_ndcg10_served"] = {v: float(g["hidden_ndcg10"].mean()) for v, g in served.groupby("version")}
            at = int(w_end - t0)
            if action == "promote":
                stable = registry.promote_candidate("canary complete", at=at)
                cand = None
            elif action in ("rollback", "stop_shadow"):
                stable = registry.rollback(f"{'+'.join(reasons)} in {rc['consecutive_windows']} consecutive windows", at=at)
                stable.check_snapshot(snapshot)
                cand = None
                entry["restored"] = {k: stable.manifest[k] for k in ("version", "features_version", "data_version", "code_version")}
            journal.append(entry)
            rows.extend(window_rows)
            window_rows = []
            w_idx += 1
            w_end += rc["window_s"]
            if item is None:
                break
            continue
        body = payload(item)
        use_cand = cand is not None and ctl.state == "canary" and bucket(item.user_id, rc["assignment_salt"]) < ctl.share
        fault = (lambda: item.ts >= fault_from and rng_fault.random() < fault_rate)
        target = cand if use_cand else stable
        status, out, ms = serve(Ranker(target), body, features, fault if target is cand else None)
        ndcg = None
        if out is not None:
            _, ndcg = simulate_feedback(item, out["ranking"], stream.relevance[item.row], rng_click, ds.data_cfg["clicks"])
        window_rows.append(record(item, target.version, status, out, ms, ndcg))
        if cand is not None and ctl.state == "shadow":
            s_status, s_out, s_ms = serve(Ranker(cand), body, features, fault)
            window_rows.append(record(item, cand.version, s_status, s_out, s_ms, None, role="shadow"))
        i += 1

    with open(out_dir / "journal.jsonl", "w") as f:
        for e in journal:
            f.write(json.dumps(e, ensure_ascii=False, default=float) + "\n")
    flat = []
    for e in journal[1:]:
        st, cs = e["stable_stats"], e["candidate_stats"] or {}
        flat.append({"window": e["window"], "from_min": e["from_s"] // 60, "to_min": e["to_s"] // 60, "state": e["state"],
                     "share": e["share"], "requests": e["requests"], "stable": e["stable"], "stable_n": st["n"],
                     "stable_err": st["error_rate"], "stable_p95_ms": st["p95_ms"], "candidate": e["candidate"],
                     "cand_n": cs.get("n"), "cand_5xx": cs.get("errors_5xx"), "cand_err": cs.get("error_rate"),
                     "cand_p95_ms": cs.get("p95_ms"), "shadow_top10_overlap": e.get("shadow_top10_overlap"),
                     "action": e["action"], "reasons": ";".join(e["reasons"]), "next_share": e["next_share"]})
    windows = pd.DataFrame(flat)
    windows.to_csv(out_dir / "windows.csv", index=False)
    return journal, windows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="full")
    ap.add_argument("--scenario", default="healthy", choices=["healthy", "fault"])
    args = ap.parse_args()
    _, windows = rehearse(args.profile, args.scenario)
    pd.set_option("display.width", 200)
    print(windows[["window", "from_min", "state", "share", "requests", "stable_n", "cand_n", "cand_5xx", "cand_err",
                   "cand_p95_ms", "action", "reasons"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
