"""Model-call and service latency, before/after the optimization, and a capacity sweep.

Run: python -m src.benchmark --profile full
Raw measurements: reports/<profile>/bench/{model_call_raw.csv,load_raw.parquet}; summaries next to them.
Numbers hold for the machine they were taken on; on another machine they differ.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")

import httpx
import numpy as np
import pandas as pd

from src.bundle import load_bundle
from src.common import ROOT, artifacts_dir, load_config, read_json, reports_dir, write_json
from src.dataset import load_dataset, queries_between, rank_frame
from src.release import p95
from src.timing import measure_calls, summarize_ms

MEM_PROBE = """
import resource, sys, numpy as np
from pathlib import Path
from src.bundle import load_bundle
from src.features import FeatureSnapshot
from src.service import Ranker, RankRequest, FeatureClient
import json
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
b = load_bundle(Path(sys.argv[1])); snap = FeatureSnapshot.load(sys.argv[2])
body = json.loads(Path(sys.argv[3]).read_text())
r, f = Ranker(b), FeatureClient(snap)
for _ in range(200):
    req = RankRequest.model_validate(body); ids = np.array([c.item_id for c in req.candidates])
    r.rank(req, f.lookup(ids))
print(json.dumps({"rss_before": before, "rss_after": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))
"""


def model_call(profile: str, versions: list[str], cfg: dict[str, Any]) -> pd.DataFrame:
    ds = load_dataset(profile)
    b = ds.bounds
    qid = int(queries_between(ds, b.test_start, b.replay_start)[0])
    raw = rank_frame(ds, np.array([qid]), ds.train_cfg["protocol"]["fixed_position"])
    rows = []
    for rep in range(cfg["model_call_repeats"]):
        for v in versions:  # alternate versions inside each repeat
            s = load_bundle(artifacts_dir(profile) / "bundles" / v).scorer
            ns = measure_calls(lambda: s.predict_click(raw), cfg["model_call_warmup"], cfg["model_call_reps"])
            rows += [{"version": v, "repeat": rep, "ns": int(x)} for x in ns]
    return pd.DataFrame(rows)


def build_payloads(profile: str, n: int) -> list[bytes]:
    ds = load_dataset(profile)
    b = ds.bounds
    q = ds.queries[(ds.queries["event_ts"] >= b.test_start) & (ds.queries["event_ts"] < b.replay_start)].head(n)
    k = ds.n_candidates
    items, sims = ds.candidates["item_id"].to_numpy(), ds.candidates["text_sim"].to_numpy()
    out = []
    for r in q.itertuples(index=False):
        sl = slice(r.query_id * k, (r.query_id + 1) * k)
        out.append(json.dumps({"request_id": f"q{r.query_id}", "user_id": int(r.user_id), "query_category": int(r.query_category),
                               "request_ts": int(r.event_ts), "client": r.client,
                               "candidates": [{"item_id": int(i), "text_sim": float(s)} for i, s in zip(items[sl], sims[sl])]}).encode())
    return out


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, bundle_dir: Path, snapshot: Path, workers: int):
        self.port = _free_port()
        env = {**os.environ, "BUNDLE_DIR": str(bundle_dir), "SNAPSHOT": str(snapshot), "OMP_NUM_THREADS": "1"}
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "src.service:app_from_env", "--factory", "--port", str(self.port),
             "--workers", str(workers), "--log-level", "warning", "--no-access-log"],
            cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.url = f"http://127.0.0.1:{self.port}"
        deadline = time.time() + 60
        while time.time() < deadline:
            try:
                if httpx.get(self.url + "/health", timeout=1).status_code == 200:
                    return
            except httpx.HTTPError:
                time.sleep(0.2)
        self.stop()
        raise RuntimeError("server did not start")

    def stop(self) -> None:
        self.proc.terminate()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


async def open_loop(url: str, payloads: list[bytes], rps: float, seconds: float) -> list[dict[str, Any]]:
    """Requests leave on a fixed schedule regardless of responses, so queueing shows up in latency."""
    n = int(rps * seconds)
    results: list[dict[str, Any]] = []
    limits = httpx.Limits(max_connections=1000, max_keepalive_connections=1000)
    async with httpx.AsyncClient(base_url=url, limits=limits, timeout=10.0) as client:
        loop = asyncio.get_running_loop()
        t0 = loop.time()

        async def one(i: int) -> None:
            await asyncio.sleep(max(0.0, t0 + i / rps - loop.time()))
            sched = t0 + i / rps
            start = loop.time()
            try:
                r = await client.post("/rank", content=payloads[i % len(payloads)], headers={"content-type": "application/json"})
                status, server_ms = r.status_code, float(r.headers.get("x-server-ms", "nan"))
            except httpx.HTTPError:
                status, server_ms = -1, float("nan")
            end = loop.time()
            results.append({"i": i, "status": status, "client_ms": (end - start) * 1e3,
                            "from_schedule_ms": (end - sched) * 1e3, "server_ms": server_ms, "send_lag_ms": (start - sched) * 1e3})

        await asyncio.gather(*(one(i) for i in range(n)))
    return results


def run_load(url: str, payloads: list[bytes], rps: float, warmup_s: float, measure_s: float) -> pd.DataFrame:
    asyncio.run(open_loop(url, payloads, rps, warmup_s))
    return pd.DataFrame(asyncio.run(open_loop(url, payloads, rps, measure_s)))


def summarize_load(df: pd.DataFrame, rps: float, seconds: float) -> dict[str, Any]:
    ok = df[df["status"] == 200]
    return {"target_rps": rps, "sent": len(df), "ok": len(ok), "status_503": int((df["status"] == 503).sum()),
            "errors": int((~df["status"].isin([200, 503])).sum()),
            "client_p50_ms": float(np.median(ok["client_ms"])) if len(ok) else np.nan, "client_p95_ms": p95(ok["client_ms"].to_numpy()),
            "server_p50_ms": float(np.median(ok["server_ms"])) if len(ok) else np.nan, "server_p95_ms": p95(ok["server_ms"].to_numpy()),
            "send_lag_p95_ms": p95(df["send_lag_ms"].to_numpy())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="full")
    ap.add_argument("--quick", action="store_true", help="short run for the smoke profile")
    args = ap.parse_args()
    cfg = load_config("serve")["load"].copy()
    if args.quick:
        cfg |= {"warmup_s": 1, "measure_s": 2, "sweep_rps": [20, 40], "sweep_workers": [1], "compare_repeats": 1,
                "model_call_reps": 50, "model_call_repeats": 1, "payload_queries": 30, "compare_rps": 20}
    art, out = artifacts_dir(args.profile), reports_dir(args.profile) / "bench"
    out.mkdir(parents=True, exist_ok=True)
    opt = read_json(reports_dir(args.profile) / "selection.json")["optimize"]
    before, after = opt["before"], opt["after"]
    snapshot = art / "features" / "snapshot_test_start.npz"

    mc = model_call(args.profile, [before, after], cfg)
    mc.to_csv(out / "model_call_raw.csv", index=False)
    mc_sum = {v: summarize_ms(g["ns"].to_numpy()) | {"repeat_medians_ms": [float(np.median(x) / 1e6) for _, x in g.groupby("repeat")["ns"]]}
              for v, g in mc.groupby("version")}

    payloads = build_payloads(args.profile, cfg["payload_queries"])
    (out / "probe_payload.json").write_bytes(payloads[0])
    mem = {}
    for v in (before, after):
        r = subprocess.run([sys.executable, "-c", MEM_PROBE, str(art / "bundles" / v), str(snapshot), str(out / "probe_payload.json")],
                           cwd=ROOT, capture_output=True, text=True, check=True, env={**os.environ, "OMP_NUM_THREADS": "1"})
        m = json.loads(r.stdout)
        mem[v] = {"model_pkl_bytes": (art / "bundles" / v / "model.pkl").stat().st_size,
                  "peak_rss_mb": m["rss_after"] / 2**20, "rss_growth_mb": (m["rss_after"] - m["rss_before"]) / 2**20}

    raw_rows, compare = [], []
    for rep in range(cfg["compare_repeats"]):
        for v in (before, after):
            srv = Server(art / "bundles" / v, snapshot, 1)
            try:
                df = run_load(srv.url, payloads, cfg["compare_rps"], cfg["warmup_s"], cfg["measure_s"])
            finally:
                srv.stop()
            raw_rows.append(df.assign(phase="compare", version=v, repeat=rep, workers=1, target_rps=cfg["compare_rps"]))
            compare.append({"version": v, "repeat": rep, **summarize_load(df, cfg["compare_rps"], cfg["measure_s"])})
            print("compare", compare[-1], flush=True)

    sweep = []
    budget = load_config("serve")["service"]["latency_budget_ms"]
    for w in cfg["sweep_workers"]:
        srv = Server(art / "bundles" / after, snapshot, w)
        try:
            for rps in cfg["sweep_rps"]:
                df = run_load(srv.url, payloads, rps, cfg["warmup_s"], cfg["measure_s"])
                raw_rows.append(df.assign(phase="sweep", version=after, repeat=0, workers=w, target_rps=rps))
                s = {"workers": w, **summarize_load(df, rps, cfg["measure_s"])}
                sweep.append(s)
                print("sweep", s, flush=True)
                if s["client_p95_ms"] > 4 * budget or s["errors"] + s["status_503"] > 0.05 * s["sent"]:
                    break
        finally:
            srv.stop()

    pd.concat(raw_rows, ignore_index=True).to_parquet(out / "load_raw.parquet", index=False)
    sweep_df = pd.DataFrame(sweep)
    sweep_df.to_csv(out / "load_sweep.csv", index=False)
    pd.DataFrame(compare).to_csv(out / "load_compare.csv", index=False)

    stable = sweep_df[(sweep_df["client_p95_ms"] <= budget) & (sweep_df["errors"] + sweep_df["status_503"] == 0)]
    per_worker = {}
    for w, g in stable.groupby("workers"):
        per_worker[int(w)] = float(g["target_rps"].max())
    one = per_worker.get(1)
    capacity = {
        "budget_p95_ms": budget, "stable_rps_by_workers": per_worker,
        "first_unstable": sweep_df[~sweep_df.index.isin(stable.index)].groupby("workers")["target_rps"].min().to_dict(),
        "target_rps": cfg["target_rps"], "headroom": cfg["capacity_headroom"],
        "workers_needed_for_target": int(np.ceil(cfg["target_rps"] / (one * cfg["capacity_headroom"]))) if one else None,
    }
    result = {
        "machine": {"platform": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count(),
                    "python": platform.python_version(), "omp_num_threads": 1},
        "settings": cfg, "model_call": mc_sum, "memory": mem,
        "service_compare": pd.DataFrame(compare).groupby("version")[["client_p50_ms", "client_p95_ms", "server_p50_ms", "server_p95_ms"]].median().to_dict("index"),
        "quality": opt, "capacity": capacity,
    }
    write_json(out / "summary.json", result)
    print(json.dumps({k: result[k] for k in ("model_call", "memory", "service_compare", "capacity")}, indent=1, default=str))


if __name__ == "__main__":
    main()
