"""One command from data to report.

Run: python -m src.run_all --profile full     (~10 min on an M2 laptop, most of it load tests)
     python -m src.run_all --profile smoke    (~1 min, contracts only)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

from src.common import ROOT, code_version, git_head, read_json, reports_dir, write_json
from src.common import data_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="full", choices=["full", "smoke"])
    ap.add_argument("--skip-bench", action="store_true")
    args = ap.parse_args()
    p = args.profile
    steps = [
        ["data.generate", "--profile", p],
        ["src.train", "--profile", p],
        ["src.evaluate", "--profile", p],
        ["src.benchmark", "--profile", p] + (["--quick"] if p == "smoke" else []),
        ["src.release", "--profile", p, "--scenario", "healthy"],
        ["src.release", "--profile", p, "--scenario", "fault"],
        ["src.replay", "--profile", p],
        ["src.monitor", "--profile", p],
        ["src.retrain", "--profile", p],
        ["src.report", "--profile", p],
    ]
    if args.skip_bench:
        steps = [s for s in steps if s[0] != "src.benchmark"]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
    timings = {}
    for step in steps:
        t0 = time.perf_counter()
        print(f"==> python -m {' '.join(step)}", flush=True)
        subprocess.run([sys.executable, "-B", "-m", *step], cwd=ROOT, env=env, check=True)
        timings[" ".join(step[:1] + step[3:])] = round(time.perf_counter() - t0, 1)
    data_manifest = read_json(data_dir(p) / "manifest.json")
    write_json(reports_dir(p) / "run_manifest.json", {
        "profile": p, "code_version": code_version(), "git_head": git_head(),
        "data_checksums": {k: v["content_sha256"] for k, v in data_manifest["files"].items()},
        "seconds": timings,
    })
    print(f"done: reports/{p}/tables.md")


if __name__ == "__main__":
    main()
