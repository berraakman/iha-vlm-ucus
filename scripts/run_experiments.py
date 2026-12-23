"""Run an experiment matrix (method x condition x seed) and write tables and plots.

    python scripts/run_experiments.py configs/scenarios/matrices/smoke.yaml
    python scripts/run_experiments.py configs/scenarios/matrices/full.yaml --workers 6 --traces

Output: runs/exp_<name>/{results.csv, summary.csv, summary.md, plots/*.png[, runs/*/trace.jsonl]}
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from uavlm.eval.methods import try_register_team_methods
from uavlm.eval.runner import load_matrix, run_matrix
from uavlm.sim.config import REPO_ROOT


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Turkish text on Windows consoles
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("matrix", help="configs/scenarios/matrices/<name>.yaml")
    ap.add_argument("--workers", type=int, default=None, help="parallel processes (default: CPU count - 1)")
    ap.add_argument("--traces", action="store_true", help="also write trace.jsonl for every run")
    ap.add_argument("--out", default=None, help="output folder (default: runs/exp_<name>)")
    a = ap.parse_args()

    try_register_team_methods()
    m = load_matrix(a.matrix)
    out = Path(a.out) if a.out else REPO_ROOT / "runs" / f"exp_{m.name}"
    n = len(m.scenarios) * len(m.methods) * len(m.conditions) * len(m.seeds)
    print(f"{m.name}: {len(m.scenarios)} scenario x {len(m.methods)} method x {len(m.conditions)} condition "
          f"x {len(m.seeds)} seed = {n} runs")
    t0 = time.perf_counter()
    run_matrix(m, out, workers=a.workers, traces=a.traces)
    print(f"done in {time.perf_counter() - t0:.1f} s -> {out}")
    print((out / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
