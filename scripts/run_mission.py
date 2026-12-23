"""Fly one scenario with one method, write the decision trace, metrics and a flight plot.

    python scripts/run_mission.py --scenario configs/scenarios/depo_gozlem.yaml --method B0 \
        --wind 8 --wind-from 60 --gust 1 --delay 0.1 --seed 0

Output: runs/<run_id>/{trace.jsonl, truth.jsonl, metrics.json, flight.png}
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

from uavlm.eval.methods import available_methods, build_method, try_register_team_methods
from uavlm.eval.metrics import compute_metrics
from uavlm.eval.plots import plot_run
from uavlm.runtime.loop import LoopConfig, MissionLoop
from uavlm.sim.config import REPO_ROOT, load_platform, load_scenario, load_sim_config, wind_from


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Turkish text on Windows consoles
    try_register_team_methods()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default=str(REPO_ROOT / "configs/scenarios/depo_gozlem.yaml"))
    ap.add_argument("--platform", default=str(REPO_ROOT / "configs/platform.yaml"))
    ap.add_argument("--method", default="B0+fake-perception", help=f"one of {available_methods()}")
    ap.add_argument("--wind", type=float, default=None, help="wind speed [m/s] (overrides scenario)")
    ap.add_argument("--wind-from", type=float, default=270.0, help="direction the wind blows from [deg]")
    ap.add_argument("--gust", type=float, default=None, help="gust std [m/s]")
    ap.add_argument("--delay", type=float, default=None, help="sensor delay [s]")
    ap.add_argument("--mass-scale", type=float, default=None)
    ap.add_argument("--drag-scale", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--out", default=str(REPO_ROOT / "runs"))
    a = ap.parse_args()

    platform = load_platform(a.platform)
    cfg = load_sim_config(a.platform)
    sc = load_scenario(a.scenario)
    over = {}
    if a.wind is not None:
        over["wind_ned"] = wind_from(a.wind, a.wind_from)
    for key, val in (("gust_std_mps", a.gust), ("sensor_delay_s", a.delay), ("mass_scale", a.mass_scale),
                     ("drag_scale", a.drag_scale), ("seed", a.seed)):
        if val is not None:
            over[key] = val
    sc = dataclasses.replace(sc, **over)
    run_id = a.run_id or f"{sc.scenario_id}__{a.method}__{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = Path(a.out) / run_id

    loop = MissionLoop(build_method(a.method, platform, cfg), platform, LoopConfig())
    rec = loop.run(sc, method=a.method, run_dir=run_dir)
    metrics = compute_metrics(rec, platform, sc.world, cfg.min_safe_altitude_m)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_run(rec, sc, platform, run_dir / "flight.png")

    print(f"run: {run_dir}")
    for gid, g in rec.tracker_summary.items():
        print(f"  {gid:<16} {g['kind']:<8} {g['status']:<10} t={g['finished_at']}  {g['note']}")
    keys = ("success", "progress", "envelope_violation_s", "nofly_incursion_s", "tracking_rms_m", "energy_wh",
            "latency_fast_p95_ms", "evidence_linked_ratio", "ekf_pos_rms_m", "mission_time_s")
    for k in keys:
        v = metrics.get(k)
        print(f"  {k:<24} {v:.3f}" if isinstance(v, float) else f"  {k:<24} {v}")


if __name__ == "__main__":
    main()
