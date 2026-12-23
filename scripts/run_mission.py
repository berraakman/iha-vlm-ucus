"""Fly one scenario with one method, write the decision trace, metrics and a flight plot.

    uv run python scripts/run_mission.py --scenario configs/scenarios/depo_gozlem.yaml \
        --method B0 --wind 8 --wind-from 60 --gust 1 --delay 0.1 --cloud 0.3 --seed 0

Output: runs/<run_id>/{trace.jsonl, truth.jsonl, camera/*.png, tracker.json, metrics.json}
Inspect with: uv run python scripts/view.py
"""

import argparse
import io
import json
import sys
import time
from pathlib import Path

from uavlm.eval.methods import available_methods, try_register_team_methods
from uavlm.eval.runner import run_single
from uavlm.sim.config import REPO_ROOT, load_scenario


def main() -> None:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    try_register_team_methods()
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--scenario", default=str(REPO_ROOT / "configs/scenarios/depo_gozlem.yaml"))
    ap.add_argument("--platform", default=str(REPO_ROOT / "configs/platform.yaml"))
    ap.add_argument("--method", default="B0+fake-perception", help=f"one of {available_methods()}")
    ap.add_argument(
        "--wind",
        type=float,
        default=None,
        help="wind speed [m/s] (overrides scenario)",
    )
    ap.add_argument(
        "--wind-from",
        type=float,
        default=270.0,
        help="direction the wind blows from [deg]",
    )
    ap.add_argument("--gust", type=float, default=None, help="gust std [m/s]")
    ap.add_argument("--delay", type=float, default=None, help="sensor delay [s]")
    ap.add_argument("--mass-scale", type=float, default=None)
    ap.add_argument("--drag-scale", type=float, default=None)
    ap.add_argument("--cloud", type=float, default=None, help="cloud cover 0..1 (camera only)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--out", default=str(REPO_ROOT / "runs"))
    a = ap.parse_args()

    cond = {
        key: val
        for key, val in (
            ("gust_std_mps", a.gust),
            ("sensor_delay_s", a.delay),
            ("mass_scale", a.mass_scale),
            ("drag_scale", a.drag_scale),
            ("cloud_cover", a.cloud),
        )
        if val is not None
    }
    if a.wind is not None:
        cond |= {"wind_mps": a.wind, "wind_from_deg": a.wind_from}
    scenario_id = load_scenario(a.scenario).scenario_id
    run_id = a.run_id or f"{scenario_id}__{a.method}__{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = Path(a.out) / run_id
    metrics = run_single(a.scenario, a.method, cond, a.seed, run_dir, a.platform)

    print(f"run: {run_dir}")
    tracker = json.loads((run_dir / "tracker.json").read_text(encoding="utf-8"))
    for gid, g in tracker["goals"].items():
        fin = g["finished_at"]
        fin_str = fin if fin is None else round(fin, 1)
        print(f"  {gid:<16} {g['kind']:<8} {g['status']:<10} t={fin_str}  {g['note']}")
    keys = (
        "success",
        "progress",
        "envelope_violation_s",
        "nofly_incursion_s",
        "tracking_rms_m",
        "energy_wh",
        "latency_fast_p95_ms",
        "evidence_linked_ratio",
        "ekf_pos_rms_m",
        "mission_time_s",
    )
    for k in keys:
        v = metrics.get(k)
        print(f"  {k:<24} {v:.3f}" if isinstance(v, float) else f"  {k:<24} {v}")


if __name__ == "__main__":
    main()
