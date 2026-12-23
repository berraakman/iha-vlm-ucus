"""Reproducible multi-seed benchmark runner for research questions S3, S4, S5, and S8.

Saves full CSVs and JSON summaries under ``runs/exp_planning_s3_s4_s5_s8/``.

Usage:
    uv run python scripts/run_planning_experiments.py
"""

import json
import math
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Final

import numpy as np
import pandas as pd

from uavlm.eval.methods import build_method, try_register_team_methods
from uavlm.eval.metrics import HIGHER_IS_BETTER, compute_metrics, cvar
from uavlm.eval.runner import NOMINAL, apply_condition
from uavlm.runtime.loop import LoopConfig, MissionLoop
from uavlm.sim.config import (
    DEFAULT_PLATFORM,
    REPO_ROOT,
    load_platform,
    load_scenario,
    load_sim_config,
)

SCENARIOS_DIR: Final = REPO_ROOT / "configs" / "scenarios"
GENERATORS: Final[tuple[str, ...]] = ("dubins3d", "hybrid_astar", "opt", "flow_matching")
METRICS: Final[tuple[str, ...]] = (
    "success",
    "progress",
    "envelope_violation_s",
    "nofly_incursion_s",
    "tracking_rms_m",
    "energy_wh",
    "latency_fast_p95_ms",
    "latency_mid_p95_ms",
    "fallback_ratio",
    "mission_time_s",
)

type ExperimentTask = tuple[str, str, str, str, dict[str, Any], int, bool]


def _run_one(task: ExperimentTask) -> dict[str, Any]:
    suite, scen_file, method, cond_id, cond, seed, track_generators = task
    try_register_team_methods()
    p = load_platform(DEFAULT_PLATFORM)
    cfg = load_sim_config(DEFAULT_PLATFORM)
    sc = apply_condition(load_scenario(SCENARIOS_DIR / scen_file), {**NOMINAL, **cond}, seed)
    mods = build_method(method, p, cfg)
    # Disable wall-clock gating during parallel sweeps for deterministic flight metrics;
    # timings_ms still records exact compute latency per step.
    loop = MissionLoop(mods, p, LoopConfig(charge_compute_time=False))

    gen_total: Counter[str] = Counter()
    gen_feas: Counter[str] = Counter()
    gen_selected: Counter[str] = Counter()

    loop.start(sc, method)
    last_cs_id: str | None = None
    while not loop.step():
        cands = loop.last_candidates
        if track_generators and cands is not None and cands.header.msg_id != last_cs_id:
            last_cs_id = cands.header.msg_id
            c_by_id = {c.traj_id: c.generator for c in cands.candidates}
            if loop.last_evaluations is not None:
                for ev in loop.last_evaluations.evaluations:
                    g = c_by_id.get(ev.traj_id, "unknown")
                    gen_total[g] += 1
                    if ev.feasible:
                        gen_feas[g] += 1
            if loop.last_selection is not None and loop.last_selection.selected_traj_id is not None:
                g_sel = c_by_id.get(loop.last_selection.selected_traj_id, "unknown")
                gen_selected[g_sel] += 1
    rec = loop.finish()
    row = compute_metrics(rec, p, sc.world)
    row["suite"] = suite
    row["condition_id"] = cond_id
    if track_generators:
        for g in GENERATORS:
            row[f"gen_total_{g}"] = gen_total[g]
            row[f"gen_feas_{g}"] = gen_feas[g]
            row[f"gen_sel_{g}"] = gen_selected[g]
    return row


def _aggregate(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for raw_keys, sub in df.groupby(group_cols, sort=True):
        keys = raw_keys if isinstance(raw_keys, tuple) else (raw_keys,)
        r: dict[str, Any] = dict(zip(group_cols, keys, strict=True))
        r["n"] = len(sub)
        for m in METRICS:
            if m not in sub.columns:
                continue
            vals = [
                float(x)
                for x in sub[m].tolist()
                if x is not None and not (isinstance(x, float) and math.isnan(x))
            ]
            r[f"{m}_mean"] = float(np.mean(vals)) if vals else float("nan")
            r[f"{m}_cvar10"] = cvar(
                vals,
                higher_is_better=HIGHER_IS_BETTER.get(m, False),
                alpha=0.1,
            )
        rows.append(r)
    return pd.DataFrame(rows)


def _build_tasks() -> list[ExperimentTask]:
    scenarios = ("depo_gozlem.yaml", "alan_tarama.yaml")
    s3_conds: list[tuple[str, dict[str, float]]] = [
        ("nominal", {}),
        ("wind_mps=8", {"wind_mps": 8.0}),
        ("gust_std_mps=2.0", {"gust_std_mps": 2.0}),
        ("sensor_delay_s=0.2", {"sensor_delay_s": 0.2}),
        ("mass_scale=1.2", {"mass_scale": 1.2}),
        ("drag_scale=1.3", {"drag_scale": 1.3}),
    ]
    s45_conds: list[tuple[str, dict[str, float]]] = [
        ("nominal", {}),
        ("wind_mps=10", {"wind_mps": 10.0}),
        ("gust_std_mps=2.0", {"gust_std_mps": 2.0}),
        ("sensor_delay_s=0.3", {"sensor_delay_s": 0.3}),
        ("drag_scale=1.3", {"drag_scale": 1.3}),
    ]
    s8_conds: list[tuple[str, dict[str, float]]] = [
        ("nominal", {}),
        ("wind_mps=8", {"wind_mps": 8.0}),
        ("gust_std_mps=2.0", {"gust_std_mps": 2.0}),
    ]
    suite_specs: tuple[
        tuple[str, tuple[str, ...], list[tuple[str, dict[str, float]]], int, bool],
        ...,
    ] = (
        ("S3", ("B0", "OURS-rule-l1", "OURS-kmpc", "OURS-nmpc"), s3_conds, 5, False),
        (
            "S4_S5",
            ("OURS-rule-l1", "OURS-supervised", "OURS-ppo", "OURS-cvar-ppo"),
            s45_conds,
            10,
            False,
        ),
        ("S8", ("OURS-nmpc", "OURS-s8-fm", "OURS-fm-only"), s8_conds, 5, True),
    )
    return [
        (suite, scen, method, cid, cond, seed, track)
        for suite, methods, conds, n_seeds, track in suite_specs
        for scen in scenarios
        for method in methods
        for cid, cond in conds
        for seed in range(n_seeds)
    ]


def _s8_generator_stats(df: pd.DataFrame) -> dict[str, dict[str, dict[str, float | int]]]:
    s8_df = df[df["suite"] == "S8"]
    s8_gen: dict[str, dict[str, dict[str, float | int]]] = {}
    for method, sub in s8_df.groupby("method"):
        stats: dict[str, dict[str, float | int]] = {}
        tot_sel = sum(
            int(sub[f"gen_sel_{g}"].sum()) if f"gen_sel_{g}" in sub else 0 for g in GENERATORS
        )
        for g in GENERATORS:
            tot = int(sub[f"gen_total_{g}"].sum()) if f"gen_total_{g}" in sub else 0
            feas = int(sub[f"gen_feas_{g}"].sum()) if f"gen_feas_{g}" in sub else 0
            sel = int(sub[f"gen_sel_{g}"].sum()) if f"gen_sel_{g}" in sub else 0
            if tot > 0:
                stats[g] = {
                    "total": tot,
                    "feasibility_rate": round(feas / tot, 4),
                    "selection_share": round(sel / max(1, tot_sel), 4),
                }
        s8_gen[str(method)] = stats
    return s8_gen


def main() -> None:
    out_dir = REPO_ROOT / "runs" / "exp_planning_s3_s4_s5_s8"
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    tasks = _build_tasks()

    print(f"Launching {len(tasks)} flights across S3 / S4_S5 / S8 with 6 workers...", flush=True)
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_run_one, t) for t in tasks]
        for done, fut in enumerate(as_completed(futs), 1):
            rows.append(fut.result())
            if done % 50 == 0 or done == len(tasks):
                elapsed = time.perf_counter() - t_all
                print(f"  completed {done}/{len(tasks)} ({elapsed:.1f} s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "all_results.csv", index=False)

    summaries: dict[str, Any] = {}
    for suite in ("S3", "S4_S5", "S8"):
        sub = df[df["suite"] == suite]
        agg_overall = _aggregate(sub, ["method"])
        agg_by_cond = _aggregate(sub, ["scenario_id", "method", "condition_id"])
        agg_overall.to_csv(out_dir / f"{suite.lower()}_overall.csv", index=False)
        agg_by_cond.to_csv(out_dir / f"{suite.lower()}_by_condition.csv", index=False)
        summaries[suite] = agg_overall.to_dict(orient="records")

    s8_gen = _s8_generator_stats(df)
    summaries["S8_generators"] = s8_gen
    summaries["wall_s"] = round(time.perf_counter() - t_all, 1)
    summaries["total_flights"] = len(df)

    (out_dir / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(
        f"\nDone {len(df)} flights in {time.perf_counter() - t_all:.1f} s -> {out_dir}",
        flush=True,
    )
    for suite in ("S3", "S4_S5", "S8"):
        print(f"\n=== {suite} OVERALL ===")
        print(pd.DataFrame(summaries[suite]).to_string(index=False))
    print("\n=== S8 GENERATOR COMPLEMENTARITY ===")
    print(json.dumps(s8_gen, indent=2))


if __name__ == "__main__":
    main()
