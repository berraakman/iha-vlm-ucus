"""Experiment runner (M19/M20): method x condition x seed grid -> results.csv, summary.csv/.md, plots.

Matrix files live in configs/scenarios/matrices/*.yaml. ``design: one_factor`` changes exactly
one factor from the nominal condition per run (same scenario, same seeds), which is what the
comparisons in the plan require; ``design: full`` takes the cartesian product.

Condition factors applied here: wind_mps, wind_from_deg, gust_std_mps, sensor_delay_s,
mass_scale, drag_scale (scenario) and cloud_cover (camera). Any other factor (e.g. Berra's
wrong-claim injection) is handed to the method factory as ``condition``; a factory that takes
no ``condition`` argument cannot consume it, so the run fails loudly instead of silently
ignoring the factor.
"""
from __future__ import annotations

import dataclasses
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

from uavlm.eval.methods import build_method, try_register_team_methods
from uavlm.eval.metrics import HIGHER_IS_BETTER, compute_metrics, cvar
from uavlm.interfaces import Scenario
from uavlm.runtime.loop import LoopConfig, MissionLoop
from uavlm.sim.config import DEFAULT_PLATFORM, REPO_ROOT, load_platform, load_scenario, load_sim_config, wind_from

SCENARIO_DIR = REPO_ROOT / "configs" / "scenarios"
KNOWN_FACTORS = ("wind_mps", "wind_from_deg", "gust_std_mps", "sensor_delay_s", "mass_scale", "drag_scale",
                 "cloud_cover")
NOMINAL = {"wind_mps": 0.0, "wind_from_deg": 270.0, "gust_std_mps": 0.0, "sensor_delay_s": 0.0,
           "mass_scale": 1.0, "drag_scale": 1.0, "cloud_cover": 0.0}


@dataclass(frozen=True)
class RunTask:
    scenario_path: str
    method: str
    condition_id: str
    condition: dict[str, Any]
    seed: int
    platform_path: str
    trace_dir: Optional[str] = None


@dataclass(frozen=True)
class Matrix:
    name: str
    scenarios: tuple[str, ...]
    methods: tuple[str, ...]
    seeds: tuple[int, ...]
    conditions: tuple[tuple[str, dict[str, Any]], ...]


def load_matrix(path: str | Path) -> Matrix:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    nominal = {**NOMINAL, **raw.get("nominal", {})}
    factors: dict[str, list[Any]] = raw.get("factors", {})
    design = raw.get("design", "one_factor")
    conds: list[tuple[str, dict[str, Any]]] = [("nominal", dict(nominal))]
    if design == "one_factor":
        for f, levels in factors.items():
            for lv in levels:
                if lv == nominal.get(f):
                    continue
                conds.append((f"{f}={lv}", {**nominal, f: lv}))
    elif design == "full":
        keys = list(factors)
        conds = []
        for combo in itertools.product(*(factors[k] for k in keys)):
            c = {**nominal, **dict(zip(keys, combo))}
            cid = ",".join(f"{k}={v}" for k, v in zip(keys, combo)) or "nominal"
            conds.append((cid, c))
    else:
        raise ValueError(f"unknown design '{design}' (one_factor | full)")
    scen = tuple(str(SCENARIO_DIR / s) if not Path(s).is_absolute() and not Path(s).exists() else str(s)
                 for s in raw["scenarios"])
    return Matrix(name=str(raw["name"]), scenarios=scen, methods=tuple(raw["methods"]),
                  seeds=tuple(int(s) for s in raw.get("seeds", [0])), conditions=tuple(conds))


def apply_condition(sc: Scenario, cond: dict[str, Any], seed: int) -> Scenario:
    return dataclasses.replace(
        sc,
        wind_ned=wind_from(float(cond.get("wind_mps", 0.0)), float(cond.get("wind_from_deg", 270.0))),
        gust_std_mps=float(cond.get("gust_std_mps", 0.0)),
        sensor_delay_s=float(cond.get("sensor_delay_s", 0.0)),
        mass_scale=float(cond.get("mass_scale", 1.0)),
        drag_scale=float(cond.get("drag_scale", 1.0)),
        seed=seed,
    )


def run_task(task: RunTask) -> dict[str, Any]:
    """Run one episode. Top-level so it works with process pools (Windows spawn)."""
    try_register_team_methods()
    platform = load_platform(task.platform_path)
    cfg = dataclasses.replace(load_sim_config(task.platform_path),
                              cloud_cover=float(task.condition.get("cloud_cover", 0.0)))
    sc = apply_condition(load_scenario(task.scenario_path), task.condition, task.seed)
    extra = {k: v for k, v in task.condition.items() if k not in KNOWN_FACTORS}
    modules = build_method(task.method, platform, cfg, extra or None)
    loop = MissionLoop(modules, platform, LoopConfig())
    t0 = time.perf_counter()
    rec = loop.run(sc, method=task.method, run_dir=task.trace_dir)
    row = compute_metrics(rec, platform, sc.world, cfg.min_safe_altitude_m)
    row.update(condition_id=task.condition_id, wall_s=time.perf_counter() - t0,
               **{f"cond_{k}": v for k, v in task.condition.items()})
    if task.trace_dir:
        Path(task.trace_dir, "metrics.json").write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")
    return row


def run_single(scenario_path: str | Path, method: str, condition: dict[str, Any], seed: Optional[int],
               run_dir: str | Path, platform_path: str | Path = DEFAULT_PLATFORM) -> dict[str, Any]:
    """One traced mission (used by scripts/run_mission.py and the viewer's "Yeni uçuş" form).

    Only factors present in ``condition`` override the scenario file. Writes trace.jsonl,
    truth.jsonl, camera/*.png, tracker.json, metrics.json and flight.png into ``run_dir``.
    """
    from uavlm.eval.plots import plot_run

    try_register_team_methods()
    platform = load_platform(platform_path)
    cfg = dataclasses.replace(load_sim_config(platform_path), cloud_cover=float(condition.get("cloud_cover", 0.0)))
    sc = load_scenario(scenario_path)
    over: dict[str, Any] = {}
    if "wind_mps" in condition:
        over["wind_ned"] = wind_from(float(condition["wind_mps"]), float(condition.get("wind_from_deg", 270.0)))
    for key in ("gust_std_mps", "sensor_delay_s", "mass_scale", "drag_scale"):
        if key in condition:
            over[key] = float(condition[key])
    if seed is not None:
        over["seed"] = int(seed)
    sc = dataclasses.replace(sc, **over)
    extra = {k: v for k, v in condition.items() if k not in KNOWN_FACTORS}
    loop = MissionLoop(build_method(method, platform, cfg, extra or None), platform, LoopConfig())
    rec = loop.run(sc, method=method, run_dir=run_dir)
    row = compute_metrics(rec, platform, sc.world, cfg.min_safe_altitude_m)
    row.update(condition_id="custom", **{f"cond_{k}": v for k, v in condition.items()})
    Path(run_dir, "metrics.json").write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_run(rec, sc, platform, Path(run_dir) / "flight.png")
    return row


def build_tasks(m: Matrix, platform_path: str | Path = DEFAULT_PLATFORM,
                trace_root: Optional[Path] = None) -> list[RunTask]:
    tasks = []
    for sc, method, (cid, cond), seed in itertools.product(m.scenarios, m.methods, m.conditions, m.seeds):
        trace = None
        if trace_root is not None:
            safe = cid.replace("=", "-").replace(",", "_")
            trace = str(trace_root / f"{Path(sc).stem}__{method}__{safe}__s{seed}")
        tasks.append(RunTask(sc, method, cid, cond, seed, str(platform_path), trace))
    return tasks


def run_matrix(m: Matrix, out_dir: str | Path, workers: Optional[int] = None, traces: bool = False,
               platform_path: str | Path = DEFAULT_PLATFORM, progress: bool = True) -> Path:
    import pandas as pd

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks(m, platform_path, out / "runs" if traces else None)
    workers = workers or max(1, min(len(tasks), (os.cpu_count() or 2) - 1))
    rows: list[dict[str, Any]] = []
    if workers == 1:
        for i, t in enumerate(tasks, 1):
            rows.append(run_task(t))
            if progress:
                print(f"[{i}/{len(tasks)}] {t.method} {t.condition_id} seed={t.seed}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(run_task, t): t for t in tasks}
            for i, f in enumerate(as_completed(futs), 1):
                rows.append(f.result())
                t = futs[f]
                if progress:
                    print(f"[{i}/{len(tasks)}] {t.method} {t.condition_id} seed={t.seed}", flush=True)
    df = pd.DataFrame(rows).sort_values(["scenario_id", "method", "condition_id", "seed"])
    df.to_csv(out / "results.csv", index=False)
    summary = summarize(df)
    summary.to_csv(out / "summary.csv", index=False)
    (out / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    try:
        from uavlm.eval.plots import plot_factor_effects

        plot_factor_effects(df, out / "plots")
    except Exception as exc:  # plotting must never lose the numbers
        print(f"plotting skipped: {exc}")
    return out


def summarize(df: "Any", alpha: float = 0.1) -> "Any":
    import pandas as pd

    metrics = [k for k in HIGHER_IS_BETTER if k in df.columns]
    rows = []
    for (sc, method, cid), g in df.groupby(["scenario_id", "method", "condition_id"], sort=True):
        row: dict[str, Any] = {"scenario_id": sc, "method": method, "condition_id": cid, "n": len(g)}
        for k in metrics:
            vals = pd.to_numeric(g[k], errors="coerce").dropna()
            row[f"{k}_mean"] = float(vals.mean()) if len(vals) else None
            row[f"{k}_std"] = float(vals.std(ddof=0)) if len(vals) else None
            row[f"{k}_cvar{int(alpha * 100)}"] = cvar(vals.tolist(), HIGHER_IS_BETTER[k], alpha)
        rows.append(row)
    return pd.DataFrame(rows)


REPORT_COLUMNS = (
    ("success", "Başarı"), ("progress", "İlerleme"), ("envelope_violation_s", "Zarf ihlali [s]"),
    ("nofly_incursion_s", "Yasak bölge [s]"), ("tracking_rms_m", "Takip RMS [m]"), ("energy_wh", "Enerji [Wh]"),
    ("latency_fast_p95_ms", "Hızlı döngü p95 [ms]"), ("evidence_linked_ratio", "Kanıta bağlı karar"),
)


def summary_markdown(summary: "Any") -> str:
    head = "| Senaryo | Yöntem | Koşul | n | " + " | ".join(t for _, t in REPORT_COLUMNS) + " |"
    sep = "|" + "---|" * (4 + len(REPORT_COLUMNS))
    lines = [head, sep]
    for _, r in summary.iterrows():
        cells = []
        for k, _ in REPORT_COLUMNS:
            mean, cv = r.get(f"{k}_mean"), r.get(f"{k}_cvar10")
            cells.append("–" if mean is None or mean != mean else
                         f"{mean:.2f}" + (f" (CVaR {cv:.2f})" if cv is not None and cv == cv else ""))
        lines.append(f"| {r['scenario_id']} | {r['method']} | {r['condition_id']} | {r['n']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n\nCVaR: en kötü %10 seed'in ortalaması.\n"
