import math
from collections.abc import Iterable
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from uavlm.interfaces import PlatformLimits, WorldMap
from uavlm.runtime.loop import RunRecord

FAST_MODULES: Final[tuple[str, ...]] = ("estimator", "controller", "gate", "tracker")
MID_MODULES: Final[tuple[str, ...]] = ("generator", "evaluator", "selector", "supervisor")
SLOW_MODULES: Final[tuple[str, ...]] = ("coverage", "interpreter", "grounder")

HIGHER_IS_BETTER: Final[dict[str, bool]] = {
    "success": True,
    "progress": True,
    "evidence_linked_ratio": True,
    "visual_evidence_linked_ratio": True,
    "crashed": False,
    "envelope_violations": False,
    "envelope_violation_s": False,
    "nofly_incursions": False,
    "nofly_incursion_s": False,
    "tracking_rms_m": False,
    "tracking_max_m": False,
    "tracking_time_rms_m": False,
    "energy_wh": False,
    "energy_wh_per_km": False,
    "battery_used_frac": False,
    "fallback_ratio": False,
    "gate_timeouts": False,
    "deadline_overruns": False,
    "latency_fast_p95_ms": False,
    "latency_mid_p95_ms": False,
    "latency_slow_p95_ms": False,
    "ekf_pos_rms_m": False,
    "ekf_wind_rms_mps": False,
    "evidence_age_mean_s": False,
    "mission_time_s": False,
}

_MIN_POLYLINE_POINTS: Final[int] = 2
_BANK_TOL_RAD: Final[float] = math.radians(1.0)
_GAMMA_TOL_RAD: Final[float] = math.radians(0.5)
_P95_PERCENTILE: Final[float] = 95.0
_MS_PER_S: Final[float] = 1000.0
_M_PER_KM: Final[float] = 1000.0


def _episodes(mask: NDArray[np.bool_]) -> int:
    if mask.size == 0:
        return 0
    return int(mask[0]) + int(np.count_nonzero(mask[1:] & ~mask[:-1]))


def _polyline_dist(
    points: NDArray[np.float64],
    line: NDArray[np.float64],
) -> NDArray[np.float64]:
    a, b = line[:-1], line[1:]
    ab = b - a
    ll = np.einsum("ij,ij->i", ab, ab)
    ll = np.where(ll == 0.0, 1e-9, ll)
    ap = points[:, None, :] - a[None, :, :]
    t = np.clip(np.einsum("nij,ij->ni", ap, ab) / ll[None, :], 0.0, 1.0)
    closest = a[None, :, :] + t[..., None] * ab[None, :, :]
    return np.linalg.norm(points[:, None, :] - closest, axis=2).min(axis=1)


def _ancestor_types(
    prov: dict[str, tuple[str, tuple[str, ...]]],
    cache: dict[str, frozenset[str]],
    msg_id: str,
) -> frozenset[str]:
    if msg_id in cache:
        return cache[msg_id]
    stack: list[str] = [msg_id]
    seen: set[str] = set()
    types: set[str] = set()
    while stack:
        mid = stack.pop()
        if mid in seen:
            continue
        seen.add(mid)
        if mid in cache:
            types |= cache[mid]
            continue
        entry = prov.get(mid)
        if entry is None:
            continue
        types.add(entry[0])
        stack.extend(entry[1])
    out = frozenset(types)
    cache[msg_id] = out
    return out


def _envelope_metrics(
    pos: NDArray[np.float64],
    va: NDArray[np.float64],
    bank: NDArray[np.float64],
    gamma: NDArray[np.float64],
    platform: PlatformLimits,
    world: WorldMap | None,
    min_safe_altitude_m: float,
    dt: float,
) -> dict[str, Any]:
    n = len(pos)
    alt = -pos[:, 2]
    checks: dict[str, NDArray[np.bool_]] = {
        "airspeed": (va < platform.v_min_mps) | (va > platform.v_max_mps),
        "bank": bank > platform.bank_max_rad + _BANK_TOL_RAD,
        "climb": gamma > platform.climb_angle_max_rad + _GAMMA_TOL_RAD,
        "descent": gamma < -platform.descent_angle_max_rad - _GAMMA_TOL_RAD,
        "altitude": alt < min_safe_altitude_m,
    }
    out: dict[str, Any] = {}
    any_v = np.zeros(n, dtype=np.bool_)
    for name, mask in checks.items():
        out[f"viol_{name}_s"] = float(mask.sum() * dt)
        any_v |= mask
    out["envelope_violations"] = sum(_episodes(m) for m in checks.values())
    out["envelope_violation_s"] = float(any_v.sum() * dt)
    nofly = np.zeros(n, dtype=np.bool_)
    if world is not None:
        for o in world.objects:
            if "no_fly" in o.tags:
                nofly |= (
                    np.hypot(pos[:, 0] - o.position_ned[0], pos[:, 1] - o.position_ned[1])
                    < o.radius_m
                )
    out["nofly_incursions"] = _episodes(nofly)
    out["nofly_incursion_s"] = float(nofly.sum() * dt)
    return out


def _tracking_metrics(
    rec: RunRecord,
    pos: NDArray[np.float64],
    modes: NDArray[Any],
) -> dict[str, float | None]:
    c = rec.cols
    n = len(pos)
    errs = np.full(n, np.nan, dtype=np.float64)
    time_errs = np.full(n, np.nan, dtype=np.float64)
    t_arr = np.asarray(c["t"], dtype=np.float64)
    by_traj: dict[str, list[int]] = {}
    for i, tid in enumerate(c["ref_traj"]):
        if tid is not None and tid in rec.trajectories and modes[i] == "nominal":
            by_traj.setdefault(tid, []).append(i)
    for tid, idx in by_traj.items():
        line = np.asarray(rec.trajectories[tid], dtype=np.float64)
        if len(line) >= _MIN_POLYLINE_POINTS:
            errs[idx] = _polyline_dist(pos[idx], line)
            tt = rec.trajectory_times.get(tid)
            if tt is not None and len(tt) == len(line):
                tt_arr = np.asarray(tt, dtype=np.float64)
                ref_p = np.column_stack(
                    [np.interp(t_arr[idx], tt_arr, line[:, j]) for j in range(3)]
                )
                time_errs[idx] = np.linalg.norm(pos[idx] - ref_p, axis=1)
    valid = errs[~np.isnan(errs)]
    tvalid = time_errs[~np.isnan(time_errs)]
    return {
        "tracking_rms_m": float(np.sqrt(np.mean(valid**2))) if valid.size else None,
        "tracking_max_m": float(valid.max()) if valid.size else None,
        "tracking_time_rms_m": float(np.sqrt(np.mean(tvalid**2))) if tvalid.size else None,
    }


def _latency_metrics(rec: RunRecord, modes: NDArray[Any], dt: float) -> dict[str, Any]:
    group_budgets = {
        "fast": dt * _MS_PER_S,
        "mid": rec.mid_period_s * _MS_PER_S,
        "slow": rec.slow_period_s * _MS_PER_S,
    }
    out: dict[str, Any] = {}
    overruns = 0
    for group, mods in (("fast", FAST_MODULES), ("mid", MID_MODULES), ("slow", SLOW_MODULES)):
        series = [
            np.asarray(rec.timings_ms[m], dtype=np.float64)
            for m in mods
            if rec.timings_ms.get(m, ())
        ]
        if series:
            min_len = min(len(s) for s in series)
            totals: NDArray[np.float64] = np.sum([s[:min_len] for s in series], axis=0)
            out[f"latency_{group}_mean_ms"] = float(totals.mean())
            out[f"latency_{group}_p95_ms"] = float(np.percentile(totals, _P95_PERCENTILE))
            out[f"latency_{group}_max_ms"] = float(totals.max())
            # Slow async VLM profiles simulate latency in sim-time rather than fast-loop wall time
            if group != "slow":
                overruns += int(np.count_nonzero(totals > group_budgets[group]))
        else:
            out[f"latency_{group}_mean_ms"] = None
            out[f"latency_{group}_p95_ms"] = None
            out[f"latency_{group}_max_ms"] = None
    for m, vals in rec.timings_ms.items():
        arr = np.asarray(vals, dtype=np.float64)
        out[f"lat_{m}_p95_ms"] = float(np.percentile(arr, _P95_PERCENTILE)) if arr.size else None
    out["deadline_overruns"] = overruns
    out["gate_timeouts"] = sum(
        v for k, v in rec.gate_reasons.items() if "expired" in k or "solver_status=timeout" in k
    )
    active = np.array([g is not None for g in rec.cols["goal_id"]], dtype=np.bool_)
    out["fallback_ratio"] = float(np.mean(modes[active] == "fallback")) if active.any() else 0.0
    return out


def _explainability_metrics(rec: RunRecord) -> dict[str, Any]:
    c = rec.cols
    prov = rec.provenance
    has_plan = any(v[0] == "SemanticPlan" for v in prov.values())
    need = {"SensorFrame", "VehicleState", "Selection"} | ({"SemanticPlan"} if has_plan else set())
    need_visual = need | {"CameraFrame", "GroundingResult"}
    cache: dict[str, frozenset[str]] = {}
    nominal = [cid for cid, m in zip(c["cmd_id"], c["mode"], strict=True) if m == "nominal"]
    linked = sum(1 for cid in nominal if need <= _ancestor_types(prov, cache, cid))
    vis_linked = sum(1 for cid in nominal if need_visual <= _ancestor_types(prov, cache, cid))
    out: dict[str, Any] = {
        "evidence_linked_ratio": linked / len(nominal) if nominal else None,
        "visual_evidence_linked_ratio": vis_linked / len(nominal) if nominal else None,
        "counterfactual_consistency": None,
        "rejected_candidates": len(rec.rejected),
    }
    if rec.profile_stats is not None:
        for pk, pv in rec.profile_stats.items():
            out[f"profile_{pk}"] = pv
    return out


def compute_metrics(
    rec: RunRecord,
    platform: PlatformLimits,
    world: WorldMap | None = None,
    min_safe_altitude_m: float | None = None,
) -> dict[str, Any]:
    safe_alt = platform.min_safe_altitude_m if min_safe_altitude_m is None else min_safe_altitude_m
    c = rec.cols
    n = len(c["t"])
    dt = rec.fast_dt_s
    statuses = [g["status"] for g in rec.tracker_summary.values()]
    out: dict[str, Any] = {
        "scenario_id": rec.scenario_id,
        "method": rec.method,
        "seed": rec.seed,
        "steps": n,
        "success": float(rec.mission_complete and not rec.crashed),
        "progress": rec.mission_progress,
        "goals_total": len(statuses),
        "goals_completed": statuses.count("completed"),
        "goals_timeout": statuses.count("timeout"),
        "goals_skipped": statuses.count("skipped"),
        "crashed": float(rec.crashed),
        "mission_time_s": rec.end_time,
    }
    if n == 0:
        return out

    pos = np.asarray(c["pos"], dtype=np.float64)
    va = np.asarray(c["airspeed"], dtype=np.float64)
    bank = np.abs(np.asarray(c["rpy"], dtype=np.float64)[:, 0])
    gamma = np.asarray(c["gamma"], dtype=np.float64)
    modes = np.asarray(c["mode"])

    out.update(_envelope_metrics(pos, va, bank, gamma, platform, world, safe_alt, dt))
    out.update(_tracking_metrics(rec, pos, modes))

    dist_km = float(np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1).sum()) / _M_PER_KM
    out["energy_wh"] = rec.energy_wh
    out["distance_km"] = dist_km
    out["energy_wh_per_km"] = rec.energy_wh / dist_km if dist_km > 0.0 else None
    out["battery_used_frac"] = rec.energy_wh / platform.battery_wh

    out.update(_latency_metrics(rec, modes, dt))
    out.update(_explainability_metrics(rec))

    est = np.asarray(c["est_pos"], dtype=np.float64)
    out["ekf_pos_rms_m"] = float(np.sqrt(np.mean(np.sum((est - pos) ** 2, axis=1))))
    if c.get("wind_true", ()):
        ew = np.asarray(c["est_wind"], dtype=np.float64)[:, :2]
        tw = np.asarray(c["wind_true"], dtype=np.float64)[:, :2]
        half = n // 2
        out["ekf_wind_rms_mps"] = float(
            np.sqrt(np.mean(np.sum((ew[half:] - tw[half:]) ** 2, axis=1)))
        )
    out["evidence_age_mean_s"] = float(np.mean(c["est_age"]))
    return out


def cvar(
    values: Iterable[float | None],
    *,
    higher_is_better: bool,
    alpha: float = 0.1,
) -> float | None:
    if not (0.0 < alpha <= 1.0):
        msg = f"alpha must be in (0, 1], got {alpha}"
        raise ValueError(msg)
    cleaned: list[float] = []
    for x in values:
        if x is None:
            continue
        fx = float(x)
        if math.isfinite(fx):
            cleaned.append(fx)
    v = np.asarray(cleaned, dtype=np.float64)
    if v.size == 0:
        return None
    k = max(1, math.ceil(alpha * v.size))
    v = np.sort(v)
    worst = v[:k] if higher_is_better else v[-k:]
    return float(worst.mean())
