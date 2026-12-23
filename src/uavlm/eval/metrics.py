"""The six project metrics (+ estimation quality) computed from a RunRecord, and CVaR aggregation.

1. Task success        success, progress (partial), goals completed / timed out / skipped
2. Envelope compliance violation episodes and seconds (airspeed, bank, air-relative flight-path
                       angle, minimum altitude) + no-fly incursions; uses ground truth
3. Tracking error      RMS / max 3D distance between true position and the active reference
4. Energy              Wh drawn from the battery (simulator power model), Wh per km
5. Compute latency     per-module mean / p95 / max [ms], deadline overruns, gate timeouts
6. Explainability      share of NOMINAL commands whose parent chain reaches a SensorFrame and a
                       Selection (and the SemanticPlan when one exists). Counterfactual
                       consistency comes from Berra's uavlm.xai (S7) and is left as None here.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Optional

import numpy as np

from uavlm.interfaces import PlatformLimits, WorldMap
from uavlm.runtime.loop import RunRecord

FAST_MODULES = ("estimator", "controller", "gate", "tracker")
MID_MODULES = ("generator", "evaluator", "selector", "supervisor")
SLOW_MODULES = ("coverage", "interpreter", "grounder")

# metric -> True if higher is better (used for CVaR direction)
HIGHER_IS_BETTER = {
    "success": True,
    "progress": True,
    "evidence_linked_ratio": True,
    "envelope_violations": False,
    "envelope_violation_s": False,
    "nofly_incursion_s": False,
    "tracking_rms_m": False,
    "tracking_max_m": False,
    "energy_wh": False,
    "fallback_ratio": False,
    "deadline_overruns": False,
    "latency_fast_p95_ms": False,
    "latency_mid_p95_ms": False,
    "latency_slow_p95_ms": False,
    "ekf_pos_rms_m": False,
    "ekf_wind_rms_mps": False,
    "mission_time_s": False,
}


def _episodes(mask: np.ndarray) -> int:
    if mask.size == 0:
        return 0
    return int(mask[0]) + int(np.count_nonzero(mask[1:] & ~mask[:-1]))


def _polyline_dist(points: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Min 3D distance from each point (N,3) to a polyline (M,3)."""
    a, b = line[:-1], line[1:]
    ab = b - a
    ll = np.einsum("ij,ij->i", ab, ab)
    ll = np.where(ll == 0, 1e-9, ll)
    ap = points[:, None, :] - a[None, :, :]
    t = np.clip(np.einsum("nij,ij->ni", ap, ab) / ll[None, :], 0.0, 1.0)
    closest = a[None, :, :] + t[..., None] * ab[None, :, :]
    return np.linalg.norm(points[:, None, :] - closest, axis=2).min(axis=1)


def _ancestor_types(prov: dict[str, tuple[str, tuple[str, ...]]], cache: dict[str, frozenset[str]],
                    msg_id: str) -> frozenset[str]:
    if msg_id in cache:
        return cache[msg_id]
    stack, seen, types = [msg_id], set(), set()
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


def compute_metrics(rec: RunRecord, platform: PlatformLimits, world: Optional[WorldMap] = None,
                    min_safe_altitude_m: float = 30.0) -> dict[str, Any]:
    c = rec.cols
    n = len(c["t"])
    dt = rec.fast_dt_s
    out: dict[str, Any] = {"scenario_id": rec.scenario_id, "method": rec.method, "seed": rec.seed, "steps": n}

    # 1. task success
    statuses = [g["status"] for g in rec.tracker_summary.values()]
    out["success"] = float(rec.mission_complete and not rec.crashed)
    out["progress"] = rec.mission_progress
    out["goals_total"] = len(statuses)
    out["goals_completed"] = statuses.count("completed")
    out["goals_timeout"] = statuses.count("timeout")
    out["goals_skipped"] = statuses.count("skipped")
    out["crashed"] = float(rec.crashed)
    out["mission_time_s"] = rec.end_time

    if n == 0:
        return out
    pos = np.asarray(c["pos"], dtype=float)
    va = np.asarray(c["airspeed"], dtype=float)
    bank = np.abs(np.asarray(c["rpy"], dtype=float)[:, 0])
    gamma = np.asarray(c["gamma"], dtype=float)
    alt = -pos[:, 2]

    # 2. envelope compliance (small tolerances for sensor-level noise in the definition)
    checks = {
        "airspeed": (va < platform.v_min_mps) | (va > platform.v_max_mps),
        "bank": bank > platform.bank_max_rad + math.radians(1.0),
        "climb": gamma > platform.climb_angle_max_rad + math.radians(0.5),
        "descent": gamma < -platform.descent_angle_max_rad - math.radians(0.5),
        "altitude": alt < min_safe_altitude_m,
    }
    any_v = np.zeros(n, dtype=bool)
    for name, mask in checks.items():
        out[f"viol_{name}_s"] = float(mask.sum() * dt)
        any_v |= mask
    out["envelope_violations"] = sum(_episodes(m) for m in checks.values())
    out["envelope_violation_s"] = float(any_v.sum() * dt)
    nofly = np.zeros(n, dtype=bool)
    if world is not None:
        for o in world.objects:
            if "no_fly" in o.tags:
                nofly |= np.hypot(pos[:, 0] - o.position_ned[0], pos[:, 1] - o.position_ned[1]) < o.radius_m
    out["nofly_incursions"] = _episodes(nofly)
    out["nofly_incursion_s"] = float(nofly.sum() * dt)

    # 3. tracking error against the active accepted reference
    errs = np.full(n, np.nan)
    refs = c["ref_traj"]
    by_traj: dict[str, list[int]] = {}
    for i, tid in enumerate(refs):
        if tid is not None and tid in rec.trajectories:
            by_traj.setdefault(tid, []).append(i)
    for tid, idx in by_traj.items():
        line = np.asarray(rec.trajectories[tid], dtype=float)
        if len(line) >= 2:
            errs[idx] = _polyline_dist(pos[idx], line)
    valid = errs[~np.isnan(errs)]
    out["tracking_rms_m"] = float(np.sqrt(np.mean(valid**2))) if valid.size else None
    out["tracking_max_m"] = float(valid.max()) if valid.size else None

    # 4. energy
    out["energy_wh"] = rec.energy_wh
    dist_km = float(np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1).sum()) / 1000.0
    out["distance_km"] = dist_km
    out["energy_wh_per_km"] = rec.energy_wh / dist_km if dist_km > 0 else None
    out["battery_used_frac"] = rec.energy_wh / platform.battery_wh

    # 5. compute latency
    budgets = {**{m: dt * 1000 for m in FAST_MODULES}, **{m: 1000.0 for m in MID_MODULES + SLOW_MODULES}}
    overruns = 0
    for group, mods in (("fast", FAST_MODULES), ("mid", MID_MODULES), ("slow", SLOW_MODULES)):
        vals = np.concatenate([np.asarray(rec.timings_ms[m]) for m in mods if rec.timings_ms.get(m)] or [np.array([])])
        out[f"latency_{group}_mean_ms"] = float(vals.mean()) if vals.size else None
        out[f"latency_{group}_p95_ms"] = float(np.percentile(vals, 95)) if vals.size else None
        out[f"latency_{group}_max_ms"] = float(vals.max()) if vals.size else None
    for m, vals in rec.timings_ms.items():
        arr = np.asarray(vals)
        out[f"lat_{m}_p95_ms"] = float(np.percentile(arr, 95)) if arr.size else None
        if m in budgets:
            overruns += int(np.count_nonzero(arr > budgets[m]))
    out["deadline_overruns"] = overruns
    out["gate_timeouts"] = sum(v for k, v in rec.gate_reasons.items() if "expired" in k)
    modes = np.asarray(c["mode"])
    active = np.asarray([g is not None for g in c["goal_id"]])
    out["fallback_ratio"] = float(np.mean(modes[active] == "fallback")) if active.any() else 0.0

    # 6. explainability
    prov = rec.provenance
    has_plan = any(v[0] == "SemanticPlan" for v in prov.values())
    need = {"SensorFrame", "VehicleState", "Selection"} | ({"SemanticPlan"} if has_plan else set())
    cache: dict[str, frozenset[str]] = {}
    nominal = [cid for cid, m in zip(c["cmd_id"], c["mode"]) if m == "nominal"]
    linked = sum(1 for cid in nominal if need <= _ancestor_types(prov, cache, cid))
    out["evidence_linked_ratio"] = linked / len(nominal) if nominal else None
    out["counterfactual_consistency"] = None  # filled by uavlm.xai (Berra, S7)
    out["rejected_candidates"] = len(rec.rejected)

    # estimation quality (EKF vs truth)
    est = np.asarray(c["est_pos"], dtype=float)
    out["ekf_pos_rms_m"] = float(np.sqrt(np.mean(np.sum((est - pos) ** 2, axis=1))))
    if c.get("wind_true"):
        ew = np.asarray(c["est_wind"], dtype=float)[:, :2]
        tw = np.asarray(c["wind_true"], dtype=float)[:, :2]
        half = n // 2  # wind needs manoeuvres to converge: score the second half
        out["ekf_wind_rms_mps"] = float(np.sqrt(np.mean(np.sum((ew[half:] - tw[half:]) ** 2, axis=1))))
    out["evidence_age_mean_s"] = float(np.mean(c["est_age"]))
    return out


def cvar(values: Iterable[float], higher_is_better: bool, alpha: float = 0.1) -> Optional[float]:
    """Mean of the worst ``alpha`` share of the values (at least one value)."""
    v = np.asarray([x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))], dtype=float)
    if v.size == 0:
        return None
    k = max(1, int(math.ceil(alpha * v.size)))
    v = np.sort(v)
    worst = v[:k] if higher_is_better else v[-k:]
    return float(worst.mean())
