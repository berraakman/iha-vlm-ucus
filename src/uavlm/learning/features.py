"""Feature extraction for learned candidate selection (S4/S5)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from uavlm.interfaces import (
    CandidateSet,
    ClaimStatus,
    EvaluationSet,
    GroundingResult,
    PlatformLimits,
    SubGoal,
    SubGoalKind,
    VehicleState,
)

_KIND_INDEX = {
    SubGoalKind.GOTO: 0,
    SubGoalKind.OBSERVE: 1,
    SubGoalKind.ORBIT: 2,
    SubGoalKind.SURVEY: 3,
    SubGoalKind.RETURN: 4,
    SubGoalKind.LOITER: 5,
}
_GEN_INDEX = {"dubins3d": 0.0, "hybrid_astar": 0.5, "opt": 1.0}


@dataclass(frozen=True)
class FeatureConfig:
    max_candidates: int = 8
    per_cand_dim: int = 9  # [present, feasible, risk, energy_norm, obs_q, effort_norm, dur_norm, gen_code, min_clear_norm]
    global_dim: int = 12   # [alt_norm, va_norm, wind_mag, wind_rel, dist_goal, goal_kind_norm, min_dur, doubt_mean, doubt_max, frac_ungrounded, feasible_frac, age_s]

    @property
    def obs_dim(self) -> int:
        return self.global_dim + self.max_candidates * self.per_cand_dim


def extract_selection_features(
    candidates: CandidateSet,
    evaluations: EvaluationSet,
    grounding: GroundingResult,
    state: VehicleState,
    goal: Optional[SubGoal] = None,
    platform: Optional[PlatformLimits] = None,
    config: FeatureConfig = FeatureConfig(),
) -> tuple[np.ndarray, np.ndarray]:
    """Build fixed-size observation vector ``obs`` and boolean ``action_mask`` of shape ``(K_max,)``."""
    K = config.max_candidates
    obs = np.zeros(config.obs_dim, dtype=np.float32)
    mask = np.zeros(K, dtype=bool)

    v_c = platform.v_cruise_mps if platform else 25.0
    alt_norm = float(np.clip(state.altitude_m / 200.0, 0.0, 2.0))
    va_norm = float(np.clip(state.airspeed_mps / max(v_c, 1.0), 0.0, 2.0))
    wn, we = state.wind_ned[0], state.wind_ned[1]
    w_mag = math.hypot(wn, we)
    w_rel = math.cos(math.atan2(we, wn) - state.heading_rad) if w_mag > 0.1 else 0.0

    if goal is not None:
        dist_g = math.hypot(goal.target_ned[0] - state.position_ned[0], goal.target_ned[1] - state.position_ned[1])
        kind_norm = _KIND_INDEX.get(goal.kind, 0) / 5.0
        min_dur = min(1.0, goal.min_duration_s / 60.0)
    else:
        dist_g, kind_norm, min_dur = 0.0, 0.0, 0.0

    doubt_map = {
        ClaimStatus.SUPPORTED: 0.0,
        ClaimStatus.UNKNOWN: 0.45,
        ClaimStatus.STALE: 0.55,
        ClaimStatus.CONFLICT: 0.85,
        ClaimStatus.CONTRADICTED: 1.0,
    }
    doubts = [doubt_map.get(c.status, 0.5) for c in grounding.claims]
    doubt_mean = float(sum(doubts) / len(doubts)) if doubts else 0.0
    doubt_max = float(max(doubts, default=0.0))
    frac_ungr = (
        sum(1 for c in grounding.claims if c.status != ClaimStatus.SUPPORTED) / len(grounding.claims)
        if grounding.claims
        else 0.0
    )

    evals = evaluations.evaluations[:K]
    cand_by_id = {c.traj_id: c for c in candidates.candidates}
    feasible_evals = [e for e in evals if e.feasible]
    feasible_frac = len(feasible_evals) / max(1, len(evals))

    obs[0:12] = np.array(
        [
            alt_norm,
            va_norm,
            min(2.0, w_mag / 10.0),
            w_rel,
            min(2.0, dist_g / 1000.0),
            kind_norm,
            min_dur,
            doubt_mean,
            doubt_max,
            frac_ungr,
            feasible_frac,
            min(2.0, state.age_s),
        ],
        dtype=np.float32,
    )

    e_max = max((e.energy_wh for e in evals), default=1.0) or 1.0
    eff_max = max((e.tracking_effort for e in evals), default=1.0) or 1.0

    for i, ev in enumerate(evals):
        mask[i] = bool(ev.feasible)
        tr = cand_by_id.get(ev.traj_id)
        dur = (tr.times[-1] - tr.times[0]) if tr is not None else 0.0
        gen_code = _GEN_INDEX.get(tr.generator, 0.25) if tr is not None else 0.0
        extra_map = dict(ev.extra)
        min_clear = float(extra_map.get("min_nofly_clearance_m", 200.0))
        base = config.global_dim + i * config.per_cand_dim
        obs[base : base + config.per_cand_dim] = np.array(
            [
                1.0,
                1.0 if ev.feasible else 0.0,
                min(5.0, ev.risk),
                min(2.0, ev.energy_wh / e_max),
                float(np.clip(ev.observation_quality, 0.0, 1.0)),
                min(2.0, ev.tracking_effort / eff_max),
                min(2.0, dur / 60.0),
                gen_code,
                float(np.clip(min_clear / 200.0, -1.0, 2.0)),
            ],
            dtype=np.float32,
        )

    return obs, mask
