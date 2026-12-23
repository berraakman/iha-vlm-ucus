import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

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

_KIND_INDEX: Final[dict[SubGoalKind, int]] = {
    SubGoalKind.GOTO: 0,
    SubGoalKind.OBSERVE: 1,
    SubGoalKind.ORBIT: 2,
    SubGoalKind.SURVEY: 3,
    SubGoalKind.RETURN: 4,
    SubGoalKind.LOITER: 5,
}
_GEN_INDEX: Final[dict[str, float]] = {"dubins3d": 0.0, "hybrid_astar": 0.5, "opt": 1.0}
_DOUBT_MAP: Final[dict[ClaimStatus, float]] = {
    ClaimStatus.SUPPORTED: 0.0,
    ClaimStatus.UNKNOWN: 0.45,
    ClaimStatus.STALE: 0.55,
    ClaimStatus.CONFLICT: 0.85,
    ClaimStatus.CONTRADICTED: 1.0,
}
_DEFAULT_CRUISE_MPS: Final[float] = 25.0
_MIN_WIND_MAG_MPS: Final[float] = 0.1
_DEFAULT_CLEARANCE_M: Final[float] = 200.0


@dataclass(frozen=True, slots=True)
class FeatureConfig:
    max_candidates: int = 8
    per_cand_dim: int = 9
    global_dim: int = 12

    @property
    def obs_dim(self) -> int:
        return self.global_dim + self.max_candidates * self.per_cand_dim


def extract_selection_features(
    candidates: CandidateSet,
    evaluations: EvaluationSet,
    grounding: GroundingResult,
    state: VehicleState,
    goal: SubGoal | None = None,
    platform: PlatformLimits | None = None,
    config: FeatureConfig | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    cfg = config if config is not None else FeatureConfig()
    K = cfg.max_candidates
    obs = np.zeros(cfg.obs_dim, dtype=np.float32)
    mask = np.zeros(K, dtype=bool)

    v_c = platform.v_cruise_mps if platform else _DEFAULT_CRUISE_MPS
    alt_norm = float(np.clip(state.altitude_m / 200.0, 0.0, 2.0))
    va_norm = float(np.clip(state.airspeed_mps / max(v_c, 1.0), 0.0, 2.0))
    wn, we = state.wind_ned[0], state.wind_ned[1]
    w_mag = math.hypot(wn, we)
    w_rel = math.cos(math.atan2(we, wn) - state.heading_rad) if w_mag > _MIN_WIND_MAG_MPS else 0.0

    if goal is not None:
        dist_g = math.hypot(
            goal.target_ned[0] - state.position_ned[0],
            goal.target_ned[1] - state.position_ned[1],
        )
        kind_norm = _KIND_INDEX.get(goal.kind, 0) / 5.0
        min_dur = min(1.0, goal.min_duration_s / 60.0)
    else:
        dist_g, kind_norm, min_dur = 0.0, 0.0, 0.0

    doubts = [_DOUBT_MAP.get(c.status, 0.5) for c in grounding.claims]
    doubt_mean = float(sum(doubts) / len(doubts)) if doubts else 0.0
    doubt_max = float(max(doubts, default=0.0))
    frac_ungr = (
        sum(1 for c in grounding.claims if c.status != ClaimStatus.SUPPORTED)
        / len(grounding.claims)
        if grounding.claims
        else 0.0
    )

    evals = evaluations.evaluations[:K]
    cand_by_id = {c.traj_id: c for c in candidates.candidates}
    feasible_evals = [e for e in evals if e.feasible]
    feasible_frac = len(feasible_evals) / max(1, len(evals))

    obs[0 : cfg.global_dim] = np.array(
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
        min_clear = float(extra_map.get("min_nofly_clearance_m", _DEFAULT_CLEARANCE_M))
        base = cfg.global_dim + i * cfg.per_cand_dim
        obs[base : base + cfg.per_cand_dim] = np.array(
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
