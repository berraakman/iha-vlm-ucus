import itertools
from dataclasses import dataclass
from typing import Final

from uavlm.interfaces import (
    CandidateEvaluation,
    CandidateSet,
    ClaimStatus,
    EvaluationSet,
    GroundingResult,
    Header,
    PlatformLimits,
    Selection,
    SubGoal,
    SubGoalKind,
    VehicleState,
    WorldMap,
)

_ORBIT_KINDS: Final[tuple[SubGoalKind, ...]] = (
    SubGoalKind.OBSERVE,
    SubGoalKind.ORBIT,
    SubGoalKind.SURVEY,
    SubGoalKind.LOITER,
)

_STATUS_DOUBT: Final[dict[ClaimStatus, float]] = {
    ClaimStatus.SUPPORTED: 0.0,
    ClaimStatus.UNKNOWN: 0.45,
    ClaimStatus.STALE: 0.55,
    ClaimStatus.CONFLICT: 0.85,
    ClaimStatus.CONTRADICTED: 1.0,
}

_FAMILY_TAGS: Final[tuple[str, ...]] = (
    "-cw",
    "-ccw",
    "-det-left",
    "-det-right",
    "-direct",
    "-eco",
    "-astar",
)

_INFEASIBLE_SCORE: Final[float] = -1e6
_HYSTERESIS_BONUS: Final[float] = 0.08
_DOUBT_NOTE_THRESHOLD: Final[float] = 0.05
_STAMP_EPS: Final[float] = 1e-9


@dataclass(frozen=True, slots=True)
class SelectorWeights:
    risk: float = 3.0
    energy: float = 0.8
    observation: float = 1.4
    effort: float = 0.7
    doubt_obs_boost: float = 1.5
    doubt_risk_boost: float = 1.5


class RuleBasedSelector:
    source: Final[str] = "M11-rule"

    def __init__(self, weights: SelectorWeights | None = None) -> None:
        self.w = weights if weights is not None else SelectorWeights()
        self._ids = itertools.count(1)
        self._last_goal_id: str | None = None
        self._last_family: str | None = None
        self._last_stamp: float = -1e9

    def reset(self) -> None:
        self._ids = itertools.count(1)
        self._last_goal_id = None
        self._last_family = None
        self._last_stamp = -1e9

    @staticmethod
    def _family(traj_id: str, generator: str) -> str:
        for tag in _FAMILY_TAGS:
            if traj_id.endswith(tag):
                return f"{generator}{tag}"
        return generator

    def select(
        self,
        candidates: CandidateSet,
        evaluations: EvaluationSet,
        grounding: GroundingResult,
        state: VehicleState,
        goal: SubGoal | None = None,
        platform: PlatformLimits | None = None,
        world: WorldMap | None = None,
    ) -> Selection:
        del platform, world
        seq = next(self._ids)
        hdr = Header(
            msg_id=f"SE-{seq:06d}",
            source=self.source,
            stamp=state.time,
            parent_ids=(
                candidates.header.msg_id,
                evaluations.header.msg_id,
                grounding.header.msg_id,
            ),
        )
        feasible = [e for e in evaluations.evaluations if e.feasible]
        n_total = len(evaluations.evaluations)
        n_rej = n_total - len(feasible)

        if not feasible:
            reasons = [
                v
                for e in evaluations.evaluations
                if (v := e.first_violation) is not None and v != ""
            ]
            sample = reasons[0] if reasons else "kısıt ihlali"
            return Selection(
                header=hdr,
                selected_traj_id=None,
                scores=tuple((e.traj_id, _INFEASIBLE_SCORE) for e in evaluations.evaluations),
                policy="rule_based",
                reason=f"uygun aday yok ({n_rej}/{n_total} elendi; ilk neden: {sample})",
            )

        doubts = [
            _STATUS_DOUBT.get(c.status, 0.5) * (0.5 + 0.5 * (1.0 - c.calibrated_confidence))
            for c in grounding.claims
        ]
        doubt = 0.5 * max(doubts, default=0.0) + 0.5 * (
            sum(doubts) / len(doubts) if doubts else 0.0
        )

        w_risk = self.w.risk + doubt * self.w.doubt_risk_boost
        obs_scale = 1.25 if (goal is not None and goal.kind in _ORBIT_KINDS) else 0.7
        w_obs = self.w.observation * obs_scale + doubt * self.w.doubt_obs_boost

        e_max = max((e.energy_wh for e in feasible), default=1.0) or 1.0
        eff_max = max((e.tracking_effort for e in feasible), default=1.0) or 1.0

        gen_by_id = {c.traj_id: c.generator for c in candidates.candidates}
        same_goal = (
            self._last_goal_id == candidates.goal_id and state.time > self._last_stamp + _STAMP_EPS
        )
        scores: list[tuple[str, float]] = []
        best_eval: CandidateEvaluation = feasible[0]
        best_score = -1e18

        for e in evaluations.evaluations:
            if not e.feasible:
                scores.append((e.traj_id, _INFEASIBLE_SCORE))
                continue
            fam = self._family(e.traj_id, gen_by_id.get(e.traj_id, ""))
            hyst = _HYSTERESIS_BONUS if (same_goal and self._last_family == fam) else 0.0
            sc = (
                w_obs * e.observation_quality
                - w_risk * e.risk
                - self.w.energy * (e.energy_wh / e_max)
                - self.w.effort * (e.tracking_effort / eff_max)
                + hyst
            )
            scores.append((e.traj_id, float(sc)))
            if sc > best_score:
                best_score = sc
                best_eval = e

        gen = gen_by_id.get(best_eval.traj_id, "aday")
        if state.time > self._last_stamp + _STAMP_EPS:
            self._last_goal_id = candidates.goal_id
            self._last_family = self._family(best_eval.traj_id, gen)
            self._last_stamp = state.time
        rej_note = f", {n_rej}/{n_total} aday elendi" if n_rej else ""
        doubt_note = f", iddia şüphesi {doubt:.2f}" if doubt > _DOUBT_NOTE_THRESHOLD else ""
        reason = (
            f"{gen} seçildi: risk {best_eval.risk:.2f}, enerji {best_eval.energy_wh:.2f} Wh, "
            f"gözlem {best_eval.observation_quality:.2f}{doubt_note}{rej_note}"
        )
        return Selection(
            header=hdr,
            selected_traj_id=best_eval.traj_id,
            scores=tuple(scores),
            policy="rule_based",
            reason=reason,
        )
