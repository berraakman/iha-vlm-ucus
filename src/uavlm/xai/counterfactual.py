import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Final

from uavlm.interfaces import (
    CandidateSet,
    ClaimStatus,
    EvaluationSet,
    GroundingResult,
    Header,
    Selection,
    VehicleState,
)

type Decide = Callable[[GroundingResult], Selection]

_DOUBT: Final[dict[ClaimStatus, float]] = {
    ClaimStatus.SUPPORTED: 0.0,
    ClaimStatus.UNKNOWN: 0.5,
    ClaimStatus.STALE: 0.5,
    ClaimStatus.CONFLICT: 1.0,
    ClaimStatus.CONTRADICTED: 1.0,
}


@dataclass(frozen=True, slots=True)
class ClaimEffect:
    claim_id: str
    status: ClaimStatus
    before: str | None
    after: str | None
    score_shift: float

    @property
    def decisive(self) -> bool:
        return self.before != self.after


def claim_effects(grounding: GroundingResult, decide: Decide) -> tuple[ClaimEffect, ...]:
    base = decide(grounding)
    if decide(grounding).selected_traj_id != base.selected_traj_id:
        msg = "decide() is not repeatable: the same input gave two different selections"
        raise ValueError(msg)
    scores = dict(base.scores)
    out: list[ClaimEffect] = []
    for claim in grounding.claims:
        without = replace(grounding, claims=tuple(x for x in grounding.claims if x is not claim))
        new = decide(without)
        after = dict(new.scores)
        shift = max(
            (
                abs(after[t] - scores[t]) if t in after and t in scores else math.inf
                for t in after.keys() | scores.keys()
            ),
            default=0.0,
        )
        out.append(
            ClaimEffect(
                claim.claim_id,
                claim.status,
                base.selected_traj_id,
                new.selected_traj_id,
                shift,
            )
        )
    return tuple(out)


class ClaimAwareSelector:
    source: Final[str] = "M11-stub"

    def __init__(self) -> None:
        self._n = 0

    def select(
        self,
        candidates: CandidateSet,
        evaluations: EvaluationSet,
        grounding: GroundingResult,
        state: VehicleState,
    ) -> Selection:
        self._n += 1
        doubt = max((_DOUBT[c.status] for c in grounding.claims), default=0.0)
        ok = [e for e in evaluations.evaluations if e.feasible]
        top = max((e.energy_wh for e in ok), default=0.0) or 1.0
        scores = {
            e.traj_id: doubt * e.observation_quality - (1.0 - doubt) * e.energy_wh / top - e.risk
            for e in ok
        }
        best = max(scores, key=lambda t: scores[t]) if scores else None
        return Selection(
            header=Header(
                msg_id=f"SE-{self._n:06d}",
                source=self.source,
                stamp=state.time,
                parent_ids=(
                    candidates.header.msg_id,
                    evaluations.header.msg_id,
                    grounding.header.msg_id,
                ),
            ),
            selected_traj_id=best,
            scores=tuple(scores.items()),
            policy="claim_aware_stub",
            reason=f"iddia şüphesi {doubt:.1f}" if best is not None else "uygun aday yok",
        )
