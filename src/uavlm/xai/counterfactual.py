"""Counterfactual check (M18): take one claim away, decide again, see whether the choice changes.

``decide`` re-runs the real evaluator + selector on the same candidates with the given GroundingResult, so a claim
is called decisive only if the decision really depends on it. Interface note: GroundedClaim has no position; an
evaluator that must place an obstacle needs the region of the matching ``SemanticPlan`` claim.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable, Optional

from uavlm.interfaces import CandidateSet, ClaimStatus, EvaluationSet, GroundingResult, Header, Selection, VehicleState

Decide = Callable[[GroundingResult], Selection]


@dataclass(frozen=True)
class ClaimEffect:
    claim_id: str
    status: ClaimStatus
    before: Optional[str]
    after: Optional[str]
    score_shift: float  # largest change of any candidate's score; inf if a candidate appeared or dropped out

    @property
    def decisive(self) -> bool:
        return self.before != self.after


def claim_effects(grounding: GroundingResult, decide: Decide) -> tuple[ClaimEffect, ...]:
    base = decide(grounding)
    if decide(grounding).selected_traj_id != base.selected_traj_id:
        raise ValueError("decide() is not repeatable: the same input gave two different selections")
    scores = dict(base.scores)
    out = []
    for c in grounding.claims:
        new = decide(replace(grounding, claims=tuple(x for x in grounding.claims if x is not c)))
        after = dict(new.scores)
        shift = max((abs(after[t] - scores[t]) if t in after and t in scores else math.inf
                     for t in after.keys() | scores.keys()), default=0.0)
        out.append(ClaimEffect(c.claim_id, c.status, base.selected_traj_id, new.selected_traj_id, shift))
    return tuple(out)


_DOUBT = {ClaimStatus.SUPPORTED: 0.0, ClaimStatus.UNKNOWN: 0.5, ClaimStatus.STALE: 0.5, ClaimStatus.CONFLICT: 1.0,
          ClaimStatus.CONTRADICTED: 1.0}


class ClaimAwareSelector:
    """Minimal stand-in until the real selector lands: the more doubtful the claims, the more a route that lets the
    camera look again (observation quality) is preferred over a cheap one (energy)."""

    source = "M11-stub"

    def __init__(self) -> None:
        self._n = 0

    def select(self, candidates: CandidateSet, evaluations: EvaluationSet, grounding: GroundingResult,
               state: VehicleState) -> Selection:
        self._n += 1
        doubt = max((_DOUBT[c.status] for c in grounding.claims), default=0.0)
        ok = [e for e in evaluations.evaluations if e.feasible]
        top = max((e.energy_wh for e in ok), default=0.0) or 1.0
        scores = {e.traj_id: doubt * e.observation_quality - (1 - doubt) * e.energy_wh / top - e.risk for e in ok}
        best = max(scores, key=lambda t: scores[t]) if scores else None
        return Selection(
            header=Header(msg_id=f"SE-{self._n:06d}", source=self.source, stamp=state.time,
                          parent_ids=(candidates.header.msg_id, evaluations.header.msg_id, grounding.header.msg_id)),
            selected_traj_id=best, scores=tuple(scores.items()), policy="claim_aware_stub",
            reason=f"iddia şüphesi {doubt:.1f}" if best else "uygun aday yok",
        )
