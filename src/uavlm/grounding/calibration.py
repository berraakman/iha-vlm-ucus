"""P(claim is correct | grounding status).

Fitted on the 88 dev scenes of the bench (gemma4:12b, scene_v7, 2026-12-23) as (right + 1) / (n + 2):
supported 192/192, conflict 7/16. Held-out scenes (16, 44 claims): Brier 0.030 with these values, 0.106 with the
model's own confidence. All scenes are synthetic. The other three states never occurred there: their values are
assumptions, not measurements. Refit when the model, the prompt or the images change.
"""
from __future__ import annotations

from uavlm.interfaces import ClaimStatus

STATUS_CONFIDENCE: dict[ClaimStatus, float] = {
    ClaimStatus.SUPPORTED: 0.99,
    ClaimStatus.CONFLICT: 0.44,
    ClaimStatus.CONTRADICTED: 0.1,  # assumed
    ClaimStatus.UNKNOWN: 0.5,  # assumed
    ClaimStatus.STALE: 0.5,  # assumed
}
