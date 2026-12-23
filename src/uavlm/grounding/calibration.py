from typing import Final

from uavlm.interfaces import ClaimStatus

STATUS_CONFIDENCE: Final[dict[ClaimStatus, float]] = {
    ClaimStatus.SUPPORTED: 0.99,
    ClaimStatus.CONFLICT: 0.44,
    ClaimStatus.CONTRADICTED: 0.1,
    ClaimStatus.UNKNOWN: 0.5,
    ClaimStatus.STALE: 0.5,
}
