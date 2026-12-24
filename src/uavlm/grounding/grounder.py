import itertools
import math
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from uavlm.grounding.calibration import STATUS_CONFIDENCE
from uavlm.grounding.projection import map_gate_m, point_in_polygon
from uavlm.interfaces import (
    Claim,
    ClaimStatus,
    CoverageEvidence,
    GroundedClaim,
    GroundingResult,
    Header,
    SemanticPlan,
    Vec2,
    VehicleState,
    WorldMap,
    WorldObject,
)

SOURCE: Final[str] = "M06"
_MIN_CONFIRM_FRAMES: Final[int] = 2


@dataclass(frozen=True, slots=True)
class GrounderConfig:
    visible_max_age_s: float = 30.0
    view_max_age_s: float = 10.0
    far_m: float = 150.0
    confirm_radius_m: float = 30.0
    confirm_window_s: float = 30.0
    history: int = 400


class EvidenceClaimGrounder:
    source: Final[str] = SOURCE

    def __init__(
        self,
        config: GrounderConfig | None = None,
        calibration: Mapping[ClaimStatus, float] = STATUS_CONFIDENCE,
    ) -> None:
        self.config = GrounderConfig() if config is None else config
        self.calibration = calibration
        self._ids = itertools.count(1)
        self._coverage: OrderedDict[str, CoverageEvidence] = OrderedDict()
        self._first_seen: dict[str, float] = {}
        self._unknown: dict[tuple[str, Vec2], float] = {}
        self.reset()

    def reset(self) -> None:
        self._coverage = OrderedDict()
        self._first_seen = {}
        self._unknown = {}

    def ground(
        self,
        plan: SemanticPlan,
        state: VehicleState,
        coverage: CoverageEvidence | None,
        world: WorldMap,
        now: float,
    ) -> GroundingResult:
        if coverage is not None:
            self._coverage[coverage.frame_id] = coverage
            while len(self._coverage) > self.config.history:
                self._coverage.popitem(last=False)

        out: list[GroundedClaim] = []
        used: list[str] = [coverage.header.msg_id] if coverage is not None else []
        for claim in plan.claims:
            cov = (
                self._coverage.get(claim.source_frame_id)
                if claim.source_frame_id is not None and claim.source_frame_id != ""
                else None
            )
            seen = (
                cov.capture_time
                if cov is not None
                else self._first_seen.setdefault(claim.claim_id, min(plan.header.stamp, now))
            )
            age = max(0.0, now - seen)
            status, reason = self._status(claim, cov, world, age, seen)
            if cov is not None and cov.header.msg_id not in used:
                used.append(cov.header.msg_id)
            out.append(
                GroundedClaim(
                    claim_id=claim.claim_id,
                    status=status,
                    calibrated_confidence=self.calibration[status],
                    evidence_ids=(cov.header.msg_id,) if cov is not None else (),
                    evidence_age_s=age,
                    visible_fraction=cov.visible_fraction if cov is not None else 0.0,
                    reason=reason,
                    subject=claim.subject,
                    relation=claim.relation,
                    region_center_ne=claim.region_center_ne,
                    region_radius_m=claim.region_radius_m,
                    horizon_s=claim.horizon_s,
                )
            )
        return GroundingResult(
            header=Header(
                msg_id=f"GR-{next(self._ids):06d}",
                source=self.source,
                stamp=now,
                parent_ids=(plan.header.msg_id, state.header.msg_id, *used),
            ),
            claims=tuple(out),
        )

    def _status(
        self,
        claim: Claim,
        cov: CoverageEvidence | None,
        world: WorldMap,
        age: float,
        seen: float,
    ) -> tuple[ClaimStatus, str]:
        limit = (
            self.config.visible_max_age_s
            if claim.relation == "visible"
            else self.config.view_max_age_s
        )
        if age > limit:
            return ClaimStatus.STALE, f"görüntü {age:.0f} s eski (sınır {limit:.0f} s)"
        obj = world.find(claim.subject)
        if claim.relation in ("visible", "located_at"):
            return self._visible_status(claim, cov, obj, seen)
        return self._absence_status(claim, cov, obj)

    def _visible_status(
        self,
        claim: Claim,
        cov: CoverageEvidence | None,
        obj: WorldObject | None,
        seen: float,
    ) -> tuple[ClaimStatus, str]:
        if claim.region_center_ne is None:
            return ClaimStatus.UNKNOWN, "iddianın yerdeki konumu hesaplanamadı"
        if obj is None:
            return self._unmapped(claim, claim.region_center_ne, seen)
        dist = math.dist(claim.region_center_ne, obj.position_ned[:2])
        # "not <=" also rejects a NaN distance; the gate goes first because it can exceed far_m.
        if not dist <= map_gate_m(obj):
            if dist <= self.config.far_m:
                return ClaimStatus.CONFLICT, f"haritadaki yerinden {dist:.0f} m uzakta görüldü"
            return (
                ClaimStatus.CONTRADICTED,
                f"haritadaki yerinden {dist:.0f} m uzakta; bu nesne olamaz",
            )
        if (
            claim.relation == "visible"
            and cov is not None
            and obj.object_id not in cov.visible_object_ids
        ):
            return (
                ClaimStatus.CONFLICT,
                "kapsama bu nesneyi karede görünür saymıyor (bulut/kapsama dışı)",
            )
        return ClaimStatus.SUPPORTED, f"harita konumuyla uyumlu ({dist:.0f} m)"

    @staticmethod
    def _absence_status(
        claim: Claim,
        cov: CoverageEvidence | None,
        obj: WorldObject | None,
    ) -> tuple[ClaimStatus, str]:
        if obj is None:
            return ClaimStatus.UNKNOWN, "nesne haritada yok"
        if claim.relation not in ("not_visible", "occluded"):
            return ClaimStatus.UNKNOWN, f"'{claim.relation}' ilişkisi için kontrol yok"
        if cov is None:
            return ClaimStatus.UNKNOWN, "bu görüntünün kapsama bilgisi yok"
        if obj.object_id in cov.visible_object_ids:
            return (
                ClaimStatus.CONFLICT,
                "harita ve kapsama nesneyi açıkça görüş alanında gösteriyor",
            )
        if claim.relation == "occluded" and not point_in_polygon(
            obj.position_ned[:2], cov.footprint_ne
        ):
            return ClaimStatus.CONTRADICTED, "nesne görüş alanının dışında, kapanmış olamaz"
        return ClaimStatus.SUPPORTED, "kapsama da nesneyi görünür saymıyor"

    def _unmapped(self, claim: Claim, centre: Vec2, seen: float) -> tuple[ClaimStatus, str]:
        if claim.source_frame_id is None or claim.source_frame_id == "":
            return ClaimStatus.UNKNOWN, "haritada yok, kaynak kare kimliği eksik"
        cutoff = seen - self.config.confirm_window_s
        for key in [k for k, t in self._unknown.items() if t < cutoff]:
            del self._unknown[key]
        self._unknown[(claim.source_frame_id, centre)] = seen
        frames = {
            frame
            for (frame, place), t in self._unknown.items()
            if abs(seen - t) <= self.config.confirm_window_s
            and math.dist(place, centre) <= self.config.confirm_radius_m
        }
        if len(frames) >= _MIN_CONFIRM_FRAMES:
            return (
                ClaimStatus.SUPPORTED,
                f"haritada yok ama {len(frames)} ayrı karede aynı yerde görüldü",
            )
        return ClaimStatus.UNKNOWN, "haritada yok, yalnız bir karede görüldü"
