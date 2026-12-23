"""ClaimGrounder (M06): checks every VLM claim against the map and the camera coverage of the SAME frame.

Status, first match wins:
  STALE         the image behind the claim is too old for this kind of claim
  UNKNOWN       nothing to check it with (no region, not in the map, no coverage of that frame)
  CONTRADICTED  physically impossible or far off (seen > ``far_m`` from its map place, 'occluded' outside the view)
  CONFLICT      map and image disagree (seen 25-150 m off; map place clearly in view but 'not_visible')
  SUPPORTED     an independent source agrees
The model's own confidence does not decide the status: on the bench it is as high for wrong claims as for right ones.
"""
from __future__ import annotations

import itertools
import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Mapping, Optional

from uavlm.grounding.calibration import STATUS_CONFIDENCE
from uavlm.grounding.projection import map_gate_m, point_in_polygon
from uavlm.interfaces import (
    Claim, ClaimStatus, CoverageEvidence, GroundedClaim, GroundingResult, Header, SemanticPlan, VehicleState, WorldMap,
)

SOURCE = "M06"


@dataclass(frozen=True)
class GrounderConfig:
    visible_max_age_s: float = 30.0  # where a building stands stays true for long
    view_max_age_s: float = 10.0  # 'not visible now' is about one moment
    far_m: float = 150.0
    confirm_radius_m: float = 30.0  # unknown object: a second frame must see it this close
    confirm_window_s: float = 30.0
    history: int = 400  # coverage frames kept


class EvidenceClaimGrounder:
    source = SOURCE

    def __init__(self, config: GrounderConfig = GrounderConfig(),
                 calibration: Mapping[ClaimStatus, float] = STATUS_CONFIDENCE) -> None:
        self.config = config
        self.calibration = calibration
        self._ids = itertools.count(1)
        self.reset()

    def reset(self) -> None:
        """New flight: frame ids start again, so old evidence must go."""
        self._coverage: OrderedDict[str, CoverageEvidence] = OrderedDict()
        self._first_seen: dict[str, float] = {}  # claim id -> time, when its frame has no coverage
        self._unknown: dict[tuple[str, tuple[float, float]], float] = {}  # (frame, place) -> capture time

    def ground(self, plan: SemanticPlan, state: VehicleState, coverage: Optional[CoverageEvidence], world: WorldMap,
               now: float) -> GroundingResult:
        if coverage is not None:
            self._coverage[coverage.frame_id] = coverage
            while len(self._coverage) > self.config.history:
                self._coverage.popitem(last=False)
        out, used = [], [coverage.header.msg_id] if coverage is not None else []
        for c in plan.claims:
            cov = self._coverage.get(c.source_frame_id) if c.source_frame_id else None
            seen = cov.capture_time if cov else self._first_seen.setdefault(c.claim_id, min(plan.header.stamp, now))
            age = max(0.0, now - seen)
            status, reason = self._status(c, cov, world, age, seen)
            if cov is not None and cov.header.msg_id not in used:
                used.append(cov.header.msg_id)
            out.append(GroundedClaim(
                claim_id=c.claim_id, status=status, calibrated_confidence=self.calibration[status],
                evidence_ids=(cov.header.msg_id,) if cov else (), evidence_age_s=age,
                visible_fraction=cov.visible_fraction if cov else 0.0, reason=reason,
                subject=c.subject, relation=c.relation, region_center_ne=c.region_center_ne,
                region_radius_m=c.region_radius_m, horizon_s=c.horizon_s,
            ))
        return GroundingResult(
            header=Header(msg_id=f"GR-{next(self._ids):06d}", source=self.source, stamp=now,
                          parent_ids=(plan.header.msg_id, state.header.msg_id, *used)),
            claims=tuple(out),
        )

    # ------------------------------------------------------------------ rules
    def _status(self, c: Claim, cov: Optional[CoverageEvidence], world: WorldMap, age: float, seen: float
                ) -> tuple[ClaimStatus, str]:
        cfg = self.config
        limit = cfg.visible_max_age_s if c.relation == "visible" else cfg.view_max_age_s
        if age > limit:
            return ClaimStatus.STALE, f"görüntü {age:.0f} s eski (sınır {limit:.0f} s)"
        obj = world.find(c.subject)
        if c.relation in ("visible", "located_at"):
            if c.region_center_ne is None:
                return ClaimStatus.UNKNOWN, "iddianın yerdeki konumu hesaplanamadı"
            if obj is None:
                return self._unmapped(c, seen)
            d = math.dist(c.region_center_ne, obj.position_ned[:2])
            if d > cfg.far_m:
                return ClaimStatus.CONTRADICTED, f"haritadaki yerinden {d:.0f} m uzakta; bu nesne olamaz"
            if d > map_gate_m(obj):
                return ClaimStatus.CONFLICT, f"haritadaki yerinden {d:.0f} m uzakta görüldü"
            if c.relation == "visible" and cov is not None and obj.object_id not in cov.visible_object_ids:
                return ClaimStatus.CONFLICT, "kapsama bu nesneyi karede görünür saymıyor (bulut/kapsama dışı)"
            return ClaimStatus.SUPPORTED, f"harita konumuyla uyumlu ({d:.0f} m)"
        if obj is None:
            return ClaimStatus.UNKNOWN, "nesne haritada yok"
        if c.relation not in ("not_visible", "occluded"):
            return ClaimStatus.UNKNOWN, f"'{c.relation}' ilişkisi için kontrol yok"
        if cov is None:
            return ClaimStatus.UNKNOWN, "bu görüntünün kapsama bilgisi yok"
        if obj.object_id in cov.visible_object_ids:
            return ClaimStatus.CONFLICT, "harita ve kapsama nesneyi açıkça görüş alanında gösteriyor"
        if c.relation == "occluded" and not point_in_polygon(obj.position_ned[:2], cov.footprint_ne):
            return ClaimStatus.CONTRADICTED, "nesne görüş alanının dışında, kapanmış olamaz"
        return ClaimStatus.SUPPORTED, "kapsama da nesneyi görünür saymıyor"

    def _unmapped(self, c: Claim, seen: float) -> tuple[ClaimStatus, str]:
        """An object the map does not know: a second, different frame must see it at the same place."""
        assert c.region_center_ne is not None
        if not c.source_frame_id:
            return ClaimStatus.UNKNOWN, "haritada yok, kaynak kare kimliği eksik"
        # prune entries older than the confirmation window to bound memory
        cutoff = seen - self.config.confirm_window_s
        for key in [k for k, t in self._unknown.items() if t < cutoff]:
            del self._unknown[key]
        self._unknown[(c.source_frame_id, c.region_center_ne)] = seen
        frames = {f for (f, place), t in self._unknown.items()
                  if abs(seen - t) <= self.config.confirm_window_s
                  and math.dist(place, c.region_center_ne) <= self.config.confirm_radius_m}
        if len(frames) >= 2:
            return ClaimStatus.SUPPORTED, f"haritada yok ama {len(frames)} ayrı karede aynı yerde görüldü"
        return ClaimStatus.UNKNOWN, "haritada yok, yalnız bir karede görüldü"
