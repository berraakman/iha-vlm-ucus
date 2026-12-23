import itertools
import math
import time
from dataclasses import dataclass
from typing import Final

import numpy as np

from uavlm.interfaces import (
    CameraFrame,
    Claim,
    ClaimStatus,
    CoverageEvidence,
    GroundedClaim,
    GroundingResult,
    Header,
    MissionCommand,
    SemanticPlan,
    SubGoal,
    SubGoalKind,
    Vec2,
    VehicleState,
    WorldMap,
    WorldObject,
)
from uavlm.sim.camera import camera_rays_ned

_MIN_STEM_LEN: Final[int] = 4
_AIRBORNE_DOWN_THRESHOLD_M: Final[float] = -20.0
_MIN_RAY_DOWN: Final[float] = 1e-6

_VERBS: Final[tuple[tuple[tuple[str, ...], SubGoalKind], ...]] = (
    (("gözlem", "incele", "observe"), SubGoalKind.OBSERVE),
    (("tara", "survey"), SubGoalKind.SURVEY),
    (("etrafında", "çevresinde", "tur at", "orbit"), SubGoalKind.ORBIT),
    (("bekle", "loiter"), SubGoalKind.LOITER),
    (("dön", "geri gel", "return"), SubGoalKind.RETURN),
)


def tr_lower(text: str) -> str:
    return text.replace("I", "ı").replace("İ", "i").lower()


def _stem(name: str) -> str:
    n = tr_lower(name)
    return n[:-1] if len(n) > _MIN_STEM_LEN else n


@dataclass(frozen=True, slots=True)
class GoalDefaults:
    cruise_altitude_m: float = 100.0
    observe_radius_m: float = 150.0
    observe_duration_s: float = 10.0
    survey_margin_m: float = 100.0
    survey_duration_s: float = 30.0
    goto_radius_m: float = 60.0
    return_radius_m: float = 80.0


class KeywordSceneInterpreter:
    source: Final[str] = "M03-fake"
    model_name: Final[str] = "keyword-fake"

    def __init__(self, defaults: GoalDefaults | None = None) -> None:
        self.d = defaults if defaults is not None else GoalDefaults()
        self._ids = itertools.count(1)

    def interpret(
        self,
        mission: MissionCommand,
        camera: CameraFrame | None,
        state: VehicleState,
        world: WorldMap,
    ) -> SemanticPlan:
        t0 = time.perf_counter()
        text = tr_lower(mission.text)
        hits: list[tuple[int, int, WorldObject]] = []
        for obj in world.objects:
            stem = _stem(obj.name)
            hits.extend((m, m + len(stem), obj) for m in _find_all(text, stem))
        hits.sort(key=lambda h: (h[0], -(h[1] - h[0])))
        chosen: list[tuple[int, int, WorldObject]] = []
        for h in hits:
            if not chosen or h[0] >= chosen[-1][1]:
                chosen.append(h)
        subgoals: list[SubGoal] = []
        claims: list[Claim] = []
        for i, (_start, end, obj) in enumerate(chosen):
            seg_end = chosen[i + 1][0] if i + 1 < len(chosen) else len(text)
            kind = self._kind(text[end:seg_end], obj)
            cid = f"c-{obj.object_id}"
            claims.append(
                Claim(
                    claim_id=cid,
                    subject=obj.object_id,
                    relation="located_at",
                    region_center_ne=(obj.position_ned[0], obj.position_ned[1]),
                    region_radius_m=obj.radius_m,
                    horizon_s=0.0,
                    confidence=0.8,
                    source_frame_id=camera.frame_id if camera is not None else None,
                )
            )
            subgoals.append(self._goal(f"g{i + 1}-{obj.object_id}", kind, obj, cid))
        uncertainties = () if subgoals else ("no known map object found in mission text",)
        return SemanticPlan(
            header=Header(
                msg_id=f"SP-{next(self._ids):06d}",
                source=self.source,
                stamp=state.time,
                parent_ids=(state.header.msg_id,),
            ),
            mission_id=mission.mission_id,
            phase="executing" if subgoals else "unknown",
            subgoals=tuple(subgoals),
            claims=tuple(claims),
            uncertainties=uncertainties,
            model_name=self.model_name,
            latency_s=time.perf_counter() - t0,
        )

    @staticmethod
    def _kind(segment: str, obj: WorldObject) -> SubGoalKind:
        for words, kind in _VERBS:
            if any(w in segment for w in words):
                return kind
        return SubGoalKind.RETURN if obj.kind in ("home", "landing") else SubGoalKind.GOTO

    def _goal(self, goal_id: str, kind: SubGoalKind, obj: WorldObject, claim_id: str) -> SubGoal:
        d = self.d
        n, e, down = obj.position_ned
        alt_down = down if down < _AIRBORNE_DOWN_THRESHOLD_M else -d.cruise_altitude_m
        target = (n, e, alt_down)
        if kind in (SubGoalKind.OBSERVE, SubGoalKind.ORBIT):
            return SubGoal(
                goal_id,
                kind,
                target,
                accept_radius_m=max(d.observe_radius_m, obj.radius_m + 100.0),
                min_duration_s=d.observe_duration_s,
                claim_ids=(claim_id,),
            )
        if kind == SubGoalKind.SURVEY:
            return SubGoal(
                goal_id,
                kind,
                target,
                accept_radius_m=obj.radius_m + d.survey_margin_m,
                min_duration_s=d.survey_duration_s,
                claim_ids=(claim_id,),
            )
        if kind == SubGoalKind.RETURN:
            return SubGoal(
                goal_id,
                kind,
                target,
                accept_radius_m=d.return_radius_m,
                claim_ids=(claim_id,),
            )
        if kind == SubGoalKind.LOITER:
            return SubGoal(
                goal_id,
                kind,
                target,
                accept_radius_m=d.observe_radius_m,
                claim_ids=(claim_id,),
            )
        return SubGoal(
            goal_id,
            kind,
            target,
            accept_radius_m=d.goto_radius_m,
            claim_ids=(claim_id,),
        )


def _find_all(text: str, sub: str) -> list[int]:
    out: list[int] = []
    if not sub:
        return out
    i = text.find(sub)
    while i >= 0:
        out.append(i)
        i = text.find(sub, i + 1)
    return out


class MapClaimGrounder:
    source: Final[str] = "M06-fake"

    def __init__(self) -> None:
        self._ids = itertools.count(1)

    def ground(
        self,
        plan: SemanticPlan,
        state: VehicleState,
        coverage: CoverageEvidence | None,
        world: WorldMap,
        now: float,
    ) -> GroundingResult:
        out: list[GroundedClaim] = []
        for c in plan.claims:
            obj = world.find(c.subject)
            if obj is None:
                status, reason = ClaimStatus.UNKNOWN, f"'{c.subject}' is not in the map"
            elif c.region_center_ne is None:
                status, reason = ClaimStatus.UNKNOWN, "claim has no region"
            else:
                d = math.hypot(
                    c.region_center_ne[0] - obj.position_ned[0],
                    c.region_center_ne[1] - obj.position_ned[1],
                )
                if d <= c.region_radius_m + obj.radius_m:
                    status, reason = ClaimStatus.SUPPORTED, f"map prior agrees ({d:.0f} m)"
                else:
                    status = ClaimStatus.CONTRADICTED
                    reason = f"map puts {obj.object_id} {d:.0f} m away"
            vis = 0.0
            if (
                coverage is not None
                and obj is not None
                and obj.object_id in coverage.visible_object_ids
            ):
                vis = coverage.visible_fraction
            out.append(
                GroundedClaim(
                    claim_id=c.claim_id,
                    status=status,
                    calibrated_confidence=(
                        c.confidence if status == ClaimStatus.SUPPORTED else 1.0 - c.confidence
                    ),
                    evidence_ids=(coverage.header.msg_id,) if coverage is not None else (),
                    evidence_age_s=(now - coverage.capture_time)
                    if coverage is not None
                    else state.age_s,
                    visible_fraction=vis,
                    reason=f"fake grounder: {reason}",
                    subject=c.subject,
                    relation=c.relation,
                    region_center_ne=c.region_center_ne,
                    region_radius_m=c.region_radius_m,
                    horizon_s=c.horizon_s,
                )
            )
        parents = (
            (plan.header.msg_id, state.header.msg_id, coverage.header.msg_id)
            if coverage is not None
            else (plan.header.msg_id, state.header.msg_id)
        )
        return GroundingResult(
            header=Header(
                msg_id=f"GR-{next(self._ids):06d}",
                source=self.source,
                stamp=now,
                parent_ids=parents,
            ),
            claims=tuple(out),
        )


class GeometricCoverageProjector:
    source: Final[str] = "M02v-fake"

    def __init__(self, max_range_m: float = 1000.0) -> None:
        self.max_range = max_range_m
        self._ids = itertools.count(1)

    def project(
        self,
        camera: CameraFrame,
        state: VehicleState,
        world: WorldMap,
    ) -> CoverageEvidence:
        intr = camera.intrinsics
        corners = np.array(
            [[0.0, 0.0], [intr.width, 0.0], [intr.width, intr.height], [0.0, intr.height]],
            dtype=np.float64,
        )
        rays = camera_rays_ned(intr, camera.attitude_rpy, corners)
        pn, pe, pd = camera.position_ned
        poly: list[Vec2] = []
        for r in rays:
            rz = float(r[2])
            rx, ry = float(r[0]), float(r[1])
            if rz > _MIN_RAY_DOWN:
                s = -pd / rz
            else:
                s = self.max_range / max(math.hypot(rx, ry), _MIN_RAY_DOWN)
            p = (pn + rx * s, pe + ry * s)
            dn, de = p[0] - pn, p[1] - pe
            dist = math.hypot(dn, de)
            if dist > self.max_range:
                p = (pn + dn * self.max_range / dist, pe + de * self.max_range / dist)
            poly.append(p)
        visible = tuple(
            o.object_id
            for o in world.objects
            if _inside(poly, o.position_ned[0], o.position_ned[1])
        )
        return CoverageEvidence(
            header=Header(
                msg_id=f"CE-{next(self._ids):06d}",
                source=self.source,
                stamp=state.time,
                parent_ids=(state.header.msg_id,),
            ),
            frame_id=camera.frame_id,
            capture_time=camera.capture_time,
            footprint_ne=tuple(poly),
            visible_object_ids=visible,
            visible_fraction=1.0,
        )


def _inside(poly: list[Vec2], x: float, y: float) -> bool:
    inside = False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1], strict=True):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside
