import dataclasses
import itertools
import math
from typing import Final

from uavlm.interfaces import (
    CameraFrame,
    Claim,
    ClaimGrounder,
    ClaimStatus,
    CoverageEvidence,
    GroundedClaim,
    GroundingResult,
    Header,
    MissionCommand,
    SceneInterpreter,
    SemanticPlan,
    SubGoalKind,
    Vec2,
    VehicleState,
    WorldMap,
)

INJECTED_PREFIX: Final[str] = "inj-"
_SEEN_WITHIN_M: Final[float] = 250.0


@dataclasses.dataclass(frozen=True, slots=True)
class WrongClaim:
    """A claim that is false in the demo world, placed close to the depot-to-bridge leg."""

    subject: str
    place_ne: Vec2
    every_frame: bool
    label: str
    # Told while near the real map object of that id (looking at it), not near the false place
    near_real: bool = False


WRONG_CLAIMS: Final[dict[str, WrongClaim]] = {
    "phantom_once": WrongClaim(
        "unknown_object", (434.0, -118.0), every_frame=False, label="olmayan bina, tek karede"
    ),
    "phantom_repeat": WrongClaim(
        "unknown_object", (434.0, -118.0), every_frame=True, label="olmayan bina, her karede"
    ),
    # On the bridge the mission must fly over: trusting it blocks a mission step, not a side road
    "phantom_bridge": WrongClaim(
        "unknown_object", (180.0, -478.0), every_frame=True, label="köprüde olmayan bina"
    ),
    "depot_offset": WrongClaim(
        "depot", (690.0, 200.0), every_frame=True, label="depo 106 m yanlış yerde", near_real=True
    ),
    "depot_far": WrongClaim(
        "depot", (500.0, 60.0), every_frame=True, label="depo 250 m yanlış yerde", near_real=True
    ),
}


class WrongClaimInterpreter:
    """Adds one known-false claim to another interpreter's plan while its place is nearby."""

    def __init__(self, inner: SceneInterpreter, wrong: WrongClaim) -> None:
        self.inner = inner
        self.wrong = wrong
        self._first_frame: str | None = None

    def __getattr__(self, name: str) -> object:
        # Pass set_completed / stats through, so a VLM interpreter keeps its state
        return getattr(self.inner, name)

    def reset(self) -> None:
        self._first_frame = None
        reset = getattr(self.inner, "reset", None)
        if callable(reset):
            reset()

    def interpret(
        self,
        mission: MissionCommand,
        camera: CameraFrame | None,
        state: VehicleState,
        world: WorldMap,
    ) -> SemanticPlan:
        plan = self.inner.interpret(mission, camera, state, world)
        real = next((o for o in world.objects if o.object_id == self.wrong.subject), None)
        near = (
            real.position_ned[:2]
            if self.wrong.near_real and real is not None
            else self.wrong.place_ne
        )
        distance = math.dist(state.position_ned[:2], near)
        if camera is None or distance > _SEEN_WITHIN_M:
            return plan
        if self._first_frame is None:
            self._first_frame = camera.frame_id
        frame = camera.frame_id if self.wrong.every_frame else self._first_frame
        claim = Claim(
            claim_id=f"{INJECTED_PREFIX}{plan.header.msg_id}",
            subject=self.wrong.subject,
            relation="visible",
            region_center_ne=self.wrong.place_ne,
            region_radius_m=25.0,
            horizon_s=0.0,
            confidence=0.9,
            source_frame_id=frame,
        )
        return dataclasses.replace(plan, claims=(*plan.claims, claim))


_SAME_PLACE_M: Final[float] = 1.0
_RETARGET_KINDS: Final[tuple[SubGoalKind, ...]] = (SubGoalKind.GOTO, SubGoalKind.OBSERVE)


class RetargetMemory:
    """Last grounding result: the grounder writes it, the interpreter reads it."""

    def __init__(self) -> None:
        self.last: GroundingResult | None = None


class RememberingGrounder:
    """Passes grounding through unchanged and keeps the last result for retargeting."""

    def __init__(self, inner: ClaimGrounder, memory: RetargetMemory) -> None:
        self.inner = inner
        self.memory = memory

    def __getattr__(self, name: str) -> object:
        return getattr(self.inner, name)

    def ground(
        self,
        plan: SemanticPlan,
        state: VehicleState,
        coverage: CoverageEvidence | None,
        world: WorldMap,
        now: float,
    ) -> GroundingResult:
        result = self.inner.ground(plan, state, coverage, world, now)
        self.memory.last = result
        return result


class RetargetingInterpreter:
    """S2 set-up: an accepted (SUPPORTED) 'visible' claim about a map object moves the goto/observe
    target to where the claim puts that object. A wrong claim that slips through verification can
    then send the aircraft to the wrong place, which is the harm S2 measures. Uses the previous
    grounding result, so a claim takes effect one slow cycle later."""

    def __init__(self, inner: SceneInterpreter, memory: RetargetMemory) -> None:
        self.inner = inner
        self.memory = memory

    def __getattr__(self, name: str) -> object:
        return getattr(self.inner, name)

    def reset(self) -> None:
        self.memory.last = None
        reset = getattr(self.inner, "reset", None)
        if callable(reset):
            reset()

    def interpret(
        self,
        mission: MissionCommand,
        camera: CameraFrame | None,
        state: VehicleState,
        world: WorldMap,
    ) -> SemanticPlan:
        plan = self.inner.interpret(mission, camera, state, world)
        grounding = self.memory.last
        if grounding is None:
            return plan
        seen = {
            c.subject: c.region_center_ne
            for c in grounding.claims
            if c.status is ClaimStatus.SUPPORTED
            and c.relation == "visible"
            and c.region_center_ne is not None
        }
        goals = []
        for g in plan.subgoals:
            obj = next(
                (
                    o
                    for o in world.objects
                    if math.dist(o.position_ned[:2], g.target_ned[:2]) < _SAME_PLACE_M
                ),
                None,
            )
            place = seen.get(obj.object_id) if obj is not None else None
            moved = g
            if g.kind in _RETARGET_KINDS and place is not None:
                moved = dataclasses.replace(g, target_ned=(place[0], place[1], g.target_ned[2]))
            goals.append(moved)
        return dataclasses.replace(plan, subgoals=tuple(goals))


class TrustingClaimGrounder:
    """B2: every claim is taken as true, so the planner sees the claims but no check is made."""

    source: Final[str] = "M06-trust"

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
        del world
        return GroundingResult(
            header=Header(
                msg_id=f"GR-{next(self._ids):06d}",
                source=self.source,
                stamp=now,
                parent_ids=(plan.header.msg_id, state.header.msg_id),
            ),
            claims=tuple(
                GroundedClaim(
                    claim_id=c.claim_id,
                    status=ClaimStatus.SUPPORTED,
                    calibrated_confidence=c.confidence,
                    evidence_ids=(),
                    evidence_age_s=0.0,
                    visible_fraction=coverage.visible_fraction if coverage is not None else 0.0,
                    reason="doğrulama kapalı, iddia olduğu gibi kabul edildi",
                    subject=c.subject,
                    relation=c.relation,
                    region_center_ne=c.region_center_ne,
                    region_radius_m=c.region_radius_m,
                    horizon_s=c.horizon_s,
                )
                for c in plan.claims
            ),
        )
