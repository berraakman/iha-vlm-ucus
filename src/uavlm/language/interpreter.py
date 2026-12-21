"""SceneInterpreter implementation: frozen VLM + structured output (M03-M05).

Flow per call: build prompt -> backend -> parse + validate (schema and map ids)
-> on failure retry once with the error message -> still invalid: reuse last valid plan, marked stale.
Goal ids are assigned here, never by the model: (kind, target) pairs keep their id across calls.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterable, Optional

import numpy as np
from PIL import Image

from uavlm.interfaces import (
    CameraFrame, Claim, Header, MissionCommand, SemanticPlan, SubGoal, SubGoalKind, VehicleState, WorldMap,
    WorldObject,
)
from uavlm.language.backends import VlmBackend, VlmReply
from uavlm.language.prompt import build_prompt
from uavlm.language.schema import UNKNOWN_OBJECT, VlmOutput, VlmOutputError, parse_vlm_output

SOURCE = "M03-M05"


def norm1000_to_pixels(bbox: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    """Qwen returns boxes normalised to 0..1000 (measured on the first smoke run: IoU 0.85 vs 0.61 as pixels)."""
    x1, y1, x2, y2 = (min(max(v, 0.0), 1000.0) for v in bbox)
    return (x1 * width / 1000.0, y1 * height / 1000.0, x2 * width / 1000.0, y2 * height / 1000.0)


def downscale(image: Optional[np.ndarray], max_side: Optional[int]) -> Optional[np.ndarray]:
    if image is None or max_side is None or max(image.shape[:2]) <= max_side:
        return image
    h, w = image.shape[:2]
    s = max_side / max(h, w)
    return np.asarray(Image.fromarray(image).resize((round(w * s), round(h * s)), Image.BILINEAR))
STALE_NOTE = "eskimiş plan: model geçerli çıktı üretemedi"


@dataclass(frozen=True)
class InterpreterConfig:
    prompt_name: str = "scene_v1"
    max_retries: int = 1
    accept_radius_m: float = 40.0
    observe_duration_s: float = 4.0
    claim_radius_m: float = 30.0  # until bbox projection gives a real footprint size
    max_image_side: Optional[int] = None  # downscale the copy sent to the VLM (bbox is 0..1000, size-independent)


@dataclass
class CallRecord:
    """Everything about one interpret() call, for debugging, the UI's model tab and XAI."""

    plan_id: str
    attempts: list[VlmReply] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    output: Optional[VlmOutput] = None
    stale: bool = False
    claim_bboxes: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)  # claim_id -> pixel bbox in the camera image (until interface/claim-bbox)


class VlmSceneInterpreter:
    def __init__(self, backend: VlmBackend, config: InterpreterConfig = InterpreterConfig()) -> None:
        self.backend = backend
        self.config = config
        self._seq = 0
        self._claim_seq = 0
        self._goal_ids: dict[tuple[str, str], str] = {}
        self._completed: list[str] = []  # goal ids reported done by the MissionTracker
        self._last_plan: Optional[SemanticPlan] = None
        self.last_call: Optional[CallRecord] = None

    # ------------------------------------------------------------------ MissionTracker hook
    def set_completed(self, goal_ids: Iterable[str]) -> None:
        """Called by the runtime (Dilara's MissionTracker) with the goal ids already achieved."""
        self._completed = list(goal_ids)

    def reset(self) -> None:
        """New mission: forget goal ids and history."""
        self._goal_ids.clear()
        self._completed = []
        self._last_plan = None

    # ------------------------------------------------------------------ main entry
    def interpret(
        self, mission: MissionCommand, camera: Optional[CameraFrame], state: VehicleState, world: WorldMap
    ) -> SemanticPlan:
        self._seq += 1
        record = CallRecord(plan_id=f"plan-{self._seq:05d}")
        self.last_call = record
        prompt = build_prompt(
            self.config.prompt_name, mission, camera, state, world, completed=self._completed_descriptions(world)
        )
        image = downscale(camera.image, self.config.max_image_side) if camera is not None else None  # type: ignore[arg-type]
        user = prompt.user
        output: Optional[VlmOutput] = None
        for _ in range(1 + self.config.max_retries):
            reply = self.backend.generate(prompt.system, user, image)  # type: ignore[arg-type]
            record.attempts.append(reply)
            try:
                output = parse_vlm_output(reply.text)
                self._check_ids(output, world)
                break
            except VlmOutputError as err:
                record.errors.append(str(err))
                output = None
                user = (
                    f"{prompt.user}\n\nYour previous answer was invalid: {err}\n"
                    "Answer again with only the corrected JSON object."
                )
        latency = sum(a.latency_s for a in record.attempts)
        parents = tuple(p for p in (state.header.msg_id, camera.frame_id if camera else None) if p)
        header = Header(msg_id=record.plan_id, source=SOURCE, stamp=state.time, parent_ids=parents)

        if output is None:
            record.stale = True
            plan = self._stale_plan(header, mission, latency, record.errors)
        else:
            record.output = output
            plan = self._to_plan(output, header, mission, camera, world, latency, record)
            self._last_plan = plan
        return plan

    # ------------------------------------------------------------------ helpers
    def _completed_descriptions(self, world: WorldMap) -> list[str]:
        by_id = {gid: key for key, gid in self._goal_ids.items()}
        out = []
        for gid in self._completed:
            kind, target = by_id.get(gid, ("?", "?"))
            out.append(f"{kind} {target}")
        return out

    @staticmethod
    def _resolve(world: WorldMap, ref: str) -> Optional[WorldObject]:
        return world.find(ref)

    def _check_ids(self, output: VlmOutput, world: WorldMap) -> None:
        bad = [g.target for g in output.subgoals if self._resolve(world, g.target) is None]
        bad += [c.object for c in output.claims if c.object != UNKNOWN_OBJECT and self._resolve(world, c.object) is None]
        if bad:
            known = ", ".join(o.object_id for o in world.objects)
            raise VlmOutputError(f"unknown map object id(s): {', '.join(sorted(set(bad)))}. Known ids: {known}")
        home = next((o for o in world.objects if o.kind == "home"), None)
        for g in output.subgoals:
            if g.kind == "return" and home is not None and self._resolve(world, g.target) is not home:
                raise VlmOutputError(f"'return' must target the home object '{home.object_id}'")

    def _goal_id(self, kind: str, target_id: str) -> str:
        key = (kind, target_id)
        if key not in self._goal_ids:
            self._goal_ids[key] = f"g{len(self._goal_ids)}"
        return self._goal_ids[key]

    def _to_plan(
        self,
        out: VlmOutput,
        header: Header,
        mission: MissionCommand,
        camera: Optional[CameraFrame],
        world: WorldMap,
        latency: float,
        record: CallRecord,
    ) -> SemanticPlan:
        claims: list[Claim] = []
        for c in out.claims:
            self._claim_seq += 1
            obj = None if c.object == UNKNOWN_OBJECT else self._resolve(world, c.object)
            claim_id = f"c{self._claim_seq}"
            claims.append(
                Claim(
                    claim_id=claim_id,
                    subject=obj.object_id if obj else UNKNOWN_OBJECT,
                    relation=c.relation,
                    region_center_ne=None,  # filled after bbox -> ground projection (step 2)
                    region_radius_m=self.config.claim_radius_m,
                    horizon_s=0.0,
                    confidence=c.confidence,
                    source_frame_id=camera.frame_id if camera else None,
                )
            )
            if c.bbox is not None and camera is not None:
                record.claim_bboxes[claim_id] = norm1000_to_pixels(c.bbox, camera.intrinsics.width, camera.intrinsics.height)
        subgoals: list[SubGoal] = []
        for prio, g in enumerate(out.subgoals):
            obj = self._resolve(world, g.target)
            assert obj is not None  # checked in _check_ids
            gid = self._goal_id(g.kind, obj.object_id)
            if gid in self._completed:
                continue  # model repeated a finished step; ignore it
            subgoals.append(
                SubGoal(
                    goal_id=gid,
                    kind=SubGoalKind(g.kind),
                    target_ned=obj.position_ned,
                    accept_radius_m=max(self.config.accept_radius_m, obj.radius_m),
                    min_duration_s=self.config.observe_duration_s if g.kind == "observe" else 0.0,
                    priority=prio,
                    claim_ids=tuple(cl.claim_id for cl in claims if cl.subject == obj.object_id),
                )
            )
        return SemanticPlan(
            header=header,
            mission_id=mission.mission_id,
            phase=out.phase,
            subgoals=tuple(subgoals),
            claims=tuple(claims),
            uncertainties=tuple(out.uncertainties),
            model_name=self.backend.model,
            latency_s=latency,
        )

    def _stale_plan(self, header: Header, mission: MissionCommand, latency: float, errors: list[str]) -> SemanticPlan:
        note = f"{STALE_NOTE} ({errors[-1]})" if errors else STALE_NOTE
        if self._last_plan is None:
            return SemanticPlan(
                header=header, mission_id=mission.mission_id, phase="search", subgoals=(), claims=(),
                uncertainties=(note,), model_name=self.backend.model, latency_s=latency,
            )
        return replace(
            self._last_plan,
            header=replace(header, parent_ids=header.parent_ids + (self._last_plan.header.msg_id,)),
            uncertainties=self._last_plan.uncertainties + (note,),
            latency_s=latency,
        )
