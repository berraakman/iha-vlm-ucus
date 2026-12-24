import math
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Final

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from uavlm.grounding.projection import box_footprint, compass_tr, expected_in_view, map_gate_m
from uavlm.interfaces import (
    CameraFrame,
    Claim,
    Header,
    MissionCommand,
    SemanticPlan,
    SubGoal,
    SubGoalKind,
    VehicleState,
    WorldMap,
    WorldObject,
)
from uavlm.language.backends import BackendError, VlmBackend, VlmReply
from uavlm.language.prompt import (
    NO_FLY_TAG,
    build_prompt,
    commanded_targets,
    mentioned,
    mission_verb,
    normalize_tr,
    unmapped_clauses,
)
from uavlm.language.schema import (
    UNKNOWN_OBJECT,
    Phase,
    VlmClaim,
    VlmOutput,
    VlmOutputError,
    VlmSubGoal,
    parse_vlm_output,
)
from uavlm.language.second_look import detection_prompt, parse_detections, reconcile

type BBox = tuple[float, float, float, float]
type Footprint = tuple[tuple[float, float] | None, float | None]

SOURCE: Final[str] = "M03-M05"
STALE_NOTE: Final[str] = "eskimiş plan: model geçerli çıktı üretemedi"

_NORM_SCALE: Final[float] = 1000.0
_AIRBORNE_ALTITUDE_THRESHOLD_M: Final[float] = -20.0
_MIN_CORRIDOR_DIST_M: Final[float] = 1.0
_ALLOWED_FIRST_BY_PHASE: Final[dict[str, frozenset[str | None]]] = {
    "transit": frozenset({"goto", "observe"}),
    "search": frozenset({"goto", "observe"}),
    "observe": frozenset({"observe", "goto"}),
    "return": frozenset({"return"}),
    "done": frozenset({None}),
}


def norm1000_to_pixels(bbox: list[float], width: int, height: int) -> BBox:
    x1, y1, x2, y2 = (min(max(v, 0.0), _NORM_SCALE) for v in bbox)
    return (
        x1 * width / _NORM_SCALE,
        y1 * height / _NORM_SCALE,
        x2 * width / _NORM_SCALE,
        y2 * height / _NORM_SCALE,
    )


def downscale(image: NDArray[np.uint8] | None, max_side: int | None) -> NDArray[np.uint8] | None:
    if image is None or max_side is None or max(image.shape[:2]) <= max_side:
        return image
    height, width = image.shape[:2]
    scale = max_side / max(height, width)
    resized = Image.fromarray(image).resize(
        (round(width * scale), round(height * scale)), Image.Resampling.BILINEAR
    )
    return np.asarray(resized, dtype=np.uint8)


@dataclass(frozen=True, slots=True)
class InterpreterConfig:
    prompt_name: str = "scene_v5"
    max_retries: int = 1
    accept_radius_m: float = 40.0
    observe_radius_m: float = 150.0
    cruise_altitude_m: float = 100.0
    observe_duration_s: float = 4.0
    claim_radius_m: float = 30.0
    max_image_side: int | None = None
    map_shift_min_m: float = 25.0
    map_margin: float = 0.05
    corridor_half_width_m: float = 60.0
    corridor_overshoot_m: float = 50.0
    # Saves time in flight, but an unmapped obstacle far from every target is then not looked for.
    second_look_only_near_target: bool = False


@dataclass(slots=True)
class CallRecord:
    plan_id: str
    attempts: list[VlmReply] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    output: VlmOutput | None = None
    stale: bool = False
    merged_steps: list[str] = field(default_factory=list)
    fixed_phase: str | None = None
    model_phase: str | None = None
    second_look: list[str] = field(default_factory=list)
    second_look_s: float = 0.0
    fixed_verbs: list[str] = field(default_factory=list)
    dropped_completed: list[str] = field(default_factory=list)
    removed_notes: list[str] = field(default_factory=list)
    dropped_steps: list[str] = field(default_factory=list)
    dropped_claims: list[str] = field(default_factory=list)
    map_notes: list[str] = field(default_factory=list)
    claim_bboxes: dict[str, BBox] = field(default_factory=dict)


class VlmSceneInterpreter:
    def __init__(
        self,
        backend: VlmBackend,
        config: InterpreterConfig | None = None,
        detector: VlmBackend | None = None,
    ) -> None:
        self.backend = backend
        self.detector = detector
        self.config = InterpreterConfig() if config is None else config
        self._seq = 0
        self._claim_seq = 0
        self._goal_ids: dict[tuple[str, str], str] = {}
        self._completed: list[str] = []
        self._last_plan: SemanticPlan | None = None
        self._mission_id: str | None = None
        self.last_call: CallRecord | None = None

    def goal_step_map(self) -> dict[str, tuple[str, str]]:
        return {gid: key for key, gid in self._goal_ids.items()}

    def snapshot(self) -> SemanticPlan | None:
        return self._last_plan

    def restore(self, plan: SemanticPlan | None) -> None:
        self._last_plan = plan

    def set_completed(self, goal_ids: Iterable[str]) -> None:
        self._completed = list(goal_ids)

    def mark_completed_steps(self, steps: Iterable[tuple[str, str]]) -> None:
        self._completed = [self._goal_id(kind, target) for kind, target in steps]

    def reset(self) -> None:
        self._goal_ids.clear()
        self._completed = []
        self._last_plan = None
        self._mission_id = None

    def interpret(
        self,
        mission: MissionCommand,
        camera: CameraFrame | None,
        state: VehicleState,
        world: WorldMap,
    ) -> SemanticPlan:
        if self._mission_id is not None and self._mission_id != mission.mission_id:
            self.reset()
        self._mission_id = mission.mission_id
        self._seq += 1
        record = CallRecord(plan_id=f"plan-{self._seq:05d}")
        self.last_call = record
        prompt = build_prompt(
            self.config.prompt_name,
            mission,
            camera,
            state,
            world,
            completed=self._completed_descriptions(),
        )
        image = downscale(camera.image, self.config.max_image_side) if camera is not None else None
        output = self._run_attempts(prompt.system, prompt.user, image, world, mission.text, record)

        latency = sum(attempt.latency_s for attempt in record.attempts)
        parents = (
            (state.header.msg_id, camera.frame_id)
            if camera is not None and camera.frame_id != ""
            else (state.header.msg_id,)
        )
        header = Header(msg_id=record.plan_id, source=SOURCE, stamp=state.time, parent_ids=parents)

        if output is None:
            record.stale = True
            return self._stale_plan(header, mission, latency, record.errors)
        if camera is not None and image is not None and self.detector is not None:
            output = self._look_again(output, image, camera, world, record)
            latency += record.second_look_s
        output, footprints = self._ground(output, camera, state, world, record)
        # The checks above still use the model's phase; the plan carries the one derived in code.
        record.model_phase = output.phase
        output = output.model_copy(update={"phase": self._derive_phase(output, camera, world)})
        record.output = output
        plan = self._to_plan(output, header, mission, camera, world, latency, record, footprints)
        self._last_plan = plan
        return plan

    def _second_look_due(self, output: VlmOutput, camera: CameraFrame, world: WorldMap) -> bool:
        if not self.config.second_look_only_near_target:
            return True
        targets = (self._resolve(world, g.target) for g in output.subgoals)
        return any(
            obj is not None and expected_in_view(obj, camera, self.config.map_margin)
            for obj in targets
        )

    def _look_again(
        self,
        output: VlmOutput,
        image: NDArray[np.uint8],
        camera: CameraFrame,
        world: WorldMap,
        record: CallRecord,
    ) -> VlmOutput:
        if self.detector is None or not self._second_look_due(output, camera, world):
            return output
        try:
            reply = self.detector.generate(*detection_prompt(), image)
            record.second_look_s = reply.latency_s
            found = parse_detections(reply.text)
        except BackendError as err:
            record.second_look_s = err.latency_s
            record.errors.append(f"second look failed: {err}")
            return output
        except VlmOutputError as err:
            record.errors.append(f"second look failed: {err}")
            return output
        output, record.second_look = reconcile(
            output, found, camera, world, self.config.map_shift_min_m
        )
        return output

    def _run_attempts(
        self,
        system_prompt: str,
        base_user_prompt: str,
        image: NDArray[np.uint8] | None,
        world: WorldMap,
        mission_text: str,
        record: CallRecord,
    ) -> VlmOutput | None:
        user = base_user_prompt
        for _ in range(1 + self.config.max_retries):
            try:
                reply = self.backend.generate(system_prompt, user, image)
            except BackendError as err:
                record.attempts.append(
                    VlmReply(text="", model=self.backend.model, latency_s=err.latency_s)
                )
                record.errors.append(f"backend error: {err}")
                return None
            record.attempts.append(reply)
            try:
                return self._validate_reply(reply.text, world, mission_text, record)
            except VlmOutputError as err:
                record.errors.append(str(err))
                record.fixed_phase = None
                user = (
                    f"{base_user_prompt}\n\nYour previous answer was invalid: {err}\n"
                    "Answer again with only the corrected JSON object."
                )
        return None

    def _validate_reply(
        self,
        text: str,
        world: WorldMap,
        mission_text: str,
        record: CallRecord,
    ) -> VlmOutput:
        output = self._survey_as_observe(parse_vlm_output(text))
        output, record.dropped_steps, record.removed_notes = self._drop_unplannable(
            output, world, mission_text
        )
        self._check_ids(output, world)
        output, record.fixed_verbs = self._fix_verbs(output, world, mission_text)
        output = self._drop_completed(output, world)
        output = self._merge_redundant_goto(output, world)
        output = self._fix_return_phase(output, steps_dropped=bool(record.dropped_steps))
        self._check_steps(output, world)
        self._check_mission_steps(output, world, mission_text)
        return self._filter_no_fly_notes(output, world, mission_text)

    def _ground(
        self,
        output: VlmOutput,
        camera: CameraFrame | None,
        state: VehicleState,
        world: WorldMap,
        record: CallRecord,
    ) -> tuple[VlmOutput, list[Footprint]]:
        if camera is None:
            return output, [(None, None)] * len(output.claims)
        k = camera.intrinsics
        prints: list[Footprint] = [
            box_footprint(norm1000_to_pixels(c.bbox, k.width, k.height), camera)
            if c.bbox is not None
            else (None, None)
            for c in output.claims
        ]
        targets = [self._resolve(world, g.target) for g in output.subgoals]
        nxt = targets[0] if targets else None
        kept: list[VlmClaim] = []
        kept_prints: list[Footprint] = []
        for claim, fp in zip(output.claims, prints, strict=True):
            if claim.object == UNKNOWN_OBJECT and not self._on_path(fp[0], state, nxt):
                rounded = tuple(round(x) for x in fp[0]) if fp[0] is not None else None
                record.dropped_claims.append(f"unknown_object at {rounded}")
                continue
            kept.append(claim)
            kept_prints.append(fp)

        target_ids = {obj.object_id for obj in targets if obj is not None}
        notes = self._map_discrepancy_notes(kept, kept_prints, target_ids, camera, world)
        record.map_notes = notes
        if len(kept) == len(output.claims) and not notes:
            return output, prints
        updated = output.model_copy(
            update={"claims": kept, "uncertainties": [*output.uncertainties, *notes]}
        )
        return updated, kept_prints

    def _derive_phase(
        self, output: VlmOutput, camera: CameraFrame | None, world: WorldMap
    ) -> Phase:
        if not output.subgoals:
            return "done"
        first = output.subgoals[0]
        if first.kind in ("goto", "return"):
            return "return" if first.kind == "return" else "transit"
        target = self._resolve(world, first.target)
        if camera is None or target is None:
            return output.phase
        relations = {
            c.relation
            for c in output.claims
            if c.object != UNKNOWN_OBJECT and self._resolve(world, c.object) is target
        }
        if "visible" in relations:
            return "observe"
        if "occluded" in relations or expected_in_view(target, camera, self.config.map_margin):
            return "search"
        return "transit"

    def _map_discrepancy_notes(
        self,
        claims: list[VlmClaim],
        footprints: list[Footprint],
        target_ids: set[str],
        camera: CameraFrame,
        world: WorldMap,
    ) -> list[str]:
        notes: list[str] = []
        seen: set[str] = set()
        for claim, (centre, _) in zip(claims, footprints, strict=True):
            obj = None if claim.object == UNKNOWN_OBJECT else self._resolve(world, claim.object)
            if obj is None or obj.object_id not in target_ids or obj.object_id in seen:
                continue
            seen.add(obj.object_id)
            mn, me = obj.position_ned[0], obj.position_ned[1]
            if claim.relation == "visible" and centre is not None:
                dn, de = centre[0] - mn, centre[1] - me
                dist = math.hypot(dn, de)
                if dist > map_gate_m(obj, self.config.map_shift_min_m):
                    notes.append(
                        f"{obj.name} haritadaki yerinden {dist:.0f} m {compass_tr(dn, de)} görüldü."
                    )
            elif claim.relation == "not_visible" and expected_in_view(
                obj, camera, self.config.map_margin
            ):
                notes.append(
                    f"Harita {obj.name} nesnesini görüş alanında gösteriyor ama görünmüyor."
                )
        return notes

    def _on_path(
        self,
        centre: tuple[float, float] | None,
        state: VehicleState,
        target: WorldObject | None,
    ) -> bool:
        if centre is None or target is None:
            return False
        an, ae = state.position_ned[0], state.position_ned[1]
        tn, te = target.position_ned[0] - an, target.position_ned[1] - ae
        pn, pe = centre[0] - an, centre[1] - ae
        dist = math.hypot(tn, te)
        if dist < _MIN_CORRIDOR_DIST_M:
            return (
                math.hypot(centre[0] - target.position_ned[0], centre[1] - target.position_ned[1])
                <= self.config.corridor_half_width_m
            )
        un, ue = tn / dist, te / dist
        along, cross = pn * un + pe * ue, -pn * ue + pe * un
        return (
            0.0 <= along <= dist + self.config.corridor_overshoot_m
            and abs(cross) <= self.config.corridor_half_width_m
        )

    def _completed_descriptions(self) -> list[str]:
        by_id = self.goal_step_map()
        out: list[str] = []
        for gid in self._completed:
            kind, target = by_id.get(gid, ("?", "?"))
            out.append(f"{kind} {target}")
        return out

    @staticmethod
    def _resolve(world: WorldMap, ref: str) -> WorldObject | None:
        return world.find(ref)

    @staticmethod
    def _survey_as_observe(output: VlmOutput) -> VlmOutput:
        # The schema accepts "survey" but no prompt offers it. As "observe" it passes through the
        # same target, no-fly and order checks as every other step.
        steps = [
            g.model_copy(update={"kind": "observe"}) if g.kind == "survey" else g
            for g in output.subgoals
        ]
        return output.model_copy(update={"subgoals": steps})

    def _check_ids(self, output: VlmOutput, world: WorldMap) -> None:
        bad = [g.target for g in output.subgoals if self._resolve(world, g.target) is None]
        bad.extend(
            c.object
            for c in output.claims
            if c.object != UNKNOWN_OBJECT and self._resolve(world, c.object) is None
        )
        if bad:
            known = ", ".join(obj.object_id for obj in world.objects)
            msg = (
                f"unknown map object id(s): {', '.join(sorted(set(bad)))}. Known ids: {known}. "
                "If a mission target is not in the map, leave that step out "
                "and name it in uncertainties"
            )
            raise VlmOutputError(msg)
        no_fly = [
            g.target
            for g in output.subgoals
            if g.kind in ("goto", "observe")
            and (obj := self._resolve(world, g.target)) is not None
            and NO_FLY_TAG in obj.tags
        ]
        if no_fly:
            msg = (
                f"{', '.join(no_fly)} is a NO-FLY ZONE: "
                "leave that step out and say so in uncertainties"
            )
            raise VlmOutputError(msg)
        home = next((obj for obj in world.objects if obj.kind == "home"), None)
        for g in output.subgoals:
            if (
                g.kind == "return"
                and home is not None
                and self._resolve(world, g.target) is not home
            ):
                msg = f"'return' must target the home object '{home.object_id}'"
                raise VlmOutputError(msg)

    def _merge_redundant_goto(self, output: VlmOutput, world: WorldMap) -> VlmOutput:
        kept: list[VlmSubGoal] = []
        for i, goal in enumerate(output.subgoals):
            nxt = output.subgoals[i + 1] if i + 1 < len(output.subgoals) else None
            if goal.kind == "goto" and nxt is not None and nxt.kind in ("observe", "return"):
                a, b = self._resolve(world, goal.target), self._resolve(world, nxt.target)
                if a is not None and b is not None and a.object_id == b.object_id:
                    if self.last_call is not None:
                        self.last_call.merged_steps.append(f"goto {a.object_id}")
                    continue
            kept.append(goal)
        return (
            output.model_copy(update={"subgoals": kept})
            if len(kept) != len(output.subgoals)
            else output
        )

    def _drop_unplannable(
        self,
        output: VlmOutput,
        world: WorldMap,
        mission_text: str,
    ) -> tuple[VlmOutput, list[str], list[str]]:
        kept: list[VlmSubGoal] = []
        dropped: list[str] = []
        notes: list[str] = []
        dropped_objs: list[WorldObject] = []
        unknown: list[str] = []
        for goal in output.subgoals:
            if goal.kind in ("goto", "observe"):
                obj = self._resolve(world, goal.target)
                if obj is None:
                    dropped.append(f"{goal.kind} {goal.target}")
                    unknown.append(goal.target)
                    notes.append(f"{goal.target} haritada yok; adım çıkarıldı.")
                    continue
                if not mentioned(obj, mission_text):
                    dropped.append(f"{goal.kind} {obj.object_id}")
                    dropped_objs.append(obj)
                    notes.append(f"{obj.name} görevde geçmiyor; adım çıkarıldı.")
                    continue
            kept.append(goal)
        if not dropped:
            return output, [], []
        quoted = [
            f'Görevdeki hedef haritada yok ("{clause}"); adım çıkarıldı.'
            for clause in unmapped_clauses(world, mission_text)
        ]
        notes = quoted or list(dict.fromkeys(notes))

        def contradicts(note: str) -> bool:
            low = normalize_tr(note)
            if any(mentioned(obj, note) or obj.object_id in low for obj in dropped_objs):
                return True
            return bool(
                unknown
                and ("harita" in low or any(u.lower().replace("_", " ") in low for u in unknown))
            )

        model_notes = [u for u in output.uncertainties if not contradicts(u)]
        removed = [u for u in output.uncertainties if contradicts(u)]
        updated = output.model_copy(
            update={"subgoals": kept, "uncertainties": [*model_notes, *notes]}
        )
        return updated, dropped, removed

    def _fix_verbs(
        self, output: VlmOutput, world: WorldMap, mission_text: str
    ) -> tuple[VlmOutput, list[str]]:
        """Turn a goto into observe when the mission asks to observe that target."""
        seen = {
            obj.object_id
            for g in output.subgoals
            if g.kind == "observe" and (obj := self._resolve(world, g.target)) is not None
        }
        steps: list[VlmSubGoal] = []
        fixed: list[str] = []
        for goal in output.subgoals:
            obj = self._resolve(world, goal.target) if goal.kind == "goto" else None
            if obj is None or obj.object_id in seen or mission_verb(obj, mission_text) != "observe":
                steps.append(goal)
                continue
            seen.add(obj.object_id)
            fixed.append(f"goto -> observe {obj.object_id}")
            steps.append(goal.model_copy(update={"kind": "observe"}))
        return (output.model_copy(update={"subgoals": steps}) if fixed else output), fixed

    def _check_mission_steps(self, output: VlmOutput, world: WorldMap, mission_text: str) -> None:
        planned = {
            obj.object_id
            for g in output.subgoals
            if g.kind in ("goto", "observe") and (obj := self._resolve(world, g.target)) is not None
        }
        done = {
            target
            for (kind, target), gid in self._goal_ids.items()
            if kind in ("goto", "observe") and gid in self._completed
        }
        missing = [
            obj.object_id
            for obj in commanded_targets(world, mission_text)
            if obj.kind != "home"
            and NO_FLY_TAG not in obj.tags
            and obj.object_id not in planned | done
        ]
        if missing:
            msg = (
                f"the mission also asks for {', '.join(missing)} and it is not listed under "
                "'Completed steps': add the missing step(s) to subgoals in the mission's order"
            )
            raise VlmOutputError(msg)

    def _filter_no_fly_notes(
        self,
        output: VlmOutput,
        world: WorldMap,
        mission_text: str,
    ) -> VlmOutput:
        silent = [
            obj
            for obj in world.objects
            if NO_FLY_TAG in obj.tags and not mentioned(obj, mission_text)
        ]
        kept: list[str] = []
        for note in output.uncertainties:
            if any(mentioned(obj, note) or obj.object_id in note.lower() for obj in silent):
                if self.last_call is not None:
                    self.last_call.removed_notes.append(note)
                continue
            kept.append(note)
        return (
            output.model_copy(update={"uncertainties": kept})
            if len(kept) != len(output.uncertainties)
            else output
        )

    def _drop_completed(self, output: VlmOutput, world: WorldMap) -> VlmOutput:
        kept: list[VlmSubGoal] = []
        for goal in output.subgoals:
            obj = self._resolve(world, goal.target)
            if (
                obj is not None
                and self._goal_ids.get((goal.kind, obj.object_id)) in self._completed
            ):
                if self.last_call is not None:
                    self.last_call.dropped_completed.append(f"{goal.kind} {obj.object_id}")
                continue
            kept.append(goal)
        return (
            output.model_copy(update={"subgoals": kept})
            if len(kept) != len(output.subgoals)
            else output
        )

    def _fix_return_phase(self, output: VlmOutput, *, steps_dropped: bool = False) -> VlmOutput:
        lone_return = [g.kind for g in output.subgoals] == ["return"]
        # Only coerce observe->return when steps are completed or dropped, not when skipped.
        if lone_return and (
            output.phase in ("transit", "search")
            or (output.phase == "observe" and (self._completed or steps_dropped))
        ):
            if self.last_call is not None:
                self.last_call.fixed_phase = f"{output.phase} -> return"
            return output.model_copy(update={"phase": "return"})
        return output

    def _check_steps(self, output: VlmOutput, world: WorldMap) -> None:
        first = output.subgoals[0].kind if output.subgoals else None
        if first not in _ALLOWED_FIRST_BY_PHASE[output.phase]:
            msg = (
                f"phase '{output.phase}' does not match the first remaining step '{first}'. "
                "Do not skip steps: a step is finished only if it is listed under 'Completed steps'"
            )
            raise VlmOutputError(msg)
        if output.phase == "done" and output.subgoals:
            msg = "phase 'done' must have no remaining subgoals"
            raise VlmOutputError(msg)
        if self._last_plan is None:
            return
        given = {
            (g.kind, obj.object_id)
            for g in output.subgoals
            if (obj := self._resolve(world, g.target)) is not None
        }
        by_id = self.goal_step_map()
        dropped = [
            by_id[g.goal_id]
            for g in self._last_plan.subgoals
            if g.goal_id not in self._completed and by_id.get(g.goal_id) not in given
        ]
        if dropped:
            names = ", ".join(f"{k} {t}" for k, t in dropped)
            msg = (
                f"you dropped step(s) that are not completed: {names}. "
                "A step is finished only if it is listed under 'Completed steps'; "
                "keep it in subgoals"
            )
            raise VlmOutputError(msg)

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
        camera: CameraFrame | None,
        world: WorldMap,
        latency: float,
        record: CallRecord,
        footprints: list[Footprint] | None = None,
    ) -> SemanticPlan:
        claims = self._build_claims(out, camera, world, record, footprints)
        subgoals = self._build_subgoals(out, world, claims)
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

    def _build_claims(
        self,
        out: VlmOutput,
        camera: CameraFrame | None,
        world: WorldMap,
        record: CallRecord,
        footprints: list[Footprint] | None,
    ) -> list[Claim]:
        claims: list[Claim] = []
        for i, claim in enumerate(out.claims):
            centre, radius = (
                footprints[i] if footprints is not None and i < len(footprints) else (None, None)
            )
            if claim.relation != "visible":
                centre, radius = None, None
            self._claim_seq += 1
            obj = None if claim.object == UNKNOWN_OBJECT else self._resolve(world, claim.object)
            claim_id = f"c{self._claim_seq}"
            claims.append(
                Claim(
                    claim_id=claim_id,
                    subject=obj.object_id if obj is not None else UNKNOWN_OBJECT,
                    relation=claim.relation,
                    region_center_ne=centre,
                    region_radius_m=radius if radius is not None else self.config.claim_radius_m,
                    horizon_s=0.0,
                    confidence=claim.confidence,
                    source_frame_id=camera.frame_id if camera is not None else None,
                )
            )
            if claim.bbox is not None and camera is not None:
                record.claim_bboxes[claim_id] = norm1000_to_pixels(
                    claim.bbox, camera.intrinsics.width, camera.intrinsics.height
                )
        return claims

    def _build_subgoals(
        self,
        out: VlmOutput,
        world: WorldMap,
        claims: list[Claim],
    ) -> list[SubGoal]:
        subgoals: list[SubGoal] = []
        for prio, goal in enumerate(out.subgoals):
            obj = self._resolve(world, goal.target)
            if obj is None:
                continue
            gid = self._goal_id(goal.kind, obj.object_id)
            if gid in self._completed:
                continue
            radius = (
                self.config.observe_radius_m
                if goal.kind == "observe"
                else self.config.accept_radius_m
            )
            subgoals.append(
                SubGoal(
                    goal_id=gid,
                    kind=SubGoalKind(goal.kind),
                    target_ned=self._flight_target(obj),
                    accept_radius_m=max(radius, obj.radius_m),
                    min_duration_s=self.config.observe_duration_s
                    if goal.kind == "observe"
                    else 0.0,
                    priority=prio,
                    claim_ids=tuple(cl.claim_id for cl in claims if self._supports(cl, obj)),
                )
            )
        return subgoals

    def _flight_target(self, obj: WorldObject) -> tuple[float, float, float]:
        n, e, d = obj.position_ned
        return (n, e, d if d < _AIRBORNE_ALTITUDE_THRESHOLD_M else -self.config.cruise_altitude_m)

    def _supports(self, claim: Claim, obj: WorldObject) -> bool:
        return (
            claim.subject == obj.object_id
            and claim.relation == "visible"
            and claim.region_center_ne is not None
            and math.dist(claim.region_center_ne, obj.position_ned[:2])
            <= map_gate_m(obj, self.config.map_shift_min_m)
        )

    def _stale_plan(
        self,
        header: Header,
        mission: MissionCommand,
        latency: float,
        errors: list[str],
    ) -> SemanticPlan:
        note = f"{STALE_NOTE} ({errors[-1]})" if errors else STALE_NOTE
        if self._last_plan is None:
            return SemanticPlan(
                header=header,
                mission_id=mission.mission_id,
                phase="search",
                subgoals=(),
                claims=(),
                uncertainties=(note,),
                model_name=self.backend.model,
                latency_s=latency,
            )
        left = tuple(g for g in self._last_plan.subgoals if g.goal_id not in self._completed)
        phase = self._last_plan.phase
        if len(left) != len(self._last_plan.subgoals):
            phase = (
                "done"
                if not left
                else "return"
                if left[0].kind is SubGoalKind.RETURN
                else "transit"
            )
        return replace(
            self._last_plan,
            phase=phase,
            subgoals=left,
            header=replace(header, parent_ids=(*header.parent_ids, self._last_plan.header.msg_id)),
            uncertainties=(*self._last_plan.uncertainties, note),
            latency_s=latency,
        )
