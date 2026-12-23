"""SceneInterpreter implementation: frozen VLM + structured output (M03-M05).

Flow per call: build prompt -> backend -> parse + validate (schema and map ids)
-> on failure retry once with the error message -> still invalid: reuse last valid plan, marked stale.
Goal ids are assigned here, never by the model: (kind, target) pairs keep their id across calls.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Iterable, Optional

import numpy as np
from PIL import Image

from uavlm.interfaces import (
    CameraFrame, Claim, Header, MissionCommand, SemanticPlan, SubGoal, SubGoalKind, VehicleState, WorldMap,
    WorldObject,
)
from uavlm.grounding.projection import box_footprint, compass_tr, expected_in_view, map_gate_m
from uavlm.language.backends import BackendError, VlmBackend, VlmReply
from uavlm.language.prompt import (
    NO_FLY_TAG, build_prompt, commanded_targets, mentioned, mission_verb, normalize_tr, unmapped_clauses,
)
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
    prompt_name: str = "scene_v5"
    max_retries: int = 1
    accept_radius_m: float = 40.0
    observe_radius_m: float = 150.0  # the aircraft turns with >= 91 m radius: 4 s inside 40 m is impossible
    cruise_altitude_m: float = 100.0  # ground objects are flown over at this height, never at down = 0
    observe_duration_s: float = 4.0
    claim_radius_m: float = 30.0  # until bbox projection gives a real footprint size
    max_image_side: Optional[int] = None  # downscale the copy sent to the VLM (bbox is 0..1000, size-independent)
    map_shift_min_m: float = 25.0  # a visible target this far (or 1.5 x its radius) from the map position gets a note
    map_margin: float = 0.05  # inward image margin for "the map shows it in view but it is not visible"
    corridor_half_width_m: float = 60.0  # unknown_object kept only inside this corridor to the next target
    corridor_overshoot_m: float = 50.0


@dataclass
class CallRecord:
    """Everything about one interpret() call, for debugging, the UI's model tab and XAI."""

    plan_id: str
    attempts: list[VlmReply] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    output: Optional[VlmOutput] = None
    stale: bool = False
    merged_steps: list[str] = field(default_factory=list)  # goto steps folded into the following observe/return
    fixed_phase: Optional[str] = None  # e.g. "transit -> return" when only the return step was left
    dropped_completed: list[str] = field(default_factory=list)  # finished steps the model repeated
    removed_notes: list[str] = field(default_factory=list)  # model notes removed by code: unasked no-fly zones, dropped steps
    dropped_steps: list[str] = field(default_factory=list)  # goto/observe steps to objects not in the map or not named in the mission
    dropped_claims: list[str] = field(default_factory=list)  # unknown_object claims off the path to the next target
    map_notes: list[str] = field(default_factory=list)  # code notes: map position vs what the camera saw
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
        self._mission_id: Optional[str] = None
        self.last_call: Optional[CallRecord] = None

    # ------------------------------------------------------------------ MissionTracker hook
    def snapshot(self) -> Optional[SemanticPlan]:
        """Last accepted plan; a caller that rejects an answer as too late gives it back to restore()."""
        return self._last_plan

    def restore(self, plan: Optional[SemanticPlan]) -> None:
        self._last_plan = plan

    def set_completed(self, goal_ids: Iterable[str]) -> None:
        """Called by the runtime (Dilara's MissionTracker) with the goal ids already achieved."""
        self._completed = list(goal_ids)

    def mark_completed_steps(self, steps: Iterable[tuple[str, str]]) -> None:
        """Same as set_completed, but with (kind, target_id) pairs; registers ids if needed (bench/tests)."""
        self._completed = [self._goal_id(kind, target) for kind, target in steps]

    def reset(self) -> None:
        """New mission: forget goal ids and history."""
        self._goal_ids.clear()
        self._completed = []
        self._last_plan = None
        self._mission_id = None

    # ------------------------------------------------------------------ main entry
    def interpret(
        self, mission: MissionCommand, camera: Optional[CameraFrame], state: VehicleState, world: WorldMap
    ) -> SemanticPlan:
        if self._mission_id is not None and self._mission_id != mission.mission_id:
            self.reset()  # Berra, 2026-12-23: a stale plan must never come from the previous mission
        self._mission_id = mission.mission_id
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
            try:
                reply = self.backend.generate(prompt.system, user, image)  # type: ignore[arg-type]
            except BackendError as err:
                # no retry: a timed-out backend would only time out again; fall back to the last valid plan
                record.attempts.append(VlmReply(text="", model=self.backend.model, latency_s=err.latency_s))
                record.errors.append(f"backend error: {err}")
                break
            record.attempts.append(reply)
            try:
                output = parse_vlm_output(reply.text)
                output, record.dropped_steps, record.removed_notes = self._drop_unplannable(output, world, mission.text)
                self._check_ids(output, world)
                self._check_verbs(output, world, mission.text)
                output = self._drop_completed(output, world)
                output = self._merge_redundant_goto(output, world)
                output = self._fix_return_phase(output, steps_dropped=bool(record.dropped_steps))
                self._check_steps(output, world)
                self._check_mission_steps(output, world, mission.text)
                output = self._filter_no_fly_notes(output, world, mission.text)
                break
            except VlmOutputError as err:
                record.errors.append(str(err))
                record.fixed_phase = None  # belongs to the rejected answer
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
            output, footprints = self._ground(output, camera, state, world, record)
            record.output = output
            plan = self._to_plan(output, header, mission, camera, world, latency, record, footprints)
            self._last_plan = plan
        return plan

    # ------------------------------------------------------------------ grounding (C1, Berra 2026-12-23, reviewed)
    def _ground(
        self, output: VlmOutput, camera: Optional[CameraFrame], state: VehicleState, world: WorldMap, record: CallRecord
    ) -> tuple[VlmOutput, list[tuple[Optional[tuple[float, float]], Optional[float]]]]:
        """Project claim boxes to the ground once, then (1) keep unknown_object claims only on the path to the next
        target and (2) add code notes when a target is not where the map says. Confidence is never changed here."""
        if camera is None:
            return output, [(None, None)] * len(output.claims)
        k = camera.intrinsics
        prints = [box_footprint(norm1000_to_pixels(c.bbox, k.width, k.height), camera) if c.bbox is not None else (None, None)
                  for c in output.claims]
        targets = [self._resolve(world, g.target) for g in output.subgoals]
        nxt = targets[0] if targets else None
        kept, kept_prints = [], []
        for c, fp in zip(output.claims, prints):
            if c.object == UNKNOWN_OBJECT and not self._on_path(fp[0], state, nxt):
                record.dropped_claims.append(f"unknown_object at {fp[0] and tuple(round(x) for x in fp[0])}")
                continue
            kept.append(c)
            kept_prints.append(fp)
        notes: list[str] = []
        seen: set[str] = set()
        target_ids = {o.object_id for o in targets if o is not None}
        for c, (centre, _) in zip(kept, kept_prints):
            obj = None if c.object == UNKNOWN_OBJECT else self._resolve(world, c.object)
            if obj is None or obj.object_id not in target_ids or obj.object_id in seen:
                continue
            seen.add(obj.object_id)
            mn, me = obj.position_ned[0], obj.position_ned[1]
            if c.relation == "visible" and centre is not None:
                dn, de = centre[0] - mn, centre[1] - me
                d = math.hypot(dn, de)
                if d > map_gate_m(obj, self.config.map_shift_min_m):
                    notes.append(f"{obj.name} haritadaki yerinden {d:.0f} m {compass_tr(dn, de)} görüldü.")
            elif c.relation == "not_visible" and expected_in_view(obj, camera, self.config.map_margin):
                notes.append(f"Harita {obj.name} nesnesini görüş alanında gösteriyor ama görünmüyor.")
        record.map_notes = notes
        if len(kept) == len(output.claims) and not notes:
            return output, prints
        return output.model_copy(update={"claims": kept, "uncertainties": output.uncertainties + notes}), kept_prints

    def _on_path(self, centre: Optional[tuple[float, float]], state: VehicleState, target: Optional[WorldObject]) -> bool:
        """Corridor from the aircraft to the next target: 0 <= along <= dist + overshoot, |cross| <= half width."""
        if centre is None or target is None:
            return False
        an, ae = state.position_ned[0], state.position_ned[1]
        tn, te = target.position_ned[0] - an, target.position_ned[1] - ae
        pn, pe = centre[0] - an, centre[1] - ae
        dist = math.hypot(tn, te)
        if dist < 1.0:  # right above the target: keep what is near it
            return math.hypot(centre[0] - target.position_ned[0], centre[1] - target.position_ned[1]) <= self.config.corridor_half_width_m
        un, ue = tn / dist, te / dist
        along, cross = pn * un + pe * ue, -pn * ue + pe * un
        return 0.0 <= along <= dist + self.config.corridor_overshoot_m and abs(cross) <= self.config.corridor_half_width_m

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
            raise VlmOutputError(
                f"unknown map object id(s): {', '.join(sorted(set(bad)))}. Known ids: {known}. "
                "If a mission target is not in the map, leave that step out and name it in uncertainties"
            )
        no_fly = [g.target for g in output.subgoals
                  if g.kind in ("goto", "observe") and NO_FLY_TAG in getattr(self._resolve(world, g.target), "tags", ())]
        if no_fly:  # Berra, 2026-12-21: safety is not left to the model alone
            raise VlmOutputError(
                f"{', '.join(no_fly)} is a NO-FLY ZONE: leave that step out and say so in uncertainties"
            )
        home = next((o for o in world.objects if o.kind == "home"), None)
        for g in output.subgoals:
            if g.kind == "return" and home is not None and self._resolve(world, g.target) is not home:
                raise VlmOutputError(f"'return' must target the home object '{home.object_id}'")

    def _merge_redundant_goto(self, output: VlmOutput, world: WorldMap) -> VlmOutput:
        """Berra, 2026-12-21: observe and return already include flying to the target, so a goto to the
        same object right before an observe/return of it is dropped silently (kept in CallRecord.merged_steps)."""
        kept = []
        for i, g in enumerate(output.subgoals):
            nxt = output.subgoals[i + 1] if i + 1 < len(output.subgoals) else None
            if g.kind == "goto" and nxt is not None and nxt.kind in ("observe", "return"):
                a, b = self._resolve(world, g.target), self._resolve(world, nxt.target)
                if a is not None and b is not None and a.object_id == b.object_id:
                    if self.last_call is not None:
                        self.last_call.merged_steps.append(f"goto {a.object_id}")
                    continue
            kept.append(g)
        return output.model_copy(update={"subgoals": kept}) if len(kept) != len(output.subgoals) else output

    def _drop_unplannable(
        self, output: VlmOutput, world: WorldMap, mission_text: str
    ) -> tuple[VlmOutput, list[str], list[str]]:
        """Berra, 2026-12-22 (A2): a goto/observe step whose target is not in the map, or is not named in the mission
        (name or alias), is removed by code and noted in uncertainties instead of re-asking the model
        (found: 'Hangarı gözlemle' -> 'observe depot', then 'observe hangar' -> stale)."""
        kept, dropped, notes = [], [], []
        dropped_objs: list[WorldObject] = []
        unknown: list[str] = []
        for g in output.subgoals:
            if g.kind in ("goto", "observe"):
                obj = self._resolve(world, g.target)
                if obj is None:
                    dropped.append(f"{g.kind} {g.target}")
                    unknown.append(g.target)
                    notes.append(f"{g.target} haritada yok; adım çıkarıldı.")
                    continue
                if not mentioned(obj, mission_text):
                    dropped.append(f"{g.kind} {obj.object_id}")
                    dropped_objs.append(obj)
                    notes.append(f"{obj.name} görevde geçmiyor; adım çıkarıldı.")
                    continue
            kept.append(g)
        if not dropped:
            return output, [], []
        # Berra, 2026-12-23: name the missing target in the mission's own words, once, whatever id the model invented
        quoted = [f'Görevdeki hedef haritada yok ("{c}"); adım çıkarıldı.' for c in unmapped_clauses(world, mission_text)]
        notes = quoted or list(dict.fromkeys(notes))

        def contradicts(note: str) -> bool:
            """Berra, 2026-12-22: only the code's note stays; the model's own note about a dropped step either
            contradicts the plan ('hangar haritada depo olarak tanımlanmıştır') or repeats the code's note."""
            low = normalize_tr(note)
            if any(mentioned(o, note) or o.object_id in low for o in dropped_objs):
                return True
            if unknown and ("harita" in low or any(u.lower().replace("_", " ") in low for u in unknown)):
                return True
            return False

        model_notes = [u for u in output.uncertainties if not contradicts(u)]
        removed = [u for u in output.uncertainties if contradicts(u)]
        return output.model_copy(update={"subgoals": kept, "uncertainties": model_notes + notes}), dropped, removed

    def _check_verbs(self, output: VlmOutput, world: WorldMap, mission_text: str) -> None:
        """Berra, 2026-12-22 (A2): if the mission says to observe an object, a plain goto to it is rejected and the
        model re-asked (found: 'Kulenin üzerinden geç, sonra depoyu gözlemle' -> 'goto depot')."""
        observed = {getattr(self._resolve(world, g.target), "object_id", None) for g in output.subgoals
                    if g.kind == "observe"}
        wrong = []
        for g in output.subgoals:
            obj = self._resolve(world, g.target)
            if g.kind == "goto" and obj is not None and obj.object_id not in observed \
                    and mission_verb(obj, mission_text) == "observe":
                wrong.append(obj.object_id)
        if wrong:
            raise VlmOutputError(
                f"the mission asks to OBSERVE {', '.join(wrong)}, not just fly there: use kind 'observe' for it "
                "and keep the mission's verb for every step"
            )

    def _check_mission_steps(self, output: VlmOutput, world: WorldMap, mission_text: str) -> None:
        """Berra, 2026-12-23: a target the mission clearly commands must be planned or completed; otherwise the model is
        re-asked (found: Qwen 9B answered only 'return home' with the bridge still to do, 8/8). Code never adds the step."""
        planned = {o.object_id for g in output.subgoals if g.kind in ("goto", "observe")
                   and (o := self._resolve(world, g.target)) is not None}
        done = {target for (kind, target), gid in self._goal_ids.items()
                if kind in ("goto", "observe") and gid in self._completed}
        missing = [o.object_id for o in commanded_targets(world, mission_text)
                   if o.kind != "home" and NO_FLY_TAG not in o.tags and o.object_id not in planned | done]
        if missing:
            raise VlmOutputError(
                f"the mission also asks for {', '.join(missing)} and it is not listed under 'Completed steps': "
                "add the missing step(s) to subgoals in the mission's order"
            )

    def _filter_no_fly_notes(self, output: VlmOutput, world: WorldMap, mission_text: str) -> VlmOutput:
        """Berra, 2026-12-21 (A2): drop uncertainties about no-fly objects the mission does not ask for."""
        silent = [o for o in world.objects if NO_FLY_TAG in o.tags and not mentioned(o, mission_text)]
        kept = []
        for u in output.uncertainties:
            if any(mentioned(o, u) or o.object_id in u.lower() for o in silent):
                if self.last_call is not None:
                    self.last_call.removed_notes.append(u)
                continue
            kept.append(u)
        return output.model_copy(update={"uncertainties": kept}) if len(kept) != len(output.uncertainties) else output

    def _drop_completed(self, output: VlmOutput, world: WorldMap) -> VlmOutput:
        """Steps the MissionTracker already reported as done are removed BEFORE the phase/step checks,
        so the checks see the real first remaining step (found in A1: 'goto bridge -> return' + phase transit)."""
        kept = []
        for g in output.subgoals:
            obj = self._resolve(world, g.target)
            if obj is not None and self._goal_ids.get((g.kind, obj.object_id)) in self._completed:
                if self.last_call is not None:
                    self.last_call.dropped_completed.append(f"{g.kind} {obj.object_id}")
                continue
            kept.append(g)
        return output.model_copy(update={"subgoals": kept}) if len(kept) != len(output.subgoals) else output

    def _fix_return_phase(self, output: VlmOutput, steps_dropped: bool = False) -> VlmOutput:
        """Berra, 2026-12-21: if only 'return' is left, the phase can only be 'return'; fix it instead of re-asking.
        Only when some step is really completed: with nothing done, a lone 'return' means the model skipped steps
        (Qwen 9B failure) and must stay an error."""
        lone_return = [g.kind for g in output.subgoals] == ["return"]
        # Berra, 2026-12-21 (A2): transit/search + lone return is always fixed (e.g. mission "Eve dön");
        # observe + lone return is only fixed when steps are really completed (else it is the Qwen 9B skip error).
        # Berra, 2026-12-22: also when code dropped the other steps (_drop_unplannable), the model skipped nothing.
        if lone_return and (output.phase in ("transit", "search")
                            or (output.phase == "observe" and (self._completed or steps_dropped))):
            if self.last_call is not None:
                self.last_call.fixed_phase = f"{output.phase} -> return"
            return output.model_copy(update={"phase": "return"})
        return output

    def _check_steps(self, output: VlmOutput, world: WorldMap) -> None:
        """Step guard (Berra, 2026-12-21): only the MissionTracker decides that a step is done."""
        first = output.subgoals[0].kind if output.subgoals else None
        allowed_first = {"transit": {"goto", "observe"}, "search": {"goto", "observe"}, "observe": {"observe", "goto"},
                         "return": {"return"}, "done": {None}}[output.phase]
        if first not in allowed_first:
            raise VlmOutputError(
                f"phase '{output.phase}' does not match the first remaining step '{first}'. "
                "Do not skip steps: a step is finished only if it is listed under 'Completed steps'"
            )
        if output.phase == "done" and output.subgoals:
            raise VlmOutputError("phase 'done' must have no remaining subgoals")
        if self._last_plan is None:
            return
        given = set()
        for g in output.subgoals:
            obj = self._resolve(world, g.target)
            if obj is not None:
                given.add((g.kind, obj.object_id))
        by_id = {gid: key for key, gid in self._goal_ids.items()}
        dropped = [by_id[g.goal_id] for g in self._last_plan.subgoals
                   if g.goal_id not in self._completed and by_id.get(g.goal_id) not in given]
        if dropped:
            names = ", ".join(f"{k} {t}" for k, t in dropped)
            raise VlmOutputError(
                f"you dropped step(s) that are not completed: {names}. "
                "A step is finished only if it is listed under 'Completed steps'; keep it in subgoals"
            )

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
        footprints: Optional[list[tuple[Optional[tuple[float, float]], Optional[float]]]] = None,
    ) -> SemanticPlan:
        claims: list[Claim] = []
        for i, c in enumerate(out.claims):
            centre, radius = footprints[i] if footprints and i < len(footprints) else (None, None)
            if c.relation != "visible":
                centre, radius = None, None
            self._claim_seq += 1
            obj = None if c.object == UNKNOWN_OBJECT else self._resolve(world, c.object)
            claim_id = f"c{self._claim_seq}"
            claims.append(
                Claim(
                    claim_id=claim_id,
                    subject=obj.object_id if obj else UNKNOWN_OBJECT,
                    relation=c.relation,
                    region_center_ne=centre,  # bbox centre projected to flat ground (C1)
                    region_radius_m=radius if radius is not None else self.config.claim_radius_m,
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
                    target_ned=self._flight_target(obj),
                    accept_radius_m=max(self.config.observe_radius_m if g.kind == "observe" else self.config.accept_radius_m,
                                        obj.radius_m),
                    min_duration_s=self.config.observe_duration_s if g.kind == "observe" else 0.0,
                    priority=prio,
                    claim_ids=tuple(cl.claim_id for cl in claims if self._supports(cl, obj)),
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

    def _flight_target(self, obj: WorldObject) -> tuple[float, float, float]:
        n, e, d = obj.position_ned
        return (n, e, d if d < -20.0 else -self.config.cruise_altitude_m)  # airborne waypoints keep their height

    def _supports(self, claim: Claim, obj: WorldObject) -> bool:
        """Only a sighting at the mapped place supports a goal. The MissionTracker cancels a goal whose claims are all
        contradicted, so one wrong 'visible' must not be linked to it."""
        return (claim.subject == obj.object_id and claim.relation == "visible" and claim.region_center_ne is not None
                and math.dist(claim.region_center_ne, obj.position_ned[:2]) <= map_gate_m(obj, self.config.map_shift_min_m))

    def _stale_plan(self, header: Header, mission: MissionCommand, latency: float, errors: list[str]) -> SemanticPlan:
        note = f"{STALE_NOTE} ({errors[-1]})" if errors else STALE_NOTE
        if self._last_plan is None:
            return SemanticPlan(
                header=header, mission_id=mission.mission_id, phase="search", subgoals=(), claims=(),
                uncertainties=(note,), model_name=self.backend.model, latency_s=latency,
            )
        # Berra, 2026-12-23: steps finished since the last valid plan must not come back
        left = tuple(g for g in self._last_plan.subgoals if g.goal_id not in self._completed)
        phase = self._last_plan.phase
        if len(left) != len(self._last_plan.subgoals):
            phase = "done" if not left else "return" if left[0].kind is SubGoalKind.RETURN else "transit"
        return replace(
            self._last_plan,
            phase=phase,
            subgoals=left,
            header=replace(header, parent_ids=header.parent_ids + (self._last_plan.header.msg_id,)),
            uncertainties=self._last_plan.uncertainties + (note,),
            latency_s=latency,
        )
