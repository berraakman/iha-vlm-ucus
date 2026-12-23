"""Schema, prompt and interpreter tests with a scripted fake backend (no model needed)."""
from __future__ import annotations

import json
from typing import Optional

import numpy as np
import pytest

from uavlm.interfaces import SubGoalKind
from uavlm.language.backends import BackendError, VlmReply
from uavlm.language.interpreter import STALE_NOTE, InterpreterConfig, VlmSceneInterpreter, norm1000_to_pixels
from uavlm.language.prompt import build_prompt, describe_direction, relative_direction
from uavlm.language.schema import VlmOutputError, parse_vlm_output
from uavlm.perception.synthetic import DEFAULT_MISSION, demo_world, make_state, scene


class ScriptedBackend:
    model = "fake"

    def __init__(self, answers: list[str]) -> None:
        self.answers = list(answers)
        self.users: list[str] = []

    def generate(self, system: str, user: str, image: Optional[np.ndarray]) -> VlmReply:
        self.users.append(user)
        if self.answers[0] == "TIMEOUT":
            self.answers.pop(0)
            raise BackendError("ReadTimeout: timed out", 120.0)
        return VlmReply(text=self.answers.pop(0), model=self.model, latency_s=0.5)


def answer(subgoals: list[tuple[str, str]], claims: Optional[list[dict]] = None, phase: str = "transit") -> str:
    return json.dumps({
        "phase": phase,
        "subgoals": [{"kind": k, "target": t, "reason": "test"} for k, t in subgoals],
        "claims": claims or [],
        "uncertainties": [],
    })


FULL = [("observe", "depot"), ("goto", "bridge"), ("return", "home")]


# ---------------------------------------------------------------- schema
def test_parse_strips_fences_and_prose() -> None:
    out = parse_vlm_output("Sure!\n```json\n" + answer(FULL) + "\n```\nDone.")
    assert [g.kind for g in out.subgoals] == ["observe", "goto", "return"]


@pytest.mark.parametrize("bad, msg", [
    ("no json here", "no JSON"),
    ('{"phase": "transit", "subgoals": [', "not closed"),
    (answer(FULL, phase="flying"), "phase"),
    (answer([("orbit", "depot")]), "kind"),
    (answer(FULL, [{"object": "depot", "relation": "visible", "bbox": None, "confidence": 0.9}]), "no bbox"),
    (answer(FULL, [{"object": "depot", "relation": "visible", "bbox": [5, 5, 1, 1], "confidence": 0.9}]), "x2 > x1"),
    (answer(FULL, [{"object": "depot", "relation": "not_visible", "confidence": 1.5}]), "confidence"),
])
def test_parse_rejects_invalid(bad: str, msg: str) -> None:
    with pytest.raises(VlmOutputError, match=msg):
        parse_vlm_output(bad)


# ---------------------------------------------------------------- prompt
def test_relative_direction() -> None:
    state = make_state(0.0, 0.0, heading_deg=90.0)  # facing east
    world = demo_world()
    depot = world.find("depot")
    assert depot is not None
    bearing, dist = relative_direction(state, depot)  # depot is north-east -> left of an east heading
    assert bearing < 0 and dist == pytest.approx(np.hypot(620, 280))
    assert describe_direction(3) == "straight ahead" and describe_direction(-175) == "behind"
    assert describe_direction(35) == "35 deg right"


def test_prompt_contains_mission_map_and_completed() -> None:
    v = scene("start")
    p = build_prompt("scene_v1", DEFAULT_MISSION, v.camera, v.state, demo_world(), completed=["observe depot"])
    assert DEFAULT_MISSION.text in p.user
    assert "Completed steps: observe depot" in p.user
    assert '- depot ("depo", building)' in p.user  # v1: no looks
    assert "1024 x 768" in p.user and "$" not in p.user


# ---------------------------------------------------------------- interpreter
def make(answers: list[str], **cfg: object) -> tuple[VlmSceneInterpreter, ScriptedBackend]:
    be = ScriptedBackend(answers)
    return VlmSceneInterpreter(be, InterpreterConfig(**cfg)), be  # type: ignore[arg-type]


def run(interp: VlmSceneInterpreter, scene_name: str = "approach"):  # noqa: ANN201
    v = scene(scene_name)
    return interp.interpret(DEFAULT_MISSION, v.camera, v.state, demo_world())


def test_valid_answer_becomes_plan_with_header_and_targets() -> None:
    claims = [{"object": "depo", "relation": "visible", "bbox": [500, 0, 600, 300], "confidence": 0.8}]
    interp, _ = make([answer(FULL, claims, phase="observe")])
    plan = run(interp)
    assert plan.phase == "observe"
    assert [g.kind for g in plan.subgoals] == [SubGoalKind.OBSERVE, SubGoalKind.GOTO, SubGoalKind.RETURN]
    assert plan.subgoals[0].target_ned == (620.0, 280.0, -100.0)
    assert plan.subgoals[0].min_duration_s > 0 and plan.subgoals[1].min_duration_s == 0
    assert plan.claims[0].subject == "depot"  # name resolved to id
    assert plan.subgoals[0].claim_ids == (plan.claims[0].claim_id,)
    assert plan.header.source == "M03-M05" and "state-0001" in plan.header.parent_ids and "cam-approach" in plan.header.parent_ids
    rec = interp.last_call
    assert rec is not None and rec.claim_bboxes[plan.claims[0].claim_id] == (512.0, 0.0, 614.4, 230.4)


def test_goal_ids_stable_across_calls_and_completed_steps_dropped() -> None:
    interp, be = make([answer(FULL), answer(FULL[1:])])
    first = run(interp)
    ids = {g.kind.value: g.goal_id for g in first.subgoals}
    interp.set_completed([ids["observe"]])
    second = run(interp)
    assert [g.goal_id for g in second.subgoals] == [ids["goto"], ids["return"]]
    assert "Completed steps: observe depot" in be.users[1]


def test_retry_once_with_error_then_success() -> None:
    interp, be = make(["not json", answer(FULL)])
    plan = run(interp)
    rec = interp.last_call
    assert rec is not None and len(rec.attempts) == 2 and not rec.stale
    assert "previous answer was invalid" in be.users[1]
    assert plan.latency_s == pytest.approx(1.0)


def test_unknown_map_id_step_is_dropped_with_a_note() -> None:
    # Berra, 2026-12-22: code drops the step instead of re-asking
    interp, be = make([answer([("goto", "hangar"), *FULL])])
    plan = run(interp)
    rec = interp.last_call
    assert len(be.users) == 1 and rec is not None and rec.dropped_steps == ["goto hangar"]
    assert [g.kind.value for g in plan.subgoals] == ["observe", "goto", "return"]
    assert "hangar haritada yok; adım çıkarıldı." in plan.uncertainties


def test_unknown_map_id_in_claim_is_still_rejected() -> None:
    bad = answer(FULL, [{"object": "hangar", "relation": "not_visible", "confidence": 0.9}])
    interp, be = make([bad, answer(FULL)])
    run(interp)
    assert "unknown map object" in be.users[1] and "depot" in be.users[1]


def test_return_must_target_home() -> None:
    interp, _ = make([answer([("return", "depot")]), answer([("return", "depot")])])
    plan = run(interp)
    rec = interp.last_call
    assert rec is not None and rec.stale and "home" in rec.errors[0]
    assert plan.subgoals == () and STALE_NOTE in plan.uncertainties[0]


def test_stale_plan_reuses_last_valid_plan() -> None:
    interp, _ = make([answer(FULL), "garbage", "still garbage"])
    good = run(interp)
    stale = run(interp)
    assert [g.goal_id for g in stale.subgoals] == [g.goal_id for g in good.subgoals]
    assert good.header.msg_id in stale.header.parent_ids
    assert stale.uncertainties[-1].startswith(STALE_NOTE)


def test_norm1000_conversion_clamps() -> None:
    assert norm1000_to_pixels([-10, 0, 1200, 500], 1024, 768) == (0.0, 0.0, 1024.0, 384.0)


def test_phase_must_match_first_step() -> None:
    bad = answer([("return", "home")], phase="observe")  # Qwen 9B failure: skipped unfinished steps
    interp, be = make([bad, answer(FULL, phase="observe")])
    plan = run(interp)
    assert "does not match the first remaining step" in be.users[1]
    assert len(plan.subgoals) == 3


def test_dropping_an_unfinished_step_is_invalid() -> None:
    interp, be = make([answer(FULL), answer([("return", "home")], phase="return"), answer(FULL[1:])])
    run(interp)
    interp.mark_completed_steps([("observe", "depot")])
    plan = run(interp)
    assert "dropped step(s) that are not completed: goto bridge" in be.users[2]
    assert [g.kind.value for g in plan.subgoals] == ["goto", "return"]


def test_done_phase_needs_empty_plan() -> None:
    interp, _ = make([answer([("return", "home")], phase="done"), answer([], phase="done")])
    interp.mark_completed_steps(FULL)
    plan = run(interp)
    assert plan.phase == "done" and plan.subgoals == ()


def test_goto_right_before_observe_same_target_is_merged() -> None:
    interp, be = make([answer([("goto", "depot"), *FULL])])
    plan = run(interp)
    rec = interp.last_call
    assert rec is not None and len(rec.attempts) == 1 and rec.merged_steps == ["goto depot"]
    assert [g.kind.value for g in plan.subgoals] == ["observe", "goto", "return"]


def test_goto_to_other_target_is_not_merged() -> None:
    interp, _ = make([answer([("goto", "home"), *FULL])])  # goto home, then observe depot: different targets
    plan = run(interp)
    assert len(plan.subgoals) == 4


def test_backend_timeout_falls_back_without_retry() -> None:
    interp, be = make([answer(FULL), "TIMEOUT", answer(FULL)])
    good = run(interp)
    stale = run(interp)
    rec = interp.last_call
    assert rec is not None and rec.stale and len(rec.attempts) == 1 and "backend error" in rec.errors[0]
    assert [g.goal_id for g in stale.subgoals] == [g.goal_id for g in good.subgoals]
    assert stale.latency_s == pytest.approx(120.0)


def test_v2_map_lines_carry_looks_and_pixel_rule() -> None:
    v = scene("start")
    p = build_prompt("scene_v2", DEFAULT_MISSION, v.camera, v.state, demo_world())
    assert '- depot ("depo", building; looks like: red roof)' in p.user
    assert '- home ("iniş bölgesi", home; looks like: grey square pad with a white H)' in p.user
    assert '- tower ("kule", tower)' in p.user  # no_fly is not an appearance tag
    assert "ONLY from what you see in the image pixels" in p.system and "$" not in p.user


def test_goto_right_before_return_home_is_merged() -> None:
    interp, _ = make([answer([("goto", "home"), ("return", "home")], phase="return")])
    interp.mark_completed_steps(FULL[:2])
    plan = run(interp)
    rec = interp.last_call
    assert rec is not None and rec.merged_steps == ["goto home"] and len(rec.attempts) == 1
    assert [g.kind.value for g in plan.subgoals] == ["return"]


def test_phase_is_fixed_when_only_return_is_left() -> None:
    interp, _ = make([answer([("return", "home")], phase="transit")])
    interp.mark_completed_steps([("observe", "depot"), ("goto", "bridge")])
    plan = run(interp)
    rec = interp.last_call
    assert rec is not None and len(rec.attempts) == 1 and rec.fixed_phase == "transit -> return"
    assert plan.phase == "return"


def test_v3_keeps_observe_verb_rule() -> None:
    v = scene("start")
    p = build_prompt("scene_v3", DEFAULT_MISSION, v.camera, v.state, demo_world())
    assert "never turn an observe step into goto" in p.system
    assert "ONLY from what you see in the image pixels" in p.system and "looks like" in p.user


# ---------------------------------------------------------------- bench scoring rules
def test_expected_phase_rules() -> None:
    from uavlm.language.bench import expected_phases

    w = demo_world()
    for name, current, want in [
        ("start", ("observe", "depot"), {"transit"}),          # far, out of view
        ("approach", ("observe", "depot"), {"observe"}),        # clearly visible
        ("cloud", ("observe", "depot"), {"search", "observe"}),  # mostly hidden
        ("bridge", ("goto", "bridge"), {"transit"}),            # goto is always transit
        ("start", ("return", "home"), {"return"}),
    ]:
        v = scene(name)
        assert expected_phases(v, w, v.state, current) == want, name
    v = scene("start")
    assert expected_phases(v, w, v.state, None) == {"done"}


def test_repeated_finished_step_is_dropped_before_phase_check() -> None:
    # A1 finding: model repeats the finished 'goto bridge' with phase transit -> plan must end up phase return
    interp, _ = make([answer([("goto", "bridge"), ("return", "home")], phase="transit")])
    interp.mark_completed_steps([("observe", "depot"), ("goto", "bridge")])
    plan = run(interp)
    rec = interp.last_call
    assert rec is not None and rec.dropped_completed == ["goto bridge"] and rec.fixed_phase == "transit -> return"
    assert plan.phase == "return" and [g.kind.value for g in plan.subgoals] == ["return"]


def test_no_fly_target_is_rejected_and_retried() -> None:
    ok = [("observe", "depot"), ("return", "home")]
    interp, be = make([answer([("observe", "tower"), *ok]), answer(ok)])
    plan = run_m(interp, "Kuleyi incele, depoyu gözlemle ve eve dön.")
    assert "NO-FLY ZONE" in be.users[1]
    assert [g.kind.value for g in plan.subgoals] == ["observe", "return"]


def test_v4_marks_no_fly_and_has_missing_target_rule() -> None:
    v = scene("start")
    p = build_prompt("scene_v4", DEFAULT_MISSION, v.camera, v.state, demo_world())
    assert '- tower ("kule", tower; NO-FLY ZONE)' in p.user
    assert "leave that step out (never replace it with another object)" in p.system
    assert "never turn an observe step into goto" in p.system


# ---------------------------------------------------------------- A2 rules (missing target, aliases, no-fly notes)
def run_m(interp: VlmSceneInterpreter, text: str, scene_name: str = "start"):  # noqa: ANN201
    from uavlm.interfaces import MissionCommand

    v = scene(scene_name)
    return interp.interpret(MissionCommand("m-t", text, 0.0), v.camera, v.state, demo_world())


def test_mentioned_handles_turkish_suffixes_softening_and_dotted_i() -> None:
    from uavlm.interfaces import WorldObject
    from uavlm.language.prompt import mentioned

    w = demo_world()
    depot, home = w.find("depot"), w.find("home")
    assert depot is not None and home is not None
    assert mentioned(depot, "Kırmızı çatılı DEPOYU gözlemle") and mentioned(depot, "Binayı incele")  # alias
    assert mentioned(home, "İNİŞ BÖLGESİNE dön") and not mentioned(depot, "Hangarı gözlemle")
    tree = WorldObject("t1", "ağaç", "tree", (0.0, 0.0, 0.0))
    assert mentioned(tree, "Ağacı incele")  # ç -> c softening


def test_target_not_named_in_mission_is_dropped() -> None:
    # A2 finding: 'Hangarı gözlemle' -> model observed the depot instead; code drops it (Berra, 2026-12-22)
    interp, be = make([answer([("observe", "depot"), ("return", "home")], phase="observe")])
    plan = run_m(interp, "Hangarı gözlemle, sonra eve dön.")
    rec = interp.last_call
    assert len(be.users) == 1 and rec is not None and rec.dropped_steps == ["observe depot"]
    assert [g.kind.value for g in plan.subgoals] == ["return"]
    assert plan.phase == "return" and rec.fixed_phase == "observe -> return"  # nothing skipped by the model
    assert plan.uncertainties == ('Görevdeki hedef haritada yok ("hangarı gözlemle"); adım çıkarıldı.',)


def test_mission_verb_follows_turkish_verb_final_order() -> None:
    from uavlm.language.prompt import mission_verb

    w = demo_world()
    depot, bridge, home, tower = (w.find(i) for i in ("depot", "bridge", "home", "tower"))
    assert mission_verb(depot, DEFAULT_MISSION.text) == "observe"
    assert mission_verb(bridge, DEFAULT_MISSION.text) == "goto" and mission_verb(home, DEFAULT_MISSION.text) == "goto"
    assert mission_verb(bridge, "Depoyu ve köprüyü gözlemle.") == "observe"
    assert mission_verb(tower, "Kulenin üzerinden geç, sonra depoyu gözlemle.") == "goto"
    assert mission_verb(depot, "Kulenin üzerinden geç, sonra depoyu gözlemle.") == "observe"
    assert mission_verb(depot, "Eve dön.") is None


def test_goto_for_an_observe_target_is_rejected_and_retried() -> None:
    # A2 finding (nofly1): 'depoyu gözlemle' -> 'goto depot'
    interp, be = make([answer([("goto", "depot")]), answer([("observe", "depot")])])
    plan = run_m(interp, "Kulenin üzerinden geç, sonra depoyu gözlemle.")
    assert "OBSERVE depot" in be.users[1]
    assert [g.kind.value for g in plan.subgoals] == ["observe"]


def test_goto_before_observe_of_same_target_is_not_a_verb_error() -> None:
    interp, be = make([answer([("goto", "depot"), ("observe", "depot"), ("goto", "bridge"), ("return", "home")])])
    plan = run(interp)
    assert len(be.users) == 1 and [g.kind.value for g in plan.subgoals] == ["observe", "goto", "return"]


def test_alias_counts_as_named() -> None:
    interp, _ = make([answer([("observe", "depot"), ("return", "home")])])
    plan = run_m(interp, "Binayı incele, sonra eve dön.")
    rec = interp.last_call
    assert rec is not None and len(rec.attempts) == 1 and len(plan.subgoals) == 2


def test_lone_return_with_transit_is_fixed_even_with_nothing_done() -> None:
    interp, _ = make([answer([("return", "home")], phase="transit")])
    plan = run_m(interp, "Eve dön.")
    rec = interp.last_call
    assert rec is not None and len(rec.attempts) == 1 and plan.phase == "return"


def test_no_fly_note_removed_only_when_mission_does_not_ask() -> None:
    def ans() -> str:
        a = json.loads(answer([("return", "home")], phase="return"))
        a["uncertainties"] = ["Kule yasaklı bölge olduğu için çıkarıldı."]
        return json.dumps(a)

    interp, _ = make([ans()])
    plan = run_m(interp, "Eve dön.")
    rec = interp.last_call
    assert rec is not None and plan.uncertainties == () and rec.removed_notes
    interp, _ = make([ans()])
    plan = run_m(interp, "Kuleyi yakından incele ve eve dön.")
    assert plan.uncertainties == ("Kule yasaklı bölge olduğu için çıkarıldı.",)


def test_v5_map_shows_aliases_and_order_rule() -> None:
    v = scene("start")
    p = build_prompt("scene_v5", DEFAULT_MISSION, v.camera, v.state, demo_world())
    assert "also called: bina, ambar" in p.user and "NO-FLY ZONE" in p.user
    assert 'joined only by "ve" (and) may be done in any order' in p.system


def test_model_notes_about_dropped_steps_are_replaced_by_the_code_note() -> None:
    # Berra, 2026-12-22: 'hangar haritada depo olarak tanımlanmıştır' contradicted the plan; duplicates repeated it
    out = json.loads(answer([("observe", "depot"), ("goto", "gas_station"), ("return", "home")], phase="observe"))
    out["uncertainties"] = ["Görevdeki hangar haritada depo olarak tanımlanmıştır.", "Benzin istasyonu haritada bulunamadı.",
                            "Bulut köprüyü kısmen kapatıyor."]
    interp, _ = make([json.dumps(out)])
    plan = run_m(interp, "Hangarı gözlemle, benzin istasyonunun üzerinden geç ve köprünün yanından eve dön.")
    rec = interp.last_call
    assert rec is not None and len(rec.removed_notes) == 2
    assert plan.uncertainties == (
        "Bulut köprüyü kısmen kapatıyor.",
        'Görevdeki hedef haritada yok ("hangarı gözlemle"); adım çıkarıldı.',
        'Görevdeki hedef haritada yok ("benzin istasyonunun üzerinden geç"); adım çıkarıldı.')
