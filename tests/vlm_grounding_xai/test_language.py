import json
from collections.abc import Mapping, Sequence

import numpy as np
import pytest
from numpy.typing import NDArray

from uavlm.interfaces import MissionCommand, SemanticPlan, SubGoalKind, WorldObject
from uavlm.language.backends import BackendError, VlmReply
from uavlm.language.bench import expected_phases
from uavlm.language.interpreter import (
    STALE_NOTE,
    InterpreterConfig,
    VlmSceneInterpreter,
    norm1000_to_pixels,
)
from uavlm.language.prompt import (
    build_prompt,
    describe_direction,
    mentioned,
    mission_verb,
    relative_direction,
)
from uavlm.language.schema import VlmOutputError, parse_vlm_output
from uavlm.perception.synthetic import DEFAULT_MISSION, demo_world, make_state, scene


class ScriptedBackend:
    model = "fake"

    def __init__(self, answers: Sequence[str]) -> None:
        self.answers: list[str] = list(answers)
        self.users: list[str] = []

    def generate(self, system: str, user: str, image: NDArray[np.uint8] | None) -> VlmReply:
        self.users.append(user)
        if self.answers[0] == "TIMEOUT":
            self.answers.pop(0)
            msg = "ReadTimeout: timed out"
            raise BackendError(msg, 120.0)
        return VlmReply(text=self.answers.pop(0), model=self.model, latency_s=0.5)


def answer(
    subgoals: Sequence[tuple[str, str]],
    claims: Sequence[Mapping[str, object]] | None = None,
    phase: str = "transit",
) -> str:
    return json.dumps(
        {
            "phase": phase,
            "subgoals": [{"kind": k, "target": t, "reason": "test"} for k, t in subgoals],
            "claims": list(claims) if claims is not None else [],
            "uncertainties": [],
        }
    )


FULL = [("observe", "depot"), ("goto", "bridge"), ("return", "home")]


def test_parse_strips_fences_and_prose() -> None:
    out = parse_vlm_output("Sure!\n```json\n" + answer(FULL) + "\n```\nDone.")
    assert [g.kind for g in out.subgoals] == ["observe", "goto", "return"]


@pytest.mark.parametrize(
    ("bad", "msg"),
    [
        ("no json here", "no JSON"),
        ('{"phase": "transit", "subgoals": [', "not closed"),
        (answer(FULL, phase="flying"), "phase"),
        (answer([("orbit", "depot")]), "kind"),
        (
            answer(
                FULL,
                [{"object": "depot", "relation": "visible", "bbox": None, "confidence": 0.9}],
            ),
            "no bbox",
        ),
        (
            answer(
                FULL,
                [
                    {
                        "object": "depot",
                        "relation": "visible",
                        "bbox": [5, 5, 1, 1],
                        "confidence": 0.9,
                    }
                ],
            ),
            "x2 > x1",
        ),
        (
            answer(FULL, [{"object": "depot", "relation": "not_visible", "confidence": 1.5}]),
            "confidence",
        ),
    ],
)
def test_parse_rejects_invalid(bad: str, msg: str) -> None:
    with pytest.raises(VlmOutputError, match=msg):
        parse_vlm_output(bad)


def test_relative_direction() -> None:
    state = make_state(0.0, 0.0, heading_deg=90.0)
    world = demo_world()
    depot = world.find("depot")
    assert depot is not None
    bearing, dist = relative_direction(state, depot)
    assert bearing < 0
    assert dist == pytest.approx(np.hypot(620, 280))
    assert describe_direction(3) == "straight ahead"
    assert describe_direction(-175) == "behind"
    assert describe_direction(35) == "35 deg right"


def test_prompt_contains_mission_map_and_completed() -> None:
    v = scene("start")
    p = build_prompt(
        "scene_v1",
        DEFAULT_MISSION,
        v.camera,
        v.state,
        demo_world(),
        completed=["observe depot"],
    )
    assert DEFAULT_MISSION.text in p.user
    assert "Completed steps: observe depot" in p.user
    assert '- depot ("depo", building)' in p.user
    assert "1024 x 768" in p.user
    assert "$" not in p.user


def make(
    answers: Sequence[str],
    config: InterpreterConfig | None = None,
) -> tuple[VlmSceneInterpreter, ScriptedBackend]:
    be = ScriptedBackend(answers)
    return VlmSceneInterpreter(be, config), be


def run(interp: VlmSceneInterpreter, scene_name: str = "approach") -> SemanticPlan:
    v = scene(scene_name)
    return interp.interpret(DEFAULT_MISSION, v.camera, v.state, demo_world())


def run_m(interp: VlmSceneInterpreter, text: str, scene_name: str = "start") -> SemanticPlan:
    v = scene(scene_name)
    return interp.interpret(MissionCommand("m-t", text, 0.0), v.camera, v.state, demo_world())


def test_valid_answer_becomes_plan_with_header_and_targets() -> None:
    claims = [
        {"object": "depo", "relation": "visible", "bbox": [500, 0, 600, 300], "confidence": 0.8}
    ]
    interp, _ = make([answer(FULL, claims, phase="observe")])
    plan = run(interp)
    assert plan.phase == "observe"
    assert [g.kind for g in plan.subgoals] == [
        SubGoalKind.OBSERVE,
        SubGoalKind.GOTO,
        SubGoalKind.RETURN,
    ]
    assert plan.subgoals[0].target_ned == (620.0, 280.0, -100.0)
    assert plan.subgoals[0].min_duration_s > 0
    assert plan.subgoals[1].min_duration_s == 0
    assert plan.claims[0].subject == "depot"
    assert plan.subgoals[0].claim_ids == (plan.claims[0].claim_id,)
    assert plan.header.source == "M03-M05"
    assert "state-0001" in plan.header.parent_ids
    assert "cam-approach" in plan.header.parent_ids
    rec = interp.last_call
    assert rec is not None
    assert rec.claim_bboxes[plan.claims[0].claim_id] == (512.0, 0.0, 614.4, 230.4)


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
    assert rec is not None
    assert len(rec.attempts) == 2
    assert not rec.stale
    assert "previous answer was invalid" in be.users[1]
    assert plan.latency_s == pytest.approx(1.0)


def test_unknown_map_id_step_is_dropped_with_a_note() -> None:
    interp, be = make([answer([("goto", "hangar"), *FULL])])
    plan = run(interp)
    rec = interp.last_call
    assert len(be.users) == 1
    assert rec is not None
    assert rec.dropped_steps == ["goto hangar"]
    assert [g.kind.value for g in plan.subgoals] == ["observe", "goto", "return"]
    assert "hangar haritada yok; adım çıkarıldı." in plan.uncertainties


def test_unknown_map_id_in_claim_is_still_rejected() -> None:
    bad = answer(FULL, [{"object": "hangar", "relation": "not_visible", "confidence": 0.9}])
    interp, be = make([bad, answer(FULL)])
    run(interp)
    assert "unknown map object" in be.users[1]
    assert "depot" in be.users[1]


def test_return_must_target_home() -> None:
    interp, _ = make([answer([("return", "depot")]), answer([("return", "depot")])])
    plan = run(interp)
    rec = interp.last_call
    assert rec is not None
    assert rec.stale
    assert "home" in rec.errors[0]
    assert plan.subgoals == ()
    assert STALE_NOTE in plan.uncertainties[0]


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
    bad = answer([("return", "home")], phase="observe")
    interp, be = make([bad, answer(FULL, phase="observe")])
    plan = run(interp)
    assert "does not match the first remaining step" in be.users[1]
    assert len(plan.subgoals) == 3


def test_dropping_an_unfinished_step_is_invalid() -> None:
    interp, be = make(
        [answer(FULL), answer([("return", "home")], phase="return"), answer(FULL[1:])]
    )
    run(interp)
    interp.mark_completed_steps([("observe", "depot")])
    plan = run(interp)
    assert "dropped step(s) that are not completed: goto bridge" in be.users[2]
    assert [g.kind.value for g in plan.subgoals] == ["goto", "return"]


def test_done_phase_needs_empty_plan() -> None:
    interp, _ = make([answer([("return", "home")], phase="done"), answer([], phase="done")])
    interp.mark_completed_steps(FULL)
    plan = run(interp)
    assert plan.phase == "done"
    assert plan.subgoals == ()


def test_goto_right_before_observe_same_target_is_merged() -> None:
    interp, _ = make([answer([("goto", "depot"), *FULL])])
    plan = run(interp)
    rec = interp.last_call
    assert rec is not None
    assert len(rec.attempts) == 1
    assert rec.merged_steps == ["goto depot"]
    assert [g.kind.value for g in plan.subgoals] == ["observe", "goto", "return"]


def test_goto_to_other_target_is_not_merged() -> None:
    interp, _ = make([answer([("goto", "home"), *FULL])])
    plan = run(interp)
    assert len(plan.subgoals) == 4


def test_backend_timeout_falls_back_without_retry() -> None:
    interp, _ = make([answer(FULL), "TIMEOUT", answer(FULL)])
    good = run(interp)
    stale = run(interp)
    rec = interp.last_call
    assert rec is not None
    assert rec.stale
    assert len(rec.attempts) == 1
    assert "backend error" in rec.errors[0]
    assert [g.goal_id for g in stale.subgoals] == [g.goal_id for g in good.subgoals]
    assert stale.latency_s == pytest.approx(120.0)


def test_v2_map_lines_carry_looks_and_pixel_rule() -> None:
    v = scene("start")
    p = build_prompt("scene_v2", DEFAULT_MISSION, v.camera, v.state, demo_world())
    assert '- depot ("depo", building; looks like: red roof)' in p.user
    assert '- home ("iniş bölgesi", home; looks like: grey square pad with a white H)' in p.user
    assert '- tower ("kule", tower)' in p.user
    assert "ONLY from what you see in the image pixels" in p.system
    assert "$" not in p.user


def test_goto_right_before_return_home_is_merged() -> None:
    interp, _ = make([answer([("goto", "home"), ("return", "home")], phase="return")])
    interp.mark_completed_steps(FULL[:2])
    plan = run(interp)
    rec = interp.last_call
    assert rec is not None
    assert rec.merged_steps == ["goto home"]
    assert len(rec.attempts) == 1
    assert [g.kind.value for g in plan.subgoals] == ["return"]


def test_phase_is_fixed_when_only_return_is_left() -> None:
    interp, _ = make([answer([("return", "home")], phase="transit")])
    interp.mark_completed_steps([("observe", "depot"), ("goto", "bridge")])
    plan = run(interp)
    rec = interp.last_call
    assert rec is not None
    assert len(rec.attempts) == 1
    assert rec.fixed_phase == "transit -> return"
    assert plan.phase == "return"


def test_v3_keeps_observe_verb_rule() -> None:
    v = scene("start")
    p = build_prompt("scene_v3", DEFAULT_MISSION, v.camera, v.state, demo_world())
    assert "never turn an observe step into goto" in p.system
    assert "ONLY from what you see in the image pixels" in p.system
    assert "looks like" in p.user


def test_expected_phase_rules() -> None:
    w = demo_world()
    for name, current, want in [
        ("start", ("observe", "depot"), {"transit"}),
        ("approach", ("observe", "depot"), {"observe"}),
        ("cloud", ("observe", "depot"), {"search", "observe"}),
        ("bridge", ("goto", "bridge"), {"transit"}),
        ("start", ("return", "home"), {"return"}),
    ]:
        v = scene(name)
        assert expected_phases(v, w, v.state, current) == want, name
    v = scene("start")
    assert expected_phases(v, w, v.state, None) == {"done"}


def test_repeated_finished_step_is_dropped_before_phase_check() -> None:
    interp, _ = make([answer([("goto", "bridge"), ("return", "home")], phase="transit")])
    interp.mark_completed_steps([("observe", "depot"), ("goto", "bridge")])
    plan = run(interp)
    rec = interp.last_call
    assert rec is not None
    assert rec.dropped_completed == ["goto bridge"]
    assert rec.fixed_phase == "transit -> return"
    assert plan.phase == "return"
    assert [g.kind.value for g in plan.subgoals] == ["return"]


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


def test_mentioned_handles_turkish_suffixes_softening_and_dotted_i() -> None:
    w = demo_world()
    depot, home = w.find("depot"), w.find("home")
    assert depot is not None
    assert home is not None
    assert mentioned(depot, "Kırmızı çatılı DEPOYU gözlemle")
    assert mentioned(depot, "Binayı incele")
    assert mentioned(home, "İNİŞ BÖLGESİNE dön")
    assert not mentioned(depot, "Hangarı gözlemle")
    tree = WorldObject("t1", "ağaç", "tree", (0.0, 0.0, 0.0))
    assert mentioned(tree, "Ağacı incele")


def test_target_not_named_in_mission_is_dropped() -> None:
    interp, be = make([answer([("observe", "depot"), ("return", "home")], phase="observe")])
    plan = run_m(interp, "Hangarı gözlemle, sonra eve dön.")
    rec = interp.last_call
    assert len(be.users) == 1
    assert rec is not None
    assert rec.dropped_steps == ["observe depot"]
    assert [g.kind.value for g in plan.subgoals] == ["return"]
    assert plan.phase == "return"
    assert rec.fixed_phase == "observe -> return"
    assert plan.uncertainties == (
        'Görevdeki hedef haritada yok ("hangarı gözlemle"); adım çıkarıldı.',
    )


def test_mission_verb_follows_turkish_verb_final_order() -> None:
    w = demo_world()
    depot = w.find("depot")
    bridge = w.find("bridge")
    home = w.find("home")
    tower = w.find("tower")
    assert depot is not None
    assert bridge is not None
    assert home is not None
    assert tower is not None
    assert mission_verb(depot, DEFAULT_MISSION.text) == "observe"
    assert mission_verb(bridge, DEFAULT_MISSION.text) == "goto"
    assert mission_verb(home, DEFAULT_MISSION.text) == "goto"
    assert mission_verb(bridge, "Depoyu ve köprüyü gözlemle.") == "observe"
    assert mission_verb(tower, "Kulenin üzerinden geç, sonra depoyu gözlemle.") == "goto"
    assert mission_verb(depot, "Kulenin üzerinden geç, sonra depoyu gözlemle.") == "observe"
    assert mission_verb(depot, "Eve dön.") is None


def test_goto_for_an_observe_target_becomes_observe_without_a_retry() -> None:
    interp, be = make([answer([("goto", "depot")])])
    plan = run_m(interp, "Kulenin üzerinden geç, sonra depoyu gözlemle.")
    rec = interp.last_call
    assert len(be.users) == 1
    assert rec is not None
    assert rec.fixed_verbs == ["goto -> observe depot"]
    assert [g.kind.value for g in plan.subgoals] == ["observe"]


def test_only_the_wrong_verb_is_changed_and_only_once() -> None:
    steps = [("goto", "depot"), ("goto", "bridge"), ("goto", "depot"), ("return", "home")]
    interp, be = make([answer(steps)])
    plan = run(interp)
    assert len(be.users) == 1
    assert [g.kind.value for g in plan.subgoals] == ["observe", "goto", "goto", "return"]


def test_a_finished_observe_step_written_as_goto_is_dropped() -> None:
    interp, _ = make([answer(FULL), answer([("goto", "depot"), *FULL[1:]])])
    run(interp)
    interp.mark_completed_steps([("observe", "depot")])
    assert [g.kind.value for g in run(interp).subgoals] == ["goto", "return"]


def test_goto_before_observe_of_same_target_is_not_a_verb_error() -> None:
    interp, be = make(
        [answer([("goto", "depot"), ("observe", "depot"), ("goto", "bridge"), ("return", "home")])]
    )
    plan = run(interp)
    assert len(be.users) == 1
    assert [g.kind.value for g in plan.subgoals] == ["observe", "goto", "return"]


def test_alias_counts_as_named() -> None:
    interp, _ = make([answer([("observe", "depot"), ("return", "home")])])
    plan = run_m(interp, "Binayı incele, sonra eve dön.")
    rec = interp.last_call
    assert rec is not None
    assert len(rec.attempts) == 1
    assert len(plan.subgoals) == 2


def test_lone_return_with_transit_is_fixed_even_with_nothing_done() -> None:
    interp, _ = make([answer([("return", "home")], phase="transit")])
    plan = run_m(interp, "Eve dön.")
    rec = interp.last_call
    assert rec is not None
    assert len(rec.attempts) == 1
    assert plan.phase == "return"


def test_no_fly_note_removed_only_when_mission_does_not_ask() -> None:
    def ans() -> str:
        a = json.loads(answer([("return", "home")], phase="return"))
        a["uncertainties"] = ["Kule yasaklı bölge olduğu için çıkarıldı."]
        return json.dumps(a)

    interp, _ = make([ans()])
    plan = run_m(interp, "Eve dön.")
    rec = interp.last_call
    assert rec is not None
    assert plan.uncertainties == ()
    assert rec.removed_notes
    interp, _ = make([ans()])
    plan = run_m(interp, "Kuleyi yakından incele ve eve dön.")
    assert plan.uncertainties == ("Kule yasaklı bölge olduğu için çıkarıldı.",)


def test_v5_map_shows_aliases_and_order_rule() -> None:
    v = scene("start")
    p = build_prompt("scene_v5", DEFAULT_MISSION, v.camera, v.state, demo_world())
    assert "also called: bina, ambar" in p.user
    assert "NO-FLY ZONE" in p.user
    assert 'joined only by "ve" (and) may be done in any order' in p.system


def test_model_notes_about_dropped_steps_are_replaced_by_the_code_note() -> None:
    out = json.loads(
        answer([("observe", "depot"), ("goto", "gas_station"), ("return", "home")], phase="observe")
    )
    out["uncertainties"] = [
        "Görevdeki hangar haritada depo olarak tanımlanmıştır.",
        "Benzin istasyonu haritada bulunamadı.",
        "Bulut köprüyü kısmen kapatıyor.",
    ]
    interp, _ = make([json.dumps(out)])
    plan = run_m(
        interp,
        "Hangarı gözlemle, benzin istasyonunun üzerinden geç ve köprünün yanından eve dön.",
    )
    rec = interp.last_call
    assert rec is not None
    assert len(rec.removed_notes) == 2
    assert plan.uncertainties == (
        "Bulut köprüyü kısmen kapatıyor.",
        'Görevdeki hedef haritada yok ("hangarı gözlemle"); adım çıkarıldı.',
        'Görevdeki hedef haritada yok ("benzin istasyonunun üzerinden geç"); adım çıkarıldı.',
    )
