import json
from collections.abc import Sequence

import numpy as np
import pytest
from numpy.typing import NDArray

from uavlm.eval.methods import build_method, try_register_team_methods
from uavlm.grounding.grounder import EvidenceClaimGrounder
from uavlm.interfaces import MissionCommand, SemanticPlan, SubGoalKind, WorldMap, WorldObject
from uavlm.language.backends import BackendError, OllamaBackend, VlmReply
from uavlm.language.bench import MISSIONS
from uavlm.language.interpreter import VlmSceneInterpreter
from uavlm.language.profiles import ProfiledInterpreter
from uavlm.language.prompt import commanded_targets, mentioned, mission_verb, unmapped_clauses
from uavlm.perception.synthetic import DEFAULT_MISSION, demo_world, make_state
from uavlm.sim.config import load_platform, load_sim_config

FULL = [("observe", "depot"), ("goto", "bridge"), ("return", "home")]
HOME = [("return", "home")]


class Scripted:
    model = "fake"

    def __init__(self, answers: Sequence[str]) -> None:
        self.answers: list[str] = list(answers)
        self.users: list[str] = []

    def generate(self, system: str, user: str, image: NDArray[np.uint8] | None) -> VlmReply:
        self.users.append(user)
        text = self.answers.pop(0)
        if text == "TIMEOUT":
            msg = "timed out"
            raise BackendError(msg, 120.0)
        return VlmReply(text=text, model=self.model, latency_s=0.1)


def answer(steps: Sequence[tuple[str, str]], phase: str = "transit") -> str:
    return json.dumps(
        {
            "phase": phase,
            "subgoals": [{"kind": k, "target": t} for k, t in steps],
            "claims": [],
        }
    )


def ask(
    interp: VlmSceneInterpreter,
    text: str = DEFAULT_MISSION.text,
    mission_id: str = "m1",
) -> SemanticPlan:
    return interp.interpret(
        MissionCommand(mission_id, text, 0.0),
        None,
        make_state(0.0, 0.0, 0.0),
        demo_world(),
    )


def kinds(plan: SemanticPlan) -> list[str]:
    return [g.kind.value for g in plan.subgoals]


def test_skipped_step_is_re_asked_on_the_first_call() -> None:
    be = Scripted([answer(HOME, "return"), answer(FULL[1:])])
    interp = VlmSceneInterpreter(be)
    interp.mark_completed_steps(FULL[:1])
    assert kinds(ask(interp)) == ["goto", "return"]
    assert "also asks for bridge" in be.users[1]


def test_step_skipped_twice_is_stale_and_never_added_by_code() -> None:
    interp = VlmSceneInterpreter(Scripted([answer(HOME, "return")] * 2))
    interp.mark_completed_steps(FULL[:1])
    plan = ask(interp)
    assert interp.last_call is not None
    assert interp.last_call.stale
    assert plan.subgoals == ()


def test_only_return_is_fine_when_the_rest_is_completed() -> None:
    interp = VlmSceneInterpreter(Scripted([answer(HOME, "return")]))
    interp.mark_completed_steps(FULL[:2])
    assert kinds(ask(interp)) == ["return"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Depoyu ve köprüyü gözlemle, sonra iniş bölgesine dön.", {"depot", "bridge"}),
        ("Köprüye ulaş, ardından depoyu izle; iş bitince geri dön.", {"bridge", "depot"}),
        ("Köprünün üzerinden uç ve iniş bölgesine geri dön.", {"bridge"}),
        ("Köprünün yanındaki depoyu gözlemle, iniş bölgesine dön.", {"depot"}),
        ("Köprüye gitmeden depoyu gözlemle.", {"depot"}),
        ("Depoyu gözlemle ve köprüye git.", {"depot", "bridge"}),
        ("Köprüye yaklaşmadan depoyu gözlemle.", {"depot"}),
        ("Köprüye yaklaşma, depoyu gözlemle.", {"depot"}),
        ("Köprüye gitme, depoyu gözlemle.", {"depot"}),
        ("Köprüden uzak dur, depoyu gözlemle.", {"depot"}),
        ("Köprüye yakın depoyu incele.", {"depot"}),
        ("Köprüde araç varsa eve dön.", set()),
        ("Köprünün üzerinden uçuş yasak, depoyu gözlemle, iniş bölgesine dön.", {"depot"}),
        ("Köprüyü geçici olarak bırak, depoyu gözlemle.", {"depot"}),
        ("Köprüyü geçemeyiz, depoyu gözlemle, iniş bölgesine dön.", {"depot"}),
        ("Köprüye gitmiyoruz, depoyu gözlemle.", {"depot"}),
        ("Köprünün üzerinden geçerek depoyu inceleyin.", {"bridge", "depot"}),
        ("Köprüde araç varsa depoyu incele.", set()),
        ("Depoyu veya köprüyü gözlemle, eve dön.", set()),
        ("Görev bitince eve dön.", set()),
    ],
)
def test_commanded_targets_only_counts_clear_wording(text: str, expected: set[str]) -> None:
    assert {o.object_id for o in commanded_targets(demo_world(), text)} == expected


def test_commanded_targets_never_exceed_the_bench_missions() -> None:
    w = demo_world()
    for mid, text, steps, _ in MISSIONS:
        got = {o.object_id for o in commanded_targets(w, text)} - {"tower", "home"}
        assert got == {t for k, t in steps if k != "return"}, mid


def test_no_fly_target_is_not_required() -> None:
    interp = VlmSceneInterpreter(Scripted([answer([("observe", "depot")])]))
    assert kinds(ask(interp, "Kulenin üzerinden geç, sonra depoyu gözlemle.")) == ["observe"]


@pytest.mark.parametrize(
    ("completed", "phase", "left"),
    [
        ([], "observe", ["observe", "goto", "return"]),
        (FULL[:1], "transit", ["goto", "return"]),
        (FULL[:2], "return", ["return"]),
        (FULL, "done", []),
    ],
)
def test_stale_plan_leaves_out_finished_steps(
    completed: list[tuple[str, str]],
    phase: str,
    left: list[str],
) -> None:
    interp = VlmSceneInterpreter(Scripted([answer(FULL, "observe"), "TIMEOUT"]))
    ask(interp)
    interp.mark_completed_steps(completed)
    plan = ask(interp)
    assert interp.last_call is not None
    assert interp.last_call.stale
    assert (plan.phase, kinds(plan)) == (phase, left)


def test_stale_plan_never_comes_from_the_previous_mission() -> None:
    interp = VlmSceneInterpreter(Scripted([answer(FULL), "TIMEOUT"]))
    ask(interp)
    plan = ask(interp, "Köprüyü incele.", "m2")
    assert plan.mission_id == "m2"
    assert plan.subgoals == ()


def test_reset_then_completed_steps_survive_a_new_mission_id() -> None:
    interp = VlmSceneInterpreter(Scripted([answer(FULL), answer(FULL)]))
    ask(interp)
    interp.reset()
    interp.mark_completed_steps(FULL[:1])
    assert kinds(ask(interp, mission_id="m2")) == ["goto", "return"]


def test_izle_is_an_observe_verb() -> None:
    depot = demo_world().find("depot")
    assert depot is not None
    assert mission_verb(depot, "Depoyu izle; iş bitince geri dön.") == "observe"
    be = Scripted([answer([("goto", "depot")]), answer([("observe", "depot")])])
    assert kinds(ask(VlmSceneInterpreter(be), "Depoyu izle.")) == ["observe"]
    assert len(be.users) == 2


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hangarı gözlemle, sonra eve dön.", ["hangarı gözlemle"]),
        (
            "Depoyu gözlemle, sonra benzin istasyonunun üzerinden geç ve eve dön.",
            ["benzin istasyonunun üzerinden geç"],
        ),
        ("Depoyu gözlemle, sonra geri dön.", []),
        ("Depoyu gözlemle, sonra eve git.", []),
        ("Depoya git, orayı incele.", []),
        ("Alçaktan uç, depoyu gözlemle, geri dön.", []),
    ],
)
def test_unmapped_clauses(text: str, expected: list[str]) -> None:
    assert unmapped_clauses(demo_world(), text) == expected


def test_wrong_extra_step_keeps_the_old_note_once() -> None:
    steps = [("observe", "depot"), ("goto", "bridge"), ("observe", "bridge"), *HOME]
    interp = VlmSceneInterpreter(Scripted([answer(steps)]))
    plan = ask(interp, "Depoyu gözlemle, sonra geri dön.")
    assert plan.uncertainties == ("köprü görevde geçmiyor; adım çıkarıldı.",)


@pytest.mark.parametrize("num_ctx", [None, 16384])
def test_num_ctx_is_sent_only_when_set(num_ctx: int | None) -> None:
    pytest.importorskip("ollama")
    options = OllamaBackend("m", num_ctx=num_ctx)._options
    assert options.get("num_ctx") == num_ctx
    assert ("num_ctx" in options) == (num_ctx is not None)


@pytest.mark.parametrize(
    ("text", "depot", "bridge", "commanded"),
    [
        ("Depoya gidip köprüyü gözlemle.", "goto", "observe", ["depot", "bridge"]),
        ("Depoya gidin, köprüyü inceleyin.", "goto", "observe", ["depot", "bridge"]),
        ("Depoya varıp köprüyü gözlemle.", "goto", "observe", ["depot", "bridge"]),
        ("Depoyu kontrol edip üsse dön.", "observe", None, ["depot"]),
        ("Depoyu kontrol ederek köprüye git.", "observe", "goto", ["depot", "bridge"]),
    ],
)
def test_softened_verb_stems(
    text: str, depot: str, bridge: str | None, commanded: list[str]
) -> None:
    world = demo_world()
    objs = {o.object_id: o for o in world.objects}
    assert mission_verb(objs["depot"], text) == depot
    assert mission_verb(objs["bridge"], text) == bridge
    assert [o.object_id for o in commanded_targets(world, text)] == commanded


def test_survey_step_gets_the_same_checks_as_observe() -> None:
    steps = [("survey", "tower"), ("survey", "depot"), *HOME]
    fixed = [("survey", "depot"), *HOME]
    interp = VlmSceneInterpreter(Scripted([answer(steps), answer(fixed)]))
    plan = ask(interp, "Kuleyi tara, depoyu tara, sonra geri dön.")
    assert [g.kind for g in plan.subgoals] == [SubGoalKind.OBSERVE, SubGoalKind.RETURN]
    assert interp.last_call is not None
    assert len(interp.last_call.attempts) == 2


def test_vlm_flies_with_the_team_planner() -> None:
    try_register_team_methods()
    platform, cfg = load_platform(), load_sim_config()
    ours, vlm = (build_method(n, platform, cfg) for n in ("OURS-nmpc", "VLM-P1-OURS"))
    assert isinstance(vlm.interpreter, ProfiledInterpreter)
    assert isinstance(vlm.grounder, EvidenceClaimGrounder)
    for slot in ("generator", "evaluator", "selector", "supervisor", "controller"):
        assert type(getattr(vlm, slot)) is type(getattr(ours, slot))


def test_name_match_needs_the_softened_letter() -> None:
    car = WorldObject("car", "araç", "vehicle", (0.0, 0.0, 0.0), 5.0)
    assert mentioned(car, "Aracı gözlemle.")
    assert not mentioned(car, "Araziyi tara.")
    assert unmapped_clauses(WorldMap("m", (car,)), "Araziyi tara.") == ["araziyi tara"]
