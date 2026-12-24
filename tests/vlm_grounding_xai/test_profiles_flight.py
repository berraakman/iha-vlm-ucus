import json
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from uavlm.eval.methods import default_modules
from uavlm.grounding.grounder import EvidenceClaimGrounder
from uavlm.interfaces import CameraFrame, MissionCommand, SceneInterpreter, SemanticPlan
from uavlm.language.backends import VlmReply
from uavlm.language.interpreter import VlmSceneInterpreter
from uavlm.language.profiles import Profile, ProfileConfig, ProfiledInterpreter
from uavlm.perception.coverage import GroundCoverageProjector
from uavlm.perception.synthetic import DEFAULT_MISSION, default_intrinsics, demo_world, make_state
from uavlm.runtime.loop import MissionLoop, RunRecord
from uavlm.sim.config import load_platform, load_scenario, load_sim_config
from uavlm.xai.trace import DecisionTrace

STEPS = [("observe", "depot"), ("goto", "bridge"), ("return", "home")]


class PerfectModel:
    model = "perfect"

    def __init__(self, forget_once_at: int = -1) -> None:
        self.calls = 0
        self.forget = forget_once_at
        self.done = ""

    def generate(self, system: str, user: str, image: NDArray[np.uint8] | None) -> VlmReply:
        self.calls += 1
        self.done = user.split("Completed steps:")[1].split("\n", maxsplit=1)[0]
        left = [s for s in STEPS if " ".join(s) not in self.done]
        phase = "done" if not left else "return" if left[0][0] == "return" else "transit"
        payload = {
            "phase": phase,
            "claims": [],
            "subgoals": [{"kind": k, "target": t} for k, t in left],
        }
        return VlmReply(json.dumps(payload), self.model, 0.0)


def make(
    profile: Profile,
    *,
    latency_s: float | None = None,
    deadline_s: float = 20.0,
    period_s: float = 30.0,
) -> tuple[ProfiledInterpreter, PerfectModel]:
    m = PerfectModel()
    cfg = ProfileConfig(
        profile=profile,
        deadline_s=deadline_s,
        period_s=period_s,
        latency_s=latency_s,
    )
    return ProfiledInterpreter(VlmSceneInterpreter(m), cfg), m


def tick(
    p: ProfiledInterpreter,
    t: float,
    mission: MissionCommand = DEFAULT_MISSION,
) -> SemanticPlan:
    return p.interpret(mission, None, make_state(0.0, 0.0, 0.0, t=t), demo_world())


def test_p1_hands_out_the_answer_only_after_the_latency() -> None:
    p, m = make("P1", latency_s=7.5)
    plans = [tick(p, float(t)) for t in range(17)]
    assert all(not x.subgoals for x in plans[:8])
    assert len(plans[8].subgoals) == 3
    assert plans[8] is plans[15]
    assert plans[16] is not plans[15]
    assert m.calls == 3
    assert p.stats.ages_s == [8.0, 8.0]


def test_too_old_answers_are_rejected_and_do_not_become_the_last_plan() -> None:
    p, _ = make("P1", latency_s=7.5, deadline_s=5.0)
    assert all(not tick(p, float(t)).subgoals for t in range(9))
    assert p.stats.rejected == 1
    assert p.stats.triggers.get("rejected") == 1


def test_p0_is_immediate_and_reports_the_blind_distance() -> None:
    p, _ = make("P0", latency_s=10.0)
    assert len(tick(p, 0.0).subgoals) == 3
    assert p.stats.blind_distance_m == pytest.approx(180.0)


def test_p3_calls_only_on_triggers_and_keeps_one_that_fires_during_a_call() -> None:
    p, m = make("P3", latency_s=7.5, period_s=60.0)
    for t in range(3):
        tick(p, float(t))
    p.set_completed(["g0"])
    for t in range(3, 40):
        tick(p, float(t))
    assert m.calls == 2
    assert "observe depot" in m.done
    assert p.stats.triggers == {"first": 1, "completed": 1}
    assert max(p.stats.queue_waits_s) == pytest.approx(5.0)


def test_new_mission_and_new_flight_forget_the_old_plan() -> None:
    p, _ = make("P1", latency_s=2.0)
    for t in range(4):
        tick(p, float(t))
    assert not tick(p, 5.0, MissionCommand("other", "Köprüyü incele.", 0.0)).subgoals
    assert not tick(p, 0.0).subgoals


def fly(interpreter: SceneInterpreter, run_dir: Path | None = None) -> RunRecord:
    platform = load_platform()
    modules = default_modules(
        platform,
        load_sim_config(),
        interpreter=interpreter,
        coverage=GroundCoverageProjector(),
        grounder=EvidenceClaimGrounder(),
    )
    scenario = load_scenario(Path(__file__).parents[2] / "configs/scenarios/depo_gozlem.yaml")
    return MissionLoop(modules, platform).run(scenario, run_dir=run_dir)


@pytest.mark.parametrize(("profile", "max_calls"), [("P0", 200), ("P1", 20), ("P3", 12)])
def test_mission_completes_with_a_slow_model(profile: Profile, max_calls: int) -> None:
    p, m = make(profile, latency_s=7.5)
    rec = fly(p)
    assert rec.mission_complete, rec.tracker_summary
    assert m.calls <= max_calls
    assert p.stats.rejected == 0
    assert "observe depot" in m.done


def test_trace_leads_from_a_command_back_to_the_camera(tmp_path: Path) -> None:
    p, _ = make("P1", latency_s=7.5)
    fly(p, tmp_path)
    trace = DecisionTrace.load(tmp_path / "trace.jsonl")
    commands = [
        i
        for i, (kind, msg) in trace.nodes.items()
        if kind == "AuthorizedCommand" and msg["mode"] == "nominal"
    ]
    chain = trace.chain(commands[-1])
    expected_nodes = {
        "Reference",
        "Selection",
        "GroundingResult",
        "SemanticPlan",
        "CoverageEvidence",
        "SensorFrame",
    }
    assert expected_nodes <= set(chain)
    plan_id = chain["SemanticPlan"][0]
    assert trace.missing_parents(plan_id) == []
    assert any(line.startswith("Plan ") for line in trace.explain(commands[-1]))


def test_old_camera_frame_does_not_start_a_call_on_every_tick() -> None:
    p, m = make("P1", latency_s=5.0)
    camera = CameraFrame(
        "old", 0.0, None, (0.0, 0.0, -100.0), (0.0, 0.0, 0.0), default_intrinsics()
    )
    for t in range(25, 35):
        state = make_state(0.0, 0.0, 0.0, t=float(t))
        p.interpret(DEFAULT_MISSION, camera, state, demo_world())
    assert m.calls == 2


def test_call_log_keeps_the_answers_that_never_reach_the_mission() -> None:
    late, _ = make("P1", latency_s=25.0)
    for t in range(22):
        tick(late, float(t))
    first = late.call_log[0]
    assert first["outcome"] == "too_late"
    assert first["steps"] == ["observe", "goto", "return"]
    assert first["replies"]
    good, _ = make("P1", latency_s=7.5)
    for t in range(9):
        tick(good, float(t))
    assert [c["outcome"] for c in good.call_log] == ["accepted", "unfinished"]
