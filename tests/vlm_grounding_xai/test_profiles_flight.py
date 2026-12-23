"""Call profiles alone, then whole flights in the real loop with a scripted model (needs the simulation packages)."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from uavlm.interfaces import MissionCommand
from uavlm.language.backends import VlmReply
from uavlm.language.interpreter import VlmSceneInterpreter
from uavlm.language.profiles import ProfileConfig, ProfiledInterpreter
from uavlm.perception.synthetic import DEFAULT_MISSION, demo_world, make_state

STEPS = [("observe", "depot"), ("goto", "bridge"), ("return", "home")]


class PerfectModel:
    """Plans every step the prompt does not list as completed."""

    model = "perfect"

    def __init__(self, forget_once_at: int = -1) -> None:
        self.calls, self.forget, self.done = 0, forget_once_at, ""

    def generate(self, system, user, image) -> VlmReply:  # noqa: ANN001
        self.calls += 1
        self.done = user.split("Completed steps:")[1].split("\n")[0]
        left = [s for s in STEPS if " ".join(s) not in self.done]
        phase = "done" if not left else "return" if left[0][0] == "return" else "transit"
        return VlmReply(json.dumps({"phase": phase, "claims": [],
                                    "subgoals": [{"kind": k, "target": t} for k, t in left]}), self.model, 0.0)


def make(profile: str, **kw: float) -> tuple[ProfiledInterpreter, PerfectModel]:
    m = PerfectModel()
    return ProfiledInterpreter(VlmSceneInterpreter(m), ProfileConfig(profile=profile, **kw)), m  # type: ignore[arg-type]


def tick(p: ProfiledInterpreter, t: float, mission: MissionCommand = DEFAULT_MISSION):  # noqa: ANN201
    return p.interpret(mission, None, make_state(0.0, 0.0, 0.0, t=t), demo_world())


def test_p1_hands_out_the_answer_only_after_the_latency() -> None:
    p, m = make("P1", latency_s=7.5)
    plans = [tick(p, float(t)) for t in range(17)]
    assert all(not x.subgoals for x in plans[:8]) and len(plans[8].subgoals) == 3
    assert plans[8] is plans[15] and plans[16] is not plans[15]  # next answer: started at 8, ready at 15.5
    assert m.calls == 3 and p.stats.ages_s == [8.0, 8.0]


def test_too_old_answers_are_rejected_and_do_not_become_the_last_plan() -> None:
    p, _ = make("P1", latency_s=7.5, deadline_s=5.0)
    assert all(not tick(p, float(t)).subgoals for t in range(9))
    assert p.stats.rejected == 1 and p.stats.triggers.get("rejected") == 1


def test_p0_is_immediate_and_reports_the_blind_distance() -> None:
    p, _ = make("P0", latency_s=10.0)
    assert len(tick(p, 0.0).subgoals) == 3 and p.stats.blind_distance_m == pytest.approx(180.0)


def test_p3_calls_only_on_triggers_and_keeps_one_that_fires_during_a_call() -> None:
    p, m = make("P3", latency_s=7.5, period_s=60.0)
    for t in range(3):
        tick(p, float(t))
    p.set_completed(["g0"])  # while the first call is still running
    for t in range(3, 40):
        tick(p, float(t))
    assert m.calls == 2 and "observe depot" in m.done
    assert p.stats.triggers == {"first": 1, "completed": 1} and max(p.stats.queue_waits_s) == pytest.approx(5.0)


def test_new_mission_and_new_flight_forget_the_old_plan() -> None:
    p, _ = make("P1", latency_s=2.0)
    for t in range(4):
        tick(p, float(t))
    assert not tick(p, 5.0, MissionCommand("other", "Köprüyü incele.", 0.0)).subgoals
    assert not tick(p, 0.0).subgoals


# ---------------------------------------------------------------- flights
def fly(interpreter, run_dir: Path | None = None):  # noqa: ANN001, ANN201
    pytest.importorskip("scipy")
    methods = pytest.importorskip("uavlm.eval.methods")
    from uavlm.grounding.grounder import EvidenceClaimGrounder
    from uavlm.perception.coverage import GroundCoverageProjector
    from uavlm.runtime.loop import MissionLoop
    from uavlm.sim.config import load_platform, load_scenario, load_sim_config

    platform = load_platform()
    modules = methods.default_modules(platform, load_sim_config(), interpreter=interpreter,
                                      coverage=GroundCoverageProjector(), grounder=EvidenceClaimGrounder())
    scenario = load_scenario(Path(__file__).parents[2] / "configs/scenarios/depo_gozlem.yaml")
    return MissionLoop(modules, platform).run(scenario, run_dir=run_dir)


@pytest.mark.parametrize("profile, max_calls", [("P0", 200), ("P1", 20), ("P3", 12)])
def test_mission_completes_with_a_slow_model(profile: str, max_calls: int) -> None:
    p, m = make(profile, latency_s=7.5)
    rec = fly(p)
    assert rec.mission_complete, rec.tracker_summary
    assert m.calls <= max_calls and p.stats.rejected == 0
    assert "observe depot" in m.done  # the loop reports finished steps to the model


def test_trace_leads_from_a_command_back_to_the_camera(tmp_path: Path) -> None:
    from uavlm.xai.trace import DecisionTrace

    p, _ = make("P1", latency_s=7.5)
    fly(p, tmp_path)
    trace = DecisionTrace.load(tmp_path / "trace.jsonl")
    commands = [i for i, (kind, msg) in trace.nodes.items() if kind == "AuthorizedCommand" and msg["mode"] == "nominal"]
    chain = trace.chain(commands[-1])
    assert {"Reference", "Selection", "GroundingResult", "SemanticPlan", "CoverageEvidence", "SensorFrame"} <= set(chain)
    plan_id = chain["SemanticPlan"][0]
    assert trace.missing_parents(plan_id) == []
    assert any(line.startswith("Plan ") for line in trace.explain(commands[-1]))
