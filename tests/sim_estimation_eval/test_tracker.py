from __future__ import annotations

from uavlm.interfaces import (ClaimStatus, GroundedClaim, GroundingResult, Header, SemanticPlan, SubGoal,
                              SubGoalKind, VehicleState)
from uavlm.runtime import GoalStatus, MissionTracker
from uavlm.runtime.fakes import KeywordSceneInterpreter


def _st(n, e, t=0.0) -> VehicleState:
    return VehicleState(Header(f"VS-{t}", "M23", t), t, t, (n, e, -100), (25, 0, 0), (0, 0, 0), 25)


def _plan(*goals: SubGoal) -> SemanticPlan:
    return SemanticPlan(Header("SP-1", "M03", 0.0), "m", "executing", goals, ())


def test_sequence_goto_and_observe():
    tr = MissionTracker()
    tr.update_plan(_plan(SubGoal("a", SubGoalKind.GOTO, (500, 0, -100), 50),
                         SubGoal("b", SubGoalKind.OBSERVE, (500, 500, -100), 150, min_duration_s=5)))
    assert tr.update(_st(0, 0), 0.0).goal_id == "a"
    assert tr.update(_st(480, 0), 20.0).goal_id == "b"  # a reached, b active in the same tick
    t = 30.0
    tr.update(_st(500, 450), t)
    for _ in range(60):
        t += 0.1
        tr.update(_st(500, 450, t), t)
    assert tr.finished and tr.goals["b"].status == GoalStatus.COMPLETED
    assert tr.progress() == 1.0


def test_progress_survives_replanning_and_timeout():
    tr = MissionTracker(base_timeout_s=10.0)
    g = SubGoal("x", SubGoalKind.OBSERVE, (0, 0, -100), 100, min_duration_s=10)
    tr.update_plan(_plan(g))
    tr.update(_st(0, 0, 0.0), 0.0)
    tr.update(_st(0, 0, 4.0), 4.0)
    tr.update_plan(_plan(g))  # VLM called again: same goal_id, progress kept
    assert tr.goals["x"].time_inside_s == 4.0
    tr.update(_st(5000, 0, 100.0), 100.0)
    assert tr.goals["x"].status == GoalStatus.TIMEOUT


def test_contradicted_goal_is_skipped():
    tr = MissionTracker()
    tr.update_plan(_plan(SubGoal("a", SubGoalKind.GOTO, (500, 0, -100), claim_ids=("c1",)),
                         SubGoal("b", SubGoalKind.GOTO, (0, 500, -100))))
    gr = GroundingResult(Header("GR-1", "M06", 0.0),
                         (GroundedClaim("c1", ClaimStatus.CONTRADICTED, 0.9, (), 0.0, 0.0, "seen elsewhere"),))
    tr.apply_grounding(gr, 0.0)
    assert tr.update(_st(0, 0), 0.0).goal_id == "b"


def test_keyword_interpreter(depo):
    ki = KeywordSceneInterpreter()
    plan = ki.interpret(depo.mission, None, _st(0, 0), depo.world)
    kinds = [(g.goal_id, g.kind) for g in plan.subgoals]
    assert kinds == [("g1-depot", SubGoalKind.OBSERVE), ("g2-bridge", SubGoalKind.GOTO),
                     ("g3-home", SubGoalKind.RETURN)]
    again = ki.interpret(depo.mission, None, _st(10, 10, 1.0), depo.world)
    assert [g.goal_id for g in again.subgoals] == [g.goal_id for g in plan.subgoals]  # stable ids
    claim_ids = {c.claim_id for c in plan.claims}
    assert all(set(g.claim_ids) <= claim_ids for g in plan.subgoals)


def test_goal_missing_from_one_plan_is_flown_when_it_comes_back() -> None:
    a, b = SubGoal("a", SubGoalKind.GOTO, (0.0, 0.0, -100.0)), SubGoal("b", SubGoalKind.GOTO, (500.0, 0.0, -100.0))

    def plan(*goals: SubGoal) -> SemanticPlan:
        return SemanticPlan(Header("p", "t", 0.0), "m", "transit", goals, ())

    tr = MissionTracker()
    tr.update_plan(plan(a, b))
    tr.update_plan(plan(a))
    assert tr.goals["b"].status is GoalStatus.SKIPPED
    tr.update_plan(plan(a, b))
    assert tr.goals["b"].status is GoalStatus.PENDING and tr.goals["b"].finished_at is None
