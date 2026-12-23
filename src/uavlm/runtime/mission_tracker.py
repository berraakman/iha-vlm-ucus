"""MissionTracker: picks the one sub-goal to fly now from the latest SemanticPlan.

Progress is kept per ``goal_id`` (stable across VLM calls), so re-planning never loses it.
Sub-goals are flown in plan order. Completion rules (horizontal distance, EKF state only):

* GOTO / RETURN: inside ``accept_radius_m``.
* OBSERVE / ORBIT / SURVEY: ``min_duration_s`` accumulated inside ``accept_radius_m``
  (instant if ``min_duration_s == 0``).
* LOITER: completes after ``min_duration_s`` inside the radius; never if it is 0.
A goal is skipped if every claim it depends on is CONTRADICTED, and times out after
``timeout_s`` (default: 120 s + 3x the straight-line flight time when it became active).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from uavlm.interfaces import ClaimStatus, GroundingResult, SemanticPlan, SubGoal, SubGoalKind, VehicleState


REMOVED_NOTE = "removed from plan"


class GoalStatus(str, Enum):
    PENDING = "pending"
    ACTIVE = "active"
    COMPLETED = "completed"
    SKIPPED = "skipped"
    TIMEOUT = "timeout"


@dataclass
class GoalProgress:
    goal: SubGoal
    status: GoalStatus = GoalStatus.PENDING
    time_inside_s: float = 0.0
    activated_at: Optional[float] = None
    finished_at: Optional[float] = None
    deadline: Optional[float] = None
    note: str = ""

    @property
    def fraction(self) -> float:
        if self.status == GoalStatus.COMPLETED:
            return 1.0
        if self.goal.min_duration_s > 0:
            return min(1.0, self.time_inside_s / self.goal.min_duration_s) * 0.99
        return 0.0


@dataclass
class TrackerEvent:
    time: float
    goal_id: str
    status: GoalStatus
    note: str


class MissionTracker:
    def __init__(self, cruise_speed_mps: float = 25.0, base_timeout_s: float = 120.0) -> None:
        self.v = cruise_speed_mps
        self.base_timeout = base_timeout_s
        self.order: list[str] = []
        self.goals: dict[str, GoalProgress] = {}
        self.events: list[TrackerEvent] = []
        self.plan_id: Optional[str] = None
        self._last_t: Optional[float] = None

    # ------------------------------------------------------------------ inputs
    def update_plan(self, plan: SemanticPlan, now: Optional[float] = None) -> None:
        self.plan_id = plan.header.msg_id
        ev_t = plan.header.stamp if now is None else now
        if self._last_t is not None and ev_t < self._last_t:
            ev_t = self._last_t
        new_order: list[str] = []
        seen: set[str] = set()
        for g in plan.subgoals:
            if g.goal_id in seen:
                continue
            seen.add(g.goal_id)
            new_order.append(g.goal_id)
            if g.goal_id in self.goals:
                gp = self.goals[g.goal_id]
                if gp.status not in (GoalStatus.COMPLETED, GoalStatus.TIMEOUT):
                    gp.goal = g  # targets may be refined; progress stays
                if gp.status == GoalStatus.SKIPPED and gp.note == REMOVED_NOTE:
                    # one plan without the goal (a model slip) must not cancel it for the whole flight
                    gp.status, gp.note, gp.finished_at = GoalStatus.PENDING, "", None
                    self.events.append(TrackerEvent(ev_t, g.goal_id, gp.status, "back in plan"))
            else:
                self.goals[g.goal_id] = GoalProgress(g)
        # goals the planner dropped are kept in order only if already finished (for reporting)
        dropped = [gid for gid in self.order if gid not in seen]
        kept_finished: list[str] = []
        for gid in dropped:
            gp = self.goals[gid]
            if gp.status in (GoalStatus.PENDING, GoalStatus.ACTIVE):
                gp.status = GoalStatus.SKIPPED
                gp.finished_at = ev_t
                gp.note = REMOVED_NOTE
                self.events.append(TrackerEvent(ev_t, gid, gp.status, gp.note))
            elif gp.status in (GoalStatus.COMPLETED, GoalStatus.TIMEOUT) or (
                gp.status == GoalStatus.SKIPPED and gp.note != REMOVED_NOTE
            ):
                kept_finished.append(gid)
        self.order = new_order + kept_finished

    def apply_grounding(self, grounding: GroundingResult, now: float) -> None:
        for gid in self.order:
            gp = self.goals[gid]
            if gp.status not in (GoalStatus.PENDING, GoalStatus.ACTIVE) or not gp.goal.claim_ids:
                continue
            states = [grounding.status_of(cid) for cid in gp.goal.claim_ids]
            if states and all(s == ClaimStatus.CONTRADICTED for s in states):
                self._finish(gp, GoalStatus.SKIPPED, now, "all supporting claims contradicted")

    def update(self, state: VehicleState, now: float) -> Optional[SubGoal]:
        dt = 0.0 if self._last_t is None else max(0.0, now - self._last_t)
        self._last_t = now
        gp = self._active()
        while gp is not None:
            if gp.status == GoalStatus.PENDING:
                gp.status = GoalStatus.ACTIVE
                gp.activated_at = now
                dist = self._hdist(state, gp.goal)
                gp.deadline = now + self.base_timeout + 3.0 * dist / self.v + gp.goal.min_duration_s
                self.events.append(TrackerEvent(now, gp.goal.goal_id, gp.status, "activated"))
            if self._step_goal(gp, state, now, dt):
                gp = self._active()  # finished: move to the next goal in the same tick
                dt = 0.0
                continue
            return gp.goal
        return None

    # ------------------------------------------------------------------ outputs
    @property
    def finished(self) -> bool:
        return bool(self.order) and self._active() is None

    def completed_ids(self) -> tuple[str, ...]:
        return tuple(gid for gid, gp in self.goals.items() if gp.status == GoalStatus.COMPLETED)

    @property
    def active_goal_id(self) -> Optional[str]:
        gp = self._active()
        return gp.goal.goal_id if gp else None

    def progress(self) -> float:
        """Partial mission progress in [0, 1]."""
        if not self.order:
            return 0.0
        return sum(self.goals[g].fraction for g in self.order) / len(self.order)

    def summary(self) -> dict[str, dict[str, object]]:
        return {
            gid: {"kind": gp.goal.kind.value, "status": gp.status.value, "time_inside_s": round(gp.time_inside_s, 2),
                  "activated_at": gp.activated_at, "finished_at": gp.finished_at, "note": gp.note}
            for gid, gp in ((g, self.goals[g]) for g in self.order)
        }

    # ------------------------------------------------------------------ internals
    def _active(self) -> Optional[GoalProgress]:
        for gid in self.order:
            gp = self.goals[gid]
            if gp.status in (GoalStatus.PENDING, GoalStatus.ACTIVE):
                return gp
        return None

    @staticmethod
    def _hdist(state: VehicleState, goal: SubGoal) -> float:
        return math.hypot(state.position_ned[0] - goal.target_ned[0], state.position_ned[1] - goal.target_ned[1])

    def _step_goal(self, gp: GoalProgress, state: VehicleState, now: float, dt: float) -> bool:
        g = gp.goal
        inside = self._hdist(state, g) <= g.accept_radius_m
        if inside:
            gp.time_inside_s += dt
        if g.kind in (SubGoalKind.GOTO, SubGoalKind.RETURN):
            done = inside
        elif g.kind == SubGoalKind.LOITER:
            done = g.min_duration_s > 0 and gp.time_inside_s >= g.min_duration_s
        else:
            done = inside and gp.time_inside_s >= g.min_duration_s
        if done:
            self._finish(gp, GoalStatus.COMPLETED, now, "reached" if g.min_duration_s == 0 else
                         f"{gp.time_inside_s:.1f} s inside radius")
            return True
        if g.kind != SubGoalKind.LOITER and gp.deadline is not None and now > gp.deadline:
            self._finish(gp, GoalStatus.TIMEOUT, now, f"not completed by t={gp.deadline:.1f}")
            return True
        return False

    def _finish(self, gp: GoalProgress, status: GoalStatus, now: float, note: str) -> None:
        gp.status = status
        gp.finished_at = now
        gp.note = note
        self.events.append(TrackerEvent(now, gp.goal.goal_id, status, note))
