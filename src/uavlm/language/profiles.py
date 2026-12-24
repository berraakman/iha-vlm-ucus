import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Final, Literal

from uavlm.grounding.projection import expected_in_view
from uavlm.interfaces import (
    CameraFrame,
    Header,
    MissionCommand,
    SemanticPlan,
    VehicleState,
    WorldMap,
)
from uavlm.language.interpreter import VlmSceneInterpreter

type Profile = Literal["P0", "P1", "P3"]

_RELEASE_EPS_S: Final[float] = 1e-9
_TARGET_MATCH_RADIUS_M: Final[float] = 1.0


@dataclass(frozen=True, slots=True)
class ProfileConfig:
    profile: Profile = "P1"
    deadline_s: float = 20.0
    period_s: float = 30.0
    latency_s: float | None = None


@dataclass(slots=True)
class ProfileStats:
    calls: int = 0
    rejected: int = 0
    ages_s: list[float] = field(default_factory=list)
    queue_waits_s: list[float] = field(default_factory=list)
    busy_s: float = 0.0
    blind_distance_m: float = 0.0
    triggers: dict[str, int] = field(default_factory=dict)

    def summary(self) -> dict[str, float]:
        def pct(values: list[float], q: float) -> float:
            ordered = sorted(values)
            return (
                ordered[min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1)]
                if ordered
                else math.nan
            )

        return {
            "calls": self.calls,
            "rejected": self.rejected,
            "age_p50_s": pct(self.ages_s, 0.5),
            "age_p95_s": pct(self.ages_s, 0.95),
            "age_p99_s": pct(self.ages_s, 0.99),
            "queue_wait_p95_s": pct(self.queue_waits_s, 0.95),
            "busy_s": self.busy_s,
            "blind_distance_m": self.blind_distance_m,
        }


@dataclass(slots=True)
class _Pending:
    plan: SemanticPlan
    ready_at: float
    capture_time: float
    before: SemanticPlan | None
    stale: bool = False
    timed_out: bool = False
    log: dict[str, object] = field(default_factory=dict)


class ProfiledInterpreter:
    def __init__(
        self,
        inner: VlmSceneInterpreter,
        config: ProfileConfig | None = None,
    ) -> None:
        self.inner = inner
        self.config = ProfileConfig() if config is None else config
        self.stats = ProfileStats()
        # One entry per model call, including the answers that never reach the mission loop.
        self.call_log: list[dict[str, object]] = []
        self._plan: SemanticPlan | None = None
        self._pending: _Pending | None = None
        self._mission_id: str | None = None
        self._last_now = -math.inf
        self._last_start = -math.inf
        self._completed: tuple[str, ...] = ()
        self._completed_changed = False
        self._waiting: dict[str, float] = {}
        self._in_view: frozenset[str] = frozenset()
        self.reset()

    def reset(self) -> None:
        self.inner.reset()
        self.stats = ProfileStats()
        self.call_log = []
        self._plan = None
        self._pending = None
        self._mission_id = None
        self._last_now = -math.inf
        self._last_start = -math.inf
        self._completed = ()
        self._completed_changed = False
        self._waiting = {}
        self._in_view = frozenset()

    def set_completed(self, goal_ids: Iterable[str]) -> None:
        done = tuple(goal_ids)
        if set(done) != set(self._completed):
            self._completed_changed = True
        self._completed = done
        self.inner.set_completed(done)

    def interpret(
        self,
        mission: MissionCommand,
        camera: CameraFrame | None,
        state: VehicleState,
        world: WorldMap,
    ) -> SemanticPlan:
        now = state.time
        if now < self._last_now or (
            self._mission_id is not None and mission.mission_id != self._mission_id
        ):
            self.reset()
        self._mission_id = mission.mission_id
        self._last_now = now
        self._release(now)
        self._watch(camera, world, now)
        if self._pending is None and (self.config.profile != "P3" or self._waiting):
            self._start(mission, camera, state, world, now)
            self._release(now)
        return self._plan if self._plan is not None else self._empty(mission, state)

    def _start(
        self,
        mission: MissionCommand,
        camera: CameraFrame | None,
        state: VehicleState,
        world: WorldMap,
        now: float,
    ) -> None:
        triggers = list(self._waiting) or ["continuous"]
        for name, fired in self._waiting.items():
            self.stats.triggers[name] = self.stats.triggers.get(name, 0) + 1
            self.stats.queue_waits_s.append(max(0.0, now - fired))
        self._waiting.clear()
        before = self.inner.snapshot()
        plan = self.inner.interpret(mission, camera, state, world)
        latency = plan.latency_s if self.config.latency_s is None else self.config.latency_s
        self.stats.calls += 1
        self.stats.busy_s += latency
        delay = latency
        if self.config.profile == "P0":
            self.stats.blind_distance_m += latency * math.hypot(*state.velocity_ned[:2])
            delay = 0.0
        capture_t = camera.capture_time if camera is not None else now
        # Cap stalled backend waits at deadline_s in simulation time.
        timed_out = (
            self.config.profile != "P0" and (now + delay - capture_t) > self.config.deadline_s
        )
        # A lost answer still occupies the model: counting from "now" keeps an old camera frame
        # from starting a new call on every tick.
        effective_ready = now + (min(delay, self.config.deadline_s) if timed_out else delay)
        last_call = self.inner.last_call
        is_stale = last_call.stale if last_call is not None else False
        self._last_start = now
        log: dict[str, object] = {
            "plan_id": plan.header.msg_id,
            "triggers": triggers,
            "started_s": now,
            "latency_s": latency,
            "outcome": "unfinished",
            "steps": [g.kind.value for g in plan.subgoals],
            "claims": [f"{c.subject} {c.relation}" for c in plan.claims],
            "uncertainties": list(plan.uncertainties),
        }
        if last_call is not None:
            log |= {
                "errors": list(last_call.errors),
                "replies": [reply.text for reply in last_call.attempts],
                "second_look": list(last_call.second_look),
                "dropped_steps": list(last_call.dropped_steps),
                "dropped_claims": list(last_call.dropped_claims),
                "fixed_verbs": list(last_call.fixed_verbs),
            }
        self.call_log.append(log)
        self._pending = _Pending(
            plan,
            effective_ready,
            capture_t,
            before,
            stale=is_stale,
            timed_out=timed_out,
            log=log,
        )

    def _release(self, now: float) -> None:
        pending = self._pending
        if pending is None or now < pending.ready_at - _RELEASE_EPS_S:
            return
        self._pending = None
        age = now - pending.capture_time
        self.stats.ages_s.append(age)
        if pending.timed_out or age > self.config.deadline_s or pending.stale:
            self.stats.rejected += 1
            unusable = pending.stale and not pending.timed_out and age <= self.config.deadline_s
            pending.log |= {
                "outcome": "unusable" if unusable else "too_late",
                "released_s": now,
                "image_age_s": age,
                "deadline_s": self.config.deadline_s,
            }
            self.inner.restore(pending.before)
            self._waiting.setdefault("rejected", now)
            return
        pending.log |= {"outcome": "accepted", "released_s": now, "image_age_s": age}
        self._plan = pending.plan

    def _watch(self, camera: CameraFrame | None, world: WorldMap, now: float) -> None:
        if self._last_start == -math.inf:
            self._waiting.setdefault("first", now)
        elif now - self._last_start >= self.config.period_s:
            self._waiting.setdefault("period", now)
        if self._completed_changed:
            self._waiting.setdefault("completed", now)
            self._completed_changed = False
        if camera is None or self._plan is None:
            return
        targets = {
            obj.object_id
            for goal in self._plan.subgoals
            if goal.goal_id not in self._completed
            for obj in world.objects
            if math.dist(obj.position_ned[:2], goal.target_ned[:2]) < _TARGET_MATCH_RADIUS_M
        }
        view = frozenset(
            obj.object_id
            for obj in world.objects
            if obj.object_id in targets and expected_in_view(obj, camera)
        )
        if view - self._in_view:
            self._waiting.setdefault("target_in_view", now)
        self._in_view = view

    def _empty(self, mission: MissionCommand, state: VehicleState) -> SemanticPlan:
        return SemanticPlan(
            header=Header(
                msg_id=f"plan-wait-{state.time:.1f}",
                source="M16",
                stamp=state.time,
                parent_ids=(state.header.msg_id,),
            ),
            mission_id=mission.mission_id,
            phase="search",
            subgoals=(),
            claims=(),
            uncertainties=("modelin ilk cevabı bekleniyor",),
            model_name=self.inner.backend.model,
        )
