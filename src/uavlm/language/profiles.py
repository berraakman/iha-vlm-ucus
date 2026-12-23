"""VLM call profiles (M16) as a wrapper around a SceneInterpreter, in SIMULATION time.

The main loop calls interpret() about once a second and waits for it, so a slow model would cost no flight time.
Here the answer is computed at once but handed out only when ``latency_s`` of simulation time has passed; until then
the last plan is returned unchanged, so its claims age and the grounder marks them STALE.

  P0  answer used at once: reference without delay; reports the distance that would have been flown blind
  P1  asynchronous: one call in flight, always the newest frame, too old answers are rejected
  P3  like P1, but only called on a trigger (first call, step completed, target comes into view, rejected answer, period)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Literal, Optional

from uavlm.grounding.projection import expected_in_view
from uavlm.interfaces import CameraFrame, Header, MissionCommand, SemanticPlan, VehicleState, WorldMap
from uavlm.language.interpreter import VlmSceneInterpreter

Profile = Literal["P0", "P1", "P3"]


@dataclass(frozen=True)
class ProfileConfig:
    profile: Profile = "P1"
    deadline_s: float = 20.0  # information age (use time - capture time) above which an answer is thrown away
    period_s: float = 30.0  # P3: longest time without a call
    latency_s: Optional[float] = None  # fixed latency for repeatable experiments; None = the measured one


@dataclass
class ProfileStats:
    calls: int = 0
    rejected: int = 0
    ages_s: list[float] = field(default_factory=list)  # information age of every answer when it became usable
    queue_waits_s: list[float] = field(default_factory=list)  # trigger -> start of the call
    busy_s: float = 0.0
    blind_distance_m: float = 0.0  # P0 only: latency x ground speed
    triggers: dict[str, int] = field(default_factory=dict)

    def summary(self) -> dict[str, float]:
        def pct(v: list[float], q: float) -> float:
            s = sorted(v)
            return s[min(len(s) - 1, math.ceil(q * len(s)) - 1)] if s else math.nan

        return {"calls": self.calls, "rejected": self.rejected, "age_p50_s": pct(self.ages_s, 0.5),
                "age_p95_s": pct(self.ages_s, 0.95), "age_p99_s": pct(self.ages_s, 0.99),
                "queue_wait_p95_s": pct(self.queue_waits_s, 0.95), "busy_s": self.busy_s,
                "blind_distance_m": self.blind_distance_m}


@dataclass
class _Pending:
    plan: SemanticPlan
    ready_at: float
    capture_time: float
    before: Optional[SemanticPlan]  # inner interpreter's last plan, restored if this answer is rejected
    stale: bool = False
    timed_out: bool = False


class ProfiledInterpreter:
    def __init__(self, inner: VlmSceneInterpreter, config: ProfileConfig = ProfileConfig()) -> None:
        self.inner = inner
        self.config = config
        self.reset()

    # ------------------------------------------------------------------ runtime hooks
    def reset(self) -> None:
        self.inner.reset()
        self.stats = ProfileStats()
        self._plan: Optional[SemanticPlan] = None
        self._pending: Optional[_Pending] = None
        self._mission_id: Optional[str] = None
        self._last_now = -math.inf
        self._last_start = -math.inf
        self._completed: tuple[str, ...] = ()
        self._completed_changed = False
        self._waiting: dict[str, float] = {}  # trigger -> time it fired, kept until the next call starts
        self._in_view: frozenset[str] = frozenset()

    def set_completed(self, goal_ids: Iterable[str]) -> None:
        done = tuple(goal_ids)
        if set(done) != set(self._completed):
            self._completed_changed = True  # becomes a trigger at the next interpret(), which knows the time
        self._completed = done
        self.inner.set_completed(done)

    # ------------------------------------------------------------------ SceneInterpreter
    def interpret(self, mission: MissionCommand, camera: Optional[CameraFrame], state: VehicleState, world: WorldMap
                  ) -> SemanticPlan:
        now = state.time
        if now < self._last_now or (self._mission_id is not None and mission.mission_id != self._mission_id):
            self.reset()  # new flight or new mission
        self._mission_id, self._last_now = mission.mission_id, now
        self._release(now)
        self._watch(camera, world, now)
        if self._pending is None and (self.config.profile != "P3" or self._waiting):
            self._start(mission, camera, state, world, now)
            self._release(now)  # zero latency (and P0) is usable in the same tick
        return self._plan if self._plan is not None else self._empty(mission, state)

    # ------------------------------------------------------------------ internals
    def _start(self, mission: MissionCommand, camera: Optional[CameraFrame], state: VehicleState, world: WorldMap,
               now: float) -> None:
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
        capture_t = camera.capture_time if camera else now
        # do not block simulation for 120 s on a stalled backend: abort at deadline_s
        timed_out = self.config.profile != "P0" and (now + delay - capture_t) > self.config.deadline_s
        effective_ready = min(now + delay, capture_t + self.config.deadline_s + 1e-3) if timed_out else now + delay
        last_call = getattr(self.inner, "last_call", None)
        is_stale = bool(getattr(last_call, "stale", False))
        self._last_start = now
        self._pending = _Pending(plan, effective_ready, capture_t, before, stale=is_stale, timed_out=timed_out)

    def _release(self, now: float) -> None:
        p = self._pending
        if p is None or now < p.ready_at - 1e-9:
            return
        self._pending = None
        age = now - p.capture_time
        self.stats.ages_s.append(age)
        if p.timed_out or age > self.config.deadline_s or p.stale:
            self.stats.rejected += 1
            self.inner.restore(p.before)
            self._waiting.setdefault("rejected", now)
            return
        self._plan = p.plan

    def _watch(self, camera: Optional[CameraFrame], world: WorldMap, now: float) -> None:
        """Triggers of P3. They are kept while a call is running and start the next one."""
        if self._last_start == -math.inf:
            self._waiting.setdefault("first", now)
        elif now - self._last_start >= self.config.period_s:
            self._waiting.setdefault("period", now)
        if self._completed_changed:
            self._waiting.setdefault("completed", now)
            self._completed_changed = False
        if camera is None or self._plan is None:
            return
        targets = {o.object_id for g in self._plan.subgoals if g.goal_id not in self._completed
                   for o in world.objects if math.dist(o.position_ned[:2], g.target_ned[:2]) < 1.0}
        view = frozenset(o.object_id for o in world.objects if o.object_id in targets and expected_in_view(o, camera))
        if view - self._in_view:
            self._waiting.setdefault("target_in_view", now)
        self._in_view = view

    def _empty(self, mission: MissionCommand, state: VehicleState) -> SemanticPlan:
        """Before the first answer there is nothing to fly: no goals, so the command gate loiters."""
        return SemanticPlan(
            header=Header(msg_id=f"plan-wait-{state.time:.1f}", source="M16", stamp=state.time,
                          parent_ids=(state.header.msg_id,)),
            mission_id=mission.mission_id, phase="search", subgoals=(), claims=(),
            uncertainties=("modelin ilk cevabı bekleniyor",), model_name=self.inner.backend.model,
        )
