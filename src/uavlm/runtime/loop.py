import inspect
import json
import math
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Protocol

from uavlm.interfaces import (
    AuthorizedCommand,
    CameraFrame,
    CandidateEvaluator,
    CandidateGenerator,
    CandidateSet,
    ClaimGrounder,
    CommandGate,
    Controller,
    CoverageEvidence,
    CoverageProjector,
    EvaluationSet,
    GroundingResult,
    Header,
    PlatformLimits,
    Reference,
    ReferenceSupervisor,
    Scenario,
    SceneInterpreter,
    Selection,
    Selector,
    SemanticPlan,
    Simulator,
    StateEstimator,
    SubGoal,
    SubGoalKind,
    Vec3,
    VehicleState,
)
from uavlm.runtime.mission_tracker import MissionTracker
from uavlm.runtime.trace import TraceWriter, to_jsonable

_TIME_EPS_S: Final[float] = 1e-9
_MS_PER_S: Final[float] = 1000.0
_GIMBAL_ROI_KINDS: Final[tuple[SubGoalKind, ...]] = (
    SubGoalKind.OBSERVE,
    SubGoalKind.ORBIT,
    SubGoalKind.SURVEY,
    SubGoalKind.LOITER,
)


class _TruthExtrasLike(Protocol):
    @property
    def flight_path_angle_rad(self) -> float: ...

    @property
    def power_w(self) -> float: ...

    @property
    def wind_true_ned(self) -> Vec3: ...

    @property
    def energy_wh(self) -> float: ...

    @property
    def crashed(self) -> bool: ...


type SelectorOverride = Callable[
    [CandidateSet, EvaluationSet, GroundingResult, VehicleState, SubGoal],
    Selection,
]


def _accepted_kwargs(fn: Callable[..., object]) -> frozenset[str] | None:
    params = inspect.signature(fn).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return None
    return frozenset(params)


def _call_opt[T](
    fn: Callable[..., T],
    accepted: frozenset[str] | None,
    *args: object,
    **opt_kwargs: object,
) -> T:
    if accepted is None:
        return fn(*args, **opt_kwargs)
    filtered = {k: v for k, v in opt_kwargs.items() if k in accepted}
    return fn(*args, **filtered)


@dataclass(slots=True)
class ModuleSet:
    simulator: Simulator
    estimator: StateEstimator
    gate: CommandGate
    interpreter: SceneInterpreter
    generator: CandidateGenerator
    evaluator: CandidateEvaluator
    selector: Selector
    supervisor: ReferenceSupervisor
    controller: Controller
    coverage: CoverageProjector | None = None
    grounder: ClaimGrounder | None = None


@dataclass(frozen=True, slots=True)
class LoopConfig:
    fast_dt_s: float = 0.1
    mid_period_s: float = 1.0
    slow_period_s: float = 1.0
    stop_on_complete: bool = True
    post_mission_s: float = 3.0
    charge_compute_time: bool = True


@dataclass(slots=True)
class RunRecord:
    scenario_id: str
    method: str
    seed: int
    cols: dict[str, list[Any]] = field(default_factory=lambda: defaultdict(list))
    trajectories: dict[str, tuple[Vec3, ...]] = field(default_factory=dict)
    timings_ms: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    provenance: dict[str, tuple[str, tuple[str, ...]]] = field(default_factory=dict)
    gate_reasons: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    rejected: list[tuple[float, str, str]] = field(default_factory=list)
    tracker_summary: dict[str, dict[str, object]] = field(default_factory=dict)
    tracker_events: list[tuple[float, str, str, str]] = field(default_factory=list)
    mode_changes: list[tuple[float, str, str]] = field(default_factory=list)
    mission_progress: float = 0.0
    mission_complete: bool = False
    crashed: bool = False
    end_time: float = 0.0
    energy_wh: float = 0.0
    fast_dt_s: float = 0.1
    mid_period_s: float = 1.0
    slow_period_s: float = 1.0
    trajectory_times: dict[str, tuple[float, ...]] = field(default_factory=dict)
    profile_stats: dict[str, Any] | None = None


class MissionLoop:
    def __init__(
        self,
        modules: ModuleSet,
        platform: PlatformLimits,
        config: LoopConfig | None = None,
        truth_extras: Callable[[], _TruthExtrasLike] | None = None,
    ) -> None:
        self.m = modules
        self.p = platform
        self.cfg = config if config is not None else LoopConfig()
        sim_extras = getattr(modules.simulator, "truth_extras", None)
        self._extras: Callable[[], _TruthExtrasLike] | None = (
            truth_extras if truth_extras is not None else sim_extras
        )
        self.trace: TraceWriter | None = None
        self._kw_gen = _accepted_kwargs(modules.generator.generate)
        self._kw_eval = _accepted_kwargs(modules.evaluator.evaluate)
        self._kw_sel = _accepted_kwargs(modules.selector.select)
        self._kw_sup = _accepted_kwargs(modules.supervisor.refine_and_check)
        self._kw_gate = _accepted_kwargs(modules.gate.authorize)
        self.selector_override: SelectorOverride | None = None

    def run(
        self,
        scenario: Scenario,
        method: str = "custom",
        run_dir: str | Path | None = None,
    ) -> RunRecord:
        self.start(scenario, method, run_dir)
        try:
            while not self.step():
                pass
        finally:
            rec = self.finish()
        return rec

    def start(
        self,
        scenario: Scenario,
        method: str = "custom",
        run_dir: str | Path | None = None,
    ) -> VehicleState:
        m, cfg = self.m, self.cfg
        self.sc = scenario
        self.rec = RunRecord(
            scenario.scenario_id,
            method,
            scenario.seed,
            fast_dt_s=cfg.fast_dt_s,
            mid_period_s=cfg.mid_period_s,
            slow_period_s=cfg.slow_period_s,
        )
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.trace = TraceWriter(run_dir) if run_dir is not None else None
        if self.trace is not None:
            self.trace.write(scenario)
            self.trace.write(self.p)
        self.tracker = MissionTracker(cruise_speed_mps=self.p.v_cruise_mps)
        for module in (
            m.estimator,
            m.gate,
            m.interpreter,
            m.grounder,
            m.coverage,
            m.generator,
            m.evaluator,
            m.selector,
            m.supervisor,
            m.controller,
        ):
            reset = getattr(module, "reset", None)
            if callable(reset):
                reset()
        self._empty_gr_seq = 0
        frame = self._timed("simulator", m.simulator.reset, scenario)
        self._emit(frame)
        self.state: VehicleState = self._timed("estimator", m.estimator.update, frame, 0.0)
        self._emit(self.state)
        self.last_camera: CameraFrame | None = frame.camera
        self.grounding = self._empty_grounding(0.0, ())
        self.plan: SemanticPlan | None = None
        self.last_candidates: CandidateSet | None = None
        self.last_evaluations: EvaluationSet | None = None
        self.last_selection: Selection | None = None
        self.reference: Reference | None = None
        self.goal: SubGoal | None = None
        self.last_command: AuthorizedCommand | None = None
        self._next_slow = 0.0
        self._next_mid = 0.0
        self._active_id: str | None = None
        self._done_at: float | None = None
        self._last_mode: str | None = None
        self.step_index = 0
        self.n_steps = round(scenario.duration_s / cfg.fast_dt_s)
        self.done = False
        return self.state

    @property
    def time(self) -> float:
        return self.step_index * self.cfg.fast_dt_s

    def step(self) -> bool:
        if self.done:
            return True
        cfg, rec = self.cfg, self.rec
        t = self.time
        state = self.state

        if t >= self._next_slow - _TIME_EPS_S:
            self._step_slow(state, t)

        goal = self._timed("tracker", self.tracker.update, state, t)
        self.goal = goal
        gid = goal.goal_id if goal is not None else None
        force_mid = gid != self._active_id
        if force_mid and goal is not None and self.trace is not None:
            self.trace.write(goal)
        if force_mid:
            self._point_camera(goal)
        self._active_id = gid

        if goal is None:
            self.reference = None
        elif (
            force_mid
            or t >= self._next_mid - _TIME_EPS_S
            or (self.reference is not None and not self.reference.accepted)
        ):
            self.reference = self._step_mid(state, goal, t)

        cmd = self._step_fast(state, self.reference, t)
        frame = self._timed("simulator", self.m.simulator.step, cmd, cfg.fast_dt_s)
        self._emit(frame)
        self.step_index += 1
        t_next = self.time
        self.state = self._timed("estimator", self.m.estimator.update, frame, t_next)
        self._emit(self.state)
        if frame.camera is not None:
            self.last_camera = frame.camera
        self._record(rec, t_next, self.state, cmd, self._active_id, self.reference)

        if rec.crashed or self.step_index >= self.n_steps:
            self.done = True
        elif self.tracker.finished:
            if self._done_at is None:
                self._done_at = t_next
            if cfg.stop_on_complete and t_next - self._done_at >= cfg.post_mission_s - _TIME_EPS_S:
                self.done = True
        return self.done

    def finish(self) -> RunRecord:
        rec, tracker = self.rec, self.tracker
        rec.tracker_summary = tracker.summary()
        rec.tracker_events = [(e.time, e.goal_id, e.status.value, e.note) for e in tracker.events]
        rec.mission_progress = tracker.progress()
        rec.mission_complete = tracker.finished and all(
            g["status"] == "completed" for g in rec.tracker_summary.values()
        )
        rec.end_time = rec.cols["t"][-1] if rec.cols["t"] else 0.0
        stats = getattr(self.m.interpreter, "stats", None)
        summary_fn = getattr(stats, "summary", None)
        if callable(summary_fn):
            rec.profile_stats = summary_fn()
        if self.trace is not None:
            self.trace.close()
            self.trace = None
        if self.run_dir is not None:
            (self.run_dir / "tracker.json").write_text(
                json.dumps(to_jsonable(run_summary(rec)), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        return rec

    def _step_slow(self, state: VehicleState, t: float) -> None:
        m, sc = self.m, self.sc
        coverage: CoverageEvidence | None = None
        if m.coverage is not None and self.last_camera is not None:
            coverage = self._timed(
                "coverage",
                m.coverage.project,
                self.last_camera,
                state,
                sc.world,
            )
            self._emit(coverage)
        set_completed = getattr(m.interpreter, "set_completed", None)
        if callable(set_completed):
            set_completed(self.tracker.completed_ids())
        self.plan = self._timed(
            "interpreter",
            m.interpreter.interpret,
            sc.mission,
            self.last_camera,
            state,
            sc.world,
        )
        if self.plan.header.msg_id not in self.rec.provenance:
            self._emit(self.plan)
        self.tracker.update_plan(self.plan, now=t)
        if m.grounder is not None:
            self.grounding = self._timed(
                "grounder",
                m.grounder.ground,
                self.plan,
                state,
                coverage,
                sc.world,
                t,
            )
        else:
            self.grounding = self._empty_grounding(t, (self.plan.header.msg_id,))
        self._emit(self.grounding)
        self.tracker.apply_grounding(self.grounding, t)
        self._next_slow += self.cfg.slow_period_s

    def _step_mid(self, state: VehicleState, goal: SubGoal, t: float) -> Reference:
        m, p, rec, sc = self.m, self.p, self.rec, self.sc
        cands = self._timed(
            "generator",
            lambda: _call_opt(m.generator.generate, self._kw_gen, state, goal, p, world=sc.world),
        )
        self.last_candidates = cands
        self._emit(cands)
        for c in cands.candidates:
            rec.trajectories[c.traj_id] = c.positions_ned
            rec.trajectory_times[c.traj_id] = c.times
        evals = self._timed(
            "evaluator",
            lambda: _call_opt(
                m.evaluator.evaluate,
                self._kw_eval,
                cands,
                state,
                goal,
                self.grounding,
                p,
                world=sc.world,
            ),
        )
        self.last_evaluations = evals
        self._emit(evals)
        for e in evals.evaluations:
            if not e.feasible:
                rec.rejected.append((t, e.traj_id, e.first_violation or "unspecified"))
        if self.selector_override is not None:
            sel = self._timed(
                "selector",
                self.selector_override,
                cands,
                evals,
                self.grounding,
                state,
                goal,
            )
        else:
            sel = self._timed(
                "selector",
                lambda: _call_opt(
                    m.selector.select,
                    self._kw_sel,
                    cands,
                    evals,
                    self.grounding,
                    state,
                    goal=goal,
                    platform=p,
                    world=sc.world,
                ),
            )
        self.last_selection = sel
        self._emit(sel)
        reference = self._timed(
            "supervisor",
            lambda: _call_opt(
                m.supervisor.refine_and_check,
                self._kw_sup,
                sel,
                cands,
                state,
                p,
                world=sc.world,
            ),
        )
        self._emit(reference)
        if reference.trajectory is not None:
            rec.trajectories[reference.trajectory.traj_id] = reference.trajectory.positions_ned
            rec.trajectory_times[reference.trajectory.traj_id] = reference.trajectory.times
        self._next_mid = t + self.cfg.mid_period_s
        return reference

    def _step_fast(
        self,
        state: VehicleState,
        reference: Reference | None,
        t: float,
    ) -> AuthorizedCommand:
        m, cfg, p, rec, sc = self.m, self.cfg, self.p, self.rec, self.sc
        seq = None
        t_gate = t
        if reference is not None and reference.accepted:
            t0 = time.perf_counter()
            seq = self._timed("controller", m.controller.solve, reference, state, p, t)
            if cfg.charge_compute_time:
                t_gate = t + (time.perf_counter() - t0)
            self._emit(seq)
        cmd: AuthorizedCommand = self._timed(
            "gate",
            lambda: _call_opt(m.gate.authorize, self._kw_gate, seq, state, t_gate, world=sc.world),
        )
        self._emit(cmd)
        self.last_command = cmd
        if cmd.reason != "ok":
            rec.gate_reasons[cmd.reason.split(" (")[0]] += 1
        if cmd.mode.value != self._last_mode:
            rec.mode_changes.append((t, cmd.mode.value, cmd.reason))
            self._last_mode = cmd.mode.value
        return cmd

    def _timed[T](self, name: str, fn: Callable[..., T], *args: object) -> T:
        t0 = time.perf_counter()
        out = fn(*args)
        self.rec.timings_ms[name].append((time.perf_counter() - t0) * _MS_PER_S)
        return out

    def _emit(self, msg: object) -> None:
        hdr = getattr(msg, "header", None)
        if isinstance(hdr, Header):
            self.rec.provenance[hdr.msg_id] = (type(msg).__name__, hdr.parent_ids)
            cam = getattr(msg, "camera", None)
            if isinstance(cam, CameraFrame):
                self.rec.provenance[cam.frame_id] = ("CameraFrame", (hdr.msg_id,))
        if self.trace is not None:
            self.trace.write(msg)

    def _point_camera(self, goal: SubGoal | None) -> None:
        set_roi = getattr(self.m.simulator, "set_camera_roi", None)
        if not callable(set_roi):
            return
        if goal is not None and goal.kind in _GIMBAL_ROI_KINDS:
            set_roi((goal.target_ned[0], goal.target_ned[1], 0.0))
        else:
            set_roi(None)

    def _empty_grounding(self, t: float, parents: tuple[str, ...]) -> GroundingResult:
        self._empty_gr_seq += 1
        return GroundingResult(
            header=Header(
                msg_id=f"GR0-{self._empty_gr_seq:06d}",
                source="M16",
                stamp=t,
                parent_ids=parents,
            ),
            claims=(),
        )

    def _record(
        self,
        rec: RunRecord,
        t: float,
        est: VehicleState,
        cmd: AuthorizedCommand,
        goal_id: str | None,
        reference: Reference | None,
    ) -> None:
        gt = self.m.simulator.ground_truth()
        c = rec.cols
        c["t"].append(t)
        c["pos"].append(gt.position_ned)
        c["vel"].append(gt.velocity_ned)
        c["rpy"].append(gt.attitude_rpy)
        c["airspeed"].append(gt.airspeed_mps)
        c["est_pos"].append(est.position_ned)
        c["est_wind"].append(est.wind_ned)
        c["est_age"].append(est.age_s)
        c["mode"].append(cmd.mode.value)
        c["cmd"].append((cmd.command.roll_rad, cmd.command.pitch_rad, cmd.command.throttle))
        c["goal_id"].append(goal_id)
        ref_traj = (
            reference.trajectory.traj_id
            if reference is not None and reference.accepted and reference.trajectory is not None
            else None
        )
        c["ref_traj"].append(ref_traj)
        c["cmd_id"].append(cmd.header.msg_id)
        x = self._extras() if self._extras is not None else None
        if x is not None:
            c["gamma"].append(x.flight_path_angle_rad)
            c["power_w"].append(x.power_w)
            c["wind_true"].append(x.wind_true_ned)
            rec.energy_wh = x.energy_wh
            rec.crashed = bool(x.crashed)
        else:
            vn, ve, vd = gt.velocity_ned
            c["gamma"].append(math.atan2(-vd, math.hypot(vn, ve)))
            rec.crashed = gt.altitude_m <= 0.0
        if self.trace is not None:
            self.trace.write_truth(
                {
                    "t": t,
                    "position_ned": gt.position_ned,
                    "velocity_ned": gt.velocity_ned,
                    "attitude_rpy": gt.attitude_rpy,
                    "airspeed_mps": gt.airspeed_mps,
                    "wind_ned": gt.wind_ned,
                    "energy_wh": rec.energy_wh,
                }
            )


def run_summary(rec: RunRecord) -> dict[str, object]:
    return {
        "scenario_id": rec.scenario_id,
        "method": rec.method,
        "seed": rec.seed,
        "mission_complete": rec.mission_complete,
        "mission_progress": rec.mission_progress,
        "crashed": rec.crashed,
        "end_time": rec.end_time,
        "goals": rec.tracker_summary,
        "events": [
            {"t": t, "goal_id": g, "status": s, "note": n} for t, g, s, n in rec.tracker_events
        ],
        "mode_changes": [{"t": t, "mode": m, "reason": r} for t, m, r in rec.mode_changes],
        "gate_reasons": dict(rec.gate_reasons),
        "rejected_candidates": [
            {"t": t, "traj_id": i, "first_violation": v} for t, i, v in rec.rejected
        ],
    }
