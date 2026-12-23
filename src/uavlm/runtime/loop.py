"""MissionLoop (M16): wires every slot together at three rates and records the run.

* slow (~1 s):   CoverageProjector -> SceneInterpreter -> ClaimGrounder -> MissionTracker.update_plan
* mid  (~1 s):   CandidateGenerator -> Evaluator -> Selector -> ReferenceSupervisor
                 (also immediately when the active sub-goal changes or a reference was rejected)
* fast (0.1 s):  StateEstimator -> Controller -> CommandGate -> Simulator

Policy modules only ever see the EKF ``VehicleState``. Ground truth is read after each step
for evaluation (RunRecord / truth.jsonl) and is never passed to a module.
"""
from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar

from uavlm.interfaces import (
    AuthorizedCommand,
    CameraFrame,
    CandidateGenerator,
    CandidateEvaluator,
    ClaimGrounder,
    CommandGate,
    Controller,
    CoverageEvidence,
    GroundingResult,
    Header,
    PlatformLimits,
    Reference,
    ReferenceSupervisor,
    Scenario,
    SceneInterpreter,
    Selector,
    SemanticPlan,
    Simulator,
    StateEstimator,
    VehicleState,
    CoverageProjector,
)
from uavlm.runtime.mission_tracker import MissionTracker
from uavlm.runtime.trace import TraceWriter

T = TypeVar("T")


@dataclass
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
    coverage: Optional[CoverageProjector] = None
    grounder: Optional[ClaimGrounder] = None


@dataclass(frozen=True)
class LoopConfig:
    fast_dt_s: float = 0.1
    mid_period_s: float = 1.0
    slow_period_s: float = 1.0
    stop_on_complete: bool = True
    post_mission_s: float = 3.0


@dataclass
class RunRecord:
    """Everything the metrics need. Columns are per fast step (after the step)."""

    scenario_id: str
    method: str
    seed: int
    cols: dict[str, list[Any]] = field(default_factory=lambda: defaultdict(list))
    trajectories: dict[str, tuple[tuple[float, float, float], ...]] = field(default_factory=dict)
    timings_ms: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    provenance: dict[str, tuple[str, tuple[str, ...]]] = field(default_factory=dict)
    gate_reasons: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    rejected: list[tuple[float, str, str]] = field(default_factory=list)  # (t, traj_id, first_violation)
    tracker_summary: dict[str, dict[str, object]] = field(default_factory=dict)
    tracker_events: list[tuple[float, str, str, str]] = field(default_factory=list)
    mission_progress: float = 0.0
    mission_complete: bool = False
    crashed: bool = False
    end_time: float = 0.0
    energy_wh: float = 0.0
    fast_dt_s: float = 0.1


class MissionLoop:
    def __init__(self, modules: ModuleSet, platform: PlatformLimits, config: LoopConfig = LoopConfig(),
                 truth_extras: Optional[Callable[[], Any]] = None) -> None:
        self.m = modules
        self.p = platform
        self.cfg = config
        # evaluation-only hook (e.g. FixedWingSimulator.truth_extras); defaults to the simulator's if present
        self._extras = truth_extras or getattr(modules.simulator, "truth_extras", None)

    # ------------------------------------------------------------------ helpers
    def _timed(self, name: str, fn: Callable[..., T], *args: Any) -> T:
        t0 = time.perf_counter()
        out = fn(*args)
        self.rec.timings_ms[name].append((time.perf_counter() - t0) * 1000.0)
        return out

    def _emit(self, msg: Any) -> None:
        hdr: Optional[Header] = getattr(msg, "header", None)
        if hdr is not None:
            self.rec.provenance[hdr.msg_id] = (type(msg).__name__, hdr.parent_ids)
        if self.trace is not None:
            self.trace.write(msg)

    # ------------------------------------------------------------------ main
    def run(self, scenario: Scenario, method: str = "custom", run_dir: Optional[str | Path] = None) -> RunRecord:
        m, cfg, p = self.m, self.cfg, self.p
        self.rec = rec = RunRecord(scenario.scenario_id, method, scenario.seed, fast_dt_s=cfg.fast_dt_s)
        self.trace = TraceWriter(run_dir) if run_dir is not None else None
        try:
            self._run(scenario, rec, m, cfg, p)
        finally:
            if self.trace is not None:
                self.trace.close()
        return rec

    def _run(self, scenario: Scenario, rec: RunRecord, m: ModuleSet, cfg: LoopConfig, p: PlatformLimits) -> None:
        if self.trace is not None:
            self.trace.write(scenario)
            self.trace.write(p)
        tracker = MissionTracker(cruise_speed_mps=p.v_cruise_mps)
        t = 0.0
        frame = self._timed("simulator", m.simulator.reset, scenario)
        self._emit(frame)
        state: VehicleState = self._timed("estimator", m.estimator.update, frame, t)
        self._emit(state)
        last_camera: Optional[CameraFrame] = frame.camera
        grounding = self._empty_grounding(t, ())
        reference: Optional[Reference] = None
        next_slow = next_mid = 0.0
        active_id: Optional[str] = None
        done_at: Optional[float] = None
        n_steps = int(round(scenario.duration_s / cfg.fast_dt_s))

        for step in range(n_steps):
            t = step * cfg.fast_dt_s
            # ---------------- slow: perception / language / grounding
            if t >= next_slow - 1e-9:
                coverage: Optional[CoverageEvidence] = None
                if m.coverage is not None and last_camera is not None:
                    coverage = self._timed("coverage", m.coverage.project, last_camera, state, scenario.world)
                    self._emit(coverage)
                plan: SemanticPlan = self._timed("interpreter", m.interpreter.interpret, scenario.mission,
                                                 last_camera, state, scenario.world)
                self._emit(plan)
                tracker.update_plan(plan)
                if m.grounder is not None:
                    grounding = self._timed("grounder", m.grounder.ground, plan, state, coverage, scenario.world, t)
                else:
                    grounding = self._empty_grounding(t, (plan.header.msg_id,))
                self._emit(grounding)
                tracker.apply_grounding(grounding, t)
                next_slow += cfg.slow_period_s

            # ---------------- mission tracking
            goal = self._timed("tracker", tracker.update, state, t)
            gid = goal.goal_id if goal is not None else None
            force_mid = gid != active_id
            if force_mid and goal is not None and self.trace is not None:
                self.trace.write(goal)
            active_id = gid

            # ---------------- mid: candidates -> selection -> reference
            if goal is None:
                reference = None
            elif force_mid or t >= next_mid - 1e-9 or (reference is not None and not reference.accepted):
                cands = self._timed("generator", m.generator.generate, state, goal, p)
                self._emit(cands)
                for c in cands.candidates:
                    rec.trajectories[c.traj_id] = c.positions_ned
                evals = self._timed("evaluator", m.evaluator.evaluate, cands, state, goal, grounding, p)
                self._emit(evals)
                for e in evals.evaluations:
                    if not e.feasible:
                        rec.rejected.append((t, e.traj_id, e.first_violation or "unspecified"))
                sel = self._timed("selector", m.selector.select, cands, evals, grounding, state)
                self._emit(sel)
                reference = self._timed("supervisor", m.supervisor.refine_and_check, sel, cands, state, p)
                self._emit(reference)
                if reference.trajectory is not None:
                    rec.trajectories[reference.trajectory.traj_id] = reference.trajectory.positions_ned
                next_mid = t + cfg.mid_period_s

            # ---------------- fast: controller -> gate -> simulator -> estimator
            seq = None
            if reference is not None and reference.accepted:
                seq = self._timed("controller", m.controller.solve, reference, state, p, t)
                self._emit(seq)
            cmd: AuthorizedCommand = self._timed("gate", m.gate.authorize, seq, state, t)
            self._emit(cmd)
            if cmd.reason != "ok":
                rec.gate_reasons[cmd.reason.split(" (")[0]] += 1

            frame = self._timed("simulator", m.simulator.step, cmd, cfg.fast_dt_s)
            self._emit(frame)
            t_next = (step + 1) * cfg.fast_dt_s
            state = self._timed("estimator", m.estimator.update, frame, t_next)
            self._emit(state)
            if frame.camera is not None:
                last_camera = frame.camera
            self._record(rec, t_next, state, cmd, active_id, reference)

            if rec.crashed:
                break
            if tracker.finished:
                done_at = t_next if done_at is None else done_at
                if cfg.stop_on_complete and t_next - done_at >= cfg.post_mission_s - 1e-9:
                    break

        rec.tracker_summary = tracker.summary()
        rec.tracker_events = [(e.time, e.goal_id, e.status.value, e.note) for e in tracker.events]
        rec.mission_progress = tracker.progress()
        rec.mission_complete = tracker.finished and all(
            g["status"] == "completed" for g in rec.tracker_summary.values())
        rec.end_time = rec.cols["t"][-1] if rec.cols["t"] else 0.0

    def _empty_grounding(self, t: float, parents: tuple[str, ...]) -> GroundingResult:
        return GroundingResult(header=Header(msg_id=f"GR0-{t:.1f}", source="M16", stamp=t, parent_ids=parents),
                               claims=())

    def _record(self, rec: RunRecord, t: float, est: VehicleState, cmd: AuthorizedCommand,
                goal_id: Optional[str], reference: Optional[Reference]) -> None:
        gt = self.m.simulator.ground_truth()  # evaluation only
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
        c["ref_traj"].append(reference.trajectory.traj_id if reference is not None and reference.accepted
                             and reference.trajectory is not None else None)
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
            self.trace.write_truth({"t": t, "position_ned": gt.position_ned, "velocity_ned": gt.velocity_ned,
                                    "attitude_rpy": gt.attitude_rpy, "airspeed_mps": gt.airspeed_mps,
                                    "wind_ned": gt.wind_ned, "energy_wh": rec.energy_wh})
