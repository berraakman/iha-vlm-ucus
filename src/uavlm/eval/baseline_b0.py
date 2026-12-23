"""Baseline B0: waypoint + L1 lateral guidance + PID altitude/speed (M19/M20 baseline).

It fills Recep's slots with the simplest possible versions so that the full loop runs
before the real planner/NMPC exist, and it is the "classical" baseline of the experiments:

* WaypointPathGenerator: ONE candidate, straight line to the goal (+ orbit circle for
  observe/orbit/survey/loiter goals). No obstacle or no-fly awareness on purpose.
* PassThroughEvaluator / FirstCandidateSelector / AcceptAllSupervisor: no filtering.
* L1PidController: L1 path following (Park, Deyst & How 2004) + PI altitude/airspeed loops.
"""
from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass
from typing import Optional

from uavlm.interfaces import (
    CandidateEvaluation,
    CandidateSet,
    ControlCommand,
    ControlSequence,
    EvaluationSet,
    GroundingResult,
    Header,
    PlatformLimits,
    Reference,
    Selection,
    SubGoal,
    SubGoalKind,
    Trajectory,
    VehicleState,
    WorldMap,
)

G = 9.81
_ORBIT_KINDS = (SubGoalKind.OBSERVE, SubGoalKind.ORBIT, SubGoalKind.SURVEY, SubGoalKind.LOITER)


def orbit_radius_m(goal: SubGoal, platform: PlatformLimits) -> float:
    r_min = platform.min_turn_radius_m(platform.v_cruise_mps)
    return max(1.25 * r_min, min(0.7 * goal.accept_radius_m, 3.0 * r_min))


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class WaypointPathGenerator:
    source = "M09-b0"

    def __init__(self, spacing_m: float = 20.0, min_altitude_m: float = 50.0) -> None:
        self.spacing = spacing_m
        self.min_alt = min_altitude_m
        self._ids = itertools.count(1)

    def generate(
        self,
        state: VehicleState,
        goal: SubGoal,
        platform: PlatformLimits,
        world: Optional[WorldMap] = None,
    ) -> CandidateSet:
        n = next(self._ids)
        pts = self._path_ne(state, goal, platform)
        alt0 = state.altitude_m
        alt_goal = -goal.target_ned[2]
        if alt_goal < self.min_alt:
            alt_goal = max(alt0, self.min_alt)
        v = platform.v_cruise_mps
        climb = math.tan(0.7 * (platform.climb_angle_max_rad if alt_goal > alt0 else platform.descent_angle_max_rad))
        positions, times, s = [], [], 0.0
        prev = pts[0]
        for p in pts:
            s += math.hypot(p[0] - prev[0], p[1] - prev[1])
            prev = p
            alt = alt0 + math.copysign(min(abs(alt_goal - alt0), s * climb), alt_goal - alt0)
            positions.append((p[0], p[1], -alt))
            times.append(state.time + s / v)
        traj = Trajectory(traj_id=f"b0-{goal.goal_id}-{n}", generator="waypoint_l1", times=tuple(times),
                          positions_ned=tuple(positions), airspeeds_mps=tuple(v for _ in times))
        return CandidateSet(header=Header(msg_id=f"CS-{n:06d}", source=self.source, stamp=state.time,
                                          parent_ids=(state.header.msg_id,)),
                            goal_id=goal.goal_id, candidates=(traj,))

    def _path_ne(self, state: VehicleState, goal: SubGoal, platform: PlatformLimits) -> list[tuple[float, float]]:
        pn, pe = state.position_ned[0], state.position_ned[1]
        cn, ce = goal.target_ned[0], goal.target_ned[1]
        out = [(pn, pe)]
        if goal.kind in _ORBIT_KINDS:
            r = orbit_radius_m(goal, platform)
            d = math.hypot(pn - cn, pe - ce)
            phi_p = math.atan2(pe - ce, pn - cn)
            if d <= r * 1.2:  # already on the circle: continue clockwise from here
                phi_t = phi_p
            else:  # clockwise tangent point
                phi_t = phi_p + math.acos(r / d)
                self._line(out, (cn + r * math.cos(phi_t), ce + r * math.sin(phi_t)))
            steps = max(24, int(4 * math.pi * r / self.spacing))
            for k in range(1, steps + 1):
                ph = phi_t + 4 * math.pi * k / steps  # two laps
                out.append((cn + r * math.cos(ph), ce + r * math.sin(ph)))
        else:
            self._line(out, (cn, ce))
            hd = math.atan2(ce - pe, cn - pn)
            self._line(out, (cn + 300 * math.cos(hd), ce + 300 * math.sin(hd)))  # fly through the goal
        if len(out) < 2:
            out.append((pn + math.cos(state.heading_rad), pe + math.sin(state.heading_rad)))
        return out

    def _line(self, out: list[tuple[float, float]], end: tuple[float, float]) -> None:
        sn, se = out[-1]
        d = math.hypot(end[0] - sn, end[1] - se)
        if d < 1e-6:
            return
        k = max(1, int(d / self.spacing))
        out.extend((sn + (end[0] - sn) * i / k, se + (end[1] - se) * i / k) for i in range(1, k + 1))


class PassThroughEvaluator:
    source = "M10-b0"

    def __init__(self) -> None:
        self._ids = itertools.count(1)

    def evaluate(
        self,
        candidates: CandidateSet,
        state: VehicleState,
        goal: SubGoal,
        grounding: GroundingResult,
        platform: PlatformLimits,
        world: Optional[WorldMap] = None,
    ) -> EvaluationSet:
        evals = []
        for c in candidates.candidates:
            dur = c.times[-1] - c.times[0]
            evals.append(CandidateEvaluation(traj_id=c.traj_id, feasible=True, first_violation=None, risk=0.0,
                                             energy_wh=platform.cruise_power_w * dur / 3600.0,
                                             observation_quality=0.0, tracking_effort=0.0))
        return EvaluationSet(header=Header(msg_id=f"ES-{next(self._ids):06d}", source=self.source, stamp=state.time,
                                           parent_ids=(candidates.header.msg_id, grounding.header.msg_id)),
                             evaluations=tuple(evals))


class FirstCandidateSelector:
    source = "M11-b0"

    def __init__(self) -> None:
        self._ids = itertools.count(1)

    def select(
        self,
        candidates: CandidateSet,
        evaluations: EvaluationSet,
        grounding: GroundingResult,
        state: VehicleState,
        goal: Optional[SubGoal] = None,
        platform: Optional[PlatformLimits] = None,
        world: Optional[WorldMap] = None,
    ) -> Selection:
        feasible = [e for e in evaluations.evaluations if e.feasible]
        sel = feasible[0].traj_id if feasible else None
        return Selection(header=Header(msg_id=f"SE-{next(self._ids):06d}", source=self.source, stamp=state.time,
                                       parent_ids=(candidates.header.msg_id, evaluations.header.msg_id,
                                                   grounding.header.msg_id)),
                         selected_traj_id=sel, scores=tuple((e.traj_id, 0.0) for e in evaluations.evaluations),
                         policy="b0_first", reason="B0: single waypoint path, no scoring" if sel else
                         "B0: no feasible candidate")


class AcceptAllSupervisor:
    source = "M12-b0"

    def __init__(self) -> None:
        self._ids = itertools.count(1)

    def refine_and_check(
        self,
        selection: Selection,
        candidates: CandidateSet,
        state: VehicleState,
        platform: PlatformLimits,
        world: Optional[WorldMap] = None,
    ) -> Reference:
        n = next(self._ids)
        traj = next((c for c in candidates.candidates if c.traj_id == selection.selected_traj_id), None)
        hdr = Header(msg_id=f"RF-{n:06d}", source=self.source, stamp=state.time,
                     parent_ids=(selection.header.msg_id, candidates.header.msg_id))
        if traj is None:
            return Reference(hdr, f"ref-{n}", None, accepted=False, first_violation="no_selection",
                             fallback_requested=True)
        return Reference(hdr, f"ref-{n}", traj, accepted=True)


@dataclass(frozen=True)
class L1PidGains:
    l1_period_s: float = 18.0
    l1_damping: float = 0.75
    l1_min_m: float = 50.0
    k_alt_rad_per_m: float = 0.015
    ki_alt: float = 0.0005
    k_speed: float = 0.04
    ki_speed: float = 0.01
    k_gamma_throttle: float = 1.2
    trim_pitch_rad: float = 0.05
    trim_throttle: float = 0.22
    bank_margin: float = 0.8  # command at most 80% of the limits: autopilot overshoot + gusts
    gamma_margin: float = 0.6
    horizon_steps: int = 5
    dt_s: float = 0.1
    validity_s: float = 0.3


class L1PidController:
    source = "M14-b0"

    def __init__(self, gains: L1PidGains = L1PidGains()) -> None:
        self.k = gains
        self._ids = itertools.count(1)
        self._ref_id: Optional[str] = None
        self._idx = 0
        self._i_alt = 0.0
        self._i_v = 0.0
        self._last_t: Optional[float] = None
        self.last_cross_track_m = 0.0

    def reset(self) -> None:
        self._ref_id = None
        self._idx = 0
        self._i_alt = 0.0
        self._i_v = 0.0
        self._last_t = None
        self.last_cross_track_m = 0.0

    def solve(self, reference: Reference, state: VehicleState, platform: PlatformLimits, now: float) -> ControlSequence:
        t0 = time.perf_counter()
        k = self.k
        n = next(self._ids)
        hdr = Header(msg_id=f"CQ-{n:06d}", source=self.source, stamp=now,
                     parent_ids=(reference.header.msg_id, state.header.msg_id))
        traj = reference.trajectory
        if not reference.accepted or traj is None:
            return ControlSequence(hdr, reference.ref_id, now, k.dt_s, (), "failed", time.perf_counter() - t0, now)
        if reference.ref_id != self._ref_id:
            self._ref_id = reference.ref_id
            self._idx = 0
        dt = 0.0 if self._last_t is None else max(0.0, now - self._last_t)
        self._last_t = now

        v = max(state.airspeed_mps, 1.0)
        vg_n, vg_e = state.velocity_ned[0], state.velocity_ned[1]
        vg = max(math.hypot(vg_n, vg_e), 1.0)
        l1 = max(k.l1_min_m, k.l1_damping * k.l1_period_s * vg / math.pi)
        pts = traj.positions_ned
        p = state.position_ned
        # closest segment, searching forward from the last index (monotone progress)
        best, best_d = self._idx, float("inf")
        for i in range(self._idx, min(len(pts) - 1, self._idx + 60)):
            d = _point_seg_dist(p, pts[i], pts[i + 1])
            if d < best_d:
                best, best_d = i, d
        self._idx = best
        self.last_cross_track_m = best_d
        target = _walk(pts, best, p, l1)
        eta = _wrap(math.atan2(target[1] - p[1], target[0] - p[0]) - math.atan2(vg_e, vg_n))
        eta_sat = max(-math.pi / 2.0, min(math.pi / 2.0, eta))
        a_lat = 2.0 * vg * vg / l1 * math.sin(eta_sat)
        bank_lim = k.bank_margin * platform.bank_max_rad
        roll = max(-bank_lim, min(bank_lim, math.atan(a_lat / G)))

        alt_ref = -target[2]
        e_alt = alt_ref - state.altitude_m
        self._i_alt = max(-0.05, min(0.05, self._i_alt + k.ki_alt * e_alt * dt))
        gamma = max(-k.gamma_margin * platform.descent_angle_max_rad,
                    min(k.gamma_margin * platform.climb_angle_max_rad, k.k_alt_rad_per_m * e_alt + self._i_alt))
        v_ref = traj.airspeeds_mps[min(best, len(traj.airspeeds_mps) - 1)]
        e_v = v_ref - v
        self._i_v = max(-0.2, min(0.2, self._i_v + k.ki_speed * e_v * dt))
        turn_extra = 0.5 * (1.0 / max(math.cos(roll), 0.5) - 1.0)  # induced drag in turns
        throttle = k.trim_throttle + k.k_speed * e_v + self._i_v + k.k_gamma_throttle * gamma + turn_extra
        cmd = ControlCommand(roll_rad=roll, pitch_rad=k.trim_pitch_rad + gamma,
                             throttle=max(0.0, min(1.0, throttle)))
        return ControlSequence(hdr, reference.ref_id, now, k.dt_s, tuple(cmd for _ in range(k.horizon_steps)), "ok",
                               time.perf_counter() - t0, now + k.validity_s)


def _point_seg_dist(p: tuple[float, float, float], a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    ax, ay, bx, by = a[0], a[1], b[0], b[1]
    dx, dy = bx - ax, by - ay
    ll = dx * dx + dy * dy
    t = 0.0 if ll == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / ll))
    return math.hypot(p[0] - (ax + t * dx), p[1] - (ay + t * dy))


def _walk(pts: tuple[tuple[float, float, float], ...], i: int, p: tuple[float, float, float],
          dist: float) -> tuple[float, float, float]:
    """Point at arc length ``dist`` ahead of the projection of p on segment i (clamped to the end)."""
    a, b = pts[i], pts[i + 1]
    dx, dy = b[0] - a[0], b[1] - a[1]
    ll = math.hypot(dx, dy)
    t = 0.0 if ll == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (ll * ll)))
    remaining = dist + t * ll
    for j in range(i, len(pts) - 1):
        a, b = pts[j], pts[j + 1]
        seg = math.hypot(b[0] - a[0], b[1] - a[1])
        if remaining <= seg and seg > 0:
            f = remaining / seg
            return (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]))
        remaining -= seg
    return pts[-1]
