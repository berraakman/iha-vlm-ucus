"""CandidateEvaluator (M10): hard feasibility filtering and multi-objective scoring.

Checks every candidate across its full horizon for:
  1. Airspeed bounds [v_min, v_max]
  2. Minimum safe altitude (-down >= min_safe_altitude_m)
  3. Climb and descent flight-path angles
  4. Curvature / coordinated-turn bank angle (R_min = V^2 / (g * tan(bank_max)))
  5. Continuous segment-to-circle clearance from all ``no_fly`` zones

The FIRST violated constraint in time is recorded in human-readable Turkish for the UI and
decision trace (e.g. ``yasak bölge (kule) @t=+21.5 s``).

Scores (for every candidate):
  * ``risk`` (lower is better): proximity to no-fly zones, low-altitude margin, and grounding risk
    (unsupported / conflicted / contradicted / stale claims, plus spatial proximity to uncertain regions)
  * ``energy_wh`` (lower is better): aerodynamic + turn induced drag + climb power integral
  * ``observation_quality`` (higher is better, [0, 1]): dwell time & viewing geometry near the target
  * ``tracking_effort`` (lower is better): curvature/bank effort + heading discontinuity
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Optional

from uavlm.interfaces import (
    CandidateEvaluation,
    CandidateSet,
    ClaimStatus,
    EvaluationSet,
    GroundingResult,
    Header,
    PlatformLimits,
    SubGoal,
    SubGoalKind,
    Trajectory,
    Vec2,
    VehicleState,
    WorldMap,
)

G = 9.81
_ORBIT_KINDS = (SubGoalKind.OBSERVE, SubGoalKind.ORBIT, SubGoalKind.SURVEY, SubGoalKind.LOITER)

_CLAIM_DOUBT = {
    ClaimStatus.SUPPORTED: 0.0,
    ClaimStatus.UNKNOWN: 0.45,
    ClaimStatus.STALE: 0.55,
    ClaimStatus.CONFLICT: 0.85,
    ClaimStatus.CONTRADICTED: 1.0,
}


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _seg_circle_dist(a: Vec2, b: Vec2, center: Vec2) -> tuple[float, float]:
    """Return (min_distance_m, fraction_along_segment_in_0_1) from segment a->b to ``center``."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    ll = dx * dx + dy * dy
    frac = 0.0 if ll < 1e-9 else max(0.0, min(1.0, ((center[0] - a[0]) * dx + (center[1] - a[1]) * dy) / ll))
    px, py = a[0] + frac * dx, a[1] + frac * dy
    return math.hypot(px - center[0], py - center[1]), frac


@dataclass(frozen=True)
class EvaluatorConfig:
    nofly_buffer_m: float = 12.0  # safety margin outside mapped no-fly radius
    bank_tol_rad: float = math.radians(2.0)  # discrete polyline chord tolerance
    gamma_tol_rad: float = math.radians(1.0)
    speed_tol_mps: float = 0.25
    alt_margin_m: float = 0.0  # extra margin above platform.min_safe_altitude_m
    risk_proximity_band_m: float = 120.0


class FeasibilityRiskEvaluator:
    """M10 implementation: kinematic/envelope/no-fly feasibility + risk/energy/obs/effort scoring."""

    source = "M10"

    def __init__(self, config: EvaluatorConfig = EvaluatorConfig()) -> None:
        self.cfg = config
        self._ids = itertools.count(1)

    def reset(self) -> None:
        self._ids = itertools.count(1)

    def check_trajectory(
        self,
        traj: Trajectory,
        state: VehicleState,
        platform: PlatformLimits,
        world: Optional[WorldMap] = None,
    ) -> Optional[str]:
        """Return the first violated constraint string, or None if the full trajectory is feasible."""
        cfg = self.cfg
        pts = traj.positions_ned
        times = traj.times
        speeds = traj.airspeeds_mps
        t0 = state.time
        min_alt = platform.min_safe_altitude_m + cfg.alt_margin_m
        nfz = world.no_fly_objects() if world is not None else ()

        # Finite + pointwise checks + segment checks in strict time order
        prev_hdg: Optional[float] = None
        for i in range(len(pts)):
            p = pts[i]
            v = speeds[i]
            t_i = times[i]
            rel_t = max(0.0, t_i - t0)
            if not (all(math.isfinite(x) for x in p) and math.isfinite(v) and math.isfinite(t_i)):
                return f"geçersiz sayısal değer @t=+{rel_t:.1f} s"
            if v < platform.v_min_mps - cfg.speed_tol_mps or v > platform.v_max_mps + cfg.speed_tol_mps:
                return f"hız sınırı ({v:.1f} m/s) @t=+{rel_t:.1f} s"
            alt = -p[2]
            if alt < min_alt:
                return f"irtifa sınırı ({alt:.1f} m < {min_alt:.0f} m) @t=+{rel_t:.1f} s"

            if i == 0:
                continue

            p_prev = pts[i - 1]
            dt = t_i - times[i - 1]
            dn = p[0] - p_prev[0]
            de = p[1] - p_prev[1]
            dd = p[2] - p_prev[2]
            horiz = math.hypot(dn, de)
            if horiz < 1e-4:
                continue

            # Climb / descent angle check
            gamma = math.atan2(-dd, horiz)
            if gamma > platform.climb_angle_max_rad + cfg.gamma_tol_rad:
                return f"tırmanma açısı ({math.degrees(gamma):.1f}°) @t=+{rel_t:.1f} s"
            if gamma < -(platform.descent_angle_max_rad + cfg.gamma_tol_rad):
                return f"alçalma açısı ({math.degrees(gamma):.1f}°) @t=+{rel_t:.1f} s"

            # Continuous segment no-fly check
            for o in nfz:
                d_min, frac = _seg_circle_dist(p_prev[:2], p[:2], o.position_ned[:2])
                if d_min < o.radius_m + cfg.nofly_buffer_m:
                    t_hit = max(0.0, times[i - 1] + frac * dt - t0)
                    return f"yasak bölge ({o.name}) @t=+{t_hit:.1f} s"

            # Curvature -> bank angle check: phi = atan(kappa * V^2 / g)
            hdg = math.atan2(de, dn)
            if prev_hdg is not None:
                dpsi = abs(_wrap(hdg - prev_hdg))
                # Average arc length across the two adjacent segments for discrete curvature
                prev_len = math.hypot(p_prev[0] - pts[i - 2][0], p_prev[1] - pts[i - 2][1]) if i >= 2 else horiz
                ds = max(0.5 * (horiz + prev_len), 1.0)
                kappa = dpsi / ds
                v_seg = 0.5 * (speeds[i - 1] + v)
                bank_req = math.atan(kappa * v_seg * v_seg / G)
                if bank_req > platform.bank_max_rad + cfg.bank_tol_rad:
                    return f"yatış sınırı ({math.degrees(bank_req):.1f}°) @t=+{rel_t:.1f} s"
            prev_hdg = hdg

        return None

    def evaluate(
        self,
        candidates: CandidateSet,
        state: VehicleState,
        goal: SubGoal,
        grounding: GroundingResult,
        platform: PlatformLimits,
        world: Optional[WorldMap] = None,
    ) -> EvaluationSet:
        evals: list[CandidateEvaluation] = []
        for traj in candidates.candidates:
            violation = self.check_trajectory(traj, state, platform, world)
            feasible = violation is None
            risk, obs_risk, nfz_clear_m = self._score_risk(traj, goal, grounding, platform, world)
            energy_wh = self._score_energy(traj, platform)
            obs_q = self._score_observation(traj, goal, grounding, platform)
            effort = self._score_tracking_effort(traj, state, platform)
            evals.append(
                CandidateEvaluation(
                    traj_id=traj.traj_id,
                    feasible=feasible,
                    first_violation=violation,
                    risk=risk,
                    energy_wh=energy_wh,
                    observation_quality=obs_q,
                    tracking_effort=effort,
                    extra=(
                        ("grounding_risk", obs_risk),
                        ("min_nofly_clearance_m", nfz_clear_m),
                        ("duration_s", float(traj.times[-1] - traj.times[0])),
                    ),
                )
            )
        return EvaluationSet(
            header=Header(
                msg_id=f"ES-{next(self._ids):06d}",
                source=self.source,
                stamp=state.time,
                parent_ids=(candidates.header.msg_id, grounding.header.msg_id),
            ),
            evaluations=tuple(evals),
        )

    # ------------------------------------------------------------------ scoring terms
    def _score_risk(
        self,
        traj: Trajectory,
        goal: SubGoal,
        grounding: GroundingResult,
        platform: PlatformLimits,
        world: Optional[WorldMap],
    ) -> tuple[float, float, float]:
        pts = traj.positions_ned
        nfz = world.no_fly_objects() if world is not None else ()
        min_clear = 1e4
        nfz_risk = 0.0
        for o in nfz:
            for a, b in zip(pts, pts[1:]):
                d, _ = _seg_circle_dist(a[:2], b[:2], o.position_ned[:2])
                clear = d - o.radius_m
                if clear < min_clear:
                    min_clear = clear
        if nfz:
            if min_clear <= self.cfg.nofly_buffer_m:
                nfz_risk = 1.0 + max(0.0, (self.cfg.nofly_buffer_m - min_clear) / 50.0)
            elif min_clear < self.cfg.risk_proximity_band_m:
                nfz_risk = ((self.cfg.risk_proximity_band_m - min_clear) / self.cfg.risk_proximity_band_m) ** 2

        # Altitude margin risk (penalize flying close to min_safe_altitude_m)
        min_alt = min(-p[2] for p in pts)
        alt_margin = min_alt - platform.min_safe_altitude_m
        alt_risk = max(0.0, (25.0 - alt_margin) / 25.0) ** 2 if alt_margin < 25.0 else 0.0

        # Grounding risk:
        # 1) Spatial proximity to unverified/unknown/conflicting claim regions (e.g. unmapped obstacles)
        # 2) Global claim doubt when flying close to unverified target claims
        grounding_risk = 0.0
        for gc in grounding.claims:
            doubt = _CLAIM_DOUBT.get(gc.status, 0.5)
            # Scale by (1 - calibrated_confidence) for non-supported claims
            weight = doubt * (0.5 + 0.5 * (1.0 - gc.calibrated_confidence))
            if gc.region_center_ne is not None and (
                gc.subject == "unknown_object" or gc.status in (ClaimStatus.CONFLICT, ClaimStatus.CONTRADICTED)
            ):
                rad = max(gc.region_radius_m, 25.0) + 25.0
                d_claim = min(
                    (_seg_circle_dist(a[:2], b[:2], gc.region_center_ne)[0] for a, b in zip(pts, pts[1:])),
                    default=1e4,
                )
                if d_claim < rad + 60.0:
                    prox = max(0.0, (rad + 60.0 - d_claim) / (rad + 60.0))
                    grounding_risk += weight * prox
            elif gc.claim_id in goal.claim_ids and doubt > 0.0:
                grounding_risk += 0.25 * weight

        total_risk = float(nfz_risk + 0.4 * alt_risk + 0.8 * grounding_risk)
        return total_risk, float(grounding_risk), float(min_clear if nfz else 999.0)

    def _score_energy(self, traj: Trajectory, platform: PlatformLimits) -> float:
        pts = traj.positions_ned
        times = traj.times
        speeds = traj.airspeeds_mps
        p_av = platform.avionics_power_w
        p_aero_c = max(10.0, platform.cruise_power_w - p_av)
        vc = max(platform.v_cruise_mps, 1.0)
        eta = max(platform.prop_efficiency, 0.2)

        energy_j = 0.0
        prev_hdg: Optional[float] = None
        for i in range(1, len(pts)):
            dt = times[i] - times[i - 1]
            dn = pts[i][0] - pts[i - 1][0]
            de = pts[i][1] - pts[i - 1][1]
            dd = pts[i][2] - pts[i - 1][2]
            horiz = math.hypot(dn, de)
            v = 0.5 * (speeds[i - 1] + speeds[i])
            hdg = math.atan2(de, dn) if horiz > 1e-4 else (prev_hdg or 0.0)
            bank = 0.0
            if prev_hdg is not None and horiz > 1e-4:
                kappa = abs(_wrap(hdg - prev_hdg)) / max(horiz, 1.0)
                bank = min(platform.bank_max_rad, math.atan(kappa * v * v / G))
            prev_hdg = hdg
            turn_factor = (1.0 / max(math.cos(bank), 0.5)) ** 1.5
            p_aero = p_aero_c * ((v / vc) ** 3) * turn_factor
            climb_rate = -dd / max(dt, 1e-4)
            p_climb = platform.mass_kg * G * climb_rate / eta
            p_tot = max(p_av, min(platform.motor_max_power_w + p_av, p_av + p_aero + p_climb))
            energy_j += p_tot * dt
        return float(energy_j / 3600.0)

    def _score_observation(
        self,
        traj: Trajectory,
        goal: SubGoal,
        grounding: GroundingResult,
        platform: PlatformLimits,
    ) -> float:
        pts = traj.positions_ned
        times = traj.times
        tn, te = goal.target_ned[0], goal.target_ned[1]
        total_dur = max(times[-1] - times[0], 1e-3)

        time_inside = 0.0
        min_d = float("inf")
        for i in range(1, len(pts)):
            dt = times[i] - times[i - 1]
            d = math.hypot(pts[i][0] - tn, pts[i][1] - te)
            if d < min_d:
                min_d = d
            if d <= goal.accept_radius_m:
                time_inside += dt

        if goal.kind in _ORBIT_KINDS:
            req = max(goal.min_duration_s, 10.0)
            dwell_score = min(1.0, time_inside / req)
            # Prefer good gimbal viewing geometry (distance within ~0.3..0.85 * accept_radius)
            prox_score = max(0.0, 1.0 - max(0.0, min_d - 0.85 * goal.accept_radius_m) / max(goal.accept_radius_m, 50.0))
            base = 0.7 * dwell_score + 0.3 * prox_score
        else:
            # For GOTO/RETURN: higher score for passing closer to target and faster arrival
            reach = max(0.0, 1.0 - min_d / max(goal.accept_radius_m * 2.0, 100.0))
            speed_bonus = min(1.0, 40.0 / total_dur)
            base = 0.8 * reach + 0.2 * speed_bonus

        # Extra observation value if trajectory passes over uncertain/stale claim regions to refresh evidence
        reobs = 0.0
        for gc in grounding.claims:
            if gc.region_center_ne is not None and gc.status in (ClaimStatus.UNKNOWN, ClaimStatus.STALE, ClaimStatus.CONFLICT):
                d_c = min((math.hypot(p[0] - gc.region_center_ne[0], p[1] - gc.region_center_ne[1]) for p in pts), default=1e4)
                if d_c < 140.0:
                    reobs = max(reobs, 0.15 * (1.0 - d_c / 140.0))
        return float(max(0.0, min(1.0, base + reobs)))

    def _score_tracking_effort(
        self,
        traj: Trajectory,
        state: VehicleState,
        platform: PlatformLimits,
    ) -> float:
        pts = traj.positions_ned
        speeds = traj.airspeeds_mps
        # Initial heading mismatch penalty
        if len(pts) < 2:
            return 0.0
        h_init = math.atan2(pts[1][1] - pts[0][1], pts[1][0] - pts[0][0])
        effort = 1.5 * abs(_wrap(h_init - state.heading_rad))

        prev_hdg = h_init
        prev_bank = 0.0
        for i in range(2, len(pts)):
            dn = pts[i][0] - pts[i - 1][0]
            de = pts[i][1] - pts[i - 1][1]
            horiz = math.hypot(dn, de)
            if horiz < 1e-4:
                continue
            hdg = math.atan2(de, dn)
            dpsi = abs(_wrap(hdg - prev_hdg))
            v = speeds[i]
            bank = min(platform.bank_max_rad, math.atan((dpsi / max(horiz, 1.0)) * v * v / G))
            effort += 0.3 * (bank**2) + 0.8 * ((bank - prev_bank) ** 2) + 0.02 * abs(speeds[i] - speeds[i - 1])
            prev_hdg = hdg
            prev_bank = bank
        return float(effort / max(1, len(pts) - 1))
