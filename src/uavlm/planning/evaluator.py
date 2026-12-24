import itertools
import math
from dataclasses import dataclass
from itertools import pairwise
from typing import Final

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
    Vec3,
    VehicleState,
    WorldMap,
    WorldObject,
)

G: Final[float] = 9.81
_ORBIT_KINDS: Final[tuple[SubGoalKind, ...]] = (
    SubGoalKind.OBSERVE,
    SubGoalKind.ORBIT,
    SubGoalKind.SURVEY,
    SubGoalKind.LOITER,
)
_CLAIM_DOUBT: Final[dict[ClaimStatus, float]] = {
    ClaimStatus.SUPPORTED: 0.0,
    ClaimStatus.UNKNOWN: 0.45,
    ClaimStatus.STALE: 0.55,
    ClaimStatus.CONFLICT: 0.85,
    ClaimStatus.CONTRADICTED: 1.0,
}
_MIN_SEG_LEN_SQ: Final[float] = 1e-9
_MIN_HORIZ_M: Final[float] = 1e-4
_MIN_CURV_IDX: Final[int] = 2
_ALT_MARGIN_BAND_M: Final[float] = 25.0
_CLAIM_PROX_PAD_M: Final[float] = 60.0
_REOBS_DIST_M: Final[float] = 140.0
_MIN_TRACK_PTS: Final[int] = 2
_NO_NFZ_CLEARANCE_M: Final[float] = 999.0
# An unknown object the grounder accepted (SUPPORTED) is treated as an obstacle and avoided.
# Without this the planner ignores accepted claims, so a wrong claim that slips through
# verification can do no harm and S2 (does verification limit that harm?) cannot be tested.
_OBSTACLE_SUBJECT: Final[str] = "unknown_object"
_OBSTACLE_PAD_M: Final[float] = 25.0  # clearance around a seen obstacle, on top of its radius
_OBSTACLE_BAND_M: Final[float] = 80.0  # risk fades to zero this far outside the clearance


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _seg_circle_dist(a: Vec2, b: Vec2, center: Vec2) -> tuple[float, float]:
    dx, dy = b[0] - a[0], b[1] - a[1]
    ll = dx * dx + dy * dy
    frac = (
        0.0
        if ll < _MIN_SEG_LEN_SQ
        else max(0.0, min(1.0, ((center[0] - a[0]) * dx + (center[1] - a[1]) * dy) / ll))
    )
    px, py = a[0] + frac * dx, a[1] + frac * dy
    return math.hypot(px - center[0], py - center[1]), frac


@dataclass(frozen=True, slots=True)
class EvaluatorConfig:
    nofly_buffer_m: float = 12.0
    bank_tol_rad: float = math.radians(2.0)
    gamma_tol_rad: float = math.radians(1.0)
    speed_tol_mps: float = 0.25
    alt_margin_m: float = 0.0
    risk_proximity_band_m: float = 120.0


class FeasibilityRiskEvaluator:
    source: Final[str] = "M10"

    def __init__(self, config: EvaluatorConfig | None = None) -> None:
        self.cfg = config if config is not None else EvaluatorConfig()
        self._ids = itertools.count(1)

    def reset(self) -> None:
        self._ids = itertools.count(1)

    def _check_point(
        self,
        p: Vec3,
        v: float,
        t_i: float,
        rel_t: float,
        min_alt: float,
        platform: PlatformLimits,
    ) -> str | None:
        cfg = self.cfg
        if not (all(math.isfinite(x) for x in p) and math.isfinite(v) and math.isfinite(t_i)):
            return f"geçersiz sayısal değer @t=+{rel_t:.1f} s"
        if v < platform.v_min_mps - cfg.speed_tol_mps or v > platform.v_max_mps + cfg.speed_tol_mps:
            return f"hız sınırı ({v:.1f} m/s) @t=+{rel_t:.1f} s"
        alt = -p[2]
        if alt < min_alt:
            return f"irtifa sınırı ({alt:.1f} m < {min_alt:.0f} m) @t=+{rel_t:.1f} s"
        return None

    def _check_segment(
        self,
        p_prev: Vec3,
        p: Vec3,
        t_prev: float,
        dt: float,
        t0: float,
        rel_t: float,
        horiz: float,
        nfz: tuple[WorldObject, ...],
        platform: PlatformLimits,
    ) -> str | None:
        cfg = self.cfg
        gamma = math.atan2(-(p[2] - p_prev[2]), horiz)
        if gamma > platform.climb_angle_max_rad + cfg.gamma_tol_rad:
            return f"tırmanma açısı ({math.degrees(gamma):.1f}°) @t=+{rel_t:.1f} s"
        if gamma < -(platform.descent_angle_max_rad + cfg.gamma_tol_rad):
            return f"alçalma açısı ({math.degrees(gamma):.1f}°) @t=+{rel_t:.1f} s"
        for o in nfz:
            d_min, frac = _seg_circle_dist(p_prev[:2], p[:2], o.position_ned[:2])
            if d_min < o.radius_m + cfg.nofly_buffer_m:
                t_hit = max(0.0, t_prev + frac * dt - t0)
                return f"yasak bölge ({o.name}) @t=+{t_hit:.1f} s"
        return None

    def check_trajectory(
        self,
        traj: Trajectory,
        state: VehicleState,
        platform: PlatformLimits,
        world: WorldMap | None = None,
    ) -> str | None:
        cfg = self.cfg
        pts = traj.positions_ned
        times = traj.times
        speeds = traj.airspeeds_mps
        t0 = state.time
        min_alt = platform.min_safe_altitude_m + cfg.alt_margin_m
        nfz = world.no_fly_objects() if world is not None else ()

        prev_hdg: float | None = None
        for i, (p, v, t_i) in enumerate(zip(pts, speeds, times, strict=True)):
            rel_t = max(0.0, t_i - t0)
            pt_err = self._check_point(p, v, t_i, rel_t, min_alt, platform)
            if pt_err is not None:
                return pt_err
            if i == 0:
                continue

            p_prev = pts[i - 1]
            dn = p[0] - p_prev[0]
            de = p[1] - p_prev[1]
            horiz = math.hypot(dn, de)
            if horiz < _MIN_HORIZ_M:
                continue

            seg_err = self._check_segment(
                p_prev, p, times[i - 1], t_i - times[i - 1], t0, rel_t, horiz, nfz, platform
            )
            if seg_err is not None:
                return seg_err

            hdg = math.atan2(de, dn)
            if prev_hdg is not None:
                dpsi = abs(_wrap(hdg - prev_hdg))
                prev_len = (
                    math.hypot(p_prev[0] - pts[i - 2][0], p_prev[1] - pts[i - 2][1])
                    if i >= _MIN_CURV_IDX
                    else horiz
                )
                ds = max(0.5 * (horiz + prev_len), 1.0)
                v_seg = 0.5 * (speeds[i - 1] + v)
                bank_req = math.atan((dpsi / ds) * v_seg * v_seg / G)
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
        world: WorldMap | None = None,
    ) -> EvaluationSet:
        evals: list[CandidateEvaluation] = []
        for traj in candidates.candidates:
            violation = self.check_trajectory(traj, state, platform, world)
            feasible = violation is None
            risk, obs_risk, nfz_clear_m = self._score_risk(traj, goal, grounding, platform, world)
            energy_wh = self._score_energy(traj, platform)
            obs_q = self._score_observation(traj, goal, grounding)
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

    def _score_risk(
        self,
        traj: Trajectory,
        goal: SubGoal,
        grounding: GroundingResult,
        platform: PlatformLimits,
        world: WorldMap | None,
    ) -> tuple[float, float, float]:
        pts = traj.positions_ned
        nfz = world.no_fly_objects() if world is not None else ()
        min_clear = 1e4
        nfz_risk = 0.0
        for o in nfz:
            for a, b in pairwise(pts):
                d, _ = _seg_circle_dist(a[:2], b[:2], o.position_ned[:2])
                min_clear = min(min_clear, d - o.radius_m)
        if nfz:
            if min_clear <= self.cfg.nofly_buffer_m:
                nfz_risk = 1.0 + max(0.0, (self.cfg.nofly_buffer_m - min_clear) / 50.0)
            elif min_clear < self.cfg.risk_proximity_band_m:
                nfz_risk = (
                    (self.cfg.risk_proximity_band_m - min_clear) / self.cfg.risk_proximity_band_m
                ) ** 2

        min_alt = min(-p[2] for p in pts)
        alt_margin = min_alt - platform.min_safe_altitude_m
        alt_risk = (
            max(0.0, (_ALT_MARGIN_BAND_M - alt_margin) / _ALT_MARGIN_BAND_M) ** 2
            if alt_margin < _ALT_MARGIN_BAND_M
            else 0.0
        )

        grounding_risk = 0.0
        for gc in grounding.claims:
            doubt = _CLAIM_DOUBT.get(gc.status, 0.5)
            weight = doubt * (0.5 + 0.5 * (1.0 - gc.calibrated_confidence))
            if gc.region_center_ne is not None and (
                gc.subject == "unknown_object"
                or gc.status in (ClaimStatus.CONFLICT, ClaimStatus.CONTRADICTED)
            ):
                rad = max(gc.region_radius_m, 25.0) + 25.0
                d_claim = min(
                    (
                        _seg_circle_dist(a[:2], b[:2], gc.region_center_ne)[0]
                        for a, b in pairwise(pts)
                    ),
                    default=1e4,
                )
                if d_claim < rad + _CLAIM_PROX_PAD_M:
                    prox = max(0.0, (rad + _CLAIM_PROX_PAD_M - d_claim) / (rad + _CLAIM_PROX_PAD_M))
                    grounding_risk += weight * prox
            elif gc.claim_id in goal.claim_ids and doubt > 0.0:
                grounding_risk += 0.25 * weight

        grounding_risk += self._score_seen_obstacles(pts, grounding)
        total_risk = float(nfz_risk + 0.4 * alt_risk + 0.8 * grounding_risk)
        return total_risk, float(grounding_risk), float(min_clear if nfz else _NO_NFZ_CLEARANCE_M)

    def _score_energy(self, traj: Trajectory, platform: PlatformLimits) -> float:
        pts = traj.positions_ned
        times = traj.times
        speeds = traj.airspeeds_mps
        p_av = platform.avionics_power_w
        p_aero_c = max(10.0, platform.cruise_power_w - p_av)
        vc = max(platform.v_cruise_mps, 1.0)
        eta = max(platform.prop_efficiency, 0.2)

        energy_j = 0.0
        prev_hdg: float | None = None
        for i in range(1, len(pts)):
            dt = times[i] - times[i - 1]
            dn = pts[i][0] - pts[i - 1][0]
            de = pts[i][1] - pts[i - 1][1]
            dd = pts[i][2] - pts[i - 1][2]
            horiz = math.hypot(dn, de)
            v = 0.5 * (speeds[i - 1] + speeds[i])
            hdg = math.atan2(de, dn) if horiz > _MIN_HORIZ_M else (prev_hdg or 0.0)
            bank = 0.0
            if prev_hdg is not None and horiz > _MIN_HORIZ_M:
                kappa = abs(_wrap(hdg - prev_hdg)) / max(horiz, 1.0)
                bank = min(platform.bank_max_rad, math.atan(kappa * v * v / G))
            prev_hdg = hdg
            turn_factor = (1.0 / max(math.cos(bank), 0.5)) ** 1.5
            p_aero = p_aero_c * ((v / vc) ** 3) * turn_factor
            climb_rate = -dd / max(dt, _MIN_HORIZ_M)
            p_climb = platform.mass_kg * G * climb_rate / eta
            p_tot = max(p_av, min(platform.motor_max_power_w + p_av, p_av + p_aero + p_climb))
            energy_j += p_tot * dt
        return float(energy_j / 3600.0)

    @staticmethod
    def _score_seen_obstacles(pts: tuple[Vec3, ...], grounding: GroundingResult) -> float:
        """Risk of passing an accepted unknown object, weighted by its calibrated confidence."""
        risk = 0.0
        for gc in grounding.claims:
            if (
                gc.status is not ClaimStatus.SUPPORTED
                or gc.subject != _OBSTACLE_SUBJECT
                or gc.region_center_ne is None
            ):
                continue
            clear = max(gc.region_radius_m, 25.0) + _OBSTACLE_PAD_M
            d = min(
                (_seg_circle_dist(a[:2], b[:2], gc.region_center_ne)[0] for a, b in pairwise(pts)),
                default=1e4,
            )
            if d <= clear:
                risk += gc.calibrated_confidence * (1.0 + (clear - d) / 50.0)
            elif d < clear + _OBSTACLE_BAND_M:
                band = (clear + _OBSTACLE_BAND_M - d) / _OBSTACLE_BAND_M
                risk += gc.calibrated_confidence * band**2
        return risk

    def _score_observation(
        self,
        traj: Trajectory,
        goal: SubGoal,
        grounding: GroundingResult,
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
            min_d = min(min_d, d)
            if d <= goal.accept_radius_m:
                time_inside += dt

        if goal.kind in _ORBIT_KINDS:
            req = max(goal.min_duration_s, 10.0)
            dwell_score = min(1.0, time_inside / req)
            prox_score = max(
                0.0,
                1.0
                - max(0.0, min_d - 0.85 * goal.accept_radius_m) / max(goal.accept_radius_m, 50.0),
            )
            base = 0.7 * dwell_score + 0.3 * prox_score
        else:
            reach = max(0.0, 1.0 - min_d / max(goal.accept_radius_m * 2.0, 100.0))
            speed_bonus = min(1.0, 40.0 / total_dur)
            base = 0.8 * reach + 0.2 * speed_bonus

        reobs = 0.0
        for gc in grounding.claims:
            if gc.region_center_ne is not None and gc.status in (
                ClaimStatus.UNKNOWN,
                ClaimStatus.STALE,
                ClaimStatus.CONFLICT,
            ):
                d_c = min(
                    (
                        math.hypot(p[0] - gc.region_center_ne[0], p[1] - gc.region_center_ne[1])
                        for p in pts
                    ),
                    default=1e4,
                )
                if d_c < _REOBS_DIST_M:
                    reobs = max(reobs, 0.15 * (1.0 - d_c / _REOBS_DIST_M))
        return float(max(0.0, min(1.0, base + reobs)))

    def _score_tracking_effort(
        self,
        traj: Trajectory,
        state: VehicleState,
        platform: PlatformLimits,
    ) -> float:
        pts = traj.positions_ned
        speeds = traj.airspeeds_mps
        if len(pts) < _MIN_TRACK_PTS:
            return 0.0
        h_init = math.atan2(pts[1][1] - pts[0][1], pts[1][0] - pts[0][0])
        effort = 1.5 * abs(_wrap(h_init - state.heading_rad))

        prev_hdg = h_init
        prev_bank = 0.0
        for i in range(2, len(pts)):
            dn = pts[i][0] - pts[i - 1][0]
            de = pts[i][1] - pts[i - 1][1]
            horiz = math.hypot(dn, de)
            if horiz < _MIN_HORIZ_M:
                continue
            hdg = math.atan2(de, dn)
            dpsi = abs(_wrap(hdg - prev_hdg))
            v = speeds[i]
            bank = min(platform.bank_max_rad, math.atan((dpsi / max(horiz, 1.0)) * v * v / G))
            effort += (
                0.3 * (bank**2)
                + 0.8 * ((bank - prev_bank) ** 2)
                + 0.02 * abs(speeds[i] - speeds[i - 1])
            )
            prev_hdg = hdg
            prev_bank = bank
        return float(effort / max(1, len(pts) - 1))
