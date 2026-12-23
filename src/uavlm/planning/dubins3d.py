import itertools
import math
from dataclasses import dataclass
from itertools import pairwise
from typing import Final

from uavlm.interfaces import (
    CandidateSet,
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

type Pose2D = tuple[float, float, float]

_ORBIT_KINDS: Final[tuple[SubGoalKind, ...]] = (
    SubGoalKind.OBSERVE,
    SubGoalKind.ORBIT,
    SubGoalKind.SURVEY,
    SubGoalKind.LOITER,
)
_MIN_DIST_RATIO: Final[float] = 1e-6
_MIN_HDG_DIFF: Final[float] = 1e-4
_MIN_SEG_LEN: Final[float] = 1e-6
_MIN_SEG_LEN_SQ: Final[float] = 1e-9
_MIN_STEPS_PER_TURN: Final[int] = 16
_MIN_ORBIT_STEPS: Final[int] = 24
_MIN_CLEAN_DIST_M: Final[float] = 0.25
_MIN_TRAJ_PTS: Final[int] = 2
_MIN_COURSE_SPEED_MPS: Final[float] = 5.0
_MIN_DETOUR_DIST_M: Final[float] = 40.0
_MIN_HELIX_BASE_LEN_M: Final[float] = 1.0


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def mod2pi(a: float) -> float:
    return a % (2.0 * math.pi)


@dataclass(frozen=True, slots=True)
class DubinsSegment:
    kind: str
    length: float


@dataclass(frozen=True, slots=True)
class DubinsPath2D:
    word: str
    segments: tuple[DubinsSegment, DubinsSegment, DubinsSegment]
    radius_m: float
    total_length_m: float


def _dubins_candidates(
    d: float, alpha: float, beta: float
) -> list[tuple[str, float, float, float]]:
    ca, sa = math.cos(alpha), math.sin(alpha)
    cb, sb = math.cos(beta), math.sin(beta)
    c_ab = math.cos(alpha - beta)
    candidates: list[tuple[str, float, float, float]] = []

    p2 = 2.0 + d * d - 2.0 * c_ab + 2.0 * d * (sa - sb)
    if p2 >= 0.0:
        tmp1 = math.atan2(cb - ca, d + sa - sb)
        candidates.append(("LSL", mod2pi(-alpha + tmp1), math.sqrt(p2), mod2pi(beta - tmp1)))

    p2 = 2.0 + d * d - 2.0 * c_ab + 2.0 * d * (sb - sa)
    if p2 >= 0.0:
        tmp1 = math.atan2(ca - cb, d - sa + sb)
        candidates.append(("RSR", mod2pi(alpha - tmp1), math.sqrt(p2), mod2pi(-beta + tmp1)))

    p2 = -2.0 + d * d + 2.0 * c_ab + 2.0 * d * (sa + sb)
    if p2 >= 0.0:
        p = math.sqrt(p2)
        tmp2 = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2.0, p)
        candidates.append(("LSR", mod2pi(-alpha + tmp2), p, mod2pi(-mod2pi(beta) + tmp2)))

    p2 = d * d - 2.0 + 2.0 * c_ab - 2.0 * d * (sa + sb)
    if p2 >= 0.0:
        p = math.sqrt(p2)
        tmp2 = math.atan2(ca + cb, d - sa - sb) - math.atan2(2.0, p)
        candidates.append(("RSL", mod2pi(alpha - tmp2), p, mod2pi(beta - tmp2)))

    tmp_rlr = (6.0 - d * d + 2.0 * c_ab + 2.0 * d * (sa - sb)) / 8.0
    if abs(tmp_rlr) <= 1.0:
        p = mod2pi(2.0 * math.pi - math.acos(tmp_rlr))
        t = mod2pi(alpha - math.atan2(ca - cb, d - sa + sb) + p / 2.0)
        candidates.append(("RLR", t, p, mod2pi(alpha - beta - t + p)))

    tmp_lrl = (6.0 - d * d + 2.0 * c_ab + 2.0 * d * (sb - sa)) / 8.0
    if abs(tmp_lrl) <= 1.0:
        p = mod2pi(2.0 * math.pi - math.acos(tmp_lrl))
        t = mod2pi(-alpha - math.atan2(ca - cb, d + sa - sb) + p / 2.0)
        candidates.append(("LRL", t, p, mod2pi(mod2pi(beta) - alpha - t + p)))

    return candidates


def solve_dubins_2d(
    start: Pose2D,
    goal: Pose2D,
    radius_m: float,
) -> DubinsPath2D | None:
    if radius_m <= 0.0:
        return None
    n0, e0, h0 = start
    n1, e1, h1 = goal
    dn, de = n1 - n0, e1 - e0
    d = math.hypot(dn, de) / radius_m
    if d < _MIN_DIST_RATIO and abs(wrap_angle(h1 - h0)) < _MIN_HDG_DIFF:
        return DubinsPath2D(
            "LSL",
            (DubinsSegment("L", 0.0), DubinsSegment("S", 0.0), DubinsSegment("L", 0.0)),
            radius_m,
            0.0,
        )

    # Map clockwise NED heading psi to standard CCW frame (theta_ccw = -psi)
    theta = math.atan2(-de, dn)
    alpha = mod2pi(-h0 - theta)
    beta = mod2pi(-h1 - theta)

    candidates = _dubins_candidates(d, alpha, beta)
    if not candidates:
        return None
    best_word, bt, bp, bq = min(candidates, key=lambda x: x[1] + x[2] + x[3])
    segs = (
        DubinsSegment(best_word[0], bt * radius_m),
        DubinsSegment(best_word[1], bp * radius_m),
        DubinsSegment(best_word[2], bq * radius_m),
    )
    return DubinsPath2D(best_word, segs, radius_m, (bt + bp + bq) * radius_m)


def sample_dubins_2d(
    start: Pose2D,
    path: DubinsPath2D,
    step_m: float = 15.0,
) -> list[Pose2D]:
    n, e, h = start
    pts: list[Pose2D] = [(n, e, h)]
    r = path.radius_m
    for seg in path.segments:
        if seg.length <= _MIN_SEG_LEN:
            continue
        k = max(1, math.ceil(seg.length / step_m))
        ds = seg.length / k
        for _ in range(k):
            if seg.kind == "S":
                n += ds * math.cos(h)
                e += ds * math.sin(h)
            elif seg.kind == "R":
                dpsi = ds / r
                cn = n - r * math.sin(h)
                ce = e + r * math.cos(h)
                h = wrap_angle(h + dpsi)
                n = cn + r * math.sin(h)
                e = ce - r * math.cos(h)
            else:
                dpsi = -ds / r
                cn = n + r * math.sin(h)
                ce = e - r * math.cos(h)
                h = wrap_angle(h + dpsi)
                n = cn - r * math.sin(h)
                e = ce + r * math.cos(h)
            pts.append((n, e, h))
    return pts


def _add_helix(
    pose: Pose2D,
    radius_m: float,
    turn_dir: str,
    n_turns: int,
    step_m: float = 15.0,
) -> list[Pose2D]:
    if n_turns <= 0:
        return []
    n, e, h = pose
    circum = 2.0 * math.pi * radius_m
    steps_per_turn = max(_MIN_STEPS_PER_TURN, math.ceil(circum / step_m))
    total_steps = n_turns * steps_per_turn
    dpsi = (2.0 * math.pi / steps_per_turn) * (1.0 if turn_dir == "R" else -1.0)
    if turn_dir == "R":
        cn, ce = n - radius_m * math.sin(h), e + radius_m * math.cos(h)
    else:
        cn, ce = n + radius_m * math.sin(h), e - radius_m * math.cos(h)
    out: list[Pose2D] = []
    for i in range(1, total_steps + 1):
        h_i = wrap_angle(h + i * dpsi)
        if turn_dir == "R":
            out.append((cn + radius_m * math.sin(h_i), ce - radius_m * math.cos(h_i), h_i))
        else:
            out.append((cn - radius_m * math.sin(h_i), ce + radius_m * math.cos(h_i), h_i))
    return out


def build_3d_dubins_trajectory(
    traj_id: str,
    waypoints_pose: list[Pose2D],
    alt0_m: float,
    alt_goal_m: float,
    start_time: float,
    airspeed_mps: float,
    platform: PlatformLimits,
    turn_radius_m: float,
    step_m: float = 15.0,
    generator: str = "dubins3d",
) -> Trajectory:
    pts_2d: list[Pose2D] = [waypoints_pose[0]]
    for a, b in pairwise(waypoints_pose):
        seg_path = solve_dubins_2d(a, b, turn_radius_m)
        if seg_path is None:
            continue
        sampled = sample_dubins_2d(a, seg_path, step_m=step_m)
        pts_2d.extend(sampled[1:])

    total_len = sum(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) for p0, p1 in pairwise(pts_2d))
    dh = alt_goal_m - alt0_m
    max_slope = math.tan(
        0.75 * (platform.climb_angle_max_rad if dh >= 0 else platform.descent_angle_max_rad)
    )
    needed_len = abs(dh) / max(max_slope, 1e-4)
    if needed_len > total_len + _MIN_HELIX_BASE_LEN_M and total_len > _MIN_HELIX_BASE_LEN_M:
        extra_turns = math.ceil((needed_len - total_len) / (2.0 * math.pi * turn_radius_m))
        helix = _add_helix(pts_2d[0], turn_radius_m, "R", extra_turns, step_m=step_m)
        pts_2d = [pts_2d[0], *helix, *pts_2d[1:]]

    return _poses_to_trajectory(
        traj_id=traj_id,
        pts_2d=pts_2d,
        alt0_m=alt0_m,
        alt_goal_m=alt_goal_m,
        start_time=start_time,
        airspeed_mps=airspeed_mps,
        platform=platform,
        generator=generator,
    )


def _poses_to_trajectory(
    traj_id: str,
    pts_2d: list[Pose2D],
    alt0_m: float,
    alt_goal_m: float,
    start_time: float,
    airspeed_mps: float,
    platform: PlatformLimits,
    generator: str,
) -> Trajectory:
    cleaned: list[Vec2] = [(pts_2d[0][0], pts_2d[0][1])]
    for p in pts_2d[1:]:
        if math.hypot(p[0] - cleaned[-1][0], p[1] - cleaned[-1][1]) > _MIN_CLEAN_DIST_M:
            cleaned.append((p[0], p[1]))
    if len(cleaned) < _MIN_TRAJ_PTS:
        h = pts_2d[0][2]
        cleaned.append((cleaned[0][0] + 20.0 * math.cos(h), cleaned[0][1] + 20.0 * math.sin(h)))

    dh = alt_goal_m - alt0_m
    slope = math.tan(
        0.65 * (platform.climb_angle_max_rad if dh >= 0.0 else platform.descent_angle_max_rad)
    )
    min_alt = platform.min_safe_altitude_m + 10.0

    positions: list[Vec3] = []
    times: list[float] = []
    s = 0.0
    prev = cleaned[0]
    for p in cleaned:
        s += math.hypot(p[0] - prev[0], p[1] - prev[1])
        prev = p
        alt = max(alt0_m + math.copysign(min(abs(dh), s * slope), dh), min_alt)
        positions.append((float(p[0]), float(p[1]), float(-alt)))
        times.append(float(start_time + s / airspeed_mps))

    return Trajectory(
        traj_id=traj_id,
        generator=generator,
        times=tuple(times),
        positions_ned=tuple(positions),
        airspeeds_mps=tuple(float(airspeed_mps) for _ in times),
    )


def _segment_hits_circle(a: Vec2, b: Vec2, c: Vec2, radius: float) -> bool:
    dx, dy = b[0] - a[0], b[1] - a[1]
    ll = dx * dx + dy * dy
    t = (
        0.0
        if ll < _MIN_SEG_LEN_SQ
        else max(0.0, min(1.0, ((c[0] - a[0]) * dx + (c[1] - a[1]) * dy) / ll))
    )
    px, py = a[0] + t * dx, a[1] + t * dy
    return math.hypot(px - c[0], py - c[1]) < radius


def _blocking_nofly(
    start: Vec2,
    goal: Vec2,
    world: WorldMap | None,
    buffer_m: float,
) -> list[WorldObject]:
    if world is None:
        return []
    hits = [
        o
        for o in world.no_fly_objects()
        if _segment_hits_circle(start, goal, o.position_ned[:2], o.radius_m + buffer_m)
    ]
    hits.sort(key=lambda o: math.hypot(o.position_ned[0] - start[0], o.position_ned[1] - start[1]))
    return hits


def _safe_orbit_radius(
    goal: SubGoal,
    platform: PlatformLimits,
    airspeed: float,
    margin: float = 1.2,
) -> float:
    r_min = platform.min_turn_radius_m(airspeed)
    r_floor = margin * r_min
    r_target = min(0.75 * goal.accept_radius_m, 2.5 * r_min)
    return max(r_floor, r_target)


def _append_orbit_loop(
    entry_pose: Pose2D,
    center: Vec2,
    radius_m: float,
    *,
    cw: bool,
    laps: float = 1.5,
    step_m: float = 15.0,
) -> list[Pose2D]:
    cn, ce = center
    phi0 = math.atan2(entry_pose[1] - ce, entry_pose[0] - cn)
    steps = max(_MIN_ORBIT_STEPS, math.ceil(2.0 * math.pi * laps * radius_m / step_m))
    sign = 1.0 if cw else -1.0
    out: list[Pose2D] = []
    for k in range(1, steps + 1):
        ph = phi0 + sign * 2.0 * math.pi * laps * k / steps
        hdg = wrap_angle(ph + sign * math.pi / 2.0)
        out.append((cn + radius_m * math.cos(ph), ce + radius_m * math.sin(ph), hdg))
    return out


class Dubins3DGenerator:
    source: Final[str] = "M09-dubins3d"

    def __init__(
        self,
        *,
        radius_margin: float = 1.18,
        step_m: float = 18.0,
        nofly_buffer_m: float = 35.0,
        include_speed_variants: bool = True,
    ) -> None:
        self.radius_margin = radius_margin
        self.step_m = step_m
        self.nofly_buffer_m = nofly_buffer_m
        self.include_speed_variants = include_speed_variants
        self._ids = itertools.count(1)

    def reset(self) -> None:
        self._ids = itertools.count(1)

    def generate(
        self,
        state: VehicleState,
        goal: SubGoal,
        platform: PlatformLimits,
        world: WorldMap | None = None,
    ) -> CandidateSet:
        seq = next(self._ids)
        cands = self.generate_trajectories(
            state, goal, platform, world, prefix=f"d3d-{goal.goal_id}-{seq}"
        )
        return CandidateSet(
            header=Header(
                msg_id=f"CS-{seq:06d}",
                source=self.source,
                stamp=state.time,
                parent_ids=(state.header.msg_id,),
            ),
            goal_id=goal.goal_id,
            candidates=tuple(cands),
        )

    def generate_trajectories(
        self,
        state: VehicleState,
        goal: SubGoal,
        platform: PlatformLimits,
        world: WorldMap | None = None,
        prefix: str = "d3d",
    ) -> list[Trajectory]:
        pn, pe = state.position_ned[0], state.position_ned[1]
        alt0 = max(state.altitude_m, platform.min_safe_altitude_m + 5.0)
        alt_goal = max(-goal.target_ned[2], platform.min_safe_altitude_m + 15.0)
        vn, ve = state.velocity_ned[0], state.velocity_ned[1]
        h0 = math.atan2(ve, vn) if math.hypot(vn, ve) > _MIN_COURSE_SPEED_MPS else state.heading_rad
        v_cruise = platform.v_cruise_mps
        r_turn = self.radius_margin * platform.min_turn_radius_m(v_cruise)

        if goal.kind in _ORBIT_KINDS:
            return self._generate_orbit_trajectories(
                (pn, pe, h0),
                goal,
                alt0,
                alt_goal,
                state.time,
                v_cruise,
                platform,
                r_turn,
                world,
                prefix,
            )
        return self._generate_transit_trajectories(
            (pn, pe, h0),
            goal,
            alt0,
            alt_goal,
            state.time,
            v_cruise,
            platform,
            r_turn,
            world,
            prefix,
        )

    def _generate_orbit_trajectories(
        self,
        start_pose: Pose2D,
        goal: SubGoal,
        alt0: float,
        alt_goal: float,
        start_time: float,
        v_cruise: float,
        platform: PlatformLimits,
        r_turn: float,
        world: WorldMap | None,
        prefix: str,
    ) -> list[Trajectory]:
        pn, pe, _ = start_pose
        cn, ce = goal.target_ned[0], goal.target_ned[1]
        r_orb = _safe_orbit_radius(goal, platform, v_cruise, margin=self.radius_margin)
        out: list[Trajectory] = []
        for cw, tag in ((True, "cw"), (False, "ccw")):
            t_cand = self._orbit_candidate(
                f"{prefix}-{tag}",
                start_pose,
                (cn, ce),
                r_orb,
                alt0,
                alt_goal,
                start_time,
                v_cruise,
                platform,
                r_turn,
                cw=cw,
                detour_side=0,
                world=world,
            )
            if t_cand is not None:
                out.append(t_cand)
        if _blocking_nofly((pn, pe), (cn, ce), world, self.nofly_buffer_m):
            for side, sname in ((-1, "left"), (1, "right")):
                t_det = self._orbit_candidate(
                    f"{prefix}-det-{sname}",
                    start_pose,
                    (cn, ce),
                    r_orb,
                    alt0,
                    alt_goal,
                    start_time,
                    v_cruise,
                    platform,
                    r_turn,
                    cw=side > 0,
                    detour_side=side,
                    world=world,
                )
                if t_det is not None:
                    out.append(t_det)
        return out

    def _generate_transit_trajectories(
        self,
        start_pose: Pose2D,
        goal: SubGoal,
        alt0: float,
        alt_goal: float,
        start_time: float,
        v_cruise: float,
        platform: PlatformLimits,
        r_turn: float,
        world: WorldMap | None,
        prefix: str,
    ) -> list[Trajectory]:
        pn, pe, h0 = start_pose
        cn, ce = goal.target_ned[0], goal.target_ned[1]
        hdg_direct = math.atan2(ce - pe, cn - pn) if math.hypot(cn - pn, ce - pe) > 1.0 else h0
        goal_hdg = goal.view_heading_rad if goal.view_heading_rad is not None else hdg_direct
        ext_n = cn + 180.0 * math.cos(goal_hdg)
        ext_e = ce + 180.0 * math.sin(goal_hdg)
        out: list[Trajectory] = [
            build_3d_dubins_trajectory(
                f"{prefix}-direct",
                [start_pose, (cn, ce, goal_hdg), (ext_n, ext_e, goal_hdg)],
                alt0,
                alt_goal,
                start_time,
                v_cruise,
                platform,
                r_turn,
                self.step_m,
            )
        ]

        blockers = _blocking_nofly((pn, pe), (cn, ce), world, self.nofly_buffer_m)
        for side, sname in ((-1, "left"), (1, "right")):
            mid_pose = self._detour_waypoint(
                (pn, pe), (cn, ce), side, blockers, self.nofly_buffer_m + 35.0
            )
            if mid_pose is not None:
                end_hdg = math.atan2(ce - mid_pose[1], cn - mid_pose[0])
                ex_n = cn + 180.0 * math.cos(end_hdg)
                ex_e = ce + 180.0 * math.sin(end_hdg)
                out.append(
                    build_3d_dubins_trajectory(
                        f"{prefix}-det-{sname}",
                        [start_pose, mid_pose, (cn, ce, end_hdg), (ex_n, ex_e, end_hdg)],
                        alt0,
                        alt_goal,
                        start_time,
                        v_cruise,
                        platform,
                        r_turn,
                        self.step_m,
                    )
                )

        if self.include_speed_variants:
            v_slow = max(platform.v_min_mps + 2.5, 0.86 * v_cruise)
            r_slow = self.radius_margin * platform.min_turn_radius_m(v_slow)
            poses = [start_pose, (cn, ce, goal_hdg), (ext_n, ext_e, goal_hdg)]
            if blockers:
                side = self._best_detour_side((pn, pe), (cn, ce), blockers[0])
                mid_pose = self._detour_waypoint(
                    (pn, pe), (cn, ce), side, blockers, self.nofly_buffer_m + 45.0
                )
                if mid_pose is not None:
                    poses = [start_pose, mid_pose, (cn, ce, goal_hdg), (ext_n, ext_e, goal_hdg)]
            out.append(
                build_3d_dubins_trajectory(
                    f"{prefix}-eco",
                    poses,
                    alt0,
                    alt_goal,
                    start_time,
                    v_slow,
                    platform,
                    r_slow,
                    self.step_m,
                )
            )
        return out

    def _orbit_candidate(
        self,
        traj_id: str,
        start_pose: Pose2D,
        center: Vec2,
        r_orb: float,
        alt0: float,
        alt_goal: float,
        start_time: float,
        v: float,
        platform: PlatformLimits,
        r_turn: float,
        *,
        cw: bool,
        detour_side: int,
        world: WorldMap | None,
    ) -> Trajectory | None:
        pn, pe, _ = start_pose
        cn, ce = center
        d = math.hypot(pn - cn, pe - ce)
        phi_p = math.atan2(pe - ce, pn - cn)
        sign = 1.0 if cw else -1.0

        poses: list[Pose2D] = [start_pose]
        if detour_side != 0:
            blockers = _blocking_nofly((pn, pe), (cn, ce), world, self.nofly_buffer_m)
            wp = self._detour_waypoint(
                (pn, pe), (cn, ce), detour_side, blockers, self.nofly_buffer_m + 40.0
            )
            if wp is not None:
                poses.append(wp)
                d_ref = math.hypot(wp[0] - cn, wp[1] - ce)
                phi_ref = math.atan2(wp[1] - ce, wp[0] - cn)
            else:
                d_ref, phi_ref = d, phi_p
        else:
            d_ref, phi_ref = d, phi_p

        if d_ref <= r_orb * 1.15:
            phi_t = phi_ref + sign * 0.25
        else:
            alpha = math.acos(max(-1.0, min(1.0, r_orb / d_ref)))
            phi_t = phi_ref + sign * alpha
        en = cn + r_orb * math.cos(phi_t)
        ee = ce + r_orb * math.sin(phi_t)
        eh = wrap_angle(phi_t + sign * math.pi / 2.0)
        entry_pose = (en, ee, eh)
        poses.append(entry_pose)

        pts_2d: list[Pose2D] = [poses[0]]
        for a, b in pairwise(poses):
            sp = solve_dubins_2d(a, b, r_turn)
            if sp is None:
                return None
            pts_2d.extend(sample_dubins_2d(a, sp, step_m=self.step_m)[1:])
        pts_2d.extend(
            _append_orbit_loop(entry_pose, center, r_orb, cw=cw, laps=1.5, step_m=self.step_m)
        )
        return _poses_to_trajectory(
            traj_id, pts_2d, alt0, alt_goal, start_time, v, platform, "dubins3d"
        )

    @staticmethod
    def _best_detour_side(start: Vec2, goal: Vec2, obs: WorldObject) -> int:
        dn, de = goal[0] - start[0], goal[1] - start[1]
        cross = dn * (obs.position_ned[1] - start[1]) - de * (obs.position_ned[0] - start[0])
        return -1 if cross >= 0 else 1

    @staticmethod
    def _detour_waypoint(
        start: Vec2,
        goal: Vec2,
        side: int,
        blockers: list[WorldObject],
        clearance_m: float,
    ) -> Pose2D | None:
        dn, de = goal[0] - start[0], goal[1] - start[1]
        dist = math.hypot(dn, de)
        if dist < _MIN_DETOUR_DIST_M:
            return None
        ux, uy = dn / dist, de / dist
        rx, ry = -uy, ux
        if blockers:
            obs = blockers[0]
            offset = obs.radius_m + clearance_m
            wn = obs.position_ned[0] + side * offset * rx
            we = obs.position_ned[1] + side * offset * ry
        else:
            offset = min(140.0, 0.25 * dist)
            wn = 0.5 * (start[0] + goal[0]) + side * offset * rx
            we = 0.5 * (start[1] + goal[1]) + side * offset * ry
        wh = math.atan2(de, dn)
        return (wn, we, wh)
