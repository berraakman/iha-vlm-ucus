"""3D Dubins trajectory generator (CSC/CCC + helical altitude change + no-fly detours).

Produces dynamically feasible fixed-wing candidate trajectories respecting minimum turning
radius R_min = V^2 / (g * tan(bank_max)), climb/descent angle limits, and minimum safe altitude.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Optional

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

_ORBIT_KINDS = (SubGoalKind.OBSERVE, SubGoalKind.ORBIT, SubGoalKind.SURVEY, SubGoalKind.LOITER)


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def mod2pi(a: float) -> float:
    return a % (2.0 * math.pi)


@dataclass(frozen=True)
class DubinsSegment:
    kind: str  # "L", "R", "S"
    length: float  # metres


@dataclass(frozen=True)
class DubinsPath2D:
    word: str  # e.g. "LSL", "RSR", "LSR", "RSL", "RLR", "LRL"
    segments: tuple[DubinsSegment, DubinsSegment, DubinsSegment]
    radius_m: float
    total_length_m: float


def solve_dubins_2d(
    start: tuple[float, float, float],
    goal: tuple[float, float, float],
    radius_m: float,
) -> Optional[DubinsPath2D]:
    """Analytical shortest 2D Dubins path (CSC + CCC) in NED (north, east, heading_rad).

    NED heading convention: psi=0 is North (+N), psi=+pi/2 is East (+E).
    Therefore a right turn increases psi (+dpsi/ds = +1/R) and a left turn decreases psi (-1/R).
    """
    if radius_m <= 0.0:
        return None
    n0, e0, h0 = start
    n1, e1, h1 = goal
    dn, de = n1 - n0, e1 - e0
    dist = math.hypot(dn, de)
    d = dist / radius_m
    if d < 1e-6 and abs(wrap_angle(h1 - h0)) < 1e-4:
        return DubinsPath2D("LSL", (DubinsSegment("L", 0.0), DubinsSegment("S", 0.0), DubinsSegment("L", 0.0)), radius_m, 0.0)

    # Convert NED (clockwise psi) to standard CCW math frame: theta_ccw = -psi
    # In CCW frame: L increases theta, R decreases theta.
    # Here we rotate frame so start->goal lies along +x of CCW frame.
    # Vector in CCW (x=N, y=-E): dx = dn, dy = -de
    theta = math.atan2(-de, dn)
    alpha = mod2pi(-h0 - theta)
    beta = mod2pi(-h1 - theta)

    ca, sa = math.cos(alpha), math.sin(alpha)
    cb, sb = math.cos(beta), math.sin(beta)
    c_ab = math.cos(alpha - beta)

    candidates: list[tuple[str, float, float, float]] = []

    # LSL
    tmp0 = d + sa - sb
    p2 = 2.0 + d * d - 2.0 * c_ab + 2.0 * d * (sa - sb)
    if p2 >= 0.0:
        tmp1 = math.atan2(cb - ca, tmp0)
        t = mod2pi(-alpha + tmp1)
        p = math.sqrt(p2)
        q = mod2pi(beta - tmp1)
        candidates.append(("LSL", t, p, q))

    # RSR
    tmp0 = d - sa + sb
    p2 = 2.0 + d * d - 2.0 * c_ab + 2.0 * d * (sb - sa)
    if p2 >= 0.0:
        tmp1 = math.atan2(ca - cb, tmp0)
        t = mod2pi(alpha - tmp1)
        p = math.sqrt(p2)
        q = mod2pi(-beta + tmp1)
        candidates.append(("RSR", t, p, q))

    # LSR
    p2 = -2.0 + d * d + 2.0 * c_ab + 2.0 * d * (sa + sb)
    if p2 >= 0.0:
        p = math.sqrt(p2)
        tmp2 = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2.0, p)
        t = mod2pi(-alpha + tmp2)
        q = mod2pi(-mod2pi(beta) + tmp2)
        candidates.append(("LSR", t, p, q))

    # RSL
    p2 = d * d - 2.0 + 2.0 * c_ab - 2.0 * d * (sa + sb)
    if p2 >= 0.0:
        p = math.sqrt(p2)
        tmp2 = math.atan2(ca + cb, d - sa - sb) - math.atan2(2.0, p)
        t = mod2pi(alpha - tmp2)
        q = mod2pi(beta - tmp2)
        candidates.append(("RSL", t, p, q))

    # RLR (CCC)
    tmp_rlr = (6.0 - d * d + 2.0 * c_ab + 2.0 * d * (sa - sb)) / 8.0
    if abs(tmp_rlr) <= 1.0:
        p = mod2pi(2.0 * math.pi - math.acos(tmp_rlr))
        t = mod2pi(alpha - math.atan2(ca - cb, d - sa + sb) + p / 2.0)
        q = mod2pi(alpha - beta - t + p)
        candidates.append(("RLR", t, p, q))

    # LRL (CCC)
    tmp_lrl = (6.0 - d * d + 2.0 * c_ab + 2.0 * d * (sb - sa)) / 8.0
    if abs(tmp_lrl) <= 1.0:
        p = mod2pi(2.0 * math.pi - math.acos(tmp_lrl))
        t = mod2pi(-alpha - math.atan2(ca - cb, d + sa - sb) + p / 2.0)
        q = mod2pi(mod2pi(beta) - alpha - t + p)
        candidates.append(("LRL", t, p, q))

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
    start: tuple[float, float, float],
    path: DubinsPath2D,
    step_m: float = 15.0,
) -> list[tuple[float, float, float]]:
    """Sample a 2D DubinsPath2D into (north, east, heading_rad) waypoints."""
    n, e, h = start
    pts: list[tuple[float, float, float]] = [(n, e, h)]
    r = path.radius_m
    for seg in path.segments:
        if seg.length <= 1e-6:
            continue
        k = max(1, int(math.ceil(seg.length / step_m)))
        ds = seg.length / k
        for _ in range(k):
            if seg.kind == "S":
                n += ds * math.cos(h)
                e += ds * math.sin(h)
            elif seg.kind == "R":
                # NED right turn: heading increases
                dpsi = ds / r
                cn = n - r * math.sin(h)
                ce = e + r * math.cos(h)
                h = wrap_angle(h + dpsi)
                n = cn + r * math.sin(h)
                e = ce - r * math.cos(h)
            else:  # "L": NED left turn: heading decreases
                dpsi = -ds / r
                cn = n + r * math.sin(h)
                ce = e - r * math.cos(h)
                h = wrap_angle(h + dpsi)
                n = cn - r * math.sin(h)
                e = ce + r * math.cos(h)
            pts.append((n, e, h))
    return pts


def _add_helix(
    pose: tuple[float, float, float],
    radius_m: float,
    turn_dir: str,
    n_turns: int,
    step_m: float = 15.0,
) -> list[tuple[float, float, float]]:
    """Append ``n_turns`` full circles starting and ending at ``pose`` for helical altitude change."""
    if n_turns <= 0:
        return []
    n, e, h = pose
    circum = 2.0 * math.pi * radius_m
    steps_per_turn = max(16, int(math.ceil(circum / step_m)))
    total_steps = n_turns * steps_per_turn
    dpsi = (2.0 * math.pi / steps_per_turn) * (1.0 if turn_dir == "R" else -1.0)
    if turn_dir == "R":
        cn, ce = n - radius_m * math.sin(h), e + radius_m * math.cos(h)
    else:
        cn, ce = n + radius_m * math.sin(h), e - radius_m * math.cos(h)
    out: list[tuple[float, float, float]] = []
    for i in range(1, total_steps + 1):
        h_i = wrap_angle(h + i * dpsi)
        if turn_dir == "R":
            out.append((cn + radius_m * math.sin(h_i), ce - radius_m * math.cos(h_i), h_i))
        else:
            out.append((cn - radius_m * math.sin(h_i), ce + radius_m * math.cos(h_i), h_i))
    return out


def build_3d_dubins_trajectory(
    traj_id: str,
    waypoints_pose: list[tuple[float, float, float]],
    alt0_m: float,
    alt_goal_m: float,
    start_time: float,
    airspeed_mps: float,
    platform: PlatformLimits,
    turn_radius_m: float,
    step_m: float = 15.0,
    generator: str = "dubins3d",
) -> Trajectory:
    """Connect a sequence of 2D (n, e, psi) poses with 3D Dubins (CSC/CCC + helix if altitude requires)."""
    pts_2d: list[tuple[float, float, float]] = [waypoints_pose[0]]
    for a, b in zip(waypoints_pose, waypoints_pose[1:]):
        seg_path = solve_dubins_2d(a, b, turn_radius_m)
        if seg_path is None:
            continue
        sampled = sample_dubins_2d(a, seg_path, step_m=step_m)
        pts_2d.extend(sampled[1:])

    # Compute 2D path length
    arc = [0.0]
    for p0, p1 in zip(pts_2d, pts_2d[1:]):
        arc.append(arc[-1] + math.hypot(p1[0] - p0[0], p1[1] - p0[1]))
    total_len = arc[-1]

    # Helical extension if vertical change exceeds max climb/descent angle
    dh = alt_goal_m - alt0_m
    max_slope = math.tan(0.75 * (platform.climb_angle_max_rad if dh >= 0 else platform.descent_angle_max_rad))
    needed_len = abs(dh) / max(max_slope, 1e-4)
    if needed_len > total_len + 1.0 and total_len > 1.0:
        extra_turns = int(math.ceil((needed_len - total_len) / (2.0 * math.pi * turn_radius_m)))
        helix = _add_helix(pts_2d[0], turn_radius_m, "R", extra_turns, step_m=step_m)
        pts_2d = [pts_2d[0]] + helix + pts_2d[1:]
        arc = [0.0]
        for p0, p1 in zip(pts_2d, pts_2d[1:]):
            arc.append(arc[-1] + math.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        total_len = arc[-1]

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
    pts_2d: list[tuple[float, float, float]],
    alt0_m: float,
    alt_goal_m: float,
    start_time: float,
    airspeed_mps: float,
    platform: PlatformLimits,
    generator: str,
) -> Trajectory:
    # Filter degenerate zero-distance duplicates
    cleaned: list[tuple[float, float]] = [(pts_2d[0][0], pts_2d[0][1])]
    for p in pts_2d[1:]:
        if math.hypot(p[0] - cleaned[-1][0], p[1] - cleaned[-1][1]) > 0.25:
            cleaned.append((p[0], p[1]))
    if len(cleaned) < 2:
        h = pts_2d[0][2]
        cleaned.append((cleaned[0][0] + 20.0 * math.cos(h), cleaned[0][1] + 20.0 * math.sin(h)))

    dh = alt_goal_m - alt0_m
    slope = math.tan(0.65 * (platform.climb_angle_max_rad if dh >= 0.0 else platform.descent_angle_max_rad))
    min_alt = platform.min_safe_altitude_m + 10.0

    positions: list[Vec3] = []
    times: list[float] = []
    s = 0.0
    prev = cleaned[0]
    for p in cleaned:
        s += math.hypot(p[0] - prev[0], p[1] - prev[1])
        prev = p
        alt = alt0_m + math.copysign(min(abs(dh), s * slope), dh)
        alt = max(alt, min_alt)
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
    t = 0.0 if ll < 1e-9 else max(0.0, min(1.0, ((c[0] - a[0]) * dx + (c[1] - a[1]) * dy) / ll))
    px, py = a[0] + t * dx, a[1] + t * dy
    return math.hypot(px - c[0], py - c[1]) < radius


def _blocking_nofly(start: Vec2, goal: Vec2, world: Optional[WorldMap], buffer_m: float) -> list[WorldObject]:
    if world is None:
        return []
    hits = []
    for o in world.no_fly_objects():
        if _segment_hits_circle(start, goal, o.position_ned[:2], o.radius_m + buffer_m):
            hits.append(o)
    hits.sort(key=lambda o: math.hypot(o.position_ned[0] - start[0], o.position_ned[1] - start[1]))
    return hits


def _safe_orbit_radius(goal: SubGoal, platform: PlatformLimits, airspeed: float, margin: float = 1.2) -> float:
    r_min = platform.min_turn_radius_m(airspeed)
    # Keep orbit well inside accept_radius_m if physically feasible
    r_floor = margin * r_min
    r_target = min(0.75 * goal.accept_radius_m, 2.5 * r_min)
    return max(r_floor, r_target)


def _append_orbit_loop(
    entry_pose: tuple[float, float, float],
    center: Vec2,
    radius_m: float,
    cw: bool,
    laps: float = 1.5,
    step_m: float = 15.0,
) -> list[tuple[float, float, float]]:
    cn, ce = center
    phi0 = math.atan2(entry_pose[1] - ce, entry_pose[0] - cn)
    steps = max(24, int(math.ceil(2.0 * math.pi * laps * radius_m / step_m)))
    sign = 1.0 if cw else -1.0
    out: list[tuple[float, float, float]] = []
    for k in range(1, steps + 1):
        ph = phi0 + sign * 2.0 * math.pi * laps * k / steps
        hdg = wrap_angle(ph + sign * math.pi / 2.0)
        out.append((cn + radius_m * math.cos(ph), ce + radius_m * math.sin(ph), hdg))
    return out


class Dubins3DGenerator:
    """M09 candidate generator: analytical 3D Dubins (CSC/CCC + helix) with no-fly detours."""

    source = "M09-dubins3d"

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
        world: Optional[WorldMap] = None,
    ) -> CandidateSet:
        seq = next(self._ids)
        cands = self.generate_trajectories(state, goal, platform, world, prefix=f"d3d-{goal.goal_id}-{seq}")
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
        world: Optional[WorldMap] = None,
        prefix: str = "d3d",
    ) -> list[Trajectory]:
        pn, pe = state.position_ned[0], state.position_ned[1]
        alt0 = max(state.altitude_m, platform.min_safe_altitude_m + 5.0)
        alt_goal = max(-goal.target_ned[2], platform.min_safe_altitude_m + 15.0)
        vn, ve = state.velocity_ned[0], state.velocity_ned[1]
        h0 = math.atan2(ve, vn) if math.hypot(vn, ve) > 5.0 else state.heading_rad
        cn, ce = goal.target_ned[0], goal.target_ned[1]
        v_cruise = platform.v_cruise_mps
        r_turn = self.radius_margin * platform.min_turn_radius_m(v_cruise)

        out: list[Trajectory] = []
        is_orbit = goal.kind in _ORBIT_KINDS

        if is_orbit:
            r_orb = _safe_orbit_radius(goal, platform, v_cruise, margin=self.radius_margin)
            # Generate CW and CCW orbit entries + detour entries if no-fly blocks direct approach
            for cw, tag in ((True, "cw"), (False, "ccw")):
                t_cand = self._orbit_candidate(
                    f"{prefix}-{tag}", (pn, pe, h0), (cn, ce), r_orb, cw, alt0, alt_goal,
                    state.time, v_cruise, platform, r_turn, detour_side=0, world=world,
                )
                if t_cand is not None:
                    out.append(t_cand)
            # If a no-fly zone lies between aircraft and target, generate explicit left/right detour variants
            if _blocking_nofly((pn, pe), (cn, ce), world, self.nofly_buffer_m):
                for side, sname in ((-1, "left"), (1, "right")):
                    t_det = self._orbit_candidate(
                        f"{prefix}-det-{sname}", (pn, pe, h0), (cn, ce), r_orb, side > 0, alt0, alt_goal,
                        state.time, v_cruise, platform, r_turn, detour_side=side, world=world,
                    )
                    if t_det is not None:
                        out.append(t_det)
        else:
            hdg_direct = math.atan2(ce - pe, cn - pn) if math.hypot(cn - pn, ce - pe) > 1.0 else h0
            goal_hdg = goal.view_heading_rad if goal.view_heading_rad is not None else hdg_direct
            # 1) Direct 3D Dubins + fly-through extension
            ext_n = cn + 180.0 * math.cos(goal_hdg)
            ext_e = ce + 180.0 * math.sin(goal_hdg)
            out.append(
                build_3d_dubins_trajectory(
                    f"{prefix}-direct",
                    [(pn, pe, h0), (cn, ce, goal_hdg), (ext_n, ext_e, goal_hdg)],
                    alt0, alt_goal, state.time, v_cruise, platform, r_turn, self.step_m,
                )
            )
            # 2) Left and right detour candidates (around blocking no-fly or lateral offset)
            blockers = _blocking_nofly((pn, pe), (cn, ce), world, self.nofly_buffer_m)
            for side, sname in ((-1, "left"), (1, "right")):
                mid_pose = self._detour_waypoint((pn, pe), (cn, ce), side, blockers, self.nofly_buffer_m + 35.0)
                if mid_pose is not None:
                    end_hdg = math.atan2(ce - mid_pose[1], cn - mid_pose[0])
                    ex_n = cn + 180.0 * math.cos(end_hdg)
                    ex_e = ce + 180.0 * math.sin(end_hdg)
                    out.append(
                        build_3d_dubins_trajectory(
                            f"{prefix}-det-{sname}",
                            [(pn, pe, h0), mid_pose, (cn, ce, end_hdg), (ex_n, ex_e, end_hdg)],
                            alt0, alt_goal, state.time, v_cruise, platform, r_turn, self.step_m,
                        )
                    )
            # 3) Economy slower-speed variant (tighter turn radius, lower risk/energy)
            if self.include_speed_variants:
                v_slow = max(platform.v_min_mps + 2.5, 0.86 * v_cruise)
                r_slow = self.radius_margin * platform.min_turn_radius_m(v_slow)
                if blockers:
                    # Pick side that clears nearest blocker with larger margin
                    side = self._best_detour_side((pn, pe), (cn, ce), blockers[0], world)
                    mid_pose = self._detour_waypoint((pn, pe), (cn, ce), side, blockers, self.nofly_buffer_m + 45.0)
                    poses = [(pn, pe, h0), mid_pose, (cn, ce, goal_hdg), (ext_n, ext_e, goal_hdg)] if mid_pose else [(pn, pe, h0), (cn, ce, goal_hdg), (ext_n, ext_e, goal_hdg)]
                else:
                    poses = [(pn, pe, h0), (cn, ce, goal_hdg), (ext_n, ext_e, goal_hdg)]
                out.append(
                    build_3d_dubins_trajectory(
                        f"{prefix}-eco",
                        poses,
                        alt0, alt_goal, state.time, v_slow, platform, r_slow, self.step_m,
                    )
                )

        return out

    def _orbit_candidate(
        self,
        traj_id: str,
        start_pose: tuple[float, float, float],
        center: Vec2,
        r_orb: float,
        cw: bool,
        alt0: float,
        alt_goal: float,
        start_time: float,
        v: float,
        platform: PlatformLimits,
        r_turn: float,
        detour_side: int,
        world: Optional[WorldMap],
    ) -> Optional[Trajectory]:
        pn, pe, h0 = start_pose
        cn, ce = center
        d = math.hypot(pn - cn, pe - ce)
        phi_p = math.atan2(pe - ce, pn - cn)
        sign = 1.0 if cw else -1.0

        poses: list[tuple[float, float, float]] = [start_pose]
        if detour_side != 0:
            blockers = _blocking_nofly((pn, pe), (cn, ce), world, self.nofly_buffer_m)
            wp = self._detour_waypoint((pn, pe), (cn, ce), detour_side, blockers, self.nofly_buffer_m + 40.0)
            if wp is not None:
                poses.append(wp)
                pn_ref, pe_ref = wp[0], wp[1]
                d_ref = math.hypot(pn_ref - cn, pe_ref - ce)
                phi_ref = math.atan2(pe_ref - ce, pn_ref - cn)
            else:
                d_ref, phi_ref = d, phi_p
        else:
            d_ref, phi_ref = d, phi_p

        if d_ref <= r_orb * 1.15:
            phi_t = phi_ref + sign * 0.25
        else:
            # Tangent entry angle onto the orbit circle
            alpha = math.acos(max(-1.0, min(1.0, r_orb / d_ref)))
            phi_t = phi_ref + sign * alpha
        en = cn + r_orb * math.cos(phi_t)
        ee = ce + r_orb * math.sin(phi_t)
        eh = wrap_angle(phi_t + sign * math.pi / 2.0)
        entry_pose = (en, ee, eh)
        poses.append(entry_pose)

        # Sample approach Dubins
        pts_2d: list[tuple[float, float, float]] = [poses[0]]
        for a, b in zip(poses, poses[1:]):
            sp = solve_dubins_2d(a, b, r_turn)
            if sp is None:
                return None
            pts_2d.extend(sample_dubins_2d(a, sp, step_m=self.step_m)[1:])
        # Append smooth orbit loop
        pts_2d.extend(_append_orbit_loop(entry_pose, center, r_orb, cw=cw, laps=1.5, step_m=self.step_m))
        return _poses_to_trajectory(traj_id, pts_2d, alt0, alt_goal, start_time, v, platform, "dubins3d")

    @staticmethod
    def _best_detour_side(start: Vec2, goal: Vec2, obs: WorldObject, world: Optional[WorldMap]) -> int:
        # Pick side farther from obstacle center relative to start->goal line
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
    ) -> Optional[tuple[float, float, float]]:
        dn, de = goal[0] - start[0], goal[1] - start[1]
        dist = math.hypot(dn, de)
        if dist < 40.0:
            return None
        ux, uy = dn / dist, de / dist
        # Right perpendicular in NED (north, east): (-uy, ux)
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
