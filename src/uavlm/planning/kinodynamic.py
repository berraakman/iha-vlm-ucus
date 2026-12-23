import heapq
import itertools
import math
from itertools import pairwise
from typing import Final

from uavlm.interfaces import (
    CandidateSet,
    Header,
    PlatformLimits,
    SubGoal,
    Trajectory,
    Vec2,
    VehicleState,
    WorldMap,
)
from uavlm.planning.dubins3d import (
    _ORBIT_KINDS,
    Pose2D,
    _append_orbit_loop,
    _poses_to_trajectory,
    _safe_orbit_radius,
    _segment_hits_circle,
    sample_dubins_2d,
    solve_dubins_2d,
    wrap_angle,
)

type _SearchNode = tuple[Pose2D, float, int, list[Pose2D]]

_MIN_COURSE_SPEED_MPS: Final[float] = 5.0
_MIN_POSE_COUNT: Final[int] = 2
_MIN_ENTRY_BLEND_M: Final[float] = 5.0
_MIN_GOAL_END_DIST_M: Final[float] = 110.0
_CURV_EPS: Final[float] = 1e-6
_DUBINS_SHOT_MOD: Final[int] = 18
_SUBSTEPS: Final[int] = 2
_TAIL_STEPS: Final[int] = 6
_TAIL_STEP_M: Final[float] = 25.0


class KinodynamicSearchGenerator:
    source: Final[str] = "M09-hybrid-astar"

    def __init__(
        self,
        *,
        radius_margin: float = 1.22,
        step_m: float = 40.0,
        grid_xy_m: float = 35.0,
        heading_bins: int = 16,
        max_expansions: int = 900,
        nofly_buffer_m: float = 28.0,
    ) -> None:
        self.radius_margin = radius_margin
        self.step_m = step_m
        self.grid_xy_m = grid_xy_m
        self.heading_bins = heading_bins
        self.max_expansions = max_expansions
        self.nofly_buffer_m = nofly_buffer_m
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
            state, goal, platform, world, prefix=f"ha-{goal.goal_id}-{seq}"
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
        prefix: str = "ha",
    ) -> list[Trajectory]:
        pn, pe = state.position_ned[0], state.position_ned[1]
        vn, ve = state.velocity_ned[0], state.velocity_ned[1]
        h0 = math.atan2(ve, vn) if math.hypot(vn, ve) > _MIN_COURSE_SPEED_MPS else state.heading_rad
        alt0 = max(state.altitude_m, platform.min_safe_altitude_m + 5.0)
        alt_goal = max(-goal.target_ned[2], platform.min_safe_altitude_m + 15.0)
        v = platform.v_cruise_mps
        r_turn = self.radius_margin * platform.min_turn_radius_m(v)
        nfz = [
            (o.position_ned[:2], o.radius_m + self.nofly_buffer_m)
            for o in (world.no_fly_objects() if world else ())
        ]

        cn, ce = goal.target_ned[0], goal.target_ned[1]
        is_orbit = goal.kind in _ORBIT_KINDS

        if is_orbit:
            r_orb = _safe_orbit_radius(goal, platform, v, margin=self.radius_margin)
            d = math.hypot(pn - cn, pe - ce)
            phi_p = math.atan2(pe - ce, pn - cn)
            alpha = (
                math.acos(max(-1.0, min(1.0, r_orb / max(d, r_orb * 1.01))))
                if d > r_orb * 1.15
                else 0.25
            )
            phi_t = phi_p + alpha
            target_xy = (cn + r_orb * math.cos(phi_t), ce + r_orb * math.sin(phi_t))
            target_hdg: float | None = wrap_angle(phi_t + math.pi / 2.0)
            goal_tol = max(45.0, 0.45 * r_turn)
        else:
            target_xy = (cn, ce)
            target_hdg = goal.view_heading_rad
            goal_tol = max(35.0, min(goal.accept_radius_m, 0.55 * r_turn))

        poses = self._search((pn, pe, h0), target_xy, target_hdg, r_turn, goal_tol, nfz)
        if len(poses) < _MIN_POSE_COUNT:
            return []
        end_dist = math.hypot(poses[-1][0] - target_xy[0], poses[-1][1] - target_xy[1])
        if end_dist > max(goal_tol * 1.5, _MIN_GOAL_END_DIST_M):
            return []

        if is_orbit:
            r_orb = _safe_orbit_radius(goal, platform, v, margin=self.radius_margin)
            end = poses[-1]
            phi_e = math.atan2(end[1] - ce, end[0] - cn)
            entry = (
                cn + r_orb * math.cos(phi_e),
                ce + r_orb * math.sin(phi_e),
                wrap_angle(phi_e + math.pi / 2.0),
            )
            if math.hypot(end[0] - entry[0], end[1] - entry[1]) > _MIN_ENTRY_BLEND_M:
                sp = solve_dubins_2d(end, entry, r_turn)
                if sp is None or sp.total_length_m >= 6.0 * r_turn:
                    return []
                poses.extend(sample_dubins_2d(end, sp, step_m=18.0)[1:])
            poses.extend(_append_orbit_loop(entry, (cn, ce), r_orb, cw=True, laps=1.5, step_m=18.0))
        else:
            en, ee, eh = poses[-1]
            for k in range(1, _TAIL_STEPS + 1):
                poses.append(
                    (en + k * _TAIL_STEP_M * math.cos(eh), ee + k * _TAIL_STEP_M * math.sin(eh), eh)
                )

        traj = _poses_to_trajectory(
            f"{prefix}-astar", poses, alt0, alt_goal, state.time, v, platform, "hybrid_astar"
        )
        return [traj]

    def _cell(self, n: float, e: float, h: float) -> tuple[int, int, int]:
        ix = math.floor(n / self.grid_xy_m)
        iy = math.floor(e / self.grid_xy_m)
        ih = math.floor(((h % (2.0 * math.pi)) / (2.0 * math.pi)) * self.heading_bins) % (
            self.heading_bins
        )
        return (ix, iy, ih)

    @staticmethod
    def _collision(p0: Vec2, p1: Vec2, nfz: list[tuple[Vec2, float]]) -> bool:
        return any(_segment_hits_circle(p0, p1, center, rad) for center, rad in nfz)

    @staticmethod
    def _step_primitive(pose: Pose2D, curvature: float, step_len: float) -> list[Pose2D]:
        n, e, h = pose
        ds = step_len / _SUBSTEPS
        pts: list[Pose2D] = []
        for _ in range(_SUBSTEPS):
            if abs(curvature) < _CURV_EPS:
                n += ds * math.cos(h)
                e += ds * math.sin(h)
            else:
                dpsi = ds * curvature
                r = 1.0 / curvature
                cn = n - r * math.sin(h)
                ce = e + r * math.cos(h)
                h = wrap_angle(h + dpsi)
                n = cn + r * math.sin(h)
                e = ce - r * math.cos(h)
            pts.append((n, e, h))
        return pts

    def _try_dubins_shot(
        self,
        pose: Pose2D,
        target_xy: Vec2,
        target_hdg: float | None,
        r_turn: float,
        rem: float,
        nfz: list[tuple[Vec2, float]],
    ) -> list[Pose2D] | None:
        end_h = (
            target_hdg
            if target_hdg is not None
            else math.atan2(target_xy[1] - pose[1], target_xy[0] - pose[0])
        )
        sp = solve_dubins_2d(pose, (target_xy[0], target_xy[1], end_h), r_turn)
        if sp is None or sp.total_length_m >= rem * 1.8 + 2.5 * math.pi * r_turn:
            return None
        shot = sample_dubins_2d(pose, sp, step_m=18.0)
        if all(not self._collision(a[:2], b[:2], nfz) for a, b in pairwise(shot)):
            return shot
        return None

    def _search(
        self,
        start: Pose2D,
        target_xy: Vec2,
        target_hdg: float | None,
        r_turn: float,
        goal_tol: float,
        nfz: list[tuple[Vec2, float]],
    ) -> list[Pose2D]:
        k_max = 1.0 / r_turn
        primitives = (
            (0.0, 1.00),
            (0.5 * k_max, 1.03),
            (-0.5 * k_max, 1.03),
            (k_max, 1.08),
            (-k_max, 1.08),
        )
        start_dist = math.hypot(target_xy[0] - start[0], target_xy[1] - start[1])
        step_len = max(25.0, min(self.step_m, max(25.0, start_dist / 8.0)))

        nodes: list[_SearchNode] = [(start, 0.0, -1, [])]
        best_g: dict[tuple[int, int, int], float] = {self._cell(*start): 0.0}
        pq: list[tuple[float, int]] = [(start_dist, 0)]

        best_idx = 0
        best_rem = start_dist
        expansions = 0

        while pq and expansions < self.max_expansions:
            _, idx = heapq.heappop(pq)
            pose, g_cost, _, _ = nodes[idx]
            rem = math.hypot(target_xy[0] - pose[0], target_xy[1] - pose[1])
            if rem < best_rem:
                best_rem = rem
                best_idx = idx

            if rem <= max(goal_tol, 1.4 * step_len) or expansions % _DUBINS_SHOT_MOD == 0:
                shot = self._try_dubins_shot(pose, target_xy, target_hdg, r_turn, rem, nfz)
                if shot is not None:
                    path = self._reconstruct(nodes, idx)
                    path.extend(shot[1:])
                    return path

            if rem <= goal_tol:
                return self._reconstruct(nodes, idx)

            expansions += 1
            for curv, w in primitives:
                subpts = self._step_primitive(pose, curv, step_len)
                if self._subpts_blocked(pose[:2], subpts, nfz):
                    continue
                nxt = subpts[-1]
                ng = g_cost + step_len * w
                cell = self._cell(*nxt)
                if ng >= best_g.get(cell, float("inf")) - 1e-3:
                    continue
                best_g[cell] = ng
                n_idx = len(nodes)
                nodes.append((nxt, ng, idx, subpts))
                h_est = math.hypot(target_xy[0] - nxt[0], target_xy[1] - nxt[1])
                heapq.heappush(pq, (ng + 1.15 * h_est, n_idx))

        return self._reconstruct(nodes, best_idx)

    def _subpts_blocked(
        self,
        start_xy: Vec2,
        subpts: list[Pose2D],
        nfz: list[tuple[Vec2, float]],
    ) -> bool:
        prev_xy = start_xy
        for sp_p in subpts:
            if self._collision(prev_xy, sp_p[:2], nfz):
                return True
            prev_xy = sp_p[:2]
        return False

    @staticmethod
    def _reconstruct(nodes: list[_SearchNode], idx: int) -> list[Pose2D]:
        chain: list[list[Pose2D]] = []
        cur = idx
        while cur > 0:
            _, _, parent, subpts = nodes[cur]
            chain.append(subpts)
            cur = parent
        out: list[Pose2D] = [nodes[0][0]]
        for seg in reversed(chain):
            out.extend(seg)
        return out
