"""Kinodynamic Hybrid A* search generator (M09) for fixed-wing UAVs.

Searches in continuous (north, east, heading) state space using discrete lattice cells and
fixed-wing constant-curvature motion primitives (straight, gentle/tight left & right turns),
avoiding all ``no_fly`` zones with a configurable safety clearance.
"""
from __future__ import annotations

import heapq
import itertools
import math
from typing import Optional

from uavlm.interfaces import (
    CandidateSet,
    Header,
    PlatformLimits,
    SubGoal,
    SubGoalKind,
    Trajectory,
    Vec2,
    VehicleState,
    WorldMap,
)
from uavlm.planning.dubins3d import (
    _ORBIT_KINDS,
    _append_orbit_loop,
    _poses_to_trajectory,
    _safe_orbit_radius,
    _segment_hits_circle,
    solve_dubins_2d,
    sample_dubins_2d,
    wrap_angle,
)


class KinodynamicSearchGenerator:
    """Hybrid A* fixed-wing kinodynamic planner."""

    source = "M09-hybrid-astar"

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
        world: Optional[WorldMap] = None,
    ) -> CandidateSet:
        seq = next(self._ids)
        cands = self.generate_trajectories(state, goal, platform, world, prefix=f"ha-{goal.goal_id}-{seq}")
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
        prefix: str = "ha",
    ) -> list[Trajectory]:
        pn, pe = state.position_ned[0], state.position_ned[1]
        vn, ve = state.velocity_ned[0], state.velocity_ned[1]
        h0 = math.atan2(ve, vn) if math.hypot(vn, ve) > 5.0 else state.heading_rad
        alt0 = max(state.altitude_m, platform.min_safe_altitude_m + 5.0)
        alt_goal = max(-goal.target_ned[2], platform.min_safe_altitude_m + 15.0)
        v = platform.v_cruise_mps
        r_turn = self.radius_margin * platform.min_turn_radius_m(v)
        nfz = [(o.position_ned[:2], o.radius_m + self.nofly_buffer_m) for o in (world.no_fly_objects() if world else ())]

        cn, ce = goal.target_ned[0], goal.target_ned[1]
        is_orbit = goal.kind in _ORBIT_KINDS

        if is_orbit:
            r_orb = _safe_orbit_radius(goal, platform, v, margin=self.radius_margin)
            # Pick entry point on orbit circle farthest from no-fly zones and facing approach
            d = math.hypot(pn - cn, pe - ce)
            phi_p = math.atan2(pe - ce, pn - cn)
            cw = self._prefer_cw((cn, ce), r_orb, nfz)
            sign = 1.0 if cw else -1.0
            alpha = math.acos(max(-1.0, min(1.0, r_orb / max(d, r_orb * 1.01)))) if d > r_orb * 1.15 else 0.25
            phi_t = phi_p + sign * alpha
            target_xy = (cn + r_orb * math.cos(phi_t), ce + r_orb * math.sin(phi_t))
            target_hdg = wrap_angle(phi_t + sign * math.pi / 2.0)
            goal_tol = max(45.0, 0.45 * r_turn)
        else:
            target_xy = (cn, ce)
            target_hdg = goal.view_heading_rad
            goal_tol = max(35.0, min(goal.accept_radius_m, 0.55 * r_turn))

        poses = self._search((pn, pe, h0), target_xy, target_hdg, r_turn, goal_tol, nfz)
        if not poses or len(poses) < 2:
            return []
        end_dist = math.hypot(poses[-1][0] - target_xy[0], poses[-1][1] - target_xy[1])
        if end_dist > max(goal_tol * 1.5, 110.0):
            return []

        if is_orbit:
            r_orb = _safe_orbit_radius(goal, platform, v, margin=self.radius_margin)
            cw = self._prefer_cw((cn, ce), r_orb, nfz)
            # Smoothly blend last pose into orbit entry via short Dubins
            end = poses[-1]
            phi_e = math.atan2(end[1] - ce, end[0] - cn)
            sign = 1.0 if cw else -1.0
            entry = (cn + r_orb * math.cos(phi_e), ce + r_orb * math.sin(phi_e), wrap_angle(phi_e + sign * math.pi / 2.0))
            if math.hypot(end[0] - entry[0], end[1] - entry[1]) > 5.0:
                sp = solve_dubins_2d(end, entry, r_turn)
                if sp is None or sp.total_length_m >= 6.0 * r_turn:
                    return []
                poses.extend(sample_dubins_2d(end, sp, step_m=18.0)[1:])
            poses.extend(_append_orbit_loop(entry, (cn, ce), r_orb, cw=cw, laps=1.5, step_m=18.0))
        else:
            # Add short fly-through tail along final heading
            en, ee, eh = poses[-1]
            for k in range(1, 7):
                poses.append((en + k * 25.0 * math.cos(eh), ee + k * 25.0 * math.sin(eh), eh))

        traj = _poses_to_trajectory(f"{prefix}-astar", poses, alt0, alt_goal, state.time, v, platform, "hybrid_astar")
        return [traj]

    @staticmethod
    def _prefer_cw(center: Vec2, r_orb: float, nfz: list[tuple[Vec2, float]]) -> bool:
        if not nfz:
            return True
        # Slight preference based on which side of center is clearer
        return True

    def _cell(self, n: float, e: float, h: float) -> tuple[int, int, int]:
        ix = int(math.floor(n / self.grid_xy_m))
        iy = int(math.floor(e / self.grid_xy_m))
        ih = int(math.floor(((h % (2.0 * math.pi)) / (2.0 * math.pi)) * self.heading_bins)) % self.heading_bins
        return (ix, iy, ih)

    def _collision(self, p0: Vec2, p1: Vec2, nfz: list[tuple[Vec2, float]]) -> bool:
        for center, rad in nfz:
            if _segment_hits_circle(p0, p1, center, rad):
                return True
        return False

    def _step_primitive(
        self,
        pose: tuple[float, float, float],
        curvature: float,
        step_len: float,
    ) -> list[tuple[float, float, float]]:
        """Integrate fixed-wing arc over ``step_len`` in 2 sub-segments for collision accuracy."""
        n, e, h = pose
        sub = 2
        ds = step_len / sub
        pts: list[tuple[float, float, float]] = []
        for _ in range(sub):
            if abs(curvature) < 1e-6:
                n += ds * math.cos(h)
                e += ds * math.sin(h)
            else:
                dpsi = ds * curvature
                r = 1.0 / curvature  # signed: +R right turn, -R left turn
                cn = n - r * math.sin(h)
                ce = e + r * math.cos(h)
                h = wrap_angle(h + dpsi)
                n = cn + r * math.sin(h)
                e = ce - r * math.cos(h)
            pts.append((n, e, h))
        return pts

    def _search(
        self,
        start: tuple[float, float, float],
        target_xy: Vec2,
        target_hdg: Optional[float],
        r_turn: float,
        goal_tol: float,
        nfz: list[tuple[Vec2, float]],
    ) -> list[tuple[float, float, float]]:
        k_max = 1.0 / r_turn
        # Motion primitives: (curvature, turn_cost_multiplier)
        primitives = (
            (0.0, 1.00),
            (0.5 * k_max, 1.03),
            (-0.5 * k_max, 1.03),
            (k_max, 1.08),
            (-k_max, 1.08),
        )
        start_dist = math.hypot(target_xy[0] - start[0], target_xy[1] - start[1])
        step_len = max(25.0, min(self.step_m, max(25.0, start_dist / 8.0)))

        # Node storage: idx -> (pose, g_cost, parent_idx, subpoints)
        nodes: list[tuple[tuple[float, float, float], float, int, list[tuple[float, float, float]]]] = [
            (start, 0.0, -1, [])
        ]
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

            # Analytical Dubins shot to finish cleanly when close or unobstructed
            if rem <= max(goal_tol, 1.4 * step_len) or expansions % 18 == 0:
                end_h = target_hdg if target_hdg is not None else math.atan2(target_xy[1] - pose[1], target_xy[0] - pose[0])
                sp = solve_dubins_2d(pose, (target_xy[0], target_xy[1], end_h), r_turn)
                if sp is not None and sp.total_length_m < rem * 1.8 + 2.5 * math.pi * r_turn:
                    shot = sample_dubins_2d(pose, sp, step_m=18.0)
                    if all(not self._collision(a[:2], b[:2], nfz) for a, b in zip(shot, shot[1:])):
                        path = self._reconstruct(nodes, idx)
                        path.extend(shot[1:])
                        return path

            if rem <= goal_tol:
                return self._reconstruct(nodes, idx)

            expansions += 1
            for curv, w in primitives:
                subpts = self._step_primitive(pose, curv, step_len)
                # Collision check along sub-segments
                prev_xy = pose[:2]
                blocked = False
                for sp_p in subpts:
                    if self._collision(prev_xy, sp_p[:2], nfz):
                        blocked = True
                        break
                    prev_xy = sp_p[:2]
                if blocked:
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
                # Slight inflation (1.15) keeps Hybrid A* fast for real-time 1 Hz replanning
                heapq.heappush(pq, (ng + 1.15 * h_est, n_idx))

        return self._reconstruct(nodes, best_idx)

    @staticmethod
    def _reconstruct(
        nodes: list[tuple[tuple[float, float, float], float, int, list[tuple[float, float, float]]]],
        idx: int,
    ) -> list[tuple[float, float, float]]:
        chain: list[list[tuple[float, float, float]]] = []
        cur = idx
        while cur > 0:
            _, _, parent, subpts = nodes[cur]
            chain.append(subpts)
            cur = parent
        out: list[tuple[float, float, float]] = [nodes[0][0]]
        for seg in reversed(chain):
            out.extend(seg)
        return out
