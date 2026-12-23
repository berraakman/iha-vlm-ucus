import itertools
import math
from typing import Final

import casadi as ca
import numpy as np
from numpy.typing import NDArray

from uavlm.interfaces import (
    CandidateSet,
    Header,
    PlatformLimits,
    SubGoal,
    Trajectory,
    Vec3,
    VehicleState,
    WorldMap,
)
from uavlm.planning.dubins3d import Dubins3DGenerator

G: Final[float] = 9.81
_MIN_OPT_HORIZON_S: Final[float] = 3.0
_MIN_TAIL_STEP_M: Final[float] = 1.0
_MIN_TAIL_EXTRA_S: Final[float] = 1.0


class CasadiTrajectoryOptimizer:
    source: Final[str] = "M09-opt"

    def __init__(
        self,
        *,
        horizon_steps: int = 16,
        horizon_s: float = 24.0,
        nofly_buffer_m: float = 22.0,
        max_iter: int = 45,
        bank_margin: float = 0.88,
    ) -> None:
        self.N = horizon_steps
        self.horizon_s = horizon_s
        self.nofly_buffer_m = nofly_buffer_m
        self.max_iter = max_iter
        self.bank_margin = bank_margin
        self._ids = itertools.count(1)

    def reset(self) -> None:
        self._ids = itertools.count(1)

    def _resample_seed(
        self,
        seed_traj: Trajectory,
        psi0: float,
    ) -> tuple[
        float,
        float,
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        seed_t = np.asarray(seed_traj.times, dtype=float)
        seed_p = np.asarray(seed_traj.positions_ned, dtype=float)
        seed_v = np.asarray(seed_traj.airspeeds_mps, dtype=float)

        dur = min(self.horizon_s, max(_MIN_OPT_HORIZON_S, float(seed_t[-1] - seed_t[0])))
        dt = dur / self.N
        t_end = float(seed_t[0]) + dur
        t_grid = np.linspace(float(seed_t[0]), t_end, self.N + 1)
        ref_n = np.interp(t_grid, seed_t, seed_p[:, 0])
        ref_e = np.interp(t_grid, seed_t, seed_p[:, 1])
        ref_alt = -np.interp(t_grid, seed_t, seed_p[:, 2])
        ref_v = np.interp(t_grid, seed_t, seed_v)

        dn = np.gradient(ref_n)
        de = np.gradient(ref_e)
        ref_psi = np.unwrap(np.arctan2(de, dn))
        ref_psi += 2.0 * math.pi * round((psi0 - ref_psi[0]) / (2.0 * math.pi))
        return dt, t_end, ref_n, ref_e, ref_alt, ref_v, ref_psi

    def _build_problem(
        self,
        dt: float,
        ref_n: NDArray[np.float64],
        ref_e: NDArray[np.float64],
        ref_alt: NDArray[np.float64],
        ref_v: NDArray[np.float64],
        ref_psi: NDArray[np.float64],
        state: VehicleState,
        platform: PlatformLimits,
        world: WorldMap | None,
    ) -> tuple[ca.Opti, ca.MX, ca.MX, ca.MX, ca.MX]:
        N = self.N
        v_min = platform.v_min_mps + 1.5
        v_max = platform.v_max_mps - 1.5
        v_c = platform.v_cruise_mps
        phi_max = self.bank_margin * platform.bank_max_rad
        gamma_max = 0.85 * platform.climb_angle_max_rad
        gamma_min = -0.85 * platform.descent_angle_max_rad
        min_alt = platform.min_safe_altitude_m + 10.0
        wn, we = state.wind_ned[0], state.wind_ned[1]

        opti = ca.Opti()
        n_var = opti.variable(N + 1)
        e_var = opti.variable(N + 1)
        h_var = opti.variable(N + 1)
        psi_var = opti.variable(N + 1)
        v_var = opti.variable(N + 1)
        phi_u = opti.variable(N)
        gam_u = opti.variable(N)
        acc_u = opti.variable(N)

        opti.subject_to(n_var[0] == state.position_ned[0])
        opti.subject_to(e_var[0] == state.position_ned[1])
        opti.subject_to(h_var[0] == max(state.altitude_m, min_alt))
        opti.subject_to(psi_var[0] == state.heading_rad)
        opti.subject_to(v_var[0] == max(v_min, min(v_max, state.airspeed_mps)))

        cost = ca.MX(0.0)
        nfz = world.no_fly_objects() if world is not None else ()
        for k in range(N):
            vk = v_var[k]
            psik = psi_var[k]
            cg = ca.cos(gam_u[k])
            sg = ca.sin(gam_u[k])
            dpsi = (G / vk) * ca.tan(phi_u[k])
            psi_mid = psik + 0.5 * dt * dpsi
            v_mid = vk + 0.5 * dt * acc_u[k]
            opti.subject_to(n_var[k + 1] == n_var[k] + dt * (v_mid * cg * ca.cos(psi_mid) + wn))
            opti.subject_to(e_var[k + 1] == e_var[k] + dt * (v_mid * cg * ca.sin(psi_mid) + we))
            opti.subject_to(h_var[k + 1] == h_var[k] + dt * (v_mid * sg))
            opti.subject_to(psi_var[k + 1] == psik + dt * dpsi)
            opti.subject_to(v_var[k + 1] == vk + dt * acc_u[k])

            opti.subject_to(opti.bounded(-phi_max, phi_u[k], phi_max))
            opti.subject_to(opti.bounded(gamma_min, gam_u[k], gamma_max))
            opti.subject_to(opti.bounded(-2.5, acc_u[k], 2.5))
            opti.subject_to(opti.bounded(v_min, v_var[k + 1], v_max))
            opti.subject_to(h_var[k + 1] >= min_alt)

            for o in nfz:
                on, oe = o.position_ned[0], o.position_ned[1]
                r_req = o.radius_m + self.nofly_buffer_m
                opti.subject_to((n_var[k + 1] - on) ** 2 + (e_var[k + 1] - oe) ** 2 >= r_req**2)

            cost = (
                cost
                + 1.0e-3 * ((n_var[k + 1] - ref_n[k + 1]) ** 2 + (e_var[k + 1] - ref_e[k + 1]) ** 2)
                + 2.0e-2 * (h_var[k + 1] - ref_alt[k + 1]) ** 2
                + 0.25 * (v_var[k + 1] - v_c) ** 2
                + 8.0 * phi_u[k] ** 2
                + 12.0 * gam_u[k] ** 2
                + 0.5 * acc_u[k] ** 2
            )
            if k > 0:
                cost = (
                    cost
                    + 20.0 * (phi_u[k] - phi_u[k - 1]) ** 2
                    + 15.0 * (gam_u[k] - gam_u[k - 1]) ** 2
                )

        cost = (
            cost
            + 2.0e-2 * ((n_var[N] - ref_n[N]) ** 2 + (e_var[N] - ref_e[N]) ** 2)
            + 5.0e-2 * (h_var[N] - ref_alt[N]) ** 2
            + 40.0 * (1.0 - ca.cos(psi_var[N] - ref_psi[N]))
        )
        opti.minimize(cost)

        opti.set_initial(n_var, ref_n)
        opti.set_initial(e_var, ref_e)
        opti.set_initial(h_var, np.maximum(ref_alt, min_alt))
        opti.set_initial(psi_var, ref_psi)
        opti.set_initial(v_var, np.clip(ref_v, v_min, v_max))
        opti.set_initial(phi_u, 0.0)
        opti.set_initial(gam_u, 0.0)
        opti.set_initial(acc_u, 0.0)
        return opti, n_var, e_var, h_var, v_var

    def _solve_nlp(
        self,
        opti: ca.Opti,
        n_var: ca.MX,
        e_var: ca.MX,
        h_var: ca.MX,
        v_var: ca.MX,
    ) -> (
        tuple[
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
        ]
        | None
    ):
        opts = {
            "ipopt.print_level": 0,
            "print_time": 0,
            "ipopt.sb": "yes",
            "ipopt.max_iter": self.max_iter,
            "ipopt.tol": 1e-3,
            "ipopt.acceptable_tol": 1e-2,
            "ipopt.acceptable_iter": 5,
            "ipopt.max_cpu_time": 0.12,
        }
        opti.solver("ipopt", opts)
        try:
            sol = opti.solve()
            ns = np.asarray(sol.value(n_var), dtype=float)
            es = np.asarray(sol.value(e_var), dtype=float)
            hs = np.asarray(sol.value(h_var), dtype=float)
            vs = np.asarray(sol.value(v_var), dtype=float)
        except (RuntimeError, ValueError):
            return None

        if not (
            np.all(np.isfinite(ns))
            and np.all(np.isfinite(es))
            and np.all(np.isfinite(hs))
            and np.all(np.isfinite(vs))
        ):
            return None
        return ns, es, hs, vs

    def optimize_seed(
        self,
        seed_traj: Trajectory,
        state: VehicleState,
        goal: SubGoal,
        platform: PlatformLimits,
        world: WorldMap | None = None,
        traj_id: str | None = None,
    ) -> Trajectory | None:
        tid = traj_id or f"opt-{goal.goal_id}-{next(self._ids)}"
        dt, t_end, ref_n, ref_e, ref_alt, ref_v, ref_psi = self._resample_seed(
            seed_traj, state.heading_rad
        )
        opti, n_var, e_var, h_var, v_var = self._build_problem(
            dt, ref_n, ref_e, ref_alt, ref_v, ref_psi, state, platform, world
        )
        solved = self._solve_nlp(opti, n_var, e_var, h_var, v_var)
        if solved is None:
            return None
        ns, es, hs, vs = solved

        positions: list[Vec3] = [
            (float(ns[i]), float(es[i]), float(-hs[i])) for i in range(self.N + 1)
        ]
        times = [float(state.time + i * dt) for i in range(self.N + 1)]
        speeds = [float(vs[i]) for i in range(self.N + 1)]
        v_min = platform.v_min_mps + 1.5

        if seed_traj.times[-1] > t_end + _MIN_TAIL_EXTRA_S:
            last_n, last_e = positions[-1][0], positions[-1][1]
            t_cur = times[-1]
            for tt, tp, tv in zip(
                seed_traj.times, seed_traj.positions_ned, seed_traj.airspeeds_mps, strict=True
            ):
                if tt <= t_end + 0.5:
                    continue
                dist = math.hypot(tp[0] - last_n, tp[1] - last_e)
                if dist < _MIN_TAIL_STEP_M:
                    continue
                t_cur += dist / max(tv, v_min)
                positions.append(tp)
                times.append(float(t_cur))
                speeds.append(float(tv))
                last_n, last_e = tp[0], tp[1]

        return Trajectory(
            traj_id=tid,
            generator="opt",
            times=tuple(times),
            positions_ned=tuple(positions),
            airspeeds_mps=tuple(speeds),
            parent_traj_id=seed_traj.traj_id,
        )

    def generate(
        self,
        state: VehicleState,
        goal: SubGoal,
        platform: PlatformLimits,
        world: WorldMap | None = None,
    ) -> CandidateSet:
        seq = next(self._ids)
        seed_set = Dubins3DGenerator().generate(state, goal, platform, world)
        out: list[Trajectory] = []
        if seed_set.candidates:
            opt = self.optimize_seed(
                seed_set.candidates[0],
                state,
                goal,
                platform,
                world,
                f"opt-{goal.goal_id}-{seq}",
            )
            if opt is not None:
                out.append(opt)
        return CandidateSet(
            header=Header(
                msg_id=f"CS-{seq:06d}",
                source=self.source,
                stamp=state.time,
                parent_ids=(state.header.msg_id,),
            ),
            goal_id=goal.goal_id,
            candidates=tuple(out),
        )
