import itertools
import math
import time
from dataclasses import dataclass
from typing import Final

import casadi as ca
import numpy as np
from numpy.typing import NDArray

from uavlm.control.nmpc import _sample_reference_horizon
from uavlm.interfaces import (
    ControlCommand,
    ControlSequence,
    Header,
    PlatformLimits,
    Reference,
    VehicleState,
)

G: Final[float] = 9.81
_STATE_DIM: Final[int] = 4
_CONTROL_DIM: Final[int] = 2
_MIN_KIN_SPEED_MPS: Final[float] = 12.0
_MIN_COURSE_SPEED_MPS: Final[float] = 3.0
_MIN_OUTPUT_CMDS: Final[int] = 5


@dataclass(frozen=True, slots=True)
class KinematicMpcConfig:
    horizon: int = 10
    dt_mpc_s: float = 0.25
    out_dt_s: float = 0.1
    validity_s: float = 0.35
    bank_margin: float = 0.85
    gamma_margin: float = 0.60
    w_pos: float = 0.25
    w_alt: float = 0.30
    w_psi: float = 4.0
    w_phi: float = 1.5
    w_gam: float = 4.0
    w_dphi: float = 10.0
    w_dgam: float = 18.0
    max_iter: int = 30


class KinematicMpcController:
    source: Final[str] = "M14-kmpc"

    def __init__(
        self,
        platform: PlatformLimits,
        config: KinematicMpcConfig | None = None,
    ) -> None:
        self.p = platform
        self.cfg = config if config is not None else KinematicMpcConfig()
        self._ids = itertools.count(1)
        self._ref_id: str | None = None
        self._idx = 0
        self._u_prev = np.zeros(_CONTROL_DIM, dtype=float)
        self._x_warm: NDArray[np.float64] | None = None
        self._u_warm: NDArray[np.float64] | None = None
        self._solver, self._lbx, self._ubx, self._lbg, self._ubg = self._build_nlp()

    def reset(self) -> None:
        self._ids = itertools.count(1)
        self._ref_id = None
        self._idx = 0
        self._u_prev = np.zeros(_CONTROL_DIM, dtype=float)
        self._x_warm = None
        self._u_warm = None

    def _build_nlp(
        self,
    ) -> tuple[
        ca.Function,
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        cfg = self.cfg
        p = self.p
        N = cfg.horizon
        dt = cfg.dt_mpc_s

        X = ca.SX.sym("X", _STATE_DIM, N + 1)
        U = ca.SX.sym("U", _CONTROL_DIM, N)
        P_x0 = ca.SX.sym("x0", _STATE_DIM)
        P_v = ca.SX.sym("v", 1)
        P_uprev = ca.SX.sym("uprev", _CONTROL_DIM)
        P_ref = ca.SX.sym("ref", _STATE_DIM, N)
        P = ca.vertcat(P_x0, P_v, P_uprev, ca.reshape(P_ref, _STATE_DIM * N, 1))

        g_list: list[ca.SX] = [X[:, 0] - P_x0]
        obj: ca.SX | float = 0.0
        for k in range(N):
            xk, uk = X[:, k], U[:, k]
            phi, gam = uk[0], uk[1]
            v = ca.fmax(P_v[0], _MIN_KIN_SPEED_MPS)
            dpsi = (G / v) * ca.tan(phi)
            psi_m = xk[3] + 0.5 * dt * dpsi
            x_next = ca.vertcat(
                xk[0] + dt * v * ca.cos(gam) * ca.cos(psi_m),
                xk[1] + dt * v * ca.cos(gam) * ca.sin(psi_m),
                xk[2] + dt * v * ca.sin(gam),
                xk[3] + dt * dpsi,
            )
            g_list.append(X[:, k + 1] - x_next)
            rn, re, ralt, rpsi = P_ref[0, k], P_ref[1, k], P_ref[2, k], P_ref[3, k]
            obj += (
                cfg.w_pos * ((X[0, k + 1] - rn) ** 2 + (X[1, k + 1] - re) ** 2)
                + cfg.w_alt * ((X[2, k + 1] - ralt) ** 2)
                + cfg.w_psi * (1.0 - ca.cos(X[3, k + 1] - rpsi))
                + cfg.w_phi * (phi**2)
                + cfg.w_gam * (gam**2)
            )
            u_p = P_uprev if k == 0 else U[:, k - 1]
            du = uk - u_p
            obj += cfg.w_dphi * (du[0] ** 2) + cfg.w_dgam * (du[1] ** 2)

        w = ca.vertcat(ca.reshape(X, _STATE_DIM * (N + 1), 1), ca.reshape(U, _CONTROL_DIM * N, 1))
        nlp = {"x": w, "p": P, "f": obj, "g": ca.vertcat(*g_list)}
        opts = {
            "ipopt.print_level": 0,
            "print_time": 0,
            "ipopt.sb": "yes",
            "ipopt.max_iter": cfg.max_iter,
            "ipopt.tol": 1e-3,
            "ipopt.acceptable_tol": 1e-2,
            "ipopt.warm_start_init_point": "yes",
            "ipopt.max_cpu_time": 0.05,
        }
        solver = ca.nlpsol("uavlm_kmpc", "ipopt", nlp, opts)

        phi_lim = cfg.bank_margin * p.bank_max_rad
        gam_hi = cfg.gamma_margin * p.climb_angle_max_rad
        gam_lo = -cfg.gamma_margin * p.descent_angle_max_rad
        alt_min = p.min_safe_altitude_m + 5.0

        lbx_x = np.tile(np.array([-1e5, -1e5, alt_min, -1e4]), N + 1)
        ubx_x = np.tile(np.array([1e5, 1e5, 5000.0, 1e4]), N + 1)
        lbx_x[:_STATE_DIM] = -1e5
        ubx_x[:_STATE_DIM] = 1e5
        lbx_u = np.tile(np.array([-phi_lim, gam_lo]), N)
        ubx_u = np.tile(np.array([phi_lim, gam_hi]), N)
        zeros = np.zeros(_STATE_DIM * (N + 1), dtype=float)
        return (
            solver,
            np.concatenate([lbx_x, lbx_u]),
            np.concatenate([ubx_x, ubx_u]),
            zeros,
            zeros.copy(),
        )

    def solve(
        self,
        reference: Reference,
        state: VehicleState,
        platform: PlatformLimits,
        now: float,
    ) -> ControlSequence:
        t0 = time.perf_counter()
        seq_n = next(self._ids)
        hdr = Header(
            msg_id=f"CQ-{seq_n:06d}",
            source=self.source,
            stamp=now,
            parent_ids=(reference.header.msg_id, state.header.msg_id),
        )
        traj = reference.trajectory
        cfg = self.cfg
        if not reference.accepted or traj is None:
            return ControlSequence(
                hdr,
                reference.ref_id,
                now,
                cfg.out_dt_s,
                (),
                "failed",
                time.perf_counter() - t0,
                now,
            )
        if reference.ref_id != self._ref_id:
            self._ref_id = reference.ref_id
            self._idx = 0

        N = cfg.horizon
        self._idx, ref_arr = _sample_reference_horizon(
            traj.positions_ned,
            traj.airspeeds_mps,
            state.position_ned,
            self._idx,
            N,
            cfg.dt_mpc_s,
            platform.v_cruise_mps,
        )
        vn, ve = state.velocity_ned[0], state.velocity_ned[1]
        vg = math.hypot(vn, ve)
        chi0 = math.atan2(ve, vn) if vg > _MIN_COURSE_SPEED_MPS else state.heading_rad
        x0 = np.array(
            [state.position_ned[0], state.position_ned[1], state.altitude_m, chi0],
            dtype=float,
        )
        v_now = max(platform.v_min_mps, min(platform.v_max_mps, state.airspeed_mps))
        v_kin = max(_MIN_KIN_SPEED_MPS, vg)

        if self._x_warm is None or self._u_warm is None:
            x_init = np.zeros((_STATE_DIM, N + 1), dtype=float)
            x_init[:, 0] = x0
            for k in range(N):
                x_init[:, k + 1] = ref_arr[k, :_STATE_DIM]
            u_init = np.tile(self._u_prev[:, None], (1, N))
        else:
            x_init = np.hstack([self._x_warm[:, 1:], self._x_warm[:, -1:]])
            x_init[:, 0] = x0
            u_init = np.hstack([self._u_warm[:, 1:], self._u_warm[:, -1:]])

        w0 = np.concatenate([x_init.reshape(-1, order="F"), u_init.reshape(-1, order="F")])
        p_vec = np.concatenate(
            [x0, np.array([v_kin]), self._u_prev, ref_arr[:, :_STATE_DIM].T.reshape(-1, order="F")]
        )

        try:
            sol = self._solver(
                x0=w0, lbx=self._lbx, ubx=self._ubx, lbg=self._lbg, ubg=self._ubg, p=p_vec
            )
            w_opt = np.asarray(sol["x"], dtype=float).ravel()
            if not np.all(np.isfinite(w_opt)):
                return ControlSequence(
                    hdr,
                    reference.ref_id,
                    now,
                    cfg.out_dt_s,
                    (),
                    "failed",
                    time.perf_counter() - t0,
                    now,
                )
        except (RuntimeError, ValueError):
            return ControlSequence(
                hdr,
                reference.ref_id,
                now,
                cfg.out_dt_s,
                (),
                "failed",
                time.perf_counter() - t0,
                now,
            )

        self._x_warm = w_opt[: _STATE_DIM * (N + 1)].reshape((_STATE_DIM, N + 1), order="F")
        u_sol = w_opt[_STATE_DIM * (N + 1) :].reshape((_CONTROL_DIM, N), order="F")
        self._u_warm = u_sol
        self._u_prev = u_sol[:, 0].copy()

        v_ref = float(ref_arr[0, 4])
        t_u = np.arange(N, dtype=float) * cfg.dt_mpc_s
        n_out = max(_MIN_OUTPUT_CMDS, round(cfg.validity_s / cfg.out_dt_s) + 2)
        t_out = np.arange(n_out, dtype=float) * cfg.out_dt_s
        phi_out = np.interp(t_out, t_u, u_sol[0])
        gam_out = np.interp(t_out, t_u, u_sol[1])

        phi_lim = cfg.bank_margin * platform.bank_max_rad
        cmds = tuple(
            ControlCommand(
                roll_rad=float(max(-phi_lim, min(phi_lim, phi_out[k]))),
                pitch_rad=float(platform.nominal_trim_pitch_rad + gam_out[k]),
                throttle=float(
                    max(
                        0.0,
                        min(
                            1.0,
                            platform.nominal_trim_throttle
                            + 0.04 * (v_ref - v_now)
                            + 1.2 * gam_out[k],
                        ),
                    )
                ),
            )
            for k in range(n_out)
        )
        return ControlSequence(
            header=hdr,
            ref_id=reference.ref_id,
            start_time=now,
            dt=cfg.out_dt_s,
            commands=cmds,
            solver_status="ok",
            solve_time_s=time.perf_counter() - t0,
            valid_until=now + cfg.validity_s,
        )
