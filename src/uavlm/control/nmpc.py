"""CasadiNmpcController (M14): reduced-order 3D fixed-wing NMPC built with a cached CasADi/IPOPT NLP.

State:   x = [pn, pe, alt, psi, Va, gamma]
Control: u = [bank_rad, gamma_cmd_rad, throttle]
Params:  initial state x0, EKF wind (wn, we), N reference samples (n, e, alt, psi, Va), u_prev

The symbolic NLP is compiled ONCE in ``__init__`` so each 10 Hz ``solve()`` runs in ~3-10 ms,
well inside the 100 ms fast loop budget, and always populates ``valid_until`` accurately.
"""
from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from uavlm.interfaces import (
    ControlCommand,
    ControlSequence,
    Header,
    PlatformLimits,
    Reference,
    VehicleState,
)

G = 9.81
RHO = 1.225

try:
    import casadi as ca  # type: ignore[import-untyped]
except ModuleNotFoundError:  # pragma: no cover
    ca = None


@dataclass(frozen=True)
class NmpcConfig:
    horizon: int = 12
    dt_mpc_s: float = 0.25  # 3.0 s lookahead
    out_dt_s: float = 0.1
    validity_s: float = 0.35
    bank_margin: float = 0.85
    gamma_margin: float = 0.60
    tau_gamma_s: float = 0.6
    # Reduced-order Aerosonde longitudinal drag parameters (matches configs/platform.yaml)
    wing_area_m2: float = 0.55
    cd0: float = 0.032
    cd_ind: float = 0.018
    # Tracking & smoothness weights
    w_pos: float = 0.18
    w_alt: float = 0.35
    w_psi: float = 12.0
    w_v: float = 2.5
    w_phi: float = 1.5
    w_gam: float = 4.0
    w_thr: float = 1.0
    w_dphi: float = 10.0
    w_dgam: float = 20.0
    w_dthr: float = 8.0
    max_iter: int = 35
    max_cpu_time_s: float = 0.06


def _sample_reference_horizon(
    pts: tuple[tuple[float, float, float], ...],
    speeds: tuple[float, float, float] | tuple[float, ...],
    pos_ned: tuple[float, float, float],
    start_idx: int,
    horizon: int,
    dt_mpc: float,
    v_default: float,
) -> tuple[int, np.ndarray]:
    """Project vehicle onto polyline from ``start_idx`` and sample ``horizon`` lookahead points.

    Returns ``(new_idx, ref_array)`` with shape ``(horizon, 5)``: ``[n, e, alt, psi, v_ref]``.
    """
    n_pts = len(pts)
    best_i = start_idx
    best_d = float("inf")
    best_t = 0.0
    pn, pe = pos_ned[0], pos_ned[1]
    for i in range(start_idx, min(n_pts - 1, start_idx + 80)):
        ax, ay = pts[i][0], pts[i][1]
        bx, by = pts[i + 1][0], pts[i + 1][1]
        dx, dy = bx - ax, by - ay
        ll = dx * dx + dy * dy
        t = 0.0 if ll < 1e-9 else max(0.0, min(1.0, ((pn - ax) * dx + (pe - ay) * dy) / ll))
        d = math.hypot(pn - (ax + t * dx), pe - (ay + t * dy))
        if d < best_d:
            best_d = d
            best_i = i
            best_t = t

    # Cumulative arc lengths starting from best_i
    seg_lens: list[float] = []
    for j in range(best_i, n_pts - 1):
        seg_lens.append(math.hypot(pts[j + 1][0] - pts[j][0], pts[j + 1][1] - pts[j][1]))
    s0 = best_t * (seg_lens[0] if seg_lens else 0.0)

    ref = np.zeros((horizon, 5), dtype=float)
    s_cur = s0
    j_cur = 0
    for k in range(horizon):
        v_k = float(speeds[min(best_i + j_cur, len(speeds) - 1)]) if speeds else v_default
        s_cur += max(v_k, 10.0) * dt_mpc
        # Advance along segments
        rem = s_cur
        jj = 0
        while jj < len(seg_lens) - 1 and rem > seg_lens[jj]:
            rem -= seg_lens[jj]
            jj += 1
        j_cur = jj
        idx = best_i + jj
        if idx < n_pts - 1 and seg_lens[jj] > 1e-6:
            frac = max(0.0, min(1.0, rem / seg_lens[jj]))
            a, b = pts[idx], pts[idx + 1]
            rn = a[0] + frac * (b[0] - a[0])
            re = a[1] + frac * (b[1] - a[1])
            ralt = -(a[2] + frac * (b[2] - a[2]))
            rpsi = math.atan2(b[1] - a[1], b[0] - a[0])
        else:
            last = pts[-1]
            prev = pts[-2]
            rpsi = math.atan2(last[1] - prev[1], last[0] - prev[0])
            extra = max(0.0, rem - (seg_lens[jj] if seg_lens else 0.0))
            rn = last[0] + extra * math.cos(rpsi)
            re = last[1] + extra * math.sin(rpsi)
            ralt = -last[2]
        ref[k] = (rn, re, ralt, rpsi, v_k)

    return best_i, ref


class CasadiNmpcController:
    """M14 nonlinear MPC for fixed-wing 3D trajectory tracking under wind & envelope constraints."""

    source = "M14-nmpc"

    def __init__(self, platform: PlatformLimits, config: NmpcConfig = NmpcConfig()) -> None:
        self.p = platform
        self.cfg = config
        self._ids = itertools.count(1)
        self._ref_id: Optional[str] = None
        self._idx = 0
        self._u_prev = np.array([0.0, 0.0, platform.nominal_trim_throttle], dtype=float)
        self._x_warm: Optional[np.ndarray] = None
        self._u_warm: Optional[np.ndarray] = None
        self._solver: Any = None
        self._lbg: Optional[np.ndarray] = None
        self._ubg: Optional[np.ndarray] = None
        self._lbx: Optional[np.ndarray] = None
        self._ubx: Optional[np.ndarray] = None
        self._build_nlp()

    def reset(self) -> None:
        self._ids = itertools.count(1)
        self._ref_id = None
        self._idx = 0
        self._u_prev = np.array([0.0, 0.0, self.p.nominal_trim_throttle], dtype=float)
        self._x_warm = None
        self._u_warm = None

    def _build_nlp(self) -> None:
        if ca is None:
            return
        cfg = self.cfg
        p = self.p
        N = cfg.horizon
        dt = cfg.dt_mpc_s

        nx, nu = 6, 3
        X = ca.SX.sym("X", nx, N + 1)  # [n, e, alt, psi, va, gamma]
        U = ca.SX.sym("U", nu, N)  # [bank, gamma_cmd, throttle]

        # Parameters: x0 (6), wind (2), u_prev (3), ref (5*N)
        P_x0 = ca.SX.sym("x0", nx)
        P_wind = ca.SX.sym("wind", 2)
        P_uprev = ca.SX.sym("uprev", nu)
        P_ref = ca.SX.sym("ref", 5, N)
        P = ca.vertcat(P_x0, P_wind, P_uprev, ca.reshape(P_ref, 5 * N, 1))

        def rhs(x: Any, u: Any) -> Any:
            _, _, _, psi, va, gam = x[0], x[1], x[2], x[3], x[4], x[5]
            phi, gam_cmd, thr = u[0], u[1], u[2]
            va_safe = ca.fmax(va, 10.0)
            cg = ca.cos(gam)
            sg = ca.sin(gam)
            dn = va * cg * ca.cos(psi) + P_wind[0]
            de = va * cg * ca.sin(psi) + P_wind[1]
            dh = va * sg
            dpsi = (G / va_safe) * ca.tan(phi)
            cphi = ca.fmax(ca.cos(phi), 0.45)
            thrust = p.prop_efficiency * p.motor_max_power_w * thr / va_safe
            drag = 0.5 * RHO * va * va * cfg.wing_area_m2 * (cfg.cd0 + cfg.cd_ind / (cphi * cphi))
            dva = (thrust - drag) / p.mass_kg - G * sg
            dgam = (gam_cmd - gam) / cfg.tau_gamma_s
            return ca.vertcat(dn, de, dh, dpsi, dva, dgam)

        g_list: list[Any] = [X[:, 0] - P_x0]
        obj = 0
        for k in range(N):
            xk, uk = X[:, k], U[:, k]
            # RK2 midpoint discretization
            k1 = rhs(xk, uk)
            k2 = rhs(xk + 0.5 * dt * k1, uk)
            x_next = xk + dt * k2
            g_list.append(X[:, k + 1] - x_next)

            rn, re, ralt, rpsi, rv = P_ref[0, k], P_ref[1, k], P_ref[2, k], P_ref[3, k], P_ref[4, k]
            # Ground-track course vector at k+1 (accounts for wind crab angle automatically)
            vn_g = X[4, k + 1] * ca.cos(X[5, k + 1]) * ca.cos(X[3, k + 1]) + P_wind[0]
            ve_g = X[4, k + 1] * ca.cos(X[5, k + 1]) * ca.sin(X[3, k + 1]) + P_wind[1]
            vg_n = ca.sqrt(vn_g * vn_g + ve_g * ve_g + 1e-3)
            course_align_err = 1.0 - (vn_g * ca.cos(rpsi) + ve_g * ca.sin(rpsi)) / vg_n
            term_scale = 2.0 if k == N - 1 else 1.0
            obj += term_scale * (
                cfg.w_pos * ((X[0, k + 1] - rn) ** 2 + (X[1, k + 1] - re) ** 2)
                + cfg.w_alt * ((X[2, k + 1] - ralt) ** 2)
                + cfg.w_psi * course_align_err
                + cfg.w_v * ((X[4, k + 1] - rv) ** 2)
            )
            obj += (
                cfg.w_phi * (uk[0] ** 2)
                + cfg.w_gam * (uk[1] ** 2)
                + cfg.w_thr * ((uk[2] - p.nominal_trim_throttle) ** 2)
            )
            u_prev = P_uprev if k == 0 else U[:, k - 1]
            du = uk - u_prev
            obj += cfg.w_dphi * (du[0] ** 2) + cfg.w_dgam * (du[1] ** 2) + cfg.w_dthr * (du[2] ** 2)

        w = ca.vertcat(ca.reshape(X, nx * (N + 1), 1), ca.reshape(U, nu * N, 1))
        g_vec = ca.vertcat(*g_list)

        nlp = {"x": w, "p": P, "f": obj, "g": g_vec}
        opts = {
            "ipopt.print_level": 0,
            "print_time": 0,
            "ipopt.sb": "yes",
            "ipopt.max_iter": cfg.max_iter,
            "ipopt.tol": 1e-3,
            "ipopt.acceptable_tol": 1e-2,
            "ipopt.acceptable_iter": 4,
            "ipopt.warm_start_init_point": "yes",
            "ipopt.max_cpu_time": cfg.max_cpu_time_s,
        }
        self._solver = ca.nlpsol("uavlm_nmpc", "ipopt", nlp, opts)

        # Variable bounds
        phi_lim = cfg.bank_margin * p.bank_max_rad
        gam_hi = cfg.gamma_margin * p.climb_angle_max_rad
        gam_lo = -cfg.gamma_margin * p.descent_angle_max_rad
        alt_min = p.min_safe_altitude_m + 5.0
        v_lo = p.v_min_mps + 2.5
        v_hi = p.v_max_mps - 1.5

        lbx_x = np.tile(np.array([-1e5, -1e5, alt_min, -1e4, v_lo, -0.5]), N + 1)
        ubx_x = np.tile(np.array([1e5, 1e5, 5000.0, 1e4, v_hi, 0.5]), N + 1)
        # Do not over-constrain initial state X[:, 0] (it is pinned by equality constraint to EKF x0)
        lbx_x[0:nx] = -1e5
        ubx_x[0:nx] = 1e5

        lbx_u = np.tile(np.array([-phi_lim, gam_lo, 0.0]), N)
        ubx_u = np.tile(np.array([phi_lim, gam_hi, 1.0]), N)

        self._lbx = np.concatenate([lbx_x, lbx_u])
        self._ubx = np.concatenate([ubx_x, ubx_u])
        ng = nx * (N + 1)
        self._lbg = np.zeros(ng, dtype=float)
        self._ubg = np.zeros(ng, dtype=float)

    def solve(self, reference: Reference, state: VehicleState, platform: PlatformLimits, now: float) -> ControlSequence:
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
        if not reference.accepted or traj is None or self._solver is None:
            return ControlSequence(hdr, reference.ref_id, now, cfg.out_dt_s, (), "failed", time.perf_counter() - t0, now)

        if reference.ref_id != self._ref_id:
            self._ref_id = reference.ref_id
            self._idx = 0

        N = cfg.horizon
        self._idx, ref_arr = _sample_reference_horizon(
            traj.positions_ned, traj.airspeeds_mps, state.position_ned, self._idx, N, cfg.dt_mpc_s, platform.v_cruise_mps
        )

        # Build initial state from EKF (policy modules never read ground truth)
        vn, ve, vd = state.velocity_ned
        wn, we = state.wind_ned[0], state.wind_ned[1]
        va_h = math.hypot(vn - wn, ve - we)
        gam0 = math.atan2(-vd, max(va_h, 1.0))
        x0 = np.array(
            [state.position_ned[0], state.position_ned[1], state.altitude_m, state.heading_rad,
             max(platform.v_min_mps, min(platform.v_max_mps, state.airspeed_mps)), gam0],
            dtype=float,
        )

        # Warm-start guess
        if self._x_warm is None or self._u_warm is None:
            x_init = np.zeros((6, N + 1), dtype=float)
            x_init[:, 0] = x0
            for k in range(N):
                x_init[:, k + 1] = [ref_arr[k, 0], ref_arr[k, 1], ref_arr[k, 2], ref_arr[k, 3], ref_arr[k, 4], 0.0]
            u_init = np.tile(self._u_prev[:, None], (1, N))
        else:
            x_init = np.hstack([self._x_warm[:, 1:], self._x_warm[:, -1:]])
            x_init[:, 0] = x0
            u_init = np.hstack([self._u_warm[:, 1:], self._u_warm[:, -1:]])

        w0 = np.concatenate([x_init.reshape(-1, order="F"), u_init.reshape(-1, order="F")])
        p_vec = np.concatenate([x0, np.array([wn, we]), self._u_prev, ref_arr.T.reshape(-1, order="F")])

        try:
            sol = self._solver(x0=w0, lbx=self._lbx, ubx=self._ubx, lbg=self._lbg, ubg=self._ubg, p=p_vec)
            stats = self._solver.stats()
            w_opt = np.asarray(sol["x"], dtype=float).ravel()
            ok = bool(stats.get("success", False)) or stats.get("return_status") in (
                "Solve_Succeeded", "Solved_To_Acceptable_Level", "Maximum_Iterations_Exceeded"
            )
            if not ok or not np.all(np.isfinite(w_opt)):
                return ControlSequence(
                    hdr, reference.ref_id, now, cfg.out_dt_s, (), "failed", time.perf_counter() - t0, now
                )
        except Exception:
            return ControlSequence(
                hdr, reference.ref_id, now, cfg.out_dt_s, (), "failed", time.perf_counter() - t0, now
            )

        nx = 6
        x_sol = w_opt[: nx * (N + 1)].reshape((nx, N + 1), order="F")
        u_sol = w_opt[nx * (N + 1) :].reshape((3, N), order="F")
        self._x_warm = x_sol
        self._u_warm = u_sol
        self._u_prev = u_sol[:, 0].copy()

        # Resample NMPC horizon (dt_mpc_s) onto output command grid (out_dt_s)
        t_u = np.arange(N, dtype=float) * cfg.dt_mpc_s
        n_out = max(5, int(round(cfg.validity_s / cfg.out_dt_s)) + 2)
        t_out = np.arange(n_out, dtype=float) * cfg.out_dt_s
        phi_out = np.interp(t_out, t_u, u_sol[0])
        gam_out = np.interp(t_out, t_u, u_sol[1])
        thr_out = np.interp(t_out, t_u, u_sol[2])

        phi_lim = cfg.bank_margin * platform.bank_max_rad
        cmds = tuple(
            ControlCommand(
                roll_rad=float(max(-phi_lim, min(phi_lim, phi_out[k]))),
                pitch_rad=float(platform.nominal_trim_pitch_rad + gam_out[k]),
                throttle=float(max(0.0, min(1.0, thr_out[k]))),
            )
            for k in range(n_out)
        )
        solve_s = time.perf_counter() - t0
        return ControlSequence(
            header=hdr,
            ref_id=reference.ref_id,
            start_time=now,
            dt=cfg.out_dt_s,
            commands=cmds,
            solver_status="ok",
            solve_time_s=solve_s,
            valid_until=now + cfg.validity_s,
        )
