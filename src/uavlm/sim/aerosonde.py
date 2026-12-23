"""Aerosonde-class fixed-wing 6DOF rigid-body model.

Equations and coefficients follow Beard & McLain, *Small Unmanned Aircraft:
Theory and Practice* (ch. 3-4, Aerosonde parameter set). Pure-Python floats are
used on purpose: the state is tiny and this is much faster than numpy for it,
which matters when the experiment runner flies hundreds of episodes.

State vector (13): pn, pe, pd, u, v, w, e0, e1, e2, e3, p, q, r
(NED position [m], body velocity [m/s], attitude quaternion, body rates [rad/s]).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

G = 9.81


@dataclass(frozen=True)
class AeroParams:
    mass_kg: float = 11.0
    jx: float = 0.824
    jy: float = 1.135
    jz: float = 1.759
    jxz: float = 0.120
    s_wing: float = 0.55
    b: float = 2.8956
    c: float = 0.18994
    rho: float = 1.2682
    e: float = 0.9
    # longitudinal
    c_l_0: float = 0.23
    c_l_alpha: float = 5.61
    c_l_q: float = 7.95
    c_l_delta_e: float = 0.13
    c_d_p: float = 0.025  # parasitic drag; the book's 0.0 gives an unrealistically clean airframe
    c_d_q: float = 0.0
    c_d_delta_e: float = 0.0135
    c_m_0: float = 0.0135
    c_m_alpha: float = -2.74
    c_m_q: float = -38.21
    c_m_delta_e: float = -0.99
    m_blend: float = 50.0
    alpha0: float = 0.47  # stall blending angle [rad]
    # lateral
    c_y_0: float = 0.0
    c_y_beta: float = -0.98
    c_y_p: float = 0.0
    c_y_r: float = 0.0
    c_y_delta_a: float = 0.075
    c_y_delta_r: float = 0.19
    c_ell_0: float = 0.0
    c_ell_beta: float = -0.13
    c_ell_p: float = -0.51
    c_ell_r: float = 0.25
    c_ell_delta_a: float = 0.17
    c_ell_delta_r: float = 0.0024
    c_n_0: float = 0.0
    c_n_beta: float = 0.073
    c_n_p: float = -0.069
    c_n_r: float = -0.095
    c_n_delta_a: float = -0.011
    c_n_delta_r: float = -0.069
    # electric propulsion: P_elec = delta_t * motor_max_power, T = eta * P_elec / Va (capped by static thrust)
    motor_max_power_w: float = 1200.0
    static_thrust_n: float = 80.0
    prop_efficiency: float = 0.6
    avionics_power_w: float = 15.0
    surface_max_rad: float = 0.5

    @property
    def aspect_ratio(self) -> float:
        return self.b**2 / self.s_wing


class Surfaces(NamedTuple):
    delta_e: float
    delta_a: float
    delta_r: float
    delta_t: float  # throttle 0..1


class AirData(NamedTuple):
    airspeed: float
    alpha: float
    beta: float
    thrust_n: float
    specific_force_body: tuple[float, float, float]  # what an accelerometer measures


class Inertia:
    """Mass/inertia with derived Gamma terms, scaled for model uncertainty."""

    def __init__(self, p: AeroParams, mass_scale: float = 1.0) -> None:
        self.mass = p.mass_kg * mass_scale
        jx, jy, jz, jxz = (p.jx * mass_scale, p.jy * mass_scale, p.jz * mass_scale, p.jxz * mass_scale)
        self.jy = jy
        gam = jx * jz - jxz**2
        self.g1 = jxz * (jx - jy + jz) / gam
        self.g2 = (jz * (jz - jy) + jxz**2) / gam
        self.g3 = jz / gam
        self.g4 = jxz / gam
        self.g5 = (jz - jx) / jy
        self.g6 = jxz / jy
        self.g7 = ((jx - jy) * jx + jxz**2) / gam
        self.g8 = jx / gam


def rot_body_to_ned(e0: float, e1: float, e2: float, e3: float) -> tuple[tuple[float, float, float], ...]:
    return (
        (e1 * e1 + e0 * e0 - e2 * e2 - e3 * e3, 2 * (e1 * e2 - e3 * e0), 2 * (e1 * e3 + e2 * e0)),
        (2 * (e1 * e2 + e3 * e0), e2 * e2 + e0 * e0 - e1 * e1 - e3 * e3, 2 * (e2 * e3 - e1 * e0)),
        (2 * (e1 * e3 - e2 * e0), 2 * (e2 * e3 + e1 * e0), e3 * e3 + e0 * e0 - e1 * e1 - e2 * e2),
    )


def quat_to_euler(e0: float, e1: float, e2: float, e3: float) -> tuple[float, float, float]:
    phi = math.atan2(2 * (e0 * e1 + e2 * e3), e0 * e0 + e3 * e3 - e1 * e1 - e2 * e2)
    theta = math.asin(max(-1.0, min(1.0, 2 * (e0 * e2 - e1 * e3))))
    psi = math.atan2(2 * (e0 * e3 + e1 * e2), e0 * e0 + e1 * e1 - e2 * e2 - e3 * e3)
    return phi, theta, psi


def euler_to_quat(phi: float, theta: float, psi: float) -> tuple[float, float, float, float]:
    cp, sp = math.cos(psi / 2), math.sin(psi / 2)
    ct, st = math.cos(theta / 2), math.sin(theta / 2)
    cf, sf = math.cos(phi / 2), math.sin(phi / 2)
    return (
        cp * ct * cf + sp * st * sf,
        cp * ct * sf - sp * st * cf,
        cp * st * cf + sp * ct * sf,
        sp * ct * cf - cp * st * sf,
    )


def _sigma(alpha: float, p: AeroParams) -> float:
    m, a0 = p.m_blend, p.alpha0
    # clamp exponents: far past stall the blend is simply 1
    ex1 = math.exp(min(50.0, -m * (alpha - a0)))
    ex2 = math.exp(min(50.0, m * (alpha + a0)))
    return (1 + ex1 + ex2) / ((1 + ex1) * (1 + ex2))


def derivatives(
    x: list[float],
    s: Surfaces,
    wind_ned: tuple[float, float, float],
    p: AeroParams,
    inertia: Inertia,
    drag_scale: float = 1.0,
) -> tuple[list[float], AirData]:
    _, _, _, u, v, w, e0, e1, e2, e3, pr, qr, rr = x
    r = rot_body_to_ned(e0, e1, e2, e3)
    # air-relative body velocity: v_b - R^T wind
    wn, we, wd = wind_ned
    ur = u - (r[0][0] * wn + r[1][0] * we + r[2][0] * wd)
    vr = v - (r[0][1] * wn + r[1][1] * we + r[2][1] * wd)
    wr = w - (r[0][2] * wn + r[1][2] * we + r[2][2] * wd)
    va = math.sqrt(ur * ur + vr * vr + wr * wr)
    va_s = max(va, 1.0)
    alpha = math.atan2(wr, ur)
    beta = math.asin(max(-1.0, min(1.0, vr / va_s)))

    qbar = 0.5 * p.rho * va * va
    ca, sa = math.cos(alpha), math.sin(alpha)
    sig = _sigma(alpha, p)
    lin = p.c_l_0 + p.c_l_alpha * alpha
    c_l = (1 - sig) * lin + sig * (2 * math.copysign(1.0, alpha) * sa * sa * ca)
    c_d = (p.c_d_p + lin * lin / (math.pi * p.e * p.aspect_ratio)) * drag_scale
    c_x = -c_d * ca + c_l * sa
    c_xq = -p.c_d_q * ca + p.c_l_q * sa
    c_xde = -p.c_d_delta_e * ca + p.c_l_delta_e * sa
    c_z = -c_d * sa - c_l * ca
    c_zq = -p.c_d_q * sa - p.c_l_q * ca
    c_zde = -p.c_d_delta_e * sa - p.c_l_delta_e * ca

    qs = qbar * p.s_wing
    cq = p.c / (2 * va_s)
    bq = p.b / (2 * va_s)
    thrust = propeller_thrust_n(s.delta_t, va, p)

    fx_a = qs * (c_x + c_xq * cq * qr + c_xde * s.delta_e) + thrust
    fy_a = qs * (p.c_y_0 + p.c_y_beta * beta + p.c_y_p * bq * pr + p.c_y_r * bq * rr
                 + p.c_y_delta_a * s.delta_a + p.c_y_delta_r * s.delta_r)
    fz_a = qs * (c_z + c_zq * cq * qr + c_zde * s.delta_e)
    ell = qs * p.b * (p.c_ell_0 + p.c_ell_beta * beta + p.c_ell_p * bq * pr + p.c_ell_r * bq * rr
                      + p.c_ell_delta_a * s.delta_a + p.c_ell_delta_r * s.delta_r)
    mm = qs * p.c * (p.c_m_0 + p.c_m_alpha * alpha + p.c_m_q * cq * qr + p.c_m_delta_e * s.delta_e)
    nn = qs * p.b * (p.c_n_0 + p.c_n_beta * beta + p.c_n_p * bq * pr + p.c_n_r * bq * rr
                     + p.c_n_delta_a * s.delta_a + p.c_n_delta_r * s.delta_r)

    m = inertia.mass
    gx = G * 2 * (e1 * e3 - e2 * e0)
    gy = G * 2 * (e2 * e3 + e1 * e0)
    gz = G * (e3 * e3 + e0 * e0 - e1 * e1 - e2 * e2)

    dpn = r[0][0] * u + r[0][1] * v + r[0][2] * w
    dpe = r[1][0] * u + r[1][1] * v + r[1][2] * w
    dpd = r[2][0] * u + r[2][1] * v + r[2][2] * w
    du = rr * v - qr * w + fx_a / m + gx
    dv = pr * w - rr * u + fy_a / m + gy
    dw = qr * u - pr * v + fz_a / m + gz

    lam = 100.0 * (1.0 - (e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3))  # keeps |e| = 1
    de0 = 0.5 * (lam * e0 - pr * e1 - qr * e2 - rr * e3)
    de1 = 0.5 * (pr * e0 + lam * e1 + rr * e2 - qr * e3)
    de2 = 0.5 * (qr * e0 - rr * e1 + lam * e2 + pr * e3)
    de3 = 0.5 * (rr * e0 + qr * e1 - pr * e2 + lam * e3)

    i = inertia
    dp = i.g1 * pr * qr - i.g2 * qr * rr + i.g3 * ell + i.g4 * nn
    dq = i.g5 * pr * rr - i.g6 * (pr * pr - rr * rr) + mm / i.jy
    dr = i.g7 * pr * qr - i.g1 * qr * rr + i.g4 * ell + i.g8 * nn

    air = AirData(va, alpha, beta, thrust, (fx_a / m, fy_a / m, fz_a / m))
    return [dpn, dpe, dpd, du, dv, dw, de0, de1, de2, de3, dp, dq, dr], air


def rk4_step(
    x: list[float],
    s: Surfaces,
    wind_ned: tuple[float, float, float],
    dt: float,
    p: AeroParams,
    inertia: Inertia,
    drag_scale: float = 1.0,
) -> tuple[list[float], AirData]:
    k1, air = derivatives(x, s, wind_ned, p, inertia, drag_scale)
    k2, _ = derivatives([a + 0.5 * dt * b for a, b in zip(x, k1)], s, wind_ned, p, inertia, drag_scale)
    k3, _ = derivatives([a + 0.5 * dt * b for a, b in zip(x, k2)], s, wind_ned, p, inertia, drag_scale)
    k4, _ = derivatives([a + dt * b for a, b in zip(x, k3)], s, wind_ned, p, inertia, drag_scale)
    xn = [a + dt / 6.0 * (b1 + 2 * b2 + 2 * b3 + b4) for a, b1, b2, b3, b4 in zip(x, k1, k2, k3, k4)]
    n = math.sqrt(sum(c * c for c in xn[6:10]))
    xn[6:10] = [c / n for c in xn[6:10]]
    return xn, air


@dataclass(frozen=True)
class Trim:
    airspeed: float
    alpha: float
    delta_e: float
    delta_t: float


def trim_level(airspeed: float, p: AeroParams, mass_scale: float = 1.0, drag_scale: float = 1.0) -> Trim:
    """Wings-level, constant-altitude trim (no wind) by Newton iteration on (alpha, delta_e, delta_t)."""
    inertia = Inertia(p, mass_scale)

    def residual(z: list[float]) -> list[float]:
        a, de, dt_ = z
        e = euler_to_quat(0.0, a, 0.0)
        x = [0, 0, -100, airspeed * math.cos(a), 0, airspeed * math.sin(a), *e, 0, 0, 0]
        d, _ = derivatives(x, Surfaces(de, 0.0, 0.0, dt_), (0, 0, 0), p, inertia, drag_scale)
        return [d[3], d[5], d[11]]

    z = [0.05, -0.1, 0.4]
    for _ in range(50):
        f = residual(z)
        if max(abs(c) for c in f) < 1e-9:
            break
        jac = []
        for j in range(3):
            zp = list(z)
            zp[j] += 1e-6
            fp = residual(zp)
            jac.append([(fp[i] - f[i]) / 1e-6 for i in range(3)])
        # solve J^T stored column-wise: jac[j][i] = df_i/dz_j
        a = [[jac[j][i] for j in range(3)] for i in range(3)]
        step = _solve3(a, [-c for c in f])
        z = [zi + si for zi, si in zip(z, step)]
    return Trim(airspeed, z[0], z[1], z[2])


def _solve3(a: list[list[float]], b: list[float]) -> list[float]:
    m = [row[:] + [bi] for row, bi in zip(a, b)]
    for c in range(3):
        piv = max(range(c, 3), key=lambda r: abs(m[r][c]))
        m[c], m[piv] = m[piv], m[c]
        for r in range(3):
            if r != c:
                f = m[r][c] / m[c][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [m[i][3] / m[i][i] for i in range(3)]


def propeller_thrust_n(delta_t: float, airspeed: float, p: AeroParams) -> float:
    dt_ = max(0.0, min(1.0, delta_t))
    return min(p.prop_efficiency * dt_ * p.motor_max_power_w / max(airspeed, 1.0), p.static_thrust_n * dt_)


def electrical_power_w(throttle: float, p: AeroParams) -> float:
    """Battery power draw: avionics + throttle * motor max power (consistent with the thrust model)."""
    return p.avionics_power_w + max(0.0, min(1.0, throttle)) * p.motor_max_power_w
