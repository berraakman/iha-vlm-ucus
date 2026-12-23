"""Inner-loop autopilot: tracks ControlCommand (roll, pitch, throttle) setpoints with control surfaces.

This is part of the simulated aircraft (like a flight controller's attitude loop), so it may
read true attitude and rates. Gains from successive loop closure (Beard & McLain ch. 6),
tuned for the Aerosonde model around 18-35 m/s.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from uavlm.interfaces import ControlCommand
from uavlm.sim.aerosonde import Surfaces


@dataclass(frozen=True)
class AutopilotGains:
    kp_roll: float = 0.45
    kd_roll: float = 0.03
    ki_roll: float = 0.05
    kp_pitch: float = 2.0  # elevator per rad of pitch error (sign: nose high -> +delta_e -> nose down)
    kd_pitch: float = 0.3
    ki_pitch: float = 1.5
    k_beta: float = 0.6  # sideslip -> rudder
    k_yaw_damper: float = 0.15


def _sat(x: float, lim: float) -> float:
    return max(-lim, min(lim, x))


class InnerLoopAutopilot:
    def __init__(self, gains: AutopilotGains = AutopilotGains(), surface_max_rad: float = 0.5) -> None:
        self.k = gains
        self.lim = surface_max_rad
        self._i_pitch = 0.0
        self._i_roll = 0.0
        self._r_filt = 0.0

    def reset(self, trim_delta_e: float) -> None:
        self._i_pitch = trim_delta_e
        self._i_roll = 0.0
        self._r_filt = 0.0

    def surfaces(
        self, cmd: ControlCommand, phi: float, theta: float, p: float, q: float, r: float, beta: float, dt: float
    ) -> Surfaces:
        k = self.k
        e_roll = cmd.roll_rad - phi
        self._i_roll = _sat(self._i_roll + k.ki_roll * e_roll * dt, 0.1)
        delta_a = _sat(k.kp_roll * e_roll - k.kd_roll * p + self._i_roll, self.lim)

        e_pitch = theta - cmd.pitch_rad
        # turn compensation: a banked aircraft needs extra lift; feedforward on 1/cos(phi)
        ff = -0.15 * (1.0 / max(math.cos(phi), 0.5) - 1.0)
        unsat = self._i_pitch + k.kp_pitch * e_pitch + k.kd_pitch * q + ff
        if abs(unsat) < self.lim:  # conditional integration (anti-windup)
            self._i_pitch += k.ki_pitch * e_pitch * dt
        delta_e = _sat(self._i_pitch + k.kp_pitch * e_pitch + k.kd_pitch * q + ff, self.lim)

        # washout yaw damper keeps coordinated turns, beta feedback removes sideslip
        self._r_filt += (r - self._r_filt) * min(1.0, dt / 1.0)
        # Cn_delta_r < 0: +delta_r yaws left, so yaw rate is damped with +delta_r and +beta removed with -delta_r
        delta_r = _sat(-k.k_beta * beta + k.k_yaw_damper * (r - self._r_filt), self.lim)

        delta_t = max(0.0, min(1.0, cmd.throttle))
        return Surfaces(delta_e, delta_a, delta_r, delta_t)
