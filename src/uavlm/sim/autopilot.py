import math
from dataclasses import dataclass
from typing import Final

from uavlm.interfaces import ControlCommand
from uavlm.sim.aerosonde import Surfaces

_ROLL_INT_LIMIT: Final[float] = 0.1
_TURN_FF_GAIN: Final[float] = -0.15
_MIN_COS_BANK: Final[float] = 0.5
_YAW_WASHOUT_TAU_S: Final[float] = 1.0


@dataclass(frozen=True, slots=True)
class AutopilotGains:
    kp_roll: float = 0.45
    kd_roll: float = 0.03
    ki_roll: float = 0.05
    kp_pitch: float = 2.0
    kd_pitch: float = 0.3
    ki_pitch: float = 1.5
    k_beta: float = 0.6
    k_yaw_damper: float = 0.15


def _sat(x: float, lim: float) -> float:
    return max(-lim, min(lim, x))


class InnerLoopAutopilot:
    def __init__(
        self,
        gains: AutopilotGains | None = None,
        surface_max_rad: float = 0.5,
    ) -> None:
        self.k = gains if gains is not None else AutopilotGains()
        self.lim = surface_max_rad
        self._i_pitch: float = 0.0
        self._i_roll: float = 0.0
        self._r_filt: float = 0.0

    def reset(self, trim_delta_e: float) -> None:
        self._i_pitch = trim_delta_e
        self._i_roll = 0.0
        self._r_filt = 0.0

    def surfaces(
        self,
        cmd: ControlCommand,
        phi: float,
        theta: float,
        p: float,
        q: float,
        r: float,
        beta: float,
        dt: float,
    ) -> Surfaces:
        k = self.k
        e_roll = cmd.roll_rad - phi
        self._i_roll = _sat(self._i_roll + k.ki_roll * e_roll * dt, _ROLL_INT_LIMIT)
        delta_a = _sat(k.kp_roll * e_roll - k.kd_roll * p + self._i_roll, self.lim)

        e_pitch = theta - cmd.pitch_rad
        ff = _TURN_FF_GAIN * (1.0 / max(math.cos(phi), _MIN_COS_BANK) - 1.0)
        unsat = self._i_pitch + k.kp_pitch * e_pitch + k.kd_pitch * q + ff
        if abs(unsat) < self.lim:
            self._i_pitch += k.ki_pitch * e_pitch * dt
        delta_e = _sat(self._i_pitch + k.kp_pitch * e_pitch + k.kd_pitch * q + ff, self.lim)

        self._r_filt += (r - self._r_filt) * min(1.0, dt / _YAW_WASHOUT_TAU_S)
        # Cn_delta_r < 0: +delta_r yaws left, damping +r and opposing -beta
        delta_r = _sat(-k.k_beta * beta + k.k_yaw_damper * (r - self._r_filt), self.lim)

        delta_t = max(0.0, min(1.0, cmd.throttle))
        return Surfaces(delta_e, delta_a, delta_r, delta_t)
