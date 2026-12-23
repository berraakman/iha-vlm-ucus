import math
from collections import deque
from dataclasses import dataclass, replace
from typing import Final

import numpy as np

from uavlm.interfaces import CameraFrame, Vec3
from uavlm.sim.config import SensorNoise

_GYRO_BIAS_STD_RADPS: Final[float] = 0.002
_DELAY_EPS_S: Final[float] = 1e-9


@dataclass(frozen=True, slots=True)
class Measurement:
    capture_time: float
    accel_mps2: Vec3
    gyro_radps: Vec3
    airspeed_mps: float
    gnss_position_ned: Vec3
    ahrs_attitude_rpy: Vec3
    camera: CameraFrame | None


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class SensorSuite:
    def __init__(self, noise: SensorNoise, rng: np.random.Generator) -> None:
        self.n = noise
        self.rng = rng
        self.gyro_bias: Vec3 = (
            float(rng.normal(0.0, _GYRO_BIAS_STD_RADPS)),
            float(rng.normal(0.0, _GYRO_BIAS_STD_RADPS)),
            float(rng.normal(0.0, _GYRO_BIAS_STD_RADPS)),
        )

    def measure(
        self,
        t: float,
        pos: Vec3,
        rpy: Vec3,
        pqr: Vec3,
        specific_force: Vec3,
        airspeed: float,
        camera: CameraFrame | None,
    ) -> Measurement:
        g = self.rng.normal
        n = self.n
        return Measurement(
            capture_time=t,
            accel_mps2=(
                specific_force[0] + float(g(0.0, n.accel_std_mps2)),
                specific_force[1] + float(g(0.0, n.accel_std_mps2)),
                specific_force[2] + float(g(0.0, n.accel_std_mps2)),
            ),
            gyro_radps=(
                pqr[0] + self.gyro_bias[0] + float(g(0.0, n.gyro_std_radps)),
                pqr[1] + self.gyro_bias[1] + float(g(0.0, n.gyro_std_radps)),
                pqr[2] + self.gyro_bias[2] + float(g(0.0, n.gyro_std_radps)),
            ),
            airspeed_mps=max(0.0, airspeed + float(g(0.0, n.airspeed_std_mps))),
            gnss_position_ned=(
                pos[0] + float(g(0.0, n.gnss_pos_std_m[0])),
                pos[1] + float(g(0.0, n.gnss_pos_std_m[1])),
                pos[2] + float(g(0.0, n.gnss_pos_std_m[2])),
            ),
            ahrs_attitude_rpy=(
                rpy[0] + float(g(0.0, n.attitude_std_rad[0])),
                rpy[1] + float(g(0.0, n.attitude_std_rad[1])),
                wrap_pi(rpy[2] + float(g(0.0, n.attitude_std_rad[2]))),
            ),
            camera=camera,
        )


class DelayLine:
    def __init__(self, delay_s: float) -> None:
        self.delay = delay_s
        self._buf: deque[Measurement] = deque()
        self._last: Measurement | None = None

    def push(self, m: Measurement) -> None:
        self._buf.append(m)

    def pop(self, now: float) -> Measurement:
        ready: list[Measurement] = []
        while self._buf and self._buf[0].capture_time <= now - self.delay + _DELAY_EPS_S:
            ready.append(self._buf.popleft())
        if not ready:
            if self._last is None:
                ready.append(self._buf.popleft())
            else:
                return replace(self._last, camera=None)
        out = ready[-1]
        cam = next((r.camera for r in reversed(ready) if r.camera is not None), None)
        if out.camera is None and cam is not None:
            out = replace(out, camera=cam)
        self._last = out
        return out


class GustProcess:
    def __init__(self, std_mps: float, tau_s: float, rng: np.random.Generator) -> None:
        self.std = std_mps
        self.tau = tau_s
        self.rng = rng
        self.value: list[float] = [0.0, 0.0, 0.0]

    def step(self, dt: float) -> Vec3:
        if self.std <= 0.0:
            return (0.0, 0.0, 0.0)
        a = math.exp(-dt / self.tau)
        k = math.sqrt(1.0 - a * a)
        v0 = a * self.value[0] + k * self.std * float(self.rng.normal(0.0, 1.0))
        v1 = a * self.value[1] + k * self.std * float(self.rng.normal(0.0, 1.0))
        v2 = a * self.value[2] + k * 0.5 * self.std * float(self.rng.normal(0.0, 1.0))
        self.value = [v0, v1, v2]
        return (v0, v1, v2)
