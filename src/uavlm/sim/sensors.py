"""Sensor models: noise, gust process and an injected transport delay buffer."""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass
from typing import Optional

from uavlm.interfaces import CameraFrame
from uavlm.sim.config import SensorNoise


@dataclass(frozen=True)
class Measurement:
    capture_time: float
    accel_mps2: tuple[float, float, float]
    gyro_radps: tuple[float, float, float]
    airspeed_mps: float
    gnss_position_ned: tuple[float, float, float]
    ahrs_attitude_rpy: tuple[float, float, float]
    camera: Optional[CameraFrame]


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class SensorSuite:
    def __init__(self, noise: SensorNoise, rng: random.Random) -> None:
        self.n = noise
        self.rng = rng
        self.gyro_bias = tuple(rng.gauss(0.0, 0.002) for _ in range(3))

    def measure(self, t: float, pos: tuple[float, float, float], rpy: tuple[float, float, float],
                pqr: tuple[float, float, float], specific_force: tuple[float, float, float],
                airspeed: float, camera: Optional[CameraFrame]) -> Measurement:
        g, n = self.rng.gauss, self.n
        return Measurement(
            capture_time=t,
            accel_mps2=tuple(f + g(0.0, n.accel_std_mps2) for f in specific_force),  # type: ignore[arg-type]
            gyro_radps=tuple(w + b + g(0.0, n.gyro_std_radps) for w, b in zip(pqr, self.gyro_bias)),  # type: ignore[arg-type]
            airspeed_mps=max(0.0, airspeed + g(0.0, n.airspeed_std_mps)),
            gnss_position_ned=tuple(p + g(0.0, s) for p, s in zip(pos, n.gnss_pos_std_m)),  # type: ignore[arg-type]
            ahrs_attitude_rpy=(rpy[0] + g(0.0, n.attitude_std_rad[0]), rpy[1] + g(0.0, n.attitude_std_rad[1]),
                               wrap_pi(rpy[2] + g(0.0, n.attitude_std_rad[2]))),
            camera=camera,
        )


class DelayLine:
    """Holds measurements until they are ``delay_s`` old; delivers the newest available one.

    A camera image captured between two deliveries is never dropped: it is attached to the
    delivered measurement if that one has no image of its own.
    """

    def __init__(self, delay_s: float) -> None:
        self.delay = delay_s
        self._buf: deque[Measurement] = deque()
        self._last: Optional[Measurement] = None

    def push(self, m: Measurement) -> None:
        self._buf.append(m)

    def pop(self, now: float) -> Measurement:
        ready: list[Measurement] = []
        while self._buf and self._buf[0].capture_time <= now - self.delay + 1e-9:
            ready.append(self._buf.popleft())
        if not ready:
            if self._last is None:  # start-up: nothing is old enough yet, deliver the oldest
                ready.append(self._buf.popleft())
            else:
                return Measurement(**{**self._last.__dict__, "camera": None})
        out = ready[-1]
        cam = next((r.camera for r in reversed(ready) if r.camera is not None), None)
        if out.camera is None and cam is not None:
            out = Measurement(**{**out.__dict__, "camera": cam})
        self._last = out
        return out


class GustProcess:
    """First-order Gauss-Markov gusts (Dryden-like), std per axis, vertical at half strength."""

    def __init__(self, std_mps: float, tau_s: float, rng: random.Random) -> None:
        self.std = std_mps
        self.tau = tau_s
        self.rng = rng
        self.value = [0.0, 0.0, 0.0]

    def step(self, dt: float) -> tuple[float, float, float]:
        if self.std <= 0.0:
            return (0.0, 0.0, 0.0)
        a = math.exp(-dt / self.tau)
        k = math.sqrt(1 - a * a)
        stds = (self.std, self.std, 0.5 * self.std)
        self.value = [a * v + k * s * self.rng.gauss(0.0, 1.0) for v, s in zip(self.value, stds)]
        return (self.value[0], self.value[1], self.value[2])
