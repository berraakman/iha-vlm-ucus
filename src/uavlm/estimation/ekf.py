"""WindEKF: the ``StateEstimator`` slot (M02 estimation + M23).

State x = [pn, pe, pd, vn, ve, vd, wn, we]  (NED position, ground velocity, horizontal wind).

* Predict: IMU specific force rotated to NED with the AHRS attitude, plus gravity.
* Update:  GNSS position (linear), airspeed magnitude ||v - w|| (nonlinear) and the
  air-relative course = AHRS yaw pseudo-measurement (nonlinear, assumes small sideslip).
  Airspeed + heading make the wind observable, so it converges as the aircraft manoeuvres.

Sensor delay: the filter runs at the measurement capture time and the published state is
predicted forward to ``now``. ``last_measurement_time`` is the capture time (evidence age).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from uavlm.interfaces import Header, SensorFrame, VehicleState
from uavlm.sim.camera import rotation_body_to_ned

G = 9.81


@dataclass(frozen=True)
class EkfNoise:
    accel_std_mps2: float = 0.6  # IMU noise + attitude error leaking into the rotated accel
    wind_walk_mps_per_sqrt_s: float = 0.15
    gnss_std_m: tuple[float, float, float] = (1.5, 1.5, 3.0)
    airspeed_std_mps: float = 0.5
    course_std_rad: float = math.radians(4.0)  # AHRS yaw noise + unmodelled sideslip


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class WindEKF:
    source = "M23"

    def __init__(self, noise: EkfNoise = EkfNoise()) -> None:
        self.n = noise
        self.x: Optional[np.ndarray] = None
        self.P = np.zeros((8, 8))
        self.t_filter = 0.0
        self._accel_ned = np.zeros(3)
        self._attitude = (0.0, 0.0, 0.0)
        self._gyro = (0.0, 0.0, 0.0)
        self._airspeed = 0.0
        self._count = 0

    def reset(self) -> None:
        self.x = None
        self.P = np.zeros((8, 8))
        self.t_filter = 0.0
        self._accel_ned = np.zeros(3)
        self._attitude = (0.0, 0.0, 0.0)
        self._gyro = (0.0, 0.0, 0.0)
        self._airspeed = 0.0
        self._count = 0

    # ------------------------------------------------------------------ protocol
    def update(self, frame: SensorFrame, now: float) -> VehicleState:
        if self.x is None:
            self._initialise(frame)
        elif frame.capture_time > self.t_filter + 1e-9:
            self._predict(frame.capture_time - self.t_filter)
            self.t_filter = frame.capture_time
            self._set_inputs(frame)
            self._correct(frame)
        return self._publish(frame, now)

    # ------------------------------------------------------------------ internals
    def _set_inputs(self, frame: SensorFrame) -> None:
        self._attitude = frame.ahrs_attitude_rpy
        self._gyro = frame.imu.gyro_radps
        self._airspeed = frame.airspeed_mps
        r = rotation_body_to_ned(*frame.ahrs_attitude_rpy)
        self._accel_ned = r @ np.asarray(frame.imu.accel_mps2) + np.array([0.0, 0.0, G])

    def _initialise(self, frame: SensorFrame) -> None:
        _, theta, psi = frame.ahrs_attitude_rpy
        va = frame.airspeed_mps
        v0 = [va * math.cos(theta) * math.cos(psi), va * math.cos(theta) * math.sin(psi), -va * math.sin(theta)]
        self.x = np.array([*frame.gnss_position_ned, *v0, 0.0, 0.0])
        self.P = np.diag([4.0, 4.0, 9.0, 4.0, 4.0, 4.0, 25.0, 25.0])
        self.t_filter = frame.capture_time
        self._set_inputs(frame)

    def _predict(self, dt: float) -> None:
        assert self.x is not None
        a = self._accel_ned
        self.x[0:3] += self.x[3:6] * dt + 0.5 * a * dt * dt
        self.x[3:6] += a * dt
        f = np.eye(8)
        f[0:3, 3:6] = np.eye(3) * dt
        qa = self.n.accel_std_mps2**2
        q = np.zeros((8, 8))
        # white-noise acceleration on each axis
        q[0:3, 0:3] = np.eye(3) * qa * dt**4 / 4
        q[0:3, 3:6] = np.eye(3) * qa * dt**3 / 2
        q[3:6, 0:3] = np.eye(3) * qa * dt**3 / 2
        q[3:6, 3:6] = np.eye(3) * qa * dt**2
        q[6:8, 6:8] = np.eye(2) * self.n.wind_walk_mps_per_sqrt_s**2 * dt
        self.P = f @ self.P @ f.T + q

    def _kalman(self, y: np.ndarray, h: np.ndarray, r: np.ndarray) -> None:
        assert self.x is not None
        s = h @ self.P @ h.T + r
        k = self.P @ h.T @ np.linalg.inv(s)
        self.x = self.x + k @ y
        i_kh = np.eye(8) - k @ h
        self.P = i_kh @ self.P @ i_kh.T + k @ r @ k.T  # Joseph form

    def _correct(self, frame: SensorFrame) -> None:
        assert self.x is not None
        n = self.n
        # GNSS position
        h = np.zeros((3, 8))
        h[:, 0:3] = np.eye(3)
        self._kalman(np.asarray(frame.gnss_position_ned) - self.x[0:3], h, np.diag(np.square(n.gnss_std_m)))
        # airspeed magnitude and air-relative course
        vn, ve, vd, wn, we = self.x[3], self.x[4], self.x[5], self.x[6], self.x[7]
        an, ae = vn - wn, ve - we
        va_hat = math.sqrt(an * an + ae * ae + vd * vd)
        if va_hat > 5.0 and frame.airspeed_mps > 5.0:
            h = np.zeros((1, 8))
            h[0, 3:8] = [an / va_hat, ae / va_hat, vd / va_hat, -an / va_hat, -ae / va_hat]
            self._kalman(np.array([frame.airspeed_mps - va_hat]), h, np.array([[n.airspeed_std_mps**2]]))
            vn, ve, wn, we = self.x[3], self.x[4], self.x[6], self.x[7]
            an, ae = vn - wn, ve - we
            hor2 = an * an + ae * ae
            if hor2 > 4.0:  # guard against horizontal airspeed singularity
                h = np.zeros((1, 8))
                # d atan2(ae, an) = (an d ae - ae d an) / (an^2 + ae^2)
                h[0, 3:8] = [-ae / hor2, an / hor2, 0.0, ae / hor2, -an / hor2]
                y = _wrap(frame.ahrs_attitude_rpy[2] - math.atan2(ae, an))
                self._kalman(np.array([y]), h, np.array([[n.course_std_rad**2]]))

    def _publish(self, frame: SensorFrame, now: float) -> VehicleState:
        assert self.x is not None
        dt = max(0.0, now - self.t_filter)
        a = self._accel_ned
        pos = self.x[0:3] + self.x[3:6] * dt + 0.5 * a * dt * dt
        vel = self.x[3:6] + a * dt
        phi, theta, psi = self._attitude
        if dt > 0.0:
            p, q, r = self._gyro
            ct = max(0.2, abs(math.cos(theta)))
            sp, cp = math.sin(phi), math.cos(phi)
            tt = math.tan(max(-1.2, min(1.2, theta)))
            phi = _wrap(phi + (p + (q * sp + r * cp) * tt) * dt)
            theta = max(-1.2, min(1.2, theta + (q * cp - r * sp) * dt))
            psi = _wrap(psi + ((q * sp + r * cp) / ct) * dt)
        wind = (float(self.x[6]), float(self.x[7]), 0.0)
        air = vel - np.array(wind)
        self._count += 1
        var_pos = np.clip(np.diag(self.P)[0:3], 0.0, None) + (self.n.accel_std_mps2**2) * (dt**4) / 4.0
        std = np.sqrt(var_pos)
        return VehicleState(
            header=Header(msg_id=f"VS-{self._count:06d}", source=self.source, stamp=now,
                          parent_ids=(frame.header.msg_id,)),
            time=now,
            last_measurement_time=min(self.t_filter, now),
            position_ned=(float(pos[0]), float(pos[1]), float(pos[2])),
            velocity_ned=(float(vel[0]), float(vel[1]), float(vel[2])),
            attitude_rpy=(float(phi), float(theta), float(psi)),
            airspeed_mps=float(np.linalg.norm(air)),
            wind_ned=wind,
            position_std_m=(float(std[0]), float(std[1]), float(std[2])),
        )
