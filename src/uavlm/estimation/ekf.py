import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from uavlm.interfaces import G, Header, SensorFrame, Vec3, VehicleState
from uavlm.sim.camera import rotation_body_to_ned

_STATE_DIM: Final[int] = 8
_TIME_EPS_S: Final[float] = 1e-9
_MIN_AIRSPEED_UPDATE_MPS: Final[float] = 5.0
_MIN_HORIZ_AIRSPEED_SQ: Final[float] = 4.0
_MAX_PITCH_RAD: Final[float] = 1.2
_MIN_COS_THETA: Final[float] = 0.2


@dataclass(frozen=True, slots=True)
class EkfNoise:
    accel_std_mps2: float = 0.6
    wind_walk_mps_per_sqrt_s: float = 0.15
    gnss_std_m: Vec3 = (1.5, 1.5, 3.0)
    airspeed_std_mps: float = 0.5
    course_std_rad: float = math.radians(4.0)


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class WindEKF:
    source: Final[str] = "M23"

    def __init__(self, noise: EkfNoise | None = None) -> None:
        self.n = noise if noise is not None else EkfNoise()
        self.x: NDArray[np.float64] | None = None
        self.P: NDArray[np.float64] = np.zeros((_STATE_DIM, _STATE_DIM), dtype=np.float64)
        self.t_filter: float = 0.0
        self._accel_ned: NDArray[np.float64] = np.zeros(3, dtype=np.float64)
        self._attitude: Vec3 = (0.0, 0.0, 0.0)
        self._gyro: Vec3 = (0.0, 0.0, 0.0)
        self._airspeed: float = 0.0
        self._count: int = 0

    def reset(self) -> None:
        self.x = None
        self.P = np.zeros((_STATE_DIM, _STATE_DIM), dtype=np.float64)
        self.t_filter = 0.0
        self._accel_ned = np.zeros(3, dtype=np.float64)
        self._attitude = (0.0, 0.0, 0.0)
        self._gyro = (0.0, 0.0, 0.0)
        self._airspeed = 0.0
        self._count = 0

    def update(self, frame: SensorFrame, now: float) -> VehicleState:
        if self.x is None:
            x = self._initialise(frame)
        else:
            x = self.x
            if frame.capture_time > self.t_filter + _TIME_EPS_S:
                x = self._predict(x, frame.capture_time - self.t_filter)
                self.t_filter = frame.capture_time
                self._set_inputs(frame)
                x = self._correct(x, frame)
                self.x = x
        return self._publish(x, frame, now)

    def _set_inputs(self, frame: SensorFrame) -> None:
        self._attitude = frame.ahrs_attitude_rpy
        self._gyro = frame.imu.gyro_radps
        self._airspeed = frame.airspeed_mps
        r = rotation_body_to_ned(*frame.ahrs_attitude_rpy)
        self._accel_ned = r @ np.asarray(frame.imu.accel_mps2, dtype=np.float64) + np.array(
            [0.0, 0.0, G], dtype=np.float64
        )

    def _initialise(self, frame: SensorFrame) -> NDArray[np.float64]:
        _, theta, psi = frame.ahrs_attitude_rpy
        va = frame.airspeed_mps
        v0 = (
            va * math.cos(theta) * math.cos(psi),
            va * math.cos(theta) * math.sin(psi),
            -va * math.sin(theta),
        )
        x = np.array([*frame.gnss_position_ned, *v0, 0.0, 0.0], dtype=np.float64)
        self.x = x
        self.P = np.diag(np.array([4.0, 4.0, 9.0, 4.0, 4.0, 4.0, 25.0, 25.0], dtype=np.float64))
        self.t_filter = frame.capture_time
        self._set_inputs(frame)
        return x

    def _predict(self, x: NDArray[np.float64], dt: float) -> NDArray[np.float64]:
        a = self._accel_ned
        x[0:3] += x[3:6] * dt + 0.5 * a * dt * dt
        x[3:6] += a * dt
        f = np.eye(_STATE_DIM, dtype=np.float64)
        f[0:3, 3:6] = np.eye(3, dtype=np.float64) * dt
        qa = self.n.accel_std_mps2**2
        q = np.zeros((_STATE_DIM, _STATE_DIM), dtype=np.float64)
        q[0:3, 0:3] = np.eye(3, dtype=np.float64) * qa * dt**4 / 4.0
        q[0:3, 3:6] = np.eye(3, dtype=np.float64) * qa * dt**3 / 2.0
        q[3:6, 0:3] = np.eye(3, dtype=np.float64) * qa * dt**3 / 2.0
        q[3:6, 3:6] = np.eye(3, dtype=np.float64) * qa * dt**2
        q[6:8, 6:8] = np.eye(2, dtype=np.float64) * self.n.wind_walk_mps_per_sqrt_s**2 * dt
        self.P = f @ self.P @ f.T + q
        return x

    def _kalman(
        self,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        h: NDArray[np.float64],
        r: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        s = h @ self.P @ h.T + r
        k = self.P @ h.T @ np.linalg.inv(s)
        x_next = x + k @ y
        i_kh = np.eye(_STATE_DIM, dtype=np.float64) - k @ h
        # Joseph form keeps covariance symmetric positive semi-definite
        self.P = i_kh @ self.P @ i_kh.T + k @ r @ k.T
        return x_next

    def _correct(self, x: NDArray[np.float64], frame: SensorFrame) -> NDArray[np.float64]:
        n = self.n
        h_gnss = np.zeros((3, _STATE_DIM), dtype=np.float64)
        h_gnss[:, 0:3] = np.eye(3, dtype=np.float64)
        x = self._kalman(
            x,
            np.asarray(frame.gnss_position_ned, dtype=np.float64) - x[0:3],
            h_gnss,
            np.diag(np.square(n.gnss_std_m)),
        )
        vn, ve, vd, wn, we = float(x[3]), float(x[4]), float(x[5]), float(x[6]), float(x[7])
        an, ae = vn - wn, ve - we
        va_hat = math.sqrt(an * an + ae * ae + vd * vd)
        if va_hat > _MIN_AIRSPEED_UPDATE_MPS and frame.airspeed_mps > _MIN_AIRSPEED_UPDATE_MPS:
            h_va = np.zeros((1, _STATE_DIM), dtype=np.float64)
            h_va[0, 3:8] = [an / va_hat, ae / va_hat, vd / va_hat, -an / va_hat, -ae / va_hat]
            x = self._kalman(
                x,
                np.array([frame.airspeed_mps - va_hat], dtype=np.float64),
                h_va,
                np.array([[n.airspeed_std_mps**2]], dtype=np.float64),
            )
            vn, ve, wn, we = float(x[3]), float(x[4]), float(x[6]), float(x[7])
            an, ae = vn - wn, ve - we
            hor2 = an * an + ae * ae
            if hor2 > _MIN_HORIZ_AIRSPEED_SQ:
                h_course = np.zeros((1, _STATE_DIM), dtype=np.float64)
                h_course[0, 3:8] = [-ae / hor2, an / hor2, 0.0, ae / hor2, -an / hor2]
                y = _wrap(frame.ahrs_attitude_rpy[2] - math.atan2(ae, an))
                x = self._kalman(
                    x,
                    np.array([y], dtype=np.float64),
                    h_course,
                    np.array([[n.course_std_rad**2]], dtype=np.float64),
                )
        return x

    def _publish(
        self,
        x: NDArray[np.float64],
        frame: SensorFrame,
        now: float,
    ) -> VehicleState:
        dt = max(0.0, now - self.t_filter)
        a = self._accel_ned
        pos = x[0:3] + x[3:6] * dt + 0.5 * a * dt * dt
        vel = x[3:6] + a * dt
        phi, theta, psi = self._attitude
        if dt > 0.0:
            p, q, r = self._gyro
            ct = max(_MIN_COS_THETA, abs(math.cos(theta)))
            sp, cp = math.sin(phi), math.cos(phi)
            tt = math.tan(max(-_MAX_PITCH_RAD, min(_MAX_PITCH_RAD, theta)))
            phi = _wrap(phi + (p + (q * sp + r * cp) * tt) * dt)
            theta = max(-_MAX_PITCH_RAD, min(_MAX_PITCH_RAD, theta + (q * cp - r * sp) * dt))
            psi = _wrap(psi + ((q * sp + r * cp) / ct) * dt)
        wind = (float(x[6]), float(x[7]), 0.0)
        air = vel - np.array(wind, dtype=np.float64)
        self._count += 1
        var_pos = (
            np.clip(np.diag(self.P)[0:3], 0.0, None) + (self.n.accel_std_mps2**2) * (dt**4) / 4.0
        )
        std = np.sqrt(var_pos)
        return VehicleState(
            header=Header(
                msg_id=f"VS-{self._count:06d}",
                source=self.source,
                stamp=now,
                parent_ids=(frame.header.msg_id,),
            ),
            time=now,
            last_measurement_time=min(self.t_filter, now),
            position_ned=(float(pos[0]), float(pos[1]), float(pos[2])),
            velocity_ned=(float(vel[0]), float(vel[1]), float(vel[2])),
            attitude_rpy=(float(phi), float(theta), float(psi)),
            airspeed_mps=float(np.linalg.norm(air)),
            wind_ned=wind,
            position_std_m=(float(std[0]), float(std[1]), float(std[2])),
        )
