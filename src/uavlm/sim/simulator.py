"""FixedWingSimulator: the ``Simulator`` slot (M00/M01 + 6DOF plant).

Aerosonde-class 6DOF model + inner-loop autopilot + wind/gusts + noisy, delayed sensors +
synthetic down-looking camera. Only ``AuthorizedCommand`` from the CommandGate is accepted.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional

from uavlm.interfaces import (
    AuthorizedCommand,
    CameraFrame,
    ControlCommand,
    Header,
    ImuSample,
    Scenario,
    SensorFrame,
    VehicleState,
)
from uavlm.sim.aerosonde import AirData, Inertia, Surfaces, electrical_power_w, euler_to_quat, quat_to_euler, rk4_step, rot_body_to_ned, trim_level
from uavlm.sim.autopilot import InnerLoopAutopilot
from uavlm.sim.camera import GroundRenderer
from uavlm.sim.config import SimConfig, load_sim_config
from uavlm.sim.sensors import DelayLine, GustProcess, SensorSuite

GATE_SOURCE = "M22"  # only the CommandGate may write commands


class UnauthorizedCommandError(RuntimeError):
    pass


@dataclass(frozen=True)
class TruthExtras:
    """Evaluation-only quantities that are not in VehicleState."""

    time: float
    alpha_rad: float
    beta_rad: float
    flight_path_angle_rad: float  # air-relative
    throttle: float
    power_w: float
    energy_wh: float
    wind_true_ned: tuple[float, float, float]
    crashed: bool


class FixedWingSimulator:
    def __init__(self, config: Optional[SimConfig] = None) -> None:
        self.cfg = config or load_sim_config()
        self._seq = 0
        self.t = 0.0
        self.x: list[float] = []
        self._scenario: Optional[Scenario] = None

    # ------------------------------------------------------------------ protocol
    def reset(self, scenario: Scenario) -> SensorFrame:
        cfg = self.cfg
        self._scenario = scenario
        self.rng = random.Random(scenario.seed)
        self.inertia = Inertia(cfg.aero, scenario.mass_scale)
        trim = trim_level(scenario.initial_airspeed_mps, cfg.aero, scenario.mass_scale, scenario.drag_scale)
        self.trim = trim
        q = euler_to_quat(0.0, trim.alpha, scenario.initial_heading_rad)
        va = scenario.initial_airspeed_mps
        # body velocity = air-relative velocity + wind seen in body axes
        r = rot_body_to_ned(*q)
        wn, we, wd = scenario.wind_ned
        wb = [r[0][i] * wn + r[1][i] * we + r[2][i] * wd for i in range(3)]
        self.x = [*scenario.initial_position_ned, va * math.cos(trim.alpha) + wb[0], wb[1],
                  va * math.sin(trim.alpha) + wb[2], *q, 0.0, 0.0, 0.0]
        self.t = 0.0
        self.autopilot = InnerLoopAutopilot(surface_max_rad=cfg.aero.surface_max_rad)
        self.autopilot.reset(trim.delta_e)
        self.surfaces = Surfaces(trim.delta_e, 0.0, 0.0, trim.delta_t)
        self.gusts = GustProcess(scenario.gust_std_mps, cfg.gust_time_constant_s, self.rng)
        self.wind_now = scenario.wind_ned
        self.sensors = SensorSuite(cfg.noise, self.rng)
        self.delay = DelayLine(scenario.sensor_delay_s)
        self.renderer = GroundRenderer(scenario.world, cfg.camera)
        self.energy_wh = 0.0
        self.crashed = False
        self._next_camera = 0.0
        self._next_sensor = 0.0
        self._last_cmd = ControlCommand(0.0, trim.alpha, trim.delta_t)
        _, self.air = rk4_step(self.x, self.surfaces, self.wind_now, 0.0, cfg.aero, self.inertia,
                               scenario.drag_scale)
        self._sample_sensors()
        return self._deliver()

    def step(self, command: AuthorizedCommand, dt: float) -> SensorFrame:
        if not isinstance(command, AuthorizedCommand) or command.header.source != GATE_SOURCE:
            raise UnauthorizedCommandError("simulator only accepts AuthorizedCommand from the CommandGate (M22)")
        assert self._scenario is not None, "call reset() first"
        cfg = self.cfg
        self._last_cmd = command.command
        t_end = self.t + dt
        while self.t < t_end - 1e-9:
            h = min(cfg.integration_dt_s, t_end - self.t)
            phi, theta, _ = quat_to_euler(*self.x[6:10])
            self.surfaces = self.autopilot.surfaces(command.command, phi, theta, self.x[10], self.x[11],
                                                    self.x[12], self.air.beta, h)
            g = self.gusts.step(h)
            sw = self._scenario.wind_ned
            self.wind_now = (sw[0] + g[0], sw[1] + g[1], sw[2] + g[2])
            self.x, self.air = rk4_step(self.x, self.surfaces, self.wind_now, h, cfg.aero, self.inertia,
                                        self._scenario.drag_scale)
            self.energy_wh += electrical_power_w(self.surfaces.delta_t, cfg.aero) * h / 3600.0
            self.t += h
            if -self.x[2] <= 0.0:
                self.crashed = True
            if self.t >= self._next_sensor - 1e-9:
                self._sample_sensors()
        return self._deliver()

    def ground_truth(self) -> VehicleState:
        """EVALUATION ONLY. Never feed this to a policy module."""
        phi, theta, psi = quat_to_euler(*self.x[6:10])
        r = rot_body_to_ned(*self.x[6:10])
        u, v, w = self.x[3:6]
        vel = tuple(r[i][0] * u + r[i][1] * v + r[i][2] * w for i in range(3))
        return VehicleState(
            header=Header(msg_id=f"GT-{self._seq:06d}", source="M00-truth", stamp=self.t),
            time=self.t,
            last_measurement_time=self.t,
            position_ned=(self.x[0], self.x[1], self.x[2]),
            velocity_ned=vel,  # type: ignore[arg-type]
            attitude_rpy=(phi, theta, psi),
            airspeed_mps=self.air.airspeed,
            wind_ned=self.wind_now,
        )

    # ------------------------------------------------------------------ evaluation helpers
    def truth_extras(self) -> TruthExtras:
        r = rot_body_to_ned(*self.x[6:10])
        u, v, w = self.x[3:6]
        vd = r[2][0] * u + r[2][1] * v + r[2][2] * w
        va = max(self.air.airspeed, 1e-3)
        # air-relative flight-path angle: the climb/descent limits are defined w.r.t. the air mass
        gamma_air = math.asin(max(-1.0, min(1.0, -(vd - self.wind_now[2]) / va)))
        return TruthExtras(
            time=self.t,
            alpha_rad=self.air.alpha,
            beta_rad=self.air.beta,
            flight_path_angle_rad=gamma_air,
            throttle=self.surfaces.delta_t,
            power_w=electrical_power_w(self.surfaces.delta_t, self.cfg.aero),
            energy_wh=self.energy_wh,
            wind_true_ned=self.wind_now,
            crashed=self.crashed,
        )

    @property
    def air_data(self) -> AirData:
        return self.air

    # ------------------------------------------------------------------ internals
    def _sample_sensors(self) -> None:
        cfg = self.cfg
        phi, theta, psi = quat_to_euler(*self.x[6:10])
        pos = (self.x[0], self.x[1], self.x[2])
        cam: Optional[CameraFrame] = None
        if self.t >= self._next_camera - 1e-9:
            cam = CameraFrame(
                frame_id=f"CAM-{int(round(self.t * 1000)):08d}",
                capture_time=self.t,
                image=self.renderer.render(pos, (phi, theta, psi)),
                position_ned=pos,
                attitude_rpy=(phi, theta, psi),
                intrinsics=cfg.camera,
            )
            self._next_camera += cfg.camera_period_s
        m = self.sensors.measure(self.t, pos, (phi, theta, psi), (self.x[10], self.x[11], self.x[12]),
                                 self.air.specific_force_body, self.air.airspeed, cam)
        self.delay.push(m)
        self._next_sensor += cfg.sensor_period_s

    def _deliver(self) -> SensorFrame:
        m = self.delay.pop(self.t)
        self._seq += 1
        return SensorFrame(
            header=Header(msg_id=f"SF-{self._seq:06d}", source="M01", stamp=self.t),
            capture_time=m.capture_time,
            imu=ImuSample(accel_mps2=m.accel_mps2, gyro_radps=m.gyro_radps),
            airspeed_mps=m.airspeed_mps,
            gnss_position_ned=m.gnss_position_ned,
            ahrs_attitude_rpy=m.ahrs_attitude_rpy,
            camera=m.camera,
            injected_delay_s=self.t - m.capture_time,
        )
