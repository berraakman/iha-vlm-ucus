"""YAML loaders for configs/platform.yaml and configs/scenarios/*.yaml.

YAML uses degrees where humans write angles (keys ending in ``_deg``); everything
returned uses the interface conventions (radians, NED metres, seconds).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from uavlm.interfaces import CameraIntrinsics, MissionCommand, PlatformLimits, Scenario, WorldMap, WorldObject
from uavlm.sim.aerosonde import AeroParams
from uavlm.sim.camera import default_intrinsics

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PLATFORM = REPO_ROOT / "configs" / "platform.yaml"


@dataclass(frozen=True)
class SensorNoise:
    gnss_pos_std_m: tuple[float, float, float] = (1.5, 1.5, 3.0)
    airspeed_std_mps: float = 0.4
    attitude_std_rad: tuple[float, float, float] = (0.01, 0.01, 0.03)
    accel_std_mps2: float = 0.15
    gyro_std_radps: float = 0.005


@dataclass(frozen=True)
class SimConfig:
    """Simulator-only settings (not part of the interface contract)."""

    aero: AeroParams = AeroParams()
    integration_dt_s: float = 0.02
    sensor_period_s: float = 0.1
    camera_period_s: float = 1.0
    camera: CameraIntrinsics = field(default_factory=default_intrinsics)
    noise: SensorNoise = SensorNoise()
    gust_time_constant_s: float = 3.0
    min_safe_altitude_m: float = 30.0
    nominal_trim_throttle: float = 0.22  # published to controllers as a design value
    nominal_trim_pitch_rad: float = 0.05
    cloud_cover: float = 0.0  # 0..1 share of the ground hidden from the camera (test condition "bulut")
    gimbal_max_tilt_rad: float = math.radians(60.0)  # ROI pointing limit from nadir


def _deg_or_rad(d: dict[str, Any], key: str) -> float:
    if f"{key}_deg" in d:
        return math.radians(float(d[f"{key}_deg"]))
    return float(d[f"{key}_rad"])


def _vec3(v: Any) -> tuple[float, float, float]:
    a, b, c = (float(x) for x in v)
    return (a, b, c)


def load_platform(path: str | Path = DEFAULT_PLATFORM) -> PlatformLimits:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    env = raw["envelope"]
    energy = raw["energy"]
    sim = raw.get("sim", {})
    return PlatformLimits(
        name=str(raw["name"]),
        v_min_mps=float(env["v_min_mps"]),
        v_max_mps=float(env["v_max_mps"]),
        v_cruise_mps=float(env["v_cruise_mps"]),
        bank_max_rad=_deg_or_rad(env, "bank_max"),
        climb_angle_max_rad=_deg_or_rad(env, "climb_angle_max"),
        descent_angle_max_rad=_deg_or_rad(env, "descent_angle_max"),
        mass_kg=float(raw["mass_kg"]),
        battery_wh=float(energy["battery_wh"]),
        cruise_power_w=float(energy["cruise_power_w"]),
        min_safe_altitude_m=float(env.get("min_safe_altitude_m", 30.0)),
        nominal_trim_throttle=float(sim.get("nominal_trim_throttle", 0.22)),
        nominal_trim_pitch_rad=math.radians(float(sim.get("nominal_trim_pitch_deg", 3.0))),
        motor_max_power_w=float(energy.get("motor_max_power_w", 1200.0)),
        prop_efficiency=float(energy.get("prop_efficiency", 0.6)),
        avionics_power_w=float(energy.get("avionics_power_w", 15.0)),
    )


def load_sim_config(path: str | Path = DEFAULT_PLATFORM) -> SimConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    sim = raw.get("sim", {})
    aero = replace(AeroParams(), mass_kg=float(raw["mass_kg"]),
                   prop_efficiency=float(raw["energy"].get("prop_efficiency", 0.6)),
                   motor_max_power_w=float(raw["energy"].get("motor_max_power_w", 1200.0)),
                   avionics_power_w=float(raw["energy"].get("avionics_power_w", 15.0)),
                   **{k: float(v) for k, v in sim.get("aero_overrides", {}).items()})
    cam = sim.get("camera", {})
    noise = sim.get("noise", {})
    att_deg = noise.get("attitude_std_deg", [0.6, 0.6, 1.7])
    return SimConfig(
        aero=aero,
        integration_dt_s=float(sim.get("integration_dt_s", 0.02)),
        sensor_period_s=float(sim.get("sensor_period_s", 0.1)),
        camera_period_s=float(sim.get("camera_period_s", 1.0)),
        camera=default_intrinsics(int(cam.get("width", 160)), int(cam.get("height", 120)),
                                  float(cam.get("hfov_deg", 70.0))),
        noise=SensorNoise(
            gnss_pos_std_m=_vec3(noise.get("gnss_pos_std_m", [1.5, 1.5, 3.0])),
            airspeed_std_mps=float(noise.get("airspeed_std_mps", 0.4)),
            attitude_std_rad=tuple(math.radians(float(a)) for a in att_deg),  # type: ignore[arg-type]
            accel_std_mps2=float(noise.get("accel_std_mps2", 0.15)),
            gyro_std_radps=float(noise.get("gyro_std_radps", 0.005)),
        ),
        gust_time_constant_s=float(sim.get("gust_time_constant_s", 3.0)),
        min_safe_altitude_m=float(raw["envelope"].get("min_safe_altitude_m", 30.0)),
        nominal_trim_throttle=float(sim.get("nominal_trim_throttle", 0.22)),
        nominal_trim_pitch_rad=math.radians(float(sim.get("nominal_trim_pitch_deg", 3.0))),
        gimbal_max_tilt_rad=math.radians(float(cam.get("gimbal_max_tilt_deg", 60.0))),
    )


def load_scenario(path: str | Path) -> Scenario:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    world_raw = raw["world"]
    objects = tuple(
        WorldObject(
            object_id=str(o["object_id"]),
            name=str(o["name"]),
            kind=str(o["kind"]),
            position_ned=_vec3(o["position_ned"]),
            radius_m=float(o.get("radius_m", 10.0)),
            tags=tuple(str(t) for t in o.get("tags", ())),
        )
        for o in world_raw["objects"]
    )
    m = raw["mission"]
    init = raw["initial"]
    return Scenario(
        scenario_id=str(raw["scenario_id"]),
        world=WorldMap(map_id=str(world_raw["map_id"]), objects=objects),
        mission=MissionCommand(mission_id=str(m["mission_id"]), text=str(m["text"]),
                               issued_at=float(m.get("issued_at", 0.0))),
        initial_position_ned=_vec3(init["position_ned"]),
        initial_heading_rad=_deg_or_rad(init, "heading"),
        initial_airspeed_mps=float(init["airspeed_mps"]),
        wind_ned=_vec3(raw.get("wind_ned", (0, 0, 0))),
        gust_std_mps=float(raw.get("gust_std_mps", 0.0)),
        sensor_delay_s=float(raw.get("sensor_delay_s", 0.0)),
        mass_scale=float(raw.get("mass_scale", 1.0)),
        drag_scale=float(raw.get("drag_scale", 1.0)),
        duration_s=float(raw.get("duration_s", 300.0)),
        seed=int(raw.get("seed", 0)),
    )


def wind_from(speed_mps: float, from_deg: float) -> tuple[float, float, float]:
    """Wind vector (NED, where the air goes) for a wind blowing FROM compass direction from_deg."""
    to = math.radians(from_deg + 180.0)
    return (speed_mps * math.cos(to), speed_mps * math.sin(to), 0.0)
