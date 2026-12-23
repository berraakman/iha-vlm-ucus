import math

import pytest

from uavlm.interfaces import (
    AuthorizedCommand,
    CommandMode,
    ControlCommand,
    Header,
    Scenario,
    SensorFrame,
    Simulator,
    Vec3,
)
from uavlm.sim import (
    FixedWingSimulator,
    UnauthorizedCommandError,
    load_scenario,
    load_sim_config,
    wind_from,
)
from uavlm.sim.aerosonde import AeroParams, trim_level
from uavlm.sim.config import DEFAULT_PLATFORM, SimConfig

from .conftest import SCENARIOS, gate_cmd, with_


def test_protocol_and_reset(depo: Scenario, sim_cfg: SimConfig) -> None:
    sim = FixedWingSimulator(sim_cfg)
    assert isinstance(sim, Simulator)
    f = sim.reset(depo)
    assert isinstance(f, SensorFrame)
    assert f.camera is not None
    assert f.camera.image is not None
    assert f.camera.image.shape == (sim_cfg.camera.height, sim_cfg.camera.width, 3)
    gt = sim.ground_truth()
    assert gt.altitude_m == pytest.approx(100.0)
    assert gt.airspeed_mps == pytest.approx(25.0, abs=0.01)


def test_trim_holds_level_flight(depo: Scenario, sim_cfg: SimConfig) -> None:
    sim = FixedWingSimulator(sim_cfg)
    sim.reset(depo)
    for _ in range(200):
        sim.step(gate_cmd(0.0, sim.trim.alpha, sim.trim.delta_t), 0.1)
    gt = sim.ground_truth()
    assert gt.altitude_m == pytest.approx(100.0, abs=2.0)
    assert gt.airspeed_mps == pytest.approx(25.0, abs=1.0)


def test_coordinated_turn_rate(depo: Scenario, sim_cfg: SimConfig) -> None:
    sim = FixedWingSimulator(sim_cfg)
    sim.reset(depo)
    bank = math.radians(25)
    for _ in range(100):
        sim.step(gate_cmd(bank, sim.trim.alpha + 0.02, sim.trim.delta_t + 0.04), 0.1)
    psi0 = sim.ground_truth().heading_rad
    for _ in range(20):
        sim.step(gate_cmd(bank, sim.trim.alpha + 0.02, sim.trim.delta_t + 0.04), 0.1)
    gt = sim.ground_truth()
    rate = ((gt.heading_rad - psi0 + math.pi) % (2 * math.pi) - math.pi) / 2.0
    expected = 9.81 * math.tan(gt.attitude_rpy[0]) / gt.airspeed_mps
    assert rate == pytest.approx(expected, rel=0.15)
    assert abs(sim.truth_extras().beta_rad) < math.radians(3)


def test_only_gate_may_command(depo: Scenario, sim_cfg: SimConfig) -> None:
    sim = FixedWingSimulator(sim_cfg)
    sim.reset(depo)
    bad = AuthorizedCommand(
        Header("x", "M14", 0.0),
        ControlCommand(0, 0, 0.3),
        CommandMode.NOMINAL,
        None,
        "",
    )
    with pytest.raises(UnauthorizedCommandError):
        sim.step(bad, 0.1)


def test_sensor_delay_is_injected(depo: Scenario, sim_cfg: SimConfig) -> None:
    sim = FixedWingSimulator(sim_cfg)
    f = sim.reset(with_(depo, sensor_delay_s=0.3))
    for _ in range(10):
        f = sim.step(gate_cmd(0.0, sim.trim.alpha, sim.trim.delta_t), 0.1)
    assert f.injected_delay_s == pytest.approx(0.3, abs=1e-6)
    assert f.capture_time == pytest.approx(sim.t - 0.3, abs=1e-6)


def test_camera_frames_survive_delay(depo: Scenario, sim_cfg: SimConfig) -> None:
    sim = FixedWingSimulator(sim_cfg)
    sim.reset(with_(depo, sensor_delay_s=0.25))
    cams = [
        sim.step(gate_cmd(0.0, sim.trim.alpha, sim.trim.delta_t), 0.1).camera for _ in range(50)
    ]
    assert sum(c is not None for c in cams) >= 4


def test_model_uncertainty_changes_trim() -> None:
    p = AeroParams()
    nominal = trim_level(25.0, p)
    heavy = trim_level(25.0, p, mass_scale=1.2)
    draggy = trim_level(25.0, p, drag_scale=1.3)
    assert heavy.alpha > nominal.alpha
    assert draggy.delta_t > nominal.delta_t


def test_same_seed_is_deterministic(depo: Scenario, sim_cfg: SimConfig) -> None:
    sc = with_(depo, wind_ned=wind_from(6, 45), gust_std_mps=1.5, seed=3)
    out: list[tuple[Vec3, Vec3]] = []
    for _ in range(2):
        sim = FixedWingSimulator(sim_cfg)
        f = sim.reset(sc)
        for _ in range(50):
            f = sim.step(gate_cmd(0.1, sim.trim.alpha, sim.trim.delta_t), 0.1)
        out.append((sim.ground_truth().position_ned, f.gnss_position_ned))
    assert out[0] == out[1]


def test_scenarios_load() -> None:
    for p in SCENARIOS.glob("*.yaml"):
        sc = load_scenario(p)
        assert sc.world.objects
        assert sc.mission.text


def test_camera_pose_is_measured_not_true() -> None:
    sim = FixedWingSimulator(load_sim_config())
    frame = sim.reset(load_scenario(DEFAULT_PLATFORM.parent / "scenarios/depo_gozlem.yaml"))
    truth = sim.ground_truth()
    assert frame.camera is not None
    assert frame.camera.position_ned == frame.gnss_position_ned
    assert frame.camera.position_ned != truth.position_ned
    max_diff = max(
        abs(a - b) for a, b in zip(frame.camera.position_ned, truth.position_ned, strict=True)
    )
    assert max_diff < 20.0
