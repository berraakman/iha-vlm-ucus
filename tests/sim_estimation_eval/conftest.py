from __future__ import annotations

import dataclasses

import pytest

from uavlm.interfaces import AuthorizedCommand, CommandMode, ControlCommand, Header, PlatformLimits, Scenario
from uavlm.sim import load_platform, load_scenario, load_sim_config
from uavlm.sim.config import REPO_ROOT, SimConfig

SCENARIOS = REPO_ROOT / "configs" / "scenarios"


@pytest.fixture(scope="session")
def platform() -> PlatformLimits:
    return load_platform()


@pytest.fixture(scope="session")
def sim_cfg() -> SimConfig:
    return load_sim_config()


@pytest.fixture()
def depo() -> Scenario:
    return load_scenario(SCENARIOS / "depo_gozlem.yaml")


@pytest.fixture()
def waypoints() -> Scenario:
    return load_scenario(SCENARIOS / "waypoints_manual.yaml")


def gate_cmd(roll: float, pitch: float, throttle: float) -> AuthorizedCommand:
    """A command as the gate would emit it (tests of the plant only)."""
    return AuthorizedCommand(Header("AC-test", "M22", 0.0), ControlCommand(roll, pitch, throttle),
                             CommandMode.NOMINAL, None, "test")


def with_(sc: Scenario, **kw: object) -> Scenario:
    return dataclasses.replace(sc, **kw)
