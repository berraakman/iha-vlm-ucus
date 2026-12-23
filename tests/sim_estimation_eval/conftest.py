import dataclasses
from pathlib import Path
from typing import Final

import pytest

from uavlm.interfaces import (
    AuthorizedCommand,
    CommandMode,
    ControlCommand,
    Header,
    PlatformLimits,
    Scenario,
)
from uavlm.sim import load_platform, load_scenario, load_sim_config
from uavlm.sim.config import REPO_ROOT, SimConfig

SCENARIOS: Final[Path] = REPO_ROOT / "configs" / "scenarios"


@pytest.fixture(scope="session")
def platform() -> PlatformLimits:
    return load_platform()


@pytest.fixture(scope="session")
def sim_cfg() -> SimConfig:
    return load_sim_config()


@pytest.fixture
def depo() -> Scenario:
    return load_scenario(SCENARIOS / "depo_gozlem.yaml")


@pytest.fixture
def waypoints() -> Scenario:
    return load_scenario(SCENARIOS / "waypoints_manual.yaml")


def gate_cmd(roll: float, pitch: float, throttle: float) -> AuthorizedCommand:
    return AuthorizedCommand(
        Header("AC-test", "M22", 0.0),
        ControlCommand(roll, pitch, throttle),
        CommandMode.NOMINAL,
        None,
        "test",
    )


def with_(sc: Scenario, **kw: object) -> Scenario:
    return dataclasses.replace(sc, **kw)
