import math

import numpy as np
import pytest
from numpy.typing import NDArray

from uavlm.estimation import WindEKF
from uavlm.interfaces import Scenario, StateEstimator, VehicleState
from uavlm.sim import FixedWingSimulator, wind_from
from uavlm.sim.config import SimConfig

from .conftest import gate_cmd, with_


def _fly(
    sc: Scenario,
    sim_cfg: SimConfig,
    steps: int = 900,
) -> tuple[FixedWingSimulator, VehicleState, NDArray[np.float64], list[VehicleState]]:
    sim = FixedWingSimulator(sim_cfg)
    f = sim.reset(sc)
    ekf = WindEKF()
    assert isinstance(ekf, StateEstimator)
    s = ekf.update(f, 0.0)
    pos_err: list[float] = []
    states: list[VehicleState] = []
    for i in range(steps):
        roll = math.radians(25) * math.copysign(1, math.sin(i * 0.1 * 2 * math.pi / 40))
        f = sim.step(gate_cmd(roll, sim.trim.alpha + 0.02, sim.trim.delta_t + 0.03), 0.1)
        s = ekf.update(f, sim.t)
        states.append(s)
        pos_err.append(
            float(np.linalg.norm(np.subtract(s.position_ned, sim.ground_truth().position_ned)))
        )
    return sim, s, np.array(pos_err, dtype=np.float64), states


def test_position_and_wind(depo: Scenario, sim_cfg: SimConfig) -> None:
    sc = with_(depo, wind_ned=wind_from(8, 45))
    sim, s, err, _ = _fly(sc, sim_cfg)
    assert err[100:].mean() < 2.0
    assert float(np.linalg.norm(np.subtract(s.wind_ned[:2], sc.wind_ned[:2]))) < 1.5
    assert s.airspeed_mps == pytest.approx(sim.ground_truth().airspeed_mps, abs=1.5)


def test_contract_and_evidence_age(depo: Scenario, sim_cfg: SimConfig) -> None:
    sc = with_(depo, sensor_delay_s=0.3)
    _, s, err, states = _fly(sc, sim_cfg, steps=200)
    for st in states:
        assert st.last_measurement_time <= st.time
        assert st.header.parent_ids
        assert st.header.parent_ids[0].startswith("SF-")
    assert s.age_s == pytest.approx(0.3, abs=1e-6)
    assert err[50:].mean() < 3.0
