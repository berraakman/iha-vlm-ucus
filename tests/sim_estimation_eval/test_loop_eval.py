from __future__ import annotations

import json
import math

from uavlm.eval.methods import build_method
from uavlm.eval.metrics import compute_metrics, cvar
from uavlm.eval.runner import Matrix, load_matrix, run_matrix
from uavlm.runtime import MissionLoop
from uavlm.sim import wind_from
from uavlm.sim.config import REPO_ROOT

from .conftest import with_


def test_stage1_waypoints_without_violations(waypoints, platform, sim_cfg):
    """Aşama 1 bitti ölçütü: elle verilen noktalardan sınır ihlali olmadan geçiş."""
    rec = MissionLoop(build_method("B0", platform, sim_cfg), platform).run(waypoints, "B0")
    m = compute_metrics(rec, platform, waypoints.world, sim_cfg.min_safe_altitude_m)
    assert m["success"] == 1.0 and m["goals_completed"] == 5
    assert m["envelope_violations"] == 0
    assert m["fallback_ratio"] == 0.0


def test_full_loop_with_disturbances_writes_trace(depo, platform, sim_cfg, tmp_path):
    sc = with_(depo, wind_ned=wind_from(8, 60), gust_std_mps=1.0, sensor_delay_s=0.1, mass_scale=1.2)
    rec = MissionLoop(build_method("B0+fake-perception", platform, sim_cfg), platform).run(sc, "B0", tmp_path)
    m = compute_metrics(rec, platform, sc.world, sim_cfg.min_safe_altitude_m)
    assert m["success"] == 1.0 and not m["crashed"]
    assert m["envelope_violation_s"] < 1.0
    assert m["evidence_linked_ratio"] == 1.0
    assert m["tracking_rms_m"] < 20.0
    assert m["energy_wh"] > 0
    types = {json.loads(line)["type"] for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()}
    assert {"Scenario", "SensorFrame", "VehicleState", "SemanticPlan", "GroundingResult", "CoverageEvidence",
            "CandidateSet", "Selection", "Reference", "ControlSequence", "AuthorizedCommand", "SubGoal"} <= types
    assert "M00-truth" not in (tmp_path / "trace.jsonl").read_text(encoding="utf-8")  # truth stays out


def test_cvar():
    assert cvar([1, 2, 3, 4, 10], higher_is_better=False, alpha=0.2) == 10
    assert cvar([0.0, 1, 1, 1, 1], higher_is_better=True, alpha=0.2) == 0.0
    assert math.isclose(cvar([1.0, 2.0], higher_is_better=False, alpha=0.1), 2.0)


def test_matrix_runner(tmp_path):
    m = load_matrix(REPO_ROOT / "configs/scenarios/matrices/smoke.yaml")
    assert [c[0] for c in m.conditions] == ["nominal", "wind_mps=8", "sensor_delay_s=0.3"]
    small = Matrix("t", m.scenarios, ("B0",), (0,), m.conditions[:2])
    out = run_matrix(small, tmp_path, workers=1, progress=False)
    import pandas as pd

    df = pd.read_csv(out / "results.csv")
    assert len(df) == 2 and set(df["condition_id"]) == {"nominal", "wind_mps=8"}
    assert (out / "summary.md").exists() and any((out / "plots").glob("*.png"))
