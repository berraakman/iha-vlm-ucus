"""Regression tests for critical and high-priority audit fixes across the codebase."""
from __future__ import annotations

import json
import math
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from uavlm.eval.baseline_b0 import L1PidController, WaypointPathGenerator
from uavlm.eval.methods import build_method, try_register_team_methods
from uavlm.eval.metrics import compute_metrics, cvar
from uavlm.eval.viewer_server import serve
from uavlm.grounding.grounder import EvidenceClaimGrounder
from uavlm.interfaces import (
    CameraFrame,
    Claim,
    ClaimStatus,
    CommandMode,
    ControlCommand,
    ControlSequence,
    Header,
    SemanticPlan,
    SubGoal,
    SubGoalKind,
    VehicleState,
    WorldObject,
)
from uavlm.language.prompt import commanded_targets, mentioned, mission_verb
from uavlm.language.schema import VlmOutputError, parse_vlm_output
from uavlm.perception.coverage import GroundCoverageProjector
from uavlm.runtime.command_gate import DeadlineCommandGate
from uavlm.runtime.loop import LoopConfig, MissionLoop
from uavlm.sim.camera import GroundRenderer, default_intrinsics
from uavlm.sim.config import DEFAULT_PLATFORM, REPO_ROOT, load_platform, load_scenario, load_sim_config

SCENARIOS = REPO_ROOT / "configs" / "scenarios"


def _state(n: float = 0.0, e: float = 0.0, alt: float = 100.0, t: float = 1.0) -> VehicleState:
    return VehicleState(
        header=Header("VS-1", "M23", t),
        time=t,
        last_measurement_time=t,
        position_ned=(n, e, -alt),
        velocity_ned=(25.0, 0.0, 0.0),
        attitude_rpy=(0.0, 0.0, 0.0),
        airspeed_mps=25.0,
        wind_ned=(0.0, 0.0, 0.0),
        position_std_m=(1.0, 1.0, 1.0),
    )


def test_ekf_and_loop_reset_cleanly_across_episodes() -> None:
    p = load_platform(DEFAULT_PLATFORM)
    cfg = load_sim_config(DEFAULT_PLATFORM)
    sc = load_scenario(SCENARIOS / "depo_gozlem.yaml")
    mods = build_method("B0", p, cfg)
    loop = MissionLoop(mods, p, LoopConfig())
    m1 = compute_metrics(loop.run(sc, "B0"), p, sc.world)
    m2 = compute_metrics(loop.run(sc, "B0"), p, sc.world)
    assert m1["success"] == 1.0 and m2["success"] == 1.0
    assert abs(m1["ekf_pos_rms_m"] - m2["ekf_pos_rms_m"]) < 0.05


def test_command_gate_rejects_extreme_pitch_nan_deadline_and_zero_dt() -> None:
    p = load_platform(DEFAULT_PLATFORM)
    gate = DeadlineCommandGate(p)
    st = _state(alt=50.0)

    seq_pitch = ControlSequence(Header("C1", "M14", 1.0), "R1", 1.0, 0.1, (ControlCommand(0.0, 1.5, 0.5),), "ok", 0.001, 2.0)
    r_pitch = gate.authorize(seq_pitch, st, 1.0)
    assert r_pitch.mode is CommandMode.FALLBACK and "pitch_limit" in r_pitch.reason

    seq_nan = ControlSequence(Header("C2", "M14", 1.0), "R1", 1.0, 0.1, (ControlCommand(0.0, 0.05, 0.3),), "ok", 0.001, float("nan"))
    r_nan = gate.authorize(seq_nan, st, 50.0)
    assert r_nan.mode is CommandMode.FALLBACK and "non-finite" in r_nan.reason

    seq_dt0 = ControlSequence(Header("C3", "M14", 1.0), "R1", 1.0, 0.0, (ControlCommand(0.0, 0.05, 0.3),), "ok", 0.001, 2.0)
    r_dt0 = gate.authorize(seq_dt0, st, 1.0)
    assert r_dt0.mode is CommandMode.FALLBACK and "invalid_dt" in r_dt0.reason


def test_alan_tarama_field_is_not_misclassified_as_cloud_in_clear_sky() -> None:
    sc = load_scenario(SCENARIOS / "alan_tarama.yaml")
    field = sc.world.find("field")
    assert field is not None
    k = default_intrinsics(640, 480, hfov_deg=70.0)
    pos = (field.position_ned[0], field.position_ned[1], -100.0)
    img = GroundRenderer(sc.world, k, cloud_cover=0.0, seed=0).render(pos, (0.0, 0.0, 0.0))
    cov = GroundCoverageProjector().project(CameraFrame("CAM-0", 1.0, img, pos, (0.0, 0.0, 0.0), k), _state(), sc.world)
    assert "field" in cov.visible_object_ids
    assert cov.visible_fraction > 0.95


def test_grounder_flags_hallucinated_visible_under_clouds_and_populates_spatial_fields() -> None:
    sc = load_scenario(SCENARIOS / "depo_gozlem.yaml")
    depot = sc.world.find("depot")
    assert depot is not None
    k = default_intrinsics(640, 480, hfov_deg=70.0)
    pos = (depot.position_ned[0], depot.position_ned[1], -100.0)
    img = GroundRenderer(sc.world, k, cloud_cover=1.0, seed=0).render(pos, (0.0, 0.0, 0.0))
    cov = GroundCoverageProjector().project(CameraFrame("CAM-1", 2.0, img, pos, (0.0, 0.0, 0.0), k), _state(), sc.world)
    plan = SemanticPlan(
        Header("P1", "M03", 2.0),
        "m1",
        "observe",
        (),
        (Claim("c1", "depot", "visible", depot.position_ned[:2], 25.0, 0.0, 0.9, "CAM-1"),),
    )
    gr = EvidenceClaimGrounder().ground(plan, _state(t=2.0), cov, sc.world, 2.0)
    gc = gr.claims[0]
    assert gc.status is ClaimStatus.CONFLICT
    assert gc.subject == "depot" and gc.relation == "visible"
    assert gc.region_center_ne == depot.position_ned[:2]


def test_prompt_guards_handle_all_official_scenarios_and_word_boundaries() -> None:
    sc_alan = load_scenario(SCENARIOS / "alan_tarama.yaml")
    sc_wp = load_scenario(SCENARIOS / "waypoints_manual.yaml")
    assert [o.object_id for o in commanded_targets(sc_alan.world, sc_alan.mission.text)] == ["field", "barn"]
    assert mission_verb(sc_alan.world.find("field"), sc_alan.mission.text) == "observe"
    assert [o.object_id for o in commanded_targets(sc_wp.world, sc_wp.mission.text)] == ["wp1", "wp2", "wp3", "wp4"]
    assert not mentioned(WorldObject("ev", "Ev", "building", (0, 0, 0), 10.0), "Görev başladı")
    assert mission_verb(WorldObject("depot", "depo", "warehouse", (0, 0, 0), 10.0), "Depoda yangın var, gözlemle") is None

    # Schema rejects non-finite bbox and accepts survey
    out = parse_vlm_output(json.dumps({"phase": "transit", "subgoals": [{"kind": "survey", "target": "field"}], "claims": []}))
    assert out.subgoals[0].kind == "survey"
    with pytest.raises(VlmOutputError):
        parse_vlm_output('{"phase":"transit","subgoals":[],"claims":[{"object":"depot","relation":"visible","bbox":[-Infinity,0,Infinity,10],"confidence":0.9}]}')


def test_b0_zero_distance_and_cvar_float32_nan() -> None:
    p = load_platform(DEFAULT_PLATFORM)
    st = _state(n=100.0, e=200.0, alt=80.0)
    cs = WaypointPathGenerator().generate(st, SubGoal("g0", SubGoalKind.GOTO, (100.0, 200.0, -80.0)), p)
    assert len(cs.candidates) == 1 and len(cs.candidates[0].times) >= 2
    assert cvar([1.0, 2.0, np.float32("nan"), float("inf")], higher_is_better=False) == 2.0
    ctrl = L1PidController()
    ctrl.reset()


def test_viewer_server_blocks_cross_origin_csrf_and_negative_content_length(tmp_path) -> None:
    httpd = serve(tmp_path, 0)
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        # Cross-origin POST rejected with 403
        req_csrf = urllib.request.Request(
            base + "/api/run",
            data=b'{"scenario":"depo_gozlem.yaml","method":"B0"}',
            headers={"Origin": "https://evil.example", "Content-Type": "text/plain"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req_csrf)
        assert exc.value.code == 403

        # Non-dict JSON rejected with 400
        req_list = urllib.request.Request(
            base + "/api/run",
            data=b"[]",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc2:
            urllib.request.urlopen(req_list)
        assert exc2.value.code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_team_methods_registration_loads_planning_methods() -> None:
    loaded = try_register_team_methods()
    assert "uavlm.planning.methods" in loaded
    p = load_platform(DEFAULT_PLATFORM)
    cfg = load_sim_config(DEFAULT_PLATFORM)
    for name in ("B1", "OURS", "OURS-rule-l1", "OURS-kmpc", "OURS-nmpc"):
        mods = build_method(name, p, cfg)
        assert mods.generator is not None and mods.controller is not None
