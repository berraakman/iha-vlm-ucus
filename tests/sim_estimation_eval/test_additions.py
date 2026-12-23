from __future__ import annotations

import dataclasses
import json
import threading
import time
import urllib.request

import numpy as np
import pytest

from uavlm.eval.baseline_b0 import L1PidController
from uavlm.eval.methods import build_method, default_modules, register_method
from uavlm.eval.runner import run_single
from uavlm.eval.viewer_server import build_index, serve
from uavlm.interfaces import ControlSequence
from uavlm.runtime import MissionLoop
from uavlm.sim.camera import GroundRenderer, default_intrinsics

from .conftest import SCENARIOS


class SlowController(L1PidController):
    """Takes longer than its own validity window: every solution arrives late."""

    def solve(self, reference, state, platform, now) -> ControlSequence:  # type: ignore[override]
        seq = super().solve(reference, state, platform, now)
        time.sleep(0.004)
        return dataclasses.replace(seq, valid_until=now + 0.002)


def test_late_solutions_fall_back_to_loiter(depo, platform, sim_cfg):
    mods = default_modules(platform, sim_cfg, controller=SlowController())
    loop = MissionLoop(mods, platform)
    loop.start(depo)
    for _ in range(30):
        loop.step()
    rec = loop.finish()
    assert set(rec.cols["mode"]) == {"fallback"}
    assert any("expired" in k for k in rec.gate_reasons)
    assert not rec.crashed


def test_step_api_matches_run(waypoints, platform, sim_cfg):
    a = MissionLoop(build_method("B0", platform, sim_cfg), platform).run(waypoints)
    loop = MissionLoop(build_method("B0", platform, sim_cfg), platform)
    loop.start(waypoints)
    n = 0
    while not loop.step():
        n += 1
        assert loop.goal is None or loop.goal.goal_id.startswith("g")
    b = loop.finish()
    assert a.end_time == b.end_time and a.mission_complete and b.mission_complete


def test_traced_run_writes_camera_and_tracker(tmp_path):
    row = run_single(SCENARIOS / "depo_gozlem.yaml", "B0+fake-perception", {"cloud_cover": 0.4, "wind_mps": 5},
                     1, tmp_path / "r")
    d = tmp_path / "r"
    assert row["success"] == 1.0 and row["cond_cloud_cover"] == 0.4
    for f in ("trace.jsonl", "truth.jsonl", "tracker.json", "metrics.json", "flight.png"):
        assert (d / f).exists(), f
    pngs = list((d / "camera").glob("CAM-*.png"))
    assert len(pngs) >= 50
    lines = [json.loads(x) for x in (d / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    cams = [x["msg"]["camera"]["frame_id"] for x in lines if x["type"] == "SensorFrame" and x["msg"]["camera"]]
    assert all((d / "camera" / f"{c}.png").exists() for c in cams)
    tr = json.loads((d / "tracker.json").read_text(encoding="utf-8"))
    assert [g["status"] for g in tr["goals"].values()] == ["completed"] * 3 and tr["events"]


def test_cloud_cover_hides_ground():
    from uavlm.sim import load_scenario

    world = load_scenario(SCENARIOS / "depo_gozlem.yaml").world
    clear = GroundRenderer(world, default_intrinsics(), 0.0).render((0, 0, -100), (0, 0, 0))
    cover = []
    for n in range(-600, 900, 150):
        img = GroundRenderer(world, default_intrinsics(), 0.5).render((n, 0, -100), (0, 0, 0))
        cover.append(np.mean(np.all(img > 230, axis=2)))
    assert np.mean(np.all(clear > 230, axis=2)) < 0.05
    assert 0.25 < np.mean(cover) < 0.75


def test_condition_factors_reach_only_factories_that_accept_them(platform, sim_cfg):
    seen = {}

    def factory(p, c, condition=None):
        seen.update(condition or {})
        return default_modules(p, c)

    register_method("test-with-condition", factory)
    build_method("test-with-condition", platform, sim_cfg, {"wrong_claims": 2})
    assert seen == {"wrong_claims": 2}
    with pytest.raises(ValueError):
        build_method("B0", platform, sim_cfg, {"wrong_claims": 2})


def test_viewer_server(tmp_path):
    run_single(SCENARIOS / "waypoints_manual.yaml", "B0", {}, 0, tmp_path / "a")
    idx = build_index(tmp_path)
    assert [r["id"] for r in idx["runs"]] == ["a"] and idx["runs"][0]["success"] == 1.0
    httpd = serve(tmp_path, 0)
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        assert b"viewer.js" in urllib.request.urlopen(base + "/").read()
        assert json.loads(urllib.request.urlopen(base + "/api/index.json").read())["runs"][0]["id"] == "a"
        assert urllib.request.urlopen(base + "/runs/a/trace.jsonl").read().startswith(b'{"type": "Scenario"')
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/runs/../../pyproject.toml")
        req = urllib.request.Request(base + "/api/run", data=json.dumps({"scenario": "../x.yaml"}).encode(),
                                     method="POST")
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(req)
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_gimbal_keeps_observed_target_in_view(depo, platform, sim_cfg):
    """While a goal is being observed (orbiting), the camera must actually see the target."""
    from uavlm.runtime.fakes import GeometricCoverageProjector

    loop = MissionLoop(build_method("B0+fake-perception", platform, sim_cfg), platform)
    loop.start(depo)
    seen, frames = 0, 0
    proj = GeometricCoverageProjector()
    while not loop.step():
        if loop.goal is not None and loop.goal.goal_id == "g1-depot" and loop.last_camera is not None:
            if abs(loop.last_camera.capture_time - loop.time) < 0.15:
                frames += 1
                seen += "depot" in proj.project(loop.last_camera, loop.state, depo.world).visible_object_ids
    loop.finish()
    assert frames >= 20 and seen / frames > 0.9
