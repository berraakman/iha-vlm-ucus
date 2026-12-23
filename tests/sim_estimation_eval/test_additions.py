import dataclasses
import http.client
import json
import threading
import time
from collections.abc import Mapping
from http import HTTPStatus
from pathlib import Path
from typing import override

import numpy as np
import pytest

from uavlm.eval.baseline_b0 import L1PidController
from uavlm.eval.methods import build_method, default_modules, register_method
from uavlm.eval.runner import run_single
from uavlm.eval.viewer_server import build_index, serve
from uavlm.interfaces import ControlSequence, PlatformLimits, Reference, Scenario, VehicleState
from uavlm.runtime import MissionLoop
from uavlm.runtime.fakes import GeometricCoverageProjector
from uavlm.runtime.loop import ModuleSet
from uavlm.sim import load_scenario
from uavlm.sim.camera import GroundRenderer, default_intrinsics
from uavlm.sim.config import SimConfig

from .conftest import SCENARIOS


def _http_request(
    port: int,
    method: str,
    path: str,
    body: bytes | None = None,
) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    try:
        headers = {"Content-Type": "application/json"} if body is not None else {}
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


class SlowController(L1PidController):
    @override
    def solve(
        self,
        reference: Reference,
        state: VehicleState,
        platform: PlatformLimits,
        now: float,
    ) -> ControlSequence:
        seq = super().solve(reference, state, platform, now)
        time.sleep(0.004)
        return dataclasses.replace(seq, valid_until=now + 0.002)


def test_late_solutions_fall_back_to_loiter(
    depo: Scenario,
    platform: PlatformLimits,
    sim_cfg: SimConfig,
) -> None:
    mods = default_modules(platform, sim_cfg, controller=SlowController())
    loop = MissionLoop(mods, platform)
    loop.start(depo)
    for _ in range(30):
        loop.step()
    rec = loop.finish()
    assert set(rec.cols["mode"]) == {"fallback"}
    assert any("expired" in k for k in rec.gate_reasons)
    assert not rec.crashed


def test_step_api_matches_run(
    waypoints: Scenario,
    platform: PlatformLimits,
    sim_cfg: SimConfig,
) -> None:
    a = MissionLoop(build_method("B0", platform, sim_cfg), platform).run(waypoints)
    loop = MissionLoop(build_method("B0", platform, sim_cfg), platform)
    loop.start(waypoints)
    while not loop.step():
        assert loop.goal is None or loop.goal.goal_id.startswith("g")
    b = loop.finish()
    assert a.end_time == b.end_time
    assert a.mission_complete
    assert b.mission_complete


def test_traced_run_writes_camera_and_tracker(tmp_path: Path) -> None:
    row = run_single(
        SCENARIOS / "depo_gozlem.yaml",
        "B0+fake-perception",
        {"cloud_cover": 0.4, "wind_mps": 5},
        1,
        tmp_path / "r",
    )
    d = tmp_path / "r"
    assert row["success"] == 1.0
    assert row["cond_cloud_cover"] == 0.4
    for fname in ("trace.jsonl", "truth.jsonl", "tracker.json", "metrics.json", "flight.png"):
        assert (d / fname).exists(), fname
    pngs = list((d / "camera").glob("CAM-*.png"))
    assert len(pngs) >= 50
    lines = [json.loads(x) for x in (d / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    cams = [
        x["msg"]["camera"]["frame_id"]
        for x in lines
        if x["type"] == "SensorFrame" and x["msg"]["camera"]
    ]
    assert all((d / "camera" / f"{c}.png").exists() for c in cams)
    tr = json.loads((d / "tracker.json").read_text(encoding="utf-8"))
    assert [g["status"] for g in tr["goals"].values()] == ["completed"] * 3
    assert tr["events"]


def test_cloud_cover_hides_ground() -> None:
    world = load_scenario(SCENARIOS / "depo_gozlem.yaml").world
    clear = GroundRenderer(world, default_intrinsics(), 0.0).render((0, 0, -100), (0, 0, 0))
    cover: list[float] = []
    for n in range(-600, 900, 150):
        img = GroundRenderer(world, default_intrinsics(), 0.5).render((n, 0, -100), (0, 0, 0))
        cover.append(float(np.mean(np.all(img > 230, axis=2))))
    assert float(np.mean(np.all(clear > 230, axis=2))) < 0.05
    assert 0.25 < float(np.mean(cover)) < 0.75


def test_condition_factors_reach_only_factories_that_accept_them(
    platform: PlatformLimits,
    sim_cfg: SimConfig,
) -> None:
    seen: dict[str, object] = {}

    def factory(
        p: PlatformLimits,
        c: SimConfig,
        condition: Mapping[str, object] | None = None,
    ) -> ModuleSet:
        seen.update(condition or {})
        return default_modules(p, c)

    register_method("test-with-condition", factory)
    build_method("test-with-condition", platform, sim_cfg, {"wrong_claims": 2})
    assert seen == {"wrong_claims": 2}
    with pytest.raises(ValueError, match="cannot apply condition factors"):
        build_method("B0", platform, sim_cfg, {"wrong_claims": 2})


def test_viewer_server(tmp_path: Path) -> None:
    run_single(SCENARIOS / "waypoints_manual.yaml", "B0", {}, 0, tmp_path / "a")
    idx = build_index(tmp_path)
    assert [r["id"] for r in idx["runs"]] == ["a"]
    assert idx["runs"][0]["success"] == 1.0
    httpd = serve(tmp_path, 0)
    port = httpd.server_port
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        status, body = _http_request(port, "GET", "/")
        assert status == HTTPStatus.OK
        assert b"viewer.js" in body

        status, body = _http_request(port, "GET", "/api/index.json")
        assert status == HTTPStatus.OK
        assert json.loads(body)["runs"][0]["id"] == "a"

        status, body = _http_request(port, "GET", "/runs/a/trace.jsonl")
        assert status == HTTPStatus.OK
        assert body.startswith(b'{"type": "Scenario"')

        status, _ = _http_request(port, "GET", "/runs/../../pyproject.toml")
        assert status >= HTTPStatus.BAD_REQUEST

        payload = json.dumps({"scenario": "../x.yaml"}).encode()
        status, _ = _http_request(port, "POST", "/api/run", payload)
        assert status >= HTTPStatus.BAD_REQUEST
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_gimbal_keeps_observed_target_in_view(
    depo: Scenario,
    platform: PlatformLimits,
    sim_cfg: SimConfig,
) -> None:
    loop = MissionLoop(build_method("B0+fake-perception", platform, sim_cfg), platform)
    loop.start(depo)
    seen = 0
    frames = 0
    proj = GeometricCoverageProjector()
    while not loop.step():
        if (
            loop.goal is not None
            and loop.goal.goal_id == "g1-depot"
            and loop.last_camera is not None
            and abs(loop.last_camera.capture_time - loop.time) < 0.15
        ):
            frames += 1
            seen += (
                "depot" in proj.project(loop.last_camera, loop.state, depo.world).visible_object_ids
            )
    loop.finish()
    assert frames >= 20
    assert seen / frames > 0.9
