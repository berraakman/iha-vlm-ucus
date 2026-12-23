"""C1 ground projection and the grounding step of the interpreter (map notes, path corridor). No model needed."""
from __future__ import annotations

import json
import math
from typing import Optional

import numpy as np
import pytest

from uavlm.grounding.projection import (
    box_footprint, compass_tr, ground_to_pixel, in_image, pixel_to_ground, rotation_body_to_ned,
)
from uavlm.interfaces import CameraFrame, MissionCommand, WorldMap, WorldObject
from uavlm.language.backends import VlmReply
from uavlm.language.interpreter import VlmSceneInterpreter
from uavlm.perception.synthetic import default_intrinsics, demo_world, ground_to_pixel as synth_g2p, make_state

K = default_intrinsics()


def cam(n: float = 0.0, e: float = 0.0, h: float = 100.0, roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0) -> CameraFrame:
    return CameraFrame("cam-t", 0.0, None, (n, e, -h), (math.radians(roll), math.radians(pitch), math.radians(yaw)), K)


# ---------------------------------------------------------------- projection math
@pytest.mark.parametrize("yaw", [0.0, 35.0, 200.0])
def test_nadir_matches_the_synthetic_renderer(yaw: float) -> None:
    c = cam(10.0, -20.0, 100.0, yaw=yaw)
    for gn, ge in [(40.0, -5.0), (-30.0, -60.0), (10.0, -20.0)]:
        u, v = ground_to_pixel(gn, ge, c)  # type: ignore[misc]
        su, sv = synth_g2p(gn, ge, 10.0, -20.0, 100.0, math.radians(yaw), K)
        assert (u, v) == pytest.approx((su, sv), abs=1e-6)
        assert pixel_to_ground(u, v, c) == pytest.approx((gn, ge), abs=1e-6)


def test_round_trip_with_combined_attitude() -> None:
    c = cam(5.0, 7.0, 120.0, roll=12.0, pitch=-8.0, yaw=130.0)
    for u, v in [(100.0, 80.0), (512.0, 384.0), (900.0, 700.0)]:
        g = pixel_to_ground(u, v, c)
        assert g is not None
        assert ground_to_pixel(*g, c) == pytest.approx((u, v), abs=1e-6)


def test_signs_of_roll_and_pitch() -> None:
    centre = (K.cx, K.cy)
    right_down = pixel_to_ground(*centre, cam(roll=20.0))
    nose_up = pixel_to_ground(*centre, cam(pitch=20.0))
    assert right_down is not None and right_down[1] < -30 and abs(right_down[0]) < 1e-6  # +roll -> left (-E)
    assert nose_up is not None and nose_up[0] > 30 and abs(nose_up[1]) < 1e-6  # +pitch -> forward (+N)


def test_euler_order_yaw_then_roll() -> None:
    # heading east (yaw 90), right wing down: the nadir pixel looks to the aircraft's left = north
    g = pixel_to_ground(K.cx, K.cy, cam(roll=20.0, yaw=90.0))
    assert g is not None and g[0] > 30 and abs(g[1]) < 1e-6
    r = rotation_body_to_ned(0.1, 0.2, 0.3)
    assert r.T @ r == pytest.approx(np.eye(3))


def test_invalid_geometry_returns_none() -> None:
    assert pixel_to_ground(K.cx, K.cy, cam(h=0.0)) is None
    assert ground_to_pixel(10.0, 0.0, cam(h=-5.0)) is None
    assert pixel_to_ground(K.cx, 0.0, cam(pitch=60.0)) is None  # top of the image looks above the horizon
    assert pixel_to_ground(K.cx, K.cy, cam(pitch=84.0)) is not None  # 6 deg depression, 951 m: still valid
    assert pixel_to_ground(K.cx, K.cy, cam(h=300.0, pitch=84.0)) is None  # same ray from 300 m: 2854 m > range limit
    assert pixel_to_ground(K.cx, K.cy, cam(pitch=86.0)) is None  # 4 deg depression < 5 deg minimum
    assert ground_to_pixel(-500.0, 0.0, cam(pitch=80.0)) is None  # behind the camera


def test_box_footprint_and_corner_fallback() -> None:
    centre, r = box_footprint((462.0, 334.0, 562.0, 434.0), cam())
    assert centre == pytest.approx((0.0, 0.0), abs=1e-6) and r == pytest.approx(math.hypot(50, 50) * 100 / K.fx, rel=1e-6)
    centre, r = box_footprint((400.0, 0.0, 600.0, 400.0), cam(pitch=60.0))  # top corners above the horizon
    assert centre is not None and r is None


def test_compass_sectors_and_inward_margin() -> None:
    dirs = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    assert [compass_tr(n, e) for n, e in dirs] == [
        "kuzeyde", "kuzeydoğuda", "doğuda", "güneydoğuda", "güneyde", "güneybatıda", "batıda", "kuzeybatıda"]
    c = cam()
    assert not in_image((0.04 * K.width, K.cy), c, 0.05) and in_image((0.06 * K.width, K.cy), c, 0.05)
    assert not in_image(None, c)


# ---------------------------------------------------------------- interpreter grounding step
class Fake:
    model = "fake"

    def __init__(self, text: str) -> None:
        self.text = text

    def generate(self, system: str, user: str, image: Optional[np.ndarray]) -> VlmReply:
        return VlmReply(text=self.text, model=self.model, latency_s=0.1)


def run(claims: list[dict], subgoals: list[tuple[str, str]], n: float, e: float, hdg: float = 0.0,
        notes: Optional[list[str]] = None, with_camera: bool = True, phase: str = "transit",
        completed: tuple[tuple[str, str], ...] = ()):  # noqa: ANN202
    text = json.dumps({"phase": phase, "subgoals": [{"kind": k, "target": t} for k, t in subgoals],
                       "claims": claims, "uncertainties": notes or []})
    interp = VlmSceneInterpreter(Fake(text))
    interp.mark_completed_steps(completed)
    state = make_state(n, e, hdg)
    camera = CameraFrame("cam-t", 0.0, None, state.position_ned, state.attitude_rpy, K) if with_camera else None
    mission = MissionCommand("m", "Kırmızı çatılı depoyu gözlemle, sonra köprünün üzerinden geçip iniş bölgesine dön.", 0.0)
    plan = interp.interpret(mission, camera, state, demo_world())
    return plan, interp.last_call


def box_at(n: float, e: float, cn: float, ce: float, half_m: float = 15.0) -> list[float]:
    """0..1000 bbox around ground point (n, e) for a nadir camera at (cn, ce), heading north, 100 m."""
    u, v = synth_g2p(n, e, cn, ce, 100.0, 0.0, K)
    d = half_m * K.fx / 100.0
    return [(u - d) / K.width * 1000, (v - d) / K.height * 1000, (u + d) / K.width * 1000, (v + d) / K.height * 1000]


FULL = [("observe", "depot"), ("goto", "bridge"), ("return", "home")]
DEPOT = (620.0, 280.0)


def test_visible_target_away_from_map_gets_a_note_and_keeps_confidence() -> None:
    cn, ce = DEPOT[0] + 25, DEPOT[1] - 20
    claim = {"object": "depot", "relation": "visible", "bbox": box_at(DEPOT[0] + 50, DEPOT[1] - 40, cn, ce), "confidence": 0.9}
    plan, rec = run([claim, dict(claim)], FULL, cn, ce, notes=["Benzer bir yapı var."])
    assert rec is not None and len(rec.map_notes) == 1  # duplicate claim -> one note
    assert rec.map_notes[0] == "depo haritadaki yerinden 64 m kuzeybatıda görüldü."
    assert "Benzer bir yapı var." in plan.uncertainties  # model notes are kept
    assert plan.claims[0].confidence == 0.9
    assert plan.claims[0].region_center_ne == pytest.approx((DEPOT[0] + 50, DEPOT[1] - 40), abs=0.5)


def test_visible_target_at_map_position_gets_no_note() -> None:
    claim = {"object": "depot", "relation": "visible", "bbox": box_at(*DEPOT, DEPOT[0] - 10, DEPOT[1]), "confidence": 0.9}
    plan, rec = run([claim], FULL, DEPOT[0] - 10, DEPOT[1])
    assert rec is not None and rec.map_notes == [] and plan.uncertainties == ()
    assert plan.claims[0].region_radius_m == pytest.approx(math.hypot(15, 15), rel=1e-3)


def test_not_visible_target_in_view_gets_a_note_but_occluded_does_not() -> None:
    nv = {"object": "depot", "relation": "not_visible", "confidence": 0.9}
    _, rec = run([nv], FULL, DEPOT[0] - 10, DEPOT[1])
    assert rec is not None and rec.map_notes == ["Harita depo nesnesini görüş alanında gösteriyor ama görünmüyor."]
    _, rec = run([dict(nv, relation="occluded")], FULL, DEPOT[0] - 10, DEPOT[1])
    assert rec is not None and rec.map_notes == []
    _, rec = run([nv], FULL, DEPOT[0] - 300, DEPOT[1])  # far away: out of view, no note
    assert rec is not None and rec.map_notes == []


def test_non_target_claims_get_no_map_note() -> None:
    nv = {"object": "tower", "relation": "not_visible", "confidence": 0.9}
    _, rec = run([nv], FULL, 330.0, 130.0)
    assert rec is not None and rec.map_notes == []


def test_unknown_object_kept_on_path_and_dropped_off_path() -> None:
    cn, ce = 850.0, 300.0
    hdg = math.degrees(math.atan2(DEPOT[1] - ce, DEPOT[0] - cn))
    ahead = (cn + 35 * math.cos(math.radians(hdg)), ce + 35 * math.sin(math.radians(hdg)))
    on = {"object": "unknown_object", "relation": "visible", "bbox": box_at(*ahead, cn, ce), "confidence": 0.8}
    behind = {"object": "unknown_object", "relation": "visible", "bbox": box_at(cn + 40, ce + 20, cn, ce), "confidence": 0.8}
    plan, rec = run([on, behind], FULL, cn, ce)
    assert rec is not None and len(rec.dropped_claims) == 1
    assert [c.subject for c in plan.claims] == ["unknown_object"]


def test_unknown_object_dropped_without_subgoals_and_kept_without_camera() -> None:
    on = {"object": "unknown_object", "relation": "visible", "bbox": [450, 300, 550, 400], "confidence": 0.8}
    plan, rec = run([on], [], 100.0, 0.0, phase="done", completed=tuple(FULL))
    assert rec is not None and plan.claims == () and len(rec.dropped_claims) == 1
    plan, rec = run([on], FULL, 100.0, 0.0, with_camera=False)
    assert rec is not None and len(plan.claims) == 1 and rec.dropped_claims == []


def test_corridor_right_above_the_target() -> None:
    w = demo_world()
    interp = VlmSceneInterpreter(Fake("{}"))
    depot = w.find("depot")
    state = make_state(*DEPOT, 0.0)
    assert interp._on_path((DEPOT[0] + 30, DEPOT[1]), state, depot)  # noqa: SLF001
    assert not interp._on_path((DEPOT[0] + 90, DEPOT[1]), state, depot)  # noqa: SLF001
    assert not interp._on_path(None, state, depot)  # noqa: SLF001
