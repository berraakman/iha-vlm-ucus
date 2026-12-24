import json

import numpy as np
import pytest
from numpy.typing import NDArray

from uavlm.interfaces import MissionCommand, SemanticPlan
from uavlm.language.backends import BackendError, VlmReply
from uavlm.language.bench import make_wrongmap_cases, truth_world
from uavlm.language.interpreter import CallRecord, InterpreterConfig, VlmSceneInterpreter
from uavlm.language.schema import VlmOutputError
from uavlm.language.second_look import detection_prompt, overlap, parse_detections
from uavlm.perception.synthetic import SyntheticView, demo_world, make_state, render_view

WORLD = demo_world()
CASES = {c.case_id: c for c in make_wrongmap_cases(WORLD)}


class Fixed:
    model = "fake"

    def __init__(self, text: str | None) -> None:
        self.text = text
        self.users: list[str] = []

    def generate(self, system: str, user: str, image: NDArray[np.uint8] | None) -> VlmReply:
        self.users.append(system + user)
        if self.text is None:
            msg = "down"
            raise BackendError(msg, 1.0)
        return VlmReply(text=self.text, model=self.model, latency_s=2.0)


def scene(case_id: str) -> SyntheticView:
    c = CASES[case_id]
    truth = truth_world(c.truth, (c.north, c.east), c.heading_deg)
    return render_view(truth, make_state(c.north, c.east, c.heading_deg), cloud=c.cloud)


def norm(view: SyntheticView, name: str) -> list[float]:
    k = view.camera.intrinsics
    x1, y1, x2, y2 = view.gt_boxes[name]
    return [
        1000 * x1 / k.width,
        1000 * y1 / k.height,
        1000 * x2 / k.width,
        1000 * y2 / k.height,
    ]


def detection(kind: str, box: list[float]) -> dict[str, object]:
    return {"kind": kind, **dict(zip(("x_min", "y_min", "x_max", "y_max"), box, strict=True))}


def look(
    view: SyntheticView,
    depot_box: list[float] | None,
    found: list[tuple[str, list[float]]] | None,
) -> tuple[SemanticPlan, CallRecord]:
    claim = {
        "object": "depot",
        "relation": "visible" if depot_box is not None else "not_visible",
        "bbox": depot_box,
        "confidence": 0.9,
    }
    answer = {
        "phase": "transit",
        "subgoals": [
            {"kind": "observe", "target": "depot"},
            {"kind": "goto", "target": "bridge"},
            {"kind": "return", "target": "home"},
        ],
        "claims": [claim],
    }
    second = None if found is None else json.dumps({"objects": [detection(k, b) for k, b in found]})
    interp = VlmSceneInterpreter(Fixed(json.dumps(answer)), detector=Fixed(second))
    mission = MissionCommand("m", CASES["moved-0"].mission, 0.0)
    plan = interp.interpret(mission, view.camera, view.state, WORLD)
    assert interp.last_call is not None
    return plan, interp.last_call


def test_unmapped_building_on_the_path_is_reported() -> None:
    view = scene("extra_on-0")
    plan, _ = look(view, None, [("building", norm(view, "extra"))])
    assert [c.subject for c in plan.claims] == ["depot", "unknown_object"]
    assert plan.claims[1].region_center_ne is not None


def test_unmapped_building_off_the_path_is_still_ignored() -> None:
    view = scene("extra_off-0")
    plan, _ = look(view, None, [("building", norm(view, "extra"))])
    assert [c.subject for c in plan.claims] == ["depot"]


@pytest.mark.parametrize("found", [[], [("other", [100.0, 100.0, 200.0, 200.0])]])
def test_invented_target_away_from_the_map_is_withdrawn(
    found: list[tuple[str, list[float]]],
) -> None:
    plan, rec = look(scene("missing-0"), [50, 50, 300, 300], found)
    assert plan.claims[0].relation == "not_visible"
    assert plan.phase == "search"
    assert len(rec.second_look) == 1


def test_moved_target_seen_twice_is_kept_and_not_reported_again() -> None:
    view = scene("moved-0")
    box = norm(view, "depot")
    plan, rec = look(view, box, [("building", box)])
    assert [(c.subject, c.relation) for c in plan.claims] == [("depot", "visible")]
    assert rec.second_look == []
    assert any("haritadaki yerinden" in u for u in plan.uncertainties)


def test_box_on_the_lookalike_moves_to_the_building_at_the_map_position() -> None:
    view = scene("decoy-0")
    depot, decoy = norm(view, "depot"), norm(view, "decoy")
    plan, rec = look(view, decoy, [("building", decoy), ("building", depot)])
    assert plan.claims[0].subject == "depot"
    assert rec.claim_bboxes[plan.claims[0].claim_id] == pytest.approx(view.gt_boxes["depot"])


def test_target_at_the_map_position_does_not_need_the_second_look() -> None:
    view = scene("decoy-0")
    plan, _ = look(view, norm(view, "depot"), [])
    assert plan.claims[0].relation == "visible"


@pytest.mark.parametrize("found", [None, [("spaceship", [1.0, 1.0, 2.0, 2.0])]])
def test_failed_second_look_leaves_the_answer_alone(
    found: list[tuple[str, list[float]]] | None,
) -> None:
    plan, rec = look(scene("missing-0"), [50, 50, 300, 300], found)
    assert plan.claims[0].relation == "visible"
    assert not rec.stale
    assert any("second look" in e for e in rec.errors)


def test_second_look_time_counts_as_latency() -> None:
    plan, rec = look(scene("missing-0"), None, [])
    assert plan.latency_s == pytest.approx(4.0)
    assert rec.second_look_s == pytest.approx(2.0)


def test_detector_never_hears_about_the_map_or_the_mission() -> None:
    text = " ".join(detection_prompt()).lower()
    assert not any(word in text for word in ("depot", "depo ", "mission", "heading"))


def test_detection_parsing_and_overlap() -> None:
    text = json.dumps({"objects": [detection("building", [5, 5, 5, 9])]})
    assert parse_detections(text) == []
    with pytest.raises(VlmOutputError):
        parse_detections('{"objects": [{"kind": "building", "bbox": [1, 2]}]}')
    assert overlap([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(0.5)
    assert overlap([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0


@pytest.mark.parametrize(("south_m", "calls"), [(0.0, 1), (400.0, 0)])
def test_flight_setting_looks_again_only_when_a_target_should_be_in_view(
    south_m: float, calls: int
) -> None:
    depot = next(o for o in WORLD.objects if o.object_id == "depot")
    state = make_state(depot.position_ned[0] - south_m, depot.position_ned[1], 0.0)
    view = render_view(WORLD, state)
    steps = [{"kind": "observe", "target": "depot"}, {"kind": "return", "target": "home"}]
    answer = json.dumps({"phase": "transit", "subgoals": steps, "claims": []})
    detector = Fixed('{"objects": []}')
    config = InterpreterConfig(second_look_only_near_target=True)
    interp = VlmSceneInterpreter(Fixed(answer), config, detector=detector)
    mission = MissionCommand("m", "Depoyu gözlemle, sonra eve dön.", 0.0)
    interp.interpret(mission, view.camera, view.state, WORLD)
    assert len(detector.users) == calls
