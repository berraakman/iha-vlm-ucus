"""Coverage, claim grounding, tilted-camera prompt line and counterfactuals (no model, no simulator)."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from uavlm.grounding.grounder import EvidenceClaimGrounder
from uavlm.grounding.projection import expected_in_view, image_footprint, point_in_polygon
from uavlm.interfaces import (
    CameraFrame, CandidateEvaluation, CandidateSet, Claim, ClaimStatus, EvaluationSet, GroundedClaim, GroundingResult,
    Header, SemanticPlan,
)
from uavlm.language.prompt import build_prompt, camera_line
from uavlm.perception.coverage import GroundCoverageProjector
from uavlm.perception.synthetic import DEFAULT_MISSION, default_intrinsics, demo_world, make_state, scene
from uavlm.xai.counterfactual import ClaimAwareSelector, claim_effects

W = demo_world()
DEPOT = (620.0, 280.0)
S = ClaimStatus


def cam(n: float, e: float, rpy: tuple[float, float, float] = (0.0, 0.0, 0.0), frame: str = "f1", t: float = 0.0,
        h: float = 100.0) -> CameraFrame:
    return CameraFrame(frame, t, None, (n, e, -h), rpy, default_intrinsics())


def claim(relation: str = "visible", centre=DEPOT, subject: str = "depot", frame: str = "f1", cid: str = "c1") -> Claim:  # noqa: ANN001
    return Claim(cid, subject, relation, centre, 20.0, 0.0, 0.9, frame)


def plan(*claims: Claim, stamp: float = 0.0) -> SemanticPlan:
    return SemanticPlan(Header(f"p{stamp}", "M03", stamp), "m", "transit", (), claims)


# ---------------------------------------------------------------- coverage
def test_nadir_coverage_lists_only_objects_in_the_image() -> None:
    cov = GroundCoverageProjector().project(cam(*DEPOT), make_state(*DEPOT, 0.0), W)
    assert cov.visible_object_ids == ("depot",) and cov.visible_fraction == 1.0
    assert len(cov.footprint_ne) >= 3 and point_in_polygon(DEPOT, cov.footprint_ne)
    assert not point_in_polygon((0.0, 0.0), cov.footprint_ne)


def test_strong_tilt_does_not_see_to_the_horizon() -> None:
    c = cam(420.0, 280.0, (0.0, math.radians(60.0), 0.0))  # looks north over the depot, top rays above the horizon
    poly = image_footprint(c)
    assert all(math.dist(p, (420.0, 280.0)) <= 600.5 for p in poly)
    assert point_in_polygon(DEPOT, poly) and not point_in_polygon((400.0, 280.0), poly)
    far = replace(W.find("depot"), position_ned=(1300.0, 280.0, 0.0))  # type: ignore[type-var]
    assert expected_in_view(W.find("depot"), c) and not expected_in_view(far, c)  # type: ignore[arg-type]


def test_cloud_hides_the_object_and_lowers_the_clear_fraction() -> None:
    clear, cloudy = scene("approach"), scene("cloud")
    p = GroundCoverageProjector()
    a, b = p.project(clear.camera, clear.state, W), p.project(cloudy.camera, cloudy.state, W)
    assert "depot" in a.visible_object_ids and a.visible_fraction > 0.95
    assert "depot" not in b.visible_object_ids and b.visible_fraction < 0.8
    assert point_in_polygon(DEPOT, b.footprint_ne)


# ---------------------------------------------------------------- grounding
@pytest.mark.parametrize("c, now, expected", [
    (claim(centre=(630.0, 280.0)), 1.0, S.SUPPORTED),
    (claim(centre=(680.0, 280.0)), 1.0, S.CONFLICT),
    (claim(centre=(900.0, 280.0)), 1.0, S.CONTRADICTED),
    (claim(centre=None), 1.0, S.UNKNOWN),
    (claim(), 31.0, S.STALE),
    (claim("not_visible", None), 1.0, S.CONFLICT),  # clearly in view
    (claim("not_visible", None, "bridge"), 1.0, S.SUPPORTED),
    (claim("not_visible", None, "bridge"), 11.0, S.STALE),
    (claim("occluded", None, "bridge"), 1.0, S.CONTRADICTED),  # far outside the footprint
    (claim("not_visible", None, frame="never-seen"), 1.0, S.UNKNOWN),
    (claim(subject="unknown_object", centre=(600.0, 250.0)), 1.0, S.UNKNOWN),
])
def test_grounding_states(c: Claim, now: float, expected: ClaimStatus) -> None:
    state = make_state(*DEPOT, 0.0)
    cov = GroundCoverageProjector().project(cam(*DEPOT), state, W)
    g = EvidenceClaimGrounder().ground(plan(c), state, cov, W, now).claims[0]
    assert g.status is expected and g.reason and 0.0 <= g.calibrated_confidence <= 1.0


def test_unknown_object_needs_two_different_frames() -> None:
    g, state = EvidenceClaimGrounder(), make_state(*DEPOT, 0.0)
    a = claim(subject="unknown_object", centre=(600.0, 250.0))
    for now in (1.0, 2.0):  # the same plan returned twice is still one frame
        assert g.ground(plan(a), state, None, W, now).claims[0].status is S.UNKNOWN
    b = claim(subject="unknown_object", centre=(605.0, 255.0), frame="f2", cid="c2")
    assert g.ground(plan(b, stamp=3.0), state, None, W, 3.0).claims[0].status is S.SUPPORTED
    g.reset()
    assert g.ground(plan(b, stamp=3.0), state, None, W, 3.0).claims[0].status is S.UNKNOWN


def test_reissued_stale_plan_does_not_make_a_claim_young_again() -> None:
    g, state = EvidenceClaimGrounder(), make_state(*DEPOT, 0.0)
    g.ground(plan(claim(frame="lost")), state, None, W, 0.0)
    assert g.ground(plan(claim(frame="lost"), stamp=40.0), state, None, W, 40.0).claims[0].status is S.STALE


# ---------------------------------------------------------------- prompt v7
def test_camera_line_nadir_tilt_and_bank() -> None:
    st = make_state(0.0, 0.0, 90.0)
    east = math.radians(90.0)
    assert camera_line(cam(0, 0, (0, 0, east)), st) == "points straight down, image top = flight direction."
    tilted = camera_line(cam(0, 0, (0, math.radians(45), math.radians(120))), st)
    assert "tilted 45 deg" in tilted and tilted.count("30 deg right of the flight direction") == 2
    banked = camera_line(cam(0, 0, (math.radians(30), 0, east)), st)  # body-fixed camera, right wing down
    assert "looking towards 90 deg left of the flight direction; image top = flight direction" in banked


def test_v7_differs_from_v5_only_in_the_camera_text() -> None:
    v = scene("approach")
    a, b = (build_prompt(n, DEFAULT_MISSION, v.camera, v.state, W) for n in ("scene_v5", "scene_v7"))
    assert a.user == b.user
    assert "straight down" not in b.system


# ---------------------------------------------------------------- counterfactual
def test_only_the_claim_that_changes_the_choice_is_decisive() -> None:
    st = make_state(0.0, 0.0, 0.0)
    cands = CandidateSet(Header("CS", "M09", 0.0), "g0", ())
    evals = EvaluationSet(Header("ES", "M10", 0.0), (
        CandidateEvaluation("short", True, None, 0.0, 5.0, 0.1, 0.0),
        CandidateEvaluation("look-again", True, None, 0.0, 10.0, 0.9, 0.0),
        CandidateEvaluation("illegal", False, "bank_limit@t=1", 0.0, 1.0, 1.0, 0.0)))
    grounding = GroundingResult(Header("GR", "M06", 0.0), tuple(
        GroundedClaim(i, s, 0.5, (), 0.0, 1.0, "x") for i, s in (("ok", S.SUPPORTED), ("bad", S.CONFLICT))))
    sel = ClaimAwareSelector()
    effects = {e.claim_id: e for e in claim_effects(grounding, lambda g: sel.select(cands, evals, g, st))}
    assert effects["bad"].decisive and (effects["bad"].before, effects["bad"].after) == ("look-again", "short")
    assert not effects["ok"].decisive and effects["ok"].score_shift == 0.0


def test_cloud_mask_ignores_missing_image() -> None:
    assert GroundCoverageProjector().project(cam(0, 0), make_state(0, 0, 0), W).visible_object_ids == ("home",)
    white = replace(cam(0, 0), image=np.full((60, 80, 3), 240, dtype=np.uint8))
    cov = GroundCoverageProjector().project(white, make_state(0, 0, 0), W)
    assert cov.visible_object_ids == () and cov.visible_fraction == 0.0


def test_full_cloud_hides_an_object_that_fills_the_image() -> None:
    k = default_intrinsics(640, 480, hfov_deg=60.0)
    c = CameraFrame("f", 0.0, np.full((480, 640, 3), 240, dtype=np.uint8), (330.0, 130.0, -100.0), (0.0, 0.0, 0.0), k)
    assert GroundCoverageProjector().project(c, make_state(330.0, 130.0, 0.0), W).visible_object_ids == ()


def test_empty_footprint_is_not_an_error() -> None:
    state = make_state(*DEPOT, 0.0)
    cov = replace(GroundCoverageProjector().project(cam(*DEPOT), state, W), footprint_ne=(), visible_object_ids=())
    assert EvidenceClaimGrounder().ground(plan(claim("occluded", None)), state, cov, W, 0.0).claims[0].status is S.CONTRADICTED
