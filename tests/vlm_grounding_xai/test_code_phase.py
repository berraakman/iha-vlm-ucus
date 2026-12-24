import json

import numpy as np
import pytest
from numpy.typing import NDArray

from uavlm.interfaces import MissionCommand
from uavlm.language.backends import VlmReply
from uavlm.language.bench import scored_step
from uavlm.language.interpreter import VlmSceneInterpreter
from uavlm.perception.synthetic import demo_world, make_state, render_view

WORLD = demo_world()
DEPOT = next(o for o in WORLD.objects if o.object_id == "depot")
BOX = [400, 400, 600, 600]


class OneAnswer:
    model = "fake"

    def __init__(self, answer: dict[str, object]) -> None:
        self.answer = answer
        self.calls = 0

    def generate(self, system: str, user: str, image: NDArray[np.uint8] | None) -> VlmReply:
        self.calls += 1
        return VlmReply(text=json.dumps(self.answer), model=self.model, latency_s=0.1)


@pytest.mark.parametrize(
    ("verb", "relation", "south_m", "model_phase", "want"),
    [
        ("observe", "visible", 0.0, "search", "observe"),
        ("observe", "visible", 0.0, "transit", "observe"),
        ("observe", "not_visible", 0.0, "transit", "search"),
        ("observe", "occluded", 600.0, "transit", "search"),
        ("observe", "not_visible", 600.0, "search", "transit"),
        ("goto", "visible", 0.0, "transit", "transit"),
        ("goto", "not_visible", 0.0, "search", "transit"),
    ],
)
def test_phase_follows_from_the_first_step_and_its_claim(
    verb: str, relation: str, south_m: float, model_phase: str, want: str
) -> None:
    north = DEPOT.position_ned[0] - south_m
    view = render_view(WORLD, make_state(north, DEPOT.position_ned[1], 0.0))
    claim = {
        "object": "depot",
        "relation": relation,
        "bbox": BOX if relation == "visible" else None,
        "confidence": 0.9,
    }
    backend = OneAnswer(
        {
            "phase": model_phase,
            "subgoals": [{"kind": verb, "target": "depot"}, {"kind": "return", "target": "home"}],
            "claims": [claim],
        }
    )
    interp = VlmSceneInterpreter(backend)
    text = "Depoyu gözlemle, sonra eve dön." if verb == "observe" else "Depoya git, sonra eve dön."
    plan = interp.interpret(MissionCommand("m", text, 0.0), view.camera, view.state, WORLD)
    assert plan.phase == want
    assert backend.calls == 1
    assert interp.last_call is not None
    assert interp.last_call.model_phase == model_phase


def test_phase_is_scored_for_the_accepted_order_the_plan_uses() -> None:
    orders = [
        ["observe depot", "observe bridge", "return home"],
        ["observe bridge", "observe depot", "return home"],
    ]
    assert scored_step(orders[1], orders) == ("observe", "bridge")
    assert scored_step(orders[0], orders) == ("observe", "depot")
    assert scored_step(["return home"], orders) == ("observe", "depot")
    assert scored_step([], [[]]) is None
