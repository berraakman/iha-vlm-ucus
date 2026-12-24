import json
from types import SimpleNamespace

import pytest

from uavlm.language.backends import OllamaBackend
from uavlm.language.prompt import build_prompt
from uavlm.language.schema import VlmOutput, decoding_schema, parse_vlm_output
from uavlm.perception.synthetic import DEFAULT_MISSION, demo_world, make_state


class FakeClient:
    def __init__(self) -> None:
        self.kwargs: dict[str, object] = {}

    def chat(self, **kwargs: object) -> SimpleNamespace:
        self.kwargs = kwargs
        return SimpleNamespace(
            message=SimpleNamespace(content="{}"), prompt_eval_count=1, eval_count=1
        )


@pytest.mark.parametrize("schema", [None, decoding_schema()])
def test_schema_is_sent_only_when_set(
    monkeypatch: pytest.MonkeyPatch, schema: dict[str, object] | None
) -> None:
    client = FakeClient()
    monkeypatch.setattr("uavlm.language.backends.ollama.Client", lambda **_: client)
    OllamaBackend("m", schema=schema).generate("s", "u", None)
    assert client.kwargs["format"] == schema


def test_decoding_schema_asks_for_every_field_and_four_box_numbers() -> None:
    schema = decoding_schema()
    assert schema["required"] == ["phase", "subgoals", "claims", "uncertainties"]
    defs = schema["$defs"]
    assert isinstance(defs, dict)
    claim = defs["VlmClaim"]
    assert claim["required"] == ["object", "relation", "bbox", "confidence", "reason"]
    box = claim["properties"]["bbox"]["anyOf"][0]
    assert (box["minItems"], box["maxItems"]) == (4, 4)


def test_decoding_schema_leaves_the_validator_unchanged() -> None:
    before = VlmOutput.model_json_schema()
    decoding_schema()
    assert VlmOutput.model_json_schema() == before
    assert VlmOutput.model_validate({"phase": "done", "subgoals": [], "claims": []})


def test_v8_example_is_valid_and_looks_before_it_decides() -> None:
    world, state = demo_world(), make_state(0.0, 0.0, 0.0)
    v7, v8 = (
        build_prompt(name, DEFAULT_MISSION, None, state, world) for name in ("scene_v7", "scene_v8")
    )
    assert v8.user == v7.user
    assert v8.system.count("Rules for phase") == 1
    example = v8.system.split("Answer:\n")[1]
    assert parse_vlm_output(example).phase == "observe"
    assert list(json.loads(example)) == ["claims", "subgoals", "phase", "uncertainties"]
