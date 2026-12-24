import json
import math
import re
from typing import Any, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

type Phase = Literal["transit", "search", "observe", "return", "done"]
type GoalKind = Literal["goto", "observe", "survey", "return"]
type Relation = Literal["visible", "not_visible", "occluded"]

UNKNOWN_OBJECT: Final[str] = "unknown_object"
_BBOX_LEN: Final[int] = 4
_FENCE: Final[re.Pattern[str]] = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


class VlmOutputError(ValueError):
    pass


class VlmSubGoal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: GoalKind
    target: str = Field(min_length=1)
    reason: str = ""


class VlmClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    object: str = Field(min_length=1)
    relation: Relation
    bbox: list[float] | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = ""

    @model_validator(mode="after")
    def _check_bbox(self) -> Self:
        if self.relation == "visible" and self.bbox is None:
            msg = f"claim about '{self.object}' is 'visible' but has no bbox"
            raise ValueError(msg)
        if self.bbox is not None:
            if len(self.bbox) != _BBOX_LEN:
                msg = f"bbox of '{self.object}' must have 4 numbers [x1, y1, x2, y2]"
                raise ValueError(msg)
            x1, y1, x2, y2 = self.bbox
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
                msg = f"bbox of '{self.object}' must contain finite numbers"
                raise ValueError(msg)
            if not (x2 > x1 and y2 > y1):
                msg = f"bbox of '{self.object}' must satisfy x2 > x1 and y2 > y1"
                raise ValueError(msg)
        return self


class VlmOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    phase: Phase
    subgoals: list[VlmSubGoal]
    claims: list[VlmClaim]
    uncertainties: list[str] = Field(default_factory=list)


def decoding_schema() -> dict[str, Any]:
    """JSON schema for constrained decoding: every field is required and a box has 4 numbers."""
    schema = VlmOutput.model_json_schema()
    for node in (schema, *schema["$defs"].values()):
        if "properties" in node:
            node["required"] = list(node["properties"])
    box = schema["$defs"]["VlmClaim"]["properties"]["bbox"]["anyOf"][0]
    box.update(minItems=_BBOX_LEN, maxItems=_BBOX_LEN)
    return schema


def extract_json_object(text: str) -> str:
    cleaned = _FENCE.sub("", text.strip())
    start = cleaned.find("{")
    if start < 0:
        msg = "answer contains no JSON object"
        raise VlmOutputError(msg)
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if in_str:
            escape = not escape and ch == "\\"
            if not escape and ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return cleaned[start : i + 1]
    msg = "JSON object is not closed"
    raise VlmOutputError(msg)


def parse_vlm_output(text: str) -> VlmOutput:
    raw = extract_json_object(text)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        msg = f"invalid JSON: {exc.msg} at position {exc.pos}"
        raise VlmOutputError(msg) from exc
    try:
        return VlmOutput.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'root'}: {e['msg']}" for e in exc.errors()
        )
        msg = f"schema violation: {problems}"
        raise VlmOutputError(msg) from exc
