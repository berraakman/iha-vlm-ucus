"""Output schema the VLM must follow (prompt: configs/prompts/scene_v1.md).

Design decisions (Berra, 2026-12-21):
- phase vocabulary: transit / search / observe / return / done
- subgoal kinds the VLM may use: goto / observe / return
- claim relations: visible (bbox required) / not_visible / occluded
- the VLM writes only the REMAINING subgoals; goal ids are assigned by us, not by the model
- confidence is a 0-1 number (uncalibrated; ClaimGrounder calibrates it)
- reasons and uncertainties are short Turkish sentences (shown in the UI / XAI)
"""
from __future__ import annotations

import json
import math
import re
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

Phase = Literal["transit", "search", "observe", "return", "done"]
GoalKind = Literal["goto", "observe", "survey", "return"]
Relation = Literal["visible", "not_visible", "occluded"]

UNKNOWN_OBJECT = "unknown_object"


class VlmOutputError(ValueError):
    """Raised when the model's answer is not valid; the message is fed back to the model on retry."""


class VlmSubGoal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: GoalKind
    target: str = Field(min_length=1)
    reason: str = ""


class VlmClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    object: str = Field(min_length=1)
    relation: Relation
    bbox: Optional[list[float]] = None
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = ""

    @model_validator(mode="after")
    def _check_bbox(self) -> "VlmClaim":
        if self.relation == "visible" and self.bbox is None:
            raise ValueError(f"claim about '{self.object}' is 'visible' but has no bbox")
        if self.bbox is not None:
            if len(self.bbox) != 4:
                raise ValueError(f"bbox of '{self.object}' must have 4 numbers [x1, y1, x2, y2]")
            x1, y1, x2, y2 = self.bbox
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
                raise ValueError(f"bbox of '{self.object}' must contain finite numbers")
            if not (x2 > x1 and y2 > y1):
                raise ValueError(f"bbox of '{self.object}' must satisfy x2 > x1 and y2 > y1")
        return self


class VlmOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    phase: Phase
    subgoals: list[VlmSubGoal]
    claims: list[VlmClaim]
    uncertainties: list[str] = Field(default_factory=list)


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def extract_json_object(text: str) -> str:
    """Return the first top-level {...} block (models sometimes add fences or prose)."""
    cleaned = _FENCE.sub("", text.strip())
    start = cleaned.find("{")
    if start < 0:
        raise VlmOutputError("answer contains no JSON object")
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return cleaned[start : i + 1]
    raise VlmOutputError("JSON object is not closed")


def parse_vlm_output(text: str) -> VlmOutput:
    raw = extract_json_object(text)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise VlmOutputError(f"invalid JSON: {exc.msg} at position {exc.pos}") from exc
    try:
        return VlmOutput.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(str(p) for p in e['loc']) or 'root'}: {e['msg']}" for e in exc.errors())
        raise VlmOutputError(f"schema violation: {problems}") from exc
