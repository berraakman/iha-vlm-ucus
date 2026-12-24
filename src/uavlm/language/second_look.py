"""Map-blind second look: the model lists what it sees, the code compares it with the map."""

import json
import math
from collections.abc import Sequence
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from uavlm.grounding.projection import box_footprint, map_gate_m
from uavlm.interfaces import CameraFrame, WorldMap, WorldObject
from uavlm.language.prompt import load_template
from uavlm.language.schema import (
    UNKNOWN_OBJECT,
    VlmClaim,
    VlmOutput,
    VlmOutputError,
    extract_json_object,
)

type DetectionKind = Literal[
    "building", "vehicle", "person", "crane", "smoke", "bridge", "landing_pad", "other"
]
type PixelBox = tuple[float, float, float, float]

DETECT_PROMPT: Final[str] = "detect_v1"
OBSTACLE_KINDS: Final[frozenset[str]] = frozenset(
    {"building", "vehicle", "person", "crane", "smoke"}
)
# Detector name of a map kind when the two differ.
_KIND_IN_IMAGE: Final[dict[str, str]] = {"home": "landing_pad"}
# Not measured: the detector gives no probability.
DETECTION_CONFIDENCE: Final[float] = 0.7
_SAME_BOX_OVERLAP: Final[float] = 0.5
_NORM_SCALE: Final[float] = 1000.0


class Detection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: DetectionKind
    # Named sides: as a plain list the model sometimes answers in y, x order.
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @property
    def bbox(self) -> list[float]:
        return [self.x_min, self.y_min, self.x_max, self.y_max]


class DetectionList(BaseModel):
    model_config = ConfigDict(extra="forbid")

    objects: list[Detection]


def detection_schema() -> dict[str, Any]:
    return DetectionList.model_json_schema()


def detection_prompt() -> tuple[str, str]:
    system, user = load_template(DETECT_PROMPT)
    return system.substitute(), user.substitute()


def parse_detections(text: str) -> list[Detection]:
    try:
        found = DetectionList.model_validate(json.loads(extract_json_object(text))).objects
    except (json.JSONDecodeError, ValidationError) as exc:
        msg = f"invalid detection list: {exc}"
        raise VlmOutputError(msg) from exc
    return [
        d
        for d in found
        if all(math.isfinite(v) for v in d.bbox) and d.bbox[2] > d.bbox[0] and d.bbox[3] > d.bbox[1]
    ]


def overlap(a: Sequence[float], b: Sequence[float]) -> float:
    """Shared area divided by the smaller box."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0.0 or height <= 0.0:
        return 0.0
    return width * height / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


def _place(bbox: Sequence[float], camera: CameraFrame) -> tuple[tuple[float, float] | None, float]:
    k = camera.intrinsics
    x1, y1, x2, y2 = (min(max(v, 0.0), _NORM_SCALE) / _NORM_SCALE for v in bbox)
    box: PixelBox = (x1 * k.width, y1 * k.height, x2 * k.width, y2 * k.height)
    centre, radius = box_footprint(box, camera)
    return centre, radius if radius is not None else 0.0


def _map_distance(centre: tuple[float, float], obj: WorldObject) -> float:
    return math.dist(centre, obj.position_ned[:2])


def _check_claim(
    claim: VlmClaim,
    obj: WorldObject,
    found: list[Detection],
    camera: CameraFrame,
    min_gate_m: float,
) -> tuple[VlmClaim, str | None]:
    """Only a claim that disagrees with the map needs the second look to agree with it."""
    if claim.bbox is None:
        return claim, None
    centre, _ = _place(claim.bbox, camera)
    gate = map_gate_m(obj, min_gate_m)
    if centre is None or _map_distance(centre, obj) <= gate:
        return claim, None
    kind = _KIND_IN_IMAGE.get(obj.kind, obj.kind)
    same_kind = [det for det in found if det.kind == kind]
    for det in same_kind:
        spot, _ = _place(det.bbox, camera)
        if spot is not None and _map_distance(spot, obj) <= gate:
            moved = claim.model_copy(update={"bbox": list(det.bbox)})
            return moved, f"{obj.object_id}: box moved to the object at the map position"
    if any(overlap(claim.bbox, det.bbox) >= _SAME_BOX_OVERLAP for det in same_kind):
        return claim, None
    gone = claim.model_copy(
        update={
            "relation": "not_visible",
            "bbox": None,
            "reason": "İkinci bakış bu nesneyi doğrulamadı.",
        }
    )
    return gone, f"{obj.object_id}: visible -> not_visible, second look found nothing there"


def reconcile(
    output: VlmOutput,
    found: list[Detection],
    camera: CameraFrame,
    world: WorldMap,
    min_gate_m: float,
) -> tuple[VlmOutput, list[str]]:
    claims: list[VlmClaim] = []
    changes: list[str] = []
    for claim in output.claims:
        obj = None if claim.object == UNKNOWN_OBJECT else world.find(claim.object)
        if claim.relation != "visible" or obj is None:
            claims.append(claim)
            continue
        checked, change = _check_claim(claim, obj, found, camera, min_gate_m)
        claims.append(checked)
        if change is not None:
            changes.append(change)

    for det in found:
        centre, radius = _place(det.bbox, camera)
        if det.kind not in OBSTACLE_KINDS or centre is None:
            continue
        # The radius keeps a mapped object that is cut by the image edge from looking unmapped.
        if any(
            _map_distance(centre, obj) <= map_gate_m(obj, min_gate_m) + radius
            for obj in world.objects
        ):
            continue
        if any(
            c.bbox is not None and overlap(c.bbox, det.bbox) >= _SAME_BOX_OVERLAP for c in claims
        ):
            continue
        claims.append(
            VlmClaim(
                object=UNKNOWN_OBJECT,
                relation="visible",
                bbox=list(det.bbox),
                confidence=DETECTION_CONFIDENCE,
                reason="Haritada olmayan bir nesne görüldü.",
            )
        )
        changes.append(f"{UNKNOWN_OBJECT}: {det.kind} added from the second look")
    return (output.model_copy(update={"claims": claims}) if changes else output), changes
