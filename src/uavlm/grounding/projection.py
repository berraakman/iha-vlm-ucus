import math
from collections.abc import Sequence
from typing import Final

import numpy as np
from numpy.typing import NDArray

from uavlm.interfaces import CameraFrame, WorldObject

type Box = tuple[float, float, float, float]

MIN_DEPRESSION_RAD: Final[float] = math.radians(5.0)
MAX_GROUND_RANGE_M: Final[float] = 2000.0
MAX_VIEW_RANGE_M: Final[float] = 600.0
MIN_APPARENT_RADIUS_PX: Final[float] = 8.0

_MIN_RAY_Z: Final[float] = 1e-6
_MIN_FLAT_NORM: Final[float] = 1e-9
_NO_FLY_VISUAL_RADIUS_M: Final[float] = 8.0
_MIN_POLYGON_VERTICES: Final[int] = 3
_SECTOR_STEP_DEG: Final[float] = 45.0
_SECTOR_OFFSET_DEG: Final[float] = 22.5
_SECTORS: Final[tuple[str, ...]] = (
    "kuzeyde",
    "kuzeydoğuda",
    "doğuda",
    "güneydoğuda",
    "güneyde",
    "güneybatıda",
    "batıda",
    "kuzeybatıda",
)


def rotation_body_to_ned(roll: float, pitch: float, yaw: float) -> NDArray[np.float64]:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    return np.asarray(rz @ ry @ rx, dtype=np.float64)


def pixel_to_ground(
    u: float,
    v: float,
    camera: CameraFrame,
    max_range_m: float = MAX_GROUND_RANGE_M,
) -> tuple[float, float] | None:
    h = -camera.position_ned[2]
    if h <= 0.0:
        return None
    k = camera.intrinsics
    cxr, cyr = (u - k.cx) / k.fx, (v - k.cy) / k.fy
    # Body-fixed nadir camera: image top = body +x, image right = body +y.
    ray = rotation_body_to_ned(*camera.attitude_rpy) @ np.array([-cyr, cxr, 1.0], dtype=np.float64)
    ray = ray / float(np.linalg.norm(ray))
    if float(ray[2]) < math.sin(MIN_DEPRESSION_RAD):
        return None
    t = h / float(ray[2])
    dn, de = t * float(ray[0]), t * float(ray[1])
    if math.hypot(dn, de) > max_range_m:
        return None
    return (float(camera.position_ned[0] + dn), float(camera.position_ned[1] + de))


def ground_to_pixel(n: float, e: float, camera: CameraFrame) -> tuple[float, float] | None:
    h = -camera.position_ned[2]
    if h <= 0.0:
        return None
    delta = np.array([n - camera.position_ned[0], e - camera.position_ned[1], h], dtype=np.float64)
    vb = rotation_body_to_ned(*camera.attitude_rpy).T @ delta
    cx_, cy_, cz_ = float(vb[1]), float(-vb[0]), float(vb[2])
    if cz_ <= _MIN_RAY_Z:
        return None
    k = camera.intrinsics
    return (k.cx + k.fx * cx_ / cz_, k.cy + k.fy * cy_ / cz_)


def in_image(uv: tuple[float, float] | None, camera: CameraFrame, margin: float = 0.0) -> bool:
    if uv is None:
        return False
    k = camera.intrinsics
    return (
        margin * k.width <= uv[0] <= (1.0 - margin) * k.width
        and margin * k.height <= uv[1] <= (1.0 - margin) * k.height
    )


def box_footprint(
    box: Box,
    camera: CameraFrame,
    min_r: float = 5.0,
    max_r: float = 150.0,
) -> tuple[tuple[float, float] | None, float | None]:
    x1, y1, x2, y2 = box
    centre = pixel_to_ground((x1 + x2) / 2.0, (y1 + y2) / 2.0, camera)
    if centre is None:
        return None, None
    corners = [pixel_to_ground(u, v, camera) for u, v in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))]
    if any(c is None for c in corners):
        return centre, None
    radius = max(math.hypot(c[0] - centre[0], c[1] - centre[1]) for c in corners if c is not None)
    return centre, min(max_r, max(min_r, radius))


def slant_range_m(n: float, e: float, camera: CameraFrame) -> float:
    return math.dist((n, e, 0.0), camera.position_ned)


def apparent_radius_px(obj: WorldObject, camera: CameraFrame) -> float:
    visual_radius_m = (
        min(obj.radius_m, _NO_FLY_VISUAL_RADIUS_M) if "no_fly" in obj.tags else obj.radius_m
    )
    rng = max(1.0, slant_range_m(obj.position_ned[0], obj.position_ned[1], camera))
    return camera.intrinsics.fx * visual_radius_m / rng


def expected_in_view(
    obj: WorldObject,
    camera: CameraFrame,
    margin: float = 0.05,
    max_range_m: float = MAX_VIEW_RANGE_M,
) -> bool:
    n, e = obj.position_ned[0], obj.position_ned[1]
    return (
        in_image(ground_to_pixel(n, e, camera), camera, margin)
        and slant_range_m(n, e, camera) <= max_range_m
        and apparent_radius_px(obj, camera) >= MIN_APPARENT_RADIUS_PX
    )


def map_gate_m(obj: WorldObject, min_m: float = 25.0) -> float:
    return max(min_m, 1.5 * obj.radius_m)


def image_footprint(
    camera: CameraFrame,
    max_range_m: float = MAX_VIEW_RANGE_M,
    per_side: int = 8,
) -> tuple[tuple[float, float], ...]:
    k = camera.intrinsics
    h = max(0.0, -camera.position_ned[2])
    reach = math.sqrt(max(max_range_m**2 - h**2, 1.0))
    samples = [i / per_side for i in range(per_side)]
    border = [
        *((a, 0.0) for a in samples),
        *((1.0, a) for a in samples),
        *((1.0 - a, 1.0) for a in samples),
        *((0.0, 1.0 - a) for a in samples),
    ]
    rot = rotation_body_to_ned(*camera.attitude_rpy)
    out: list[tuple[float, float]] = []
    for fu, fv in border:
        cxr = (fu * k.width - k.cx) / k.fx
        cyr = (fv * k.height - k.cy) / k.fy
        ray = rot @ np.array([-cyr, cxr, 1.0], dtype=np.float64)
        flat = math.hypot(float(ray[0]), float(ray[1]))
        dist = min(reach, h * flat / float(ray[2])) if float(ray[2]) > _MIN_RAY_Z else reach
        scale = dist / flat if flat > _MIN_FLAT_NORM else 0.0
        out.append(
            (
                float(camera.position_ned[0] + float(ray[0]) * scale),
                float(camera.position_ned[1] + float(ray[1]) * scale),
            )
        )
    return tuple(out)


def point_in_polygon(p: Sequence[float], poly: Sequence[tuple[float, float]]) -> bool:
    if len(poly) < _MIN_POLYGON_VERTICES:
        return False
    inside = False
    for (n1, e1), (n2, e2) in zip(poly, [*poly[1:], poly[0]], strict=True):
        if (e1 > p[1]) != (e2 > p[1]) and p[0] < (n2 - n1) * (p[1] - e1) / (e2 - e1) + n1:
            inside = not inside
    return inside


def compass_tr(dn: float, de: float) -> str:
    ang = math.degrees(math.atan2(de, dn)) % 360.0
    return _SECTORS[int((ang + _SECTOR_OFFSET_DEG) // _SECTOR_STEP_DEG) % len(_SECTORS)]
