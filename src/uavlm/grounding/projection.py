"""Camera pixel <-> flat ground (NED) projection for a body-fixed, downward camera (C1).

Conventions (same as uavlm.perception.synthetic):
- attitude_rpy = (roll, pitch, yaw) in RADIANS, ZYX order: R = Rz(yaw) @ Ry(pitch) @ Rx(roll), body -> NED.
- Body frame: x forward, y right, z down. The camera looks along body +z; image top = body forward,
  image right = body right. Camera ray for pixel (u, v): c = ((u-cx)/fx, (v-cy)/fy, 1) with camera x = body right,
  camera y = body BACKWARD, so the body ray is b = (-c_y, c_x, 1).
- Flat ground at down = 0; the aircraft is at down = -h (h = altitude above ground).
Signs (checked in tests): +roll (right wing down) shifts the footprint left, +pitch (nose up) shifts it forward.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from uavlm.interfaces import CameraFrame, WorldObject

MIN_DEPRESSION_RAD = math.radians(5.0)  # rays flatter than this hit the ground too far away to be useful
MAX_GROUND_RANGE_M = 2000.0
MAX_VIEW_RANGE_M = 600.0  # farther than this an object is too small to judge
MIN_APPARENT_RADIUS_PX = 8.0
Box = tuple[float, float, float, float]


def rotation_body_to_ned(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return rz @ ry @ rx


def pixel_to_ground(u: float, v: float, camera: CameraFrame, max_range_m: float = MAX_GROUND_RANGE_M) -> Optional[tuple[float, float]]:
    """Ground point (north, east) seen at pixel (u, v), or None (no altitude, ray at/above the horizon, too far)."""
    h = -camera.position_ned[2]
    if h <= 0.0:
        return None
    k = camera.intrinsics
    cxr, cyr = (u - k.cx) / k.fx, (v - k.cy) / k.fy
    d = rotation_body_to_ned(*camera.attitude_rpy) @ np.array([-cyr, cxr, 1.0])
    d = d / np.linalg.norm(d)
    if d[2] < math.sin(MIN_DEPRESSION_RAD):
        return None
    t = h / d[2]
    dn, de = t * d[0], t * d[1]
    if math.hypot(dn, de) > max_range_m:
        return None
    return camera.position_ned[0] + dn, camera.position_ned[1] + de


def ground_to_pixel(n: float, e: float, camera: CameraFrame) -> Optional[tuple[float, float]]:
    """Pixel (u, v) of a ground point, or None if it is behind the camera (may lie outside the image)."""
    h = -camera.position_ned[2]
    if h <= 0.0:
        return None
    vb = rotation_body_to_ned(*camera.attitude_rpy).T @ np.array([n - camera.position_ned[0], e - camera.position_ned[1], h])
    cx_, cy_, cz_ = vb[1], -vb[0], vb[2]
    if cz_ <= 1e-6:
        return None
    k = camera.intrinsics
    return k.cx + k.fx * cx_ / cz_, k.cy + k.fy * cy_ / cz_


def in_image(uv: Optional[tuple[float, float]], camera: CameraFrame, margin: float = 0.0) -> bool:
    """Inside the image, shrunk by `margin` (fraction of width/height) on every side."""
    if uv is None:
        return False
    k = camera.intrinsics
    return margin * k.width <= uv[0] <= (1 - margin) * k.width and margin * k.height <= uv[1] <= (1 - margin) * k.height


def box_footprint(box: Box, camera: CameraFrame, min_r: float = 5.0, max_r: float = 150.0
                  ) -> tuple[Optional[tuple[float, float]], Optional[float]]:
    """Ground centre of a pixel box and a radius (max corner distance, clamped); radius None if a corner fails."""
    x1, y1, x2, y2 = box
    centre = pixel_to_ground((x1 + x2) / 2, (y1 + y2) / 2, camera)
    if centre is None:
        return None, None
    corners = [pixel_to_ground(u, v, camera) for u, v in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))]
    if any(c is None for c in corners):
        return centre, None
    r = max(math.hypot(c[0] - centre[0], c[1] - centre[1]) for c in corners if c is not None)
    return centre, min(max_r, max(min_r, r))


def slant_range_m(n: float, e: float, camera: CameraFrame) -> float:
    return math.dist((n, e, 0.0), camera.position_ned)


def apparent_radius_px(obj: WorldObject, camera: CameraFrame) -> float:
    visual_radius_m = min(obj.radius_m, 8.0) if "no_fly" in obj.tags else obj.radius_m
    return camera.intrinsics.fx * visual_radius_m / max(1.0, slant_range_m(obj.position_ned[0], obj.position_ned[1], camera))


def expected_in_view(obj: WorldObject, camera: CameraFrame, margin: float = 0.05,
                     max_range_m: float = MAX_VIEW_RANGE_M) -> bool:
    """The map puts the object inside the image, near and large enough to be recognised."""
    n, e = obj.position_ned[0], obj.position_ned[1]
    return (in_image(ground_to_pixel(n, e, camera), camera, margin) and slant_range_m(n, e, camera) <= max_range_m
            and apparent_radius_px(obj, camera) >= MIN_APPARENT_RADIUS_PX)


def map_gate_m(obj: WorldObject, min_m: float = 25.0) -> float:
    """Largest distance between the seen and the mapped position that still counts as the same place."""
    return max(min_m, 1.5 * obj.radius_m)


def image_footprint(camera: CameraFrame, max_range_m: float = MAX_VIEW_RANGE_M, per_side: int = 8
                    ) -> tuple[tuple[float, float], ...]:
    """Ground polygon of the image border. Rays that are too flat are cut at ``max_range_m`` along their azimuth."""
    k, h = camera.intrinsics, max(0.0, -camera.position_ned[2])
    reach = math.sqrt(max(max_range_m ** 2 - h ** 2, 1.0))
    s = [i / per_side for i in range(per_side)]
    border = ([(a, 0.0) for a in s] + [(1.0, a) for a in s] + [(1 - a, 1.0) for a in s] + [(0.0, 1 - a) for a in s])
    r = rotation_body_to_ned(*camera.attitude_rpy)
    out = []
    for fu, fv in border:
        cxr, cyr = (fu * k.width - k.cx) / k.fx, (fv * k.height - k.cy) / k.fy
        d = r @ np.array([-cyr, cxr, 1.0])
        flat = math.hypot(d[0], d[1])
        dist = min(reach, h * flat / d[2]) if d[2] > 1e-6 else reach
        scale = dist / flat if flat > 1e-9 else 0.0
        out.append((float(camera.position_ned[0] + d[0] * scale), float(camera.position_ned[1] + d[1] * scale)))
    return tuple(out)


def point_in_polygon(p: Sequence[float], poly: Sequence[tuple[float, float]]) -> bool:
    if len(poly) < 3:
        return False
    inside = False
    for (n1, e1), (n2, e2) in zip(poly, [*poly[1:], poly[0]]):
        if (e1 > p[1]) != (e2 > p[1]) and p[0] < (n2 - n1) * (p[1] - e1) / (e2 - e1) + n1:
            inside = not inside
    return inside


_SECTORS = ("kuzeyde", "kuzeydoğuda", "doğuda", "güneydoğuda", "güneyde", "güneybatıda", "batıda", "kuzeybatıda")


def compass_tr(dn: float, de: float) -> str:
    """8-point Turkish direction (locative) of the vector (dn, de), clockwise from north."""
    ang = math.degrees(math.atan2(de, dn)) % 360.0
    return _SECTORS[int((ang + 22.5) // 45.0) % 8]
