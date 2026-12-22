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
from typing import Optional

import numpy as np

from uavlm.interfaces import CameraFrame

MIN_DEPRESSION_RAD = math.radians(5.0)  # rays flatter than this hit the ground too far away to be useful
MAX_GROUND_RANGE_M = 2000.0
Box = tuple[float, float, float, float]


def rotation_body_to_ned(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return rz @ ry @ rx


def pixel_to_ground(u: float, v: float, camera: CameraFrame) -> Optional[tuple[float, float]]:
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
    if math.hypot(dn, de) > MAX_GROUND_RANGE_M:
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


_SECTORS = ("kuzeyde", "kuzeydoğuda", "doğuda", "güneydoğuda", "güneyde", "güneybatıda", "batıda", "kuzeybatıda")


def compass_tr(dn: float, de: float) -> str:
    """8-point Turkish direction (locative) of the vector (dn, de), clockwise from north."""
    ang = math.degrees(math.atan2(de, dn)) % 360.0
    return _SECTORS[int((ang + 22.5) // 45.0) % 8]
