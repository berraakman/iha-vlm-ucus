"""Synthetic down-looking camera: renders the prior map onto the ground plane.

Camera mount (agree with Berra before changing): strapped down, optical axis = body +z
(nadir in level flight), image "up" = body +x (forward), image "right" = body +y (right wing).
``CameraFrame.attitude_rpy`` is the vehicle body attitude at capture time and
``CameraFrame.position_ned`` the camera position (= vehicle CG). Ground is the plane down = 0.
"""
from __future__ import annotations

import math

import numpy as np

from uavlm.interfaces import CameraIntrinsics, WorldMap

# camera -> body rotation; columns are camera x (right), y (down in image), z (optical axis)
_R_BODY_FROM_CAM = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

_GRASS = np.array([150, 178, 120], dtype=np.float32)
_SKY = np.array([200, 220, 240], dtype=np.uint8)
_KIND_COLORS: dict[str, tuple[int, int, int]] = {
    "building": (150, 150, 150),
    "warehouse": (150, 150, 150),
    "bridge": (130, 90, 50),
    "home": (225, 225, 210),
    "landing": (225, 225, 210),
    "tower": (60, 60, 60),
    "waypoint": (240, 200, 60),
    "water": (90, 140, 200),
}
_TAG_COLORS: dict[str, tuple[int, int, int]] = {
    "red_roof": (200, 50, 40),
    "blue_roof": (50, 80, 190),
    "green_roof": (40, 140, 60),
}
_SQUARE_KINDS = {"building", "warehouse", "tower"}


def default_intrinsics(width: int = 160, height: int = 120, hfov_deg: float = 70.0) -> CameraIntrinsics:
    fx = width / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
    return CameraIntrinsics(fx=fx, fy=fx, cx=width / 2.0, cy=height / 2.0, width=width, height=height)


def rotation_body_to_ned(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch),
                              math.cos(yaw), math.sin(yaw))
    return np.array([
        [cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
        [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
        [-sp, sr * cp, cr * cp],
    ])


def camera_rays_ned(intr: CameraIntrinsics, attitude_rpy: tuple[float, float, float],
                    pixels: np.ndarray | None = None) -> np.ndarray:
    """Unit-free ray directions in NED for pixels (N,2 array of u,v) or for the full image (H*W,3)."""
    if pixels is None:
        u, v = np.meshgrid(np.arange(intr.width) + 0.5, np.arange(intr.height) + 0.5)
        pixels = np.stack([u.ravel(), v.ravel()], axis=1)
    rays_cam = np.stack([(pixels[:, 0] - intr.cx) / intr.fx, (pixels[:, 1] - intr.cy) / intr.fy,
                         np.ones(len(pixels))], axis=1)
    r = rotation_body_to_ned(*attitude_rpy) @ _R_BODY_FROM_CAM
    return rays_cam @ r.T


def ground_points(position_ned: tuple[float, float, float], rays: np.ndarray,
                  max_range_m: float = 2000.0) -> tuple[np.ndarray, np.ndarray]:
    """Intersect rays with the ground plane. Returns (N,2 north-east points, valid mask)."""
    pd = position_ned[2]
    down = rays[:, 2]
    valid = down > 1e-6
    s = np.where(valid, -pd / np.where(valid, down, 1.0), 0.0)
    pts = np.asarray(position_ned[:2]) + rays[:, :2] * s[:, None]
    valid &= np.hypot(pts[:, 0] - position_ned[0], pts[:, 1] - position_ned[1]) < max_range_m
    return pts, valid


class GroundRenderer:
    def __init__(self, world: WorldMap, intrinsics: CameraIntrinsics) -> None:
        self.world = world
        self.intr = intrinsics

    def render(self, position_ned: tuple[float, float, float], attitude_rpy: tuple[float, float, float]) -> np.ndarray:
        intr = self.intr
        rays = camera_rays_ned(intr, attitude_rpy)
        pts, valid = ground_points(position_ned, rays)
        n, e = pts[:, 0], pts[:, 1]
        # procedural ground texture so motion is visible
        tex = 0.85 + 0.15 * np.sin(n * 0.11) * np.cos(e * 0.13) + 0.05 * np.sin((n + e) * 0.9)
        img = (_GRASS[None, :] * tex[:, None]).astype(np.float32)
        for obj in self.world.objects:
            dn = n - obj.position_ned[0]
            de = e - obj.position_ned[1]
            if obj.kind in _SQUARE_KINDS:
                mask = np.maximum(np.abs(dn), np.abs(de)) < obj.radius_m * 0.7
            elif obj.kind == "bridge":
                mask = (np.abs(dn) < obj.radius_m * 0.3) & (np.abs(de) < obj.radius_m)
            else:
                mask = np.hypot(dn, de) < obj.radius_m
            color = _KIND_COLORS.get(obj.kind, (200, 200, 200))
            for tag in obj.tags:
                color = _TAG_COLORS.get(tag, color)
            img[mask] = color
        out = np.clip(img, 0, 255).astype(np.uint8)
        out[~valid] = _SKY
        return out.reshape(intr.height, intr.width, 3)
