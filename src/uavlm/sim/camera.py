"""Synthetic down-looking camera: renders the prior map onto the ground plane.

Camera mount (agree with Berra before changing): 2-axis stabilised gimbal under the CG.
``CameraFrame.attitude_rpy`` is the attitude of the CAMERA frame, whose +z axis is the optical
axis and +x axis is image "up" (+y = image right):
  * no ROI: (0, 0, vehicle yaw) -> looks straight down, image up = direction of flight
  * ROI set (observe/orbit/survey goals): (0, tilt, azimuth to ROI) -> optical axis tilted
    ``tilt`` from nadir towards the ROI (max 60 deg), image up = away from the aircraft.
A strapped-down nadir camera cannot see the centre of an orbit (a fixed wing banks its belly
outwards), hence the gimbal. ``CameraFrame.position_ned`` = vehicle CG. Ground = plane down 0.
Rays: ``camera_rays_ned(intrinsics, attitude_rpy)`` gives the NED direction of every pixel.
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
    "field": (126, 162, 88),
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
    if pd >= -1e-6:
        return np.zeros((len(rays), 2), dtype=float), np.zeros(len(rays), dtype=bool)
    valid = down > 1e-6
    s = np.where(valid, -pd / np.where(valid, down, 1.0), 0.0)
    pts = np.asarray(position_ned[:2]) + rays[:, :2] * s[:, None]
    valid &= np.hypot(pts[:, 0] - position_ned[0], pts[:, 1] - position_ned[1]) < max_range_m
    return pts, valid


_CLOUD = np.array([236, 238, 242], dtype=np.float32)


class GroundRenderer:
    def __init__(self, world: WorldMap, intrinsics: CameraIntrinsics, cloud_cover: float = 0.0,
                 seed: int = 0) -> None:
        self.world = world
        self.intr = intrinsics
        self.cloud_cover = max(0.0, min(1.0, cloud_cover))
        rng = np.random.default_rng(abs(int(seed)) + 7919)
        # smooth cloud field fixed in the world (seeded): sum of random plane waves
        self._waves = [(rng.uniform(0.004, 0.012), rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi))
                       for _ in range(6)]
        # threshold so that ~cloud_cover of the map area is covered
        if self.cloud_cover <= 0.0:
            self._threshold = 2.0
        elif self.cloud_cover >= 1.0:
            self._threshold = -1.0
        else:
            gn, ge = np.meshgrid(np.linspace(-3000, 3000, 300), np.linspace(-3000, 3000, 300))
            self._threshold = float(np.quantile(self.cloud_density(gn.ravel(), ge.ravel()), 1.0 - self.cloud_cover))

    def cloud_density(self, n: np.ndarray, e: np.ndarray) -> np.ndarray:
        """Cloud field in [0, 1]; a ground point is hidden where it exceeds 1 - cloud_cover."""
        f = np.zeros_like(n, dtype=np.float64)
        for k, ang, ph in self._waves:
            f += np.sin(k * (n * np.cos(ang) + e * np.sin(ang)) + ph)
        return 0.5 + 0.5 * np.tanh(f / 2.0)

    def render(self, position_ned: tuple[float, float, float], attitude_rpy: tuple[float, float, float]) -> np.ndarray:
        intr = self.intr
        rays = camera_rays_ned(intr, attitude_rpy)
        pts, valid = ground_points(position_ned, rays)
        n, e = pts[:, 0], pts[:, 1]
        # procedural ground texture so motion is visible
        tex = (0.9 + 0.06 * np.sin(n * 0.031 + 1.3) * np.cos(e * 0.027) + 0.04 * np.sin(n * 0.083 - e * 0.061)
               + 0.025 * np.sin(n * 0.21 + e * 0.17))
        img = (_GRASS[None, :] * tex[:, None]).astype(np.float32)
        for obj in self.world.objects:
            dn = n - obj.position_ned[0]
            de = e - obj.position_ned[1]
            # a no-fly radius is airspace, not the size of the structure: draw only the structure
            size = min(obj.radius_m, 8.0) if "no_fly" in obj.tags else obj.radius_m
            if obj.kind in _SQUARE_KINDS:
                mask = np.maximum(np.abs(dn), np.abs(de)) < size * 0.7
            elif obj.kind == "bridge":
                mask = (np.abs(dn) < obj.radius_m * 0.3) & (np.abs(de) < obj.radius_m)
            else:
                mask = np.hypot(dn, de) < size
            color = _KIND_COLORS.get(obj.kind, (200, 200, 200))
            for tag in obj.tags:
                color = _TAG_COLORS.get(tag, color)
            img[mask] = color
        if self.cloud_cover >= 1.0:
            img[:] = _CLOUD[None, :]
        elif self.cloud_cover > 0.0:
            dens = self.cloud_density(n, e)
            alpha = np.clip((dens - self._threshold) / 0.05, 0.0, 1.0)[:, None]
            img = img * (1 - alpha) + _CLOUD[None, :] * alpha
        out = np.clip(img, 0, 255).astype(np.uint8)
        out[~valid] = _SKY
        return out.reshape(intr.height, intr.width, 3)
