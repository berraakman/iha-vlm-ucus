import math
from typing import Final

import numpy as np
from numpy.typing import NDArray

from uavlm.interfaces import CameraIntrinsics, Vec3, WorldMap

# Camera -> body rotation: columns are camera +x (right), +y (down in image), +z (optical axis)
_R_BODY_FROM_CAM: Final[NDArray[np.float64]] = np.array(
    [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
)
_GRASS: Final[NDArray[np.float32]] = np.array([150, 178, 120], dtype=np.float32)
_SKY: Final[NDArray[np.uint8]] = np.array([200, 220, 240], dtype=np.uint8)
_CLOUD: Final[NDArray[np.float32]] = np.array([236, 238, 242], dtype=np.float32)
_KIND_COLORS: Final[dict[str, tuple[int, int, int]]] = {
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
_TAG_COLORS: Final[dict[str, tuple[int, int, int]]] = {
    "red_roof": (200, 50, 40),
    "blue_roof": (50, 80, 190),
    "green_roof": (40, 140, 60),
}
_SQUARE_KINDS: Final[frozenset[str]] = frozenset({"building", "warehouse", "tower"})
_RAY_EPS: Final[float] = 1e-6
_CLOUD_SEED_OFFSET: Final[int] = 7919
_CLOUD_WAVES: Final[int] = 6
_CLOUD_EDGE_WIDTH: Final[float] = 0.05
_NOFLY_VISUAL_RADIUS_M: Final[float] = 8.0


def default_intrinsics(
    width: int = 160,
    height: int = 120,
    hfov_deg: float = 70.0,
) -> CameraIntrinsics:
    fx = width / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
    return CameraIntrinsics(
        fx=fx,
        fy=fx,
        cx=width / 2.0,
        cy=height / 2.0,
        width=width,
        height=height,
    )


def rotation_body_to_ned(roll: float, pitch: float, yaw: float) -> NDArray[np.float64]:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
            [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
            [-sp, sr * cp, cr * cp],
        ],
        dtype=np.float64,
    )


def camera_rays_ned(
    intr: CameraIntrinsics,
    attitude_rpy: Vec3,
    pixels: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    if pixels is None:
        u, v = np.meshgrid(np.arange(intr.width) + 0.5, np.arange(intr.height) + 0.5)
        pts = np.stack([u.ravel(), v.ravel()], axis=1).astype(np.float64, copy=False)
    else:
        pts = pixels
    rays_cam = np.stack(
        [
            (pts[:, 0] - intr.cx) / intr.fx,
            (pts[:, 1] - intr.cy) / intr.fy,
            np.ones(len(pts), dtype=np.float64),
        ],
        axis=1,
    )
    r = rotation_body_to_ned(*attitude_rpy) @ _R_BODY_FROM_CAM
    return rays_cam @ r.T


def ground_points(
    position_ned: Vec3,
    rays: NDArray[np.float64],
    max_range_m: float = 2000.0,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    pd = position_ned[2]
    down = rays[:, 2]
    if pd >= -_RAY_EPS:
        return np.zeros((len(rays), 2), dtype=np.float64), np.zeros(len(rays), dtype=np.bool_)
    valid: NDArray[np.bool_] = down > _RAY_EPS
    s = np.where(valid, -pd / np.where(valid, down, 1.0), 0.0)
    pts: NDArray[np.float64] = (
        np.asarray(position_ned[:2], dtype=np.float64) + rays[:, :2] * s[:, None]
    )
    valid &= np.hypot(pts[:, 0] - position_ned[0], pts[:, 1] - position_ned[1]) < max_range_m
    return pts, valid


class GroundRenderer:
    def __init__(
        self,
        world: WorldMap,
        intrinsics: CameraIntrinsics,
        cloud_cover: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.world = world
        self.intr = intrinsics
        self.cloud_cover = max(0.0, min(1.0, cloud_cover))
        rng = np.random.default_rng(abs(int(seed)) + _CLOUD_SEED_OFFSET)
        self._waves = [
            (
                float(rng.uniform(0.004, 0.012)),
                float(rng.uniform(0.0, 2.0 * np.pi)),
                float(rng.uniform(0.0, 2.0 * np.pi)),
            )
            for _ in range(_CLOUD_WAVES)
        ]
        if self.cloud_cover <= 0.0:
            self._threshold = 2.0
        elif self.cloud_cover >= 1.0:
            self._threshold = -1.0
        else:
            gn, ge = np.meshgrid(np.linspace(-3000, 3000, 300), np.linspace(-3000, 3000, 300))
            self._threshold = float(
                np.quantile(self.cloud_density(gn.ravel(), ge.ravel()), 1.0 - self.cloud_cover)
            )

    def cloud_density(
        self,
        n: NDArray[np.float64],
        e: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        f = np.zeros_like(n, dtype=np.float64)
        for k, ang, ph in self._waves:
            f += np.sin(k * (n * np.cos(ang) + e * np.sin(ang)) + ph)
        return 0.5 + 0.5 * np.tanh(f / 2.0)

    def render(self, position_ned: Vec3, attitude_rpy: Vec3) -> NDArray[np.uint8]:
        intr = self.intr
        rays = camera_rays_ned(intr, attitude_rpy)
        pts, valid = ground_points(position_ned, rays)
        n, e = pts[:, 0], pts[:, 1]
        tex = (
            0.9
            + 0.06 * np.sin(n * 0.031 + 1.3) * np.cos(e * 0.027)
            + 0.04 * np.sin(n * 0.083 - e * 0.061)
            + 0.025 * np.sin(n * 0.21 + e * 0.17)
        )
        img = (_GRASS[None, :] * tex[:, None]).astype(np.float32)
        for obj in self.world.objects:
            dn = n - obj.position_ned[0]
            de = e - obj.position_ned[1]
            # No-fly radius is airspace, not physical structure footprint
            size = (
                min(obj.radius_m, _NOFLY_VISUAL_RADIUS_M) if "no_fly" in obj.tags else obj.radius_m
            )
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
            alpha = np.clip((dens - self._threshold) / _CLOUD_EDGE_WIDTH, 0.0, 1.0)[:, None]
            img = img * (1.0 - alpha) + _CLOUD[None, :] * alpha
        out = np.clip(img, 0, 255).astype(np.uint8)
        out[~valid] = _SKY
        return out.reshape(intr.height, intr.width, 3)
