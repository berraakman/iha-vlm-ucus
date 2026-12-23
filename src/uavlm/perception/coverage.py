"""CoverageProjector (M02 visual): which ground the camera sees, which map objects should be visible, how much is clear.

``visible_object_ids`` = the map says the object is in view AND the pixels at its place are not cloud-like, so an
object that is inside the footprint but missing from the list is hidden, too far or too small.
The cloud test (bright, colourless pixels) fits the synthetic images; it must be re-checked on real ones.
"""
from __future__ import annotations

import itertools

import numpy as np

from uavlm.grounding.projection import (
    MAX_VIEW_RANGE_M, apparent_radius_px, expected_in_view, ground_to_pixel, image_footprint, pixel_to_ground,
)
from uavlm.interfaces import CameraFrame, CoverageEvidence, Header, VehicleState, WorldMap, WorldObject

SOURCE = "M02"
CLOUD_MIN_LEVEL = 190  # darkest channel of a cloud-like pixel
CLOUD_MAX_SPREAD = 35  # max - min channel
CLOUD_MAX_WARMTH = 8  # red - blue: pale roofs and landing pads are warmer than clouds
HIDDEN_FRACTION = 0.5  # an object with more cloud than this around it is not visible
_GRID = (24, 32)  # rows, columns of the clear-view samples


def cloud_mask(image: np.ndarray) -> np.ndarray:
    lo, hi = image.min(axis=2).astype(int), image.max(axis=2).astype(int)
    warmth = image[..., 0].astype(int) - image[..., 2].astype(int)
    return (lo >= CLOUD_MIN_LEVEL) & (hi - lo <= CLOUD_MAX_SPREAD) & (warmth <= CLOUD_MAX_WARMTH)


class GroundCoverageProjector:
    source = SOURCE

    def __init__(self, max_range_m: float = MAX_VIEW_RANGE_M) -> None:
        self.max_range = max_range_m
        self._ids = itertools.count(1)

    def project(self, camera: CameraFrame, state: VehicleState, world: WorldMap) -> CoverageEvidence:
        expected = [o for o in world.objects if expected_in_view(o, camera, max_range_m=self.max_range)]
        fraction = 1.0
        if camera.image is not None:
            clouds = cloud_mask(np.asarray(camera.image))
            expected = [o for o in expected if self._hidden_share(o, camera, clouds) < HIDDEN_FRACTION]
            fraction = self._clear_fraction(camera, clouds)
        return CoverageEvidence(
            header=Header(msg_id=f"CE-{next(self._ids):06d}", source=self.source, stamp=state.time,
                          parent_ids=(state.header.msg_id, camera.frame_id)),
            frame_id=camera.frame_id,
            capture_time=camera.capture_time,
            footprint_ne=image_footprint(camera, self.max_range),
            visible_object_ids=tuple(o.object_id for o in expected),
            visible_fraction=fraction,
        )

    @staticmethod
    def _hidden_share(obj: WorldObject, camera: CameraFrame, clouds: np.ndarray) -> float:
        """Cloud share in the ring around the object: clouds are larger than objects, a white roof has none around it."""
        uv = ground_to_pixel(obj.position_ned[0], obj.position_ned[1], camera)
        if uv is None:
            return 1.0
        r = max(4.0, apparent_radius_px(obj, camera))
        # intrinsics and image may differ in size (downscaled copies)
        sx, sy = clouds.shape[1] / camera.intrinsics.width, clouds.shape[0] / camera.intrinsics.height
        rows, cols = np.ogrid[: clouds.shape[0], : clouds.shape[1]]
        dist = np.hypot((cols + 0.5) / sx - uv[0], (rows + 0.5) / sy - uv[1]) / r
        ring = (dist >= 1.2) & (dist <= 2.0)
        if not ring.any():  # the object fills the image
            ring = dist < 1.2
        return float(clouds[ring].mean()) if ring.any() else 0.0

    def _clear_fraction(self, camera: CameraFrame, clouds: np.ndarray) -> float:
        """Share of clear pixels among those that look at ground within range (sky does not count)."""
        k = camera.intrinsics
        ground = clear = 0
        for row in range(_GRID[0]):
            for col in range(_GRID[1]):
                fu, fv = (col + 0.5) / _GRID[1], (row + 0.5) / _GRID[0]
                if pixel_to_ground(fu * k.width, fv * k.height, camera, self.max_range) is None:
                    continue
                ground += 1
                clear += not clouds[int(fv * clouds.shape[0]), int(fu * clouds.shape[1])]
        return clear / ground if ground else 0.0
