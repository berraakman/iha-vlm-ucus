import itertools
from typing import Final

import numpy as np
from numpy.typing import NDArray

from uavlm.grounding.projection import (
    MAX_VIEW_RANGE_M,
    apparent_radius_px,
    expected_in_view,
    ground_to_pixel,
    image_footprint,
    pixel_to_ground,
)
from uavlm.interfaces import (
    CameraFrame,
    CoverageEvidence,
    Header,
    VehicleState,
    WorldMap,
    WorldObject,
)

SOURCE: Final[str] = "M02"
CLOUD_MIN_LEVEL: Final[int] = 190
CLOUD_MAX_SPREAD: Final[int] = 35
CLOUD_MAX_WARMTH: Final[int] = 8
HIDDEN_FRACTION: Final[float] = 0.5

_GRID: Final[tuple[int, int]] = (24, 32)
_MIN_APPARENT_RADIUS_PX: Final[float] = 4.0
_RING_INNER_FACTOR: Final[float] = 1.2
_RING_OUTER_FACTOR: Final[float] = 2.0


def cloud_mask(image: NDArray[np.uint8]) -> NDArray[np.bool_]:
    lo = image.min(axis=2).astype(int)
    hi = image.max(axis=2).astype(int)
    warmth = image[..., 0].astype(int) - image[..., 2].astype(int)
    return np.asarray(
        (lo >= CLOUD_MIN_LEVEL) & (hi - lo <= CLOUD_MAX_SPREAD) & (warmth <= CLOUD_MAX_WARMTH),
        dtype=np.bool_,
    )


class GroundCoverageProjector:
    source: Final[str] = SOURCE

    def __init__(self, max_range_m: float = MAX_VIEW_RANGE_M) -> None:
        self.max_range = max_range_m
        self._ids = itertools.count(1)

    def project(
        self,
        camera: CameraFrame,
        state: VehicleState,
        world: WorldMap,
    ) -> CoverageEvidence:
        expected = [
            obj
            for obj in world.objects
            if expected_in_view(obj, camera, max_range_m=self.max_range)
        ]
        fraction = 1.0
        if camera.image is not None:
            clouds = cloud_mask(np.asarray(camera.image, dtype=np.uint8))
            expected = [
                obj for obj in expected if self._hidden_share(obj, camera, clouds) < HIDDEN_FRACTION
            ]
            fraction = self._clear_fraction(camera, clouds)
        return CoverageEvidence(
            header=Header(
                msg_id=f"CE-{next(self._ids):06d}",
                source=self.source,
                stamp=state.time,
                parent_ids=(state.header.msg_id, camera.frame_id),
            ),
            frame_id=camera.frame_id,
            capture_time=camera.capture_time,
            footprint_ne=image_footprint(camera, self.max_range),
            visible_object_ids=tuple(obj.object_id for obj in expected),
            visible_fraction=fraction,
        )

    @staticmethod
    def _hidden_share(
        obj: WorldObject,
        camera: CameraFrame,
        clouds: NDArray[np.bool_],
    ) -> float:
        uv = ground_to_pixel(obj.position_ned[0], obj.position_ned[1], camera)
        if uv is None:
            return 1.0
        radius = max(_MIN_APPARENT_RADIUS_PX, apparent_radius_px(obj, camera))
        sx = clouds.shape[1] / camera.intrinsics.width
        sy = clouds.shape[0] / camera.intrinsics.height
        rows, cols = np.ogrid[: clouds.shape[0], : clouds.shape[1]]
        dist = np.hypot((cols + 0.5) / sx - uv[0], (rows + 0.5) / sy - uv[1]) / radius
        ring = (dist >= _RING_INNER_FACTOR) & (dist <= _RING_OUTER_FACTOR)
        if not ring.any():
            ring = dist < _RING_INNER_FACTOR
        return float(clouds[ring].mean()) if ring.any() else 0.0

    def _clear_fraction(self, camera: CameraFrame, clouds: NDArray[np.bool_]) -> float:
        k = camera.intrinsics
        ground = 0
        clear = 0
        for row in range(_GRID[0]):
            for col in range(_GRID[1]):
                fu = (col + 0.5) / _GRID[1]
                fv = (row + 0.5) / _GRID[0]
                if pixel_to_ground(fu * k.width, fv * k.height, camera, self.max_range) is None:
                    continue
                ground += 1
                clear += int(not clouds[int(fv * clouds.shape[0]), int(fu * clouds.shape[1])])
        return clear / ground if ground else 0.0
