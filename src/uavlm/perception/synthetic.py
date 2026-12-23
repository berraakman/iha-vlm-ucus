import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from uavlm.interfaces import (
    CameraFrame,
    CameraIntrinsics,
    Header,
    MissionCommand,
    VehicleState,
    WorldMap,
    WorldObject,
)

type Box = tuple[float, float, float, float]
type PixelProjector = Callable[[float, float], tuple[float, float]]

SHAPES: Final[dict[str, tuple[float, float]]] = {
    "building": (28.0, 40.0),
    "bridge": (18.0, 76.0),
    "home": (44.0, 44.0),
    "tower": (14.0, 14.0),
}
RIVER_NE: Final[list[tuple[float, float]]] = [
    (880.0, -580.0),
    (600.0, -520.0),
    (380.0, -500.0),
    (180.0, -478.0),
    (-60.0, -440.0),
    (-300.0, -470.0),
]

_TREE_SEED: Final[int] = 1234
_TREE_COUNT: Final[int] = 600
_TREE_CLEARANCE_M: Final[float] = 45.0
_TREE_MARGIN_PX: Final[float] = 20.0
_RIVER_WIDTH_M: Final[float] = 34.0
_SCENE_BLUR_RADIUS: Final[float] = 0.6


def demo_world() -> WorldMap:
    return WorldMap(
        map_id="demo",
        objects=(
            WorldObject(
                "home",
                "iniş bölgesi",
                "home",
                (0.0, 0.0, 0.0),
                radius_m=22.0,
                tags=("helipad_h",),
            ),
            WorldObject(
                "depot",
                "depo",
                "building",
                (620.0, 280.0, 0.0),
                radius_m=18.0,
                tags=("red_roof", "alias:bina", "alias:ambar"),
            ),
            WorldObject(
                "bridge",
                "köprü",
                "bridge",
                (180.0, -478.0, 0.0),
                radius_m=30.0,
                tags=("over_river",),
            ),
            WorldObject(
                "tower",
                "kule",
                "tower",
                (330.0, 130.0, 0.0),
                radius_m=75.0,
                tags=("no_fly",),
            ),
        ),
    )


def default_intrinsics(
    width: int = 1024,
    height: int = 768,
    hfov_deg: float = 77.0,
) -> CameraIntrinsics:
    fx = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return CameraIntrinsics(
        fx=fx,
        fy=fx,
        cx=width / 2.0,
        cy=height / 2.0,
        width=width,
        height=height,
    )


def make_state(
    n: float,
    e: float,
    heading_deg: float,
    altitude_m: float = 100.0,
    airspeed_mps: float = 18.0,
    t: float = 0.0,
    msg_id: str = "state-0001",
) -> VehicleState:
    psi = math.radians(heading_deg)
    return VehicleState(
        header=Header(msg_id=msg_id, source="M23", stamp=t),
        time=t,
        last_measurement_time=t,
        position_ned=(n, e, -altitude_m),
        velocity_ned=(airspeed_mps * math.cos(psi), airspeed_mps * math.sin(psi), 0.0),
        attitude_rpy=(0.0, 0.0, psi),
        airspeed_mps=airspeed_mps,
    )


def ground_to_pixel(
    n: float,
    e: float,
    cam_n: float,
    cam_e: float,
    altitude_m: float,
    psi: float,
    k: CameraIntrinsics,
) -> tuple[float, float]:
    dn, de = n - cam_n, e - cam_e
    fwd = dn * math.cos(psi) + de * math.sin(psi)
    right = -dn * math.sin(psi) + de * math.cos(psi)
    return k.cx + k.fx * right / altitude_m, k.cy - k.fy * fwd / altitude_m


@dataclass(frozen=True, slots=True)
class SyntheticView:
    camera: CameraFrame
    state: VehicleState
    gt_boxes: dict[str, Box]
    visible_fraction: dict[str, float]


@dataclass(frozen=True, slots=True)
class Cloud:
    n: float
    e: float
    radius_m: float
    opacity: float = 0.85


def _render_grass(k: CameraIntrinsics, rng: np.random.Generator) -> Image.Image:
    base = np.array([118, 140, 92], dtype=np.float32)
    coarse = rng.normal(0, 1, (k.height // 16 + 1, k.width // 16 + 1, 1)).astype(np.float32)
    coarse_u8 = ((coarse[..., 0] + 3) * 40).clip(0, 255).astype(np.uint8)
    upscaled = np.array(
        Image.fromarray(coarse_u8).resize((k.width, k.height), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    fine = rng.normal(0, 4, (k.height, k.width, 1))
    img = (base[None, None, :] + (upscaled[..., None] - 120) * 0.12 + fine).clip(0, 255)
    return Image.fromarray(img.astype(np.uint8))


def _draw_trees(
    draw: ImageDraw.ImageDraw,
    world: WorldMap,
    px: PixelProjector,
    m2px: float,
    k: CameraIntrinsics,
) -> None:
    tree_rng = np.random.default_rng(_TREE_SEED)
    for _ in range(_TREE_COUNT):
        n, e = tree_rng.uniform(-400, 1000), tree_rng.uniform(-800, 700)
        if any(
            math.hypot(n - obj.position_ned[0], e - obj.position_ned[1]) < _TREE_CLEARANCE_M
            for obj in world.objects
        ):
            continue
        u, v = px(n, e)
        radius = tree_rng.uniform(3, 7) * m2px
        if -_TREE_MARGIN_PX < u < k.width + _TREE_MARGIN_PX and -_TREE_MARGIN_PX < v < (
            k.height + _TREE_MARGIN_PX
        ):
            draw.ellipse([u - radius, v - radius, u + radius, v + radius], fill=(66, 92, 52))


def _draw_object(
    draw: ImageDraw.ImageDraw,
    obj: WorldObject,
    corners: list[tuple[float, float]],
    px: PixelProjector,
    m2px: float,
    le: float,
) -> None:
    on, oe = obj.position_ned[0], obj.position_ned[1]
    if obj.kind == "building":
        shadow = [(u + 0.25 * m2px * 6, v + 0.25 * m2px * 6) for u, v in corners]
        draw.polygon(shadow, fill=(60, 70, 50))
        red = "red_roof" in obj.tags
        draw.polygon(
            corners,
            fill=(168, 58, 44) if red else (150, 150, 150),
            outline=(110, 35, 28) if red else (105, 105, 105),
        )
        mid_a, mid_b = px(on, oe - le / 2), px(on, oe + le / 2)
        draw.line(
            [mid_a, mid_b],
            fill=(120, 40, 30) if red else (118, 118, 118),
            width=max(1, int(1.2 * m2px)),
        )
    elif obj.kind == "bridge":
        draw.polygon(corners, fill=(140, 112, 80), outline=(90, 70, 50))
    elif obj.kind == "home":
        draw.polygon(corners, fill=(200, 200, 196))
        cu, cv = px(on, oe)
        radius = 15 * m2px
        draw.ellipse(
            [cu - radius, cv - radius, cu + radius, cv + radius],
            outline=(250, 250, 250),
            width=max(2, int(1.5 * m2px)),
        )
        size = 7 * m2px
        width = max(2, int(1.6 * m2px))
        draw.line(
            [(cu - size * 0.6, cv - size), (cu - size * 0.6, cv + size)],
            fill=(250, 250, 250),
            width=width,
        )
        draw.line(
            [(cu + size * 0.6, cv - size), (cu + size * 0.6, cv + size)],
            fill=(250, 250, 250),
            width=width,
        )
        draw.line([(cu - size * 0.6, cv), (cu + size * 0.6, cv)], fill=(250, 250, 250), width=width)
    elif obj.kind == "tower":
        shadow = [(u + 3 * m2px, v + 3 * m2px) for u, v in corners]
        draw.polygon(shadow, fill=(55, 65, 48))
        draw.polygon(corners, fill=(130, 132, 138), outline=(90, 90, 95))


def _apply_cloud(
    im: Image.Image,
    cloud: Cloud,
    px: PixelProjector,
    m2px: float,
    k: CameraIntrinsics,
) -> Image.Image:
    layer = Image.new("L", (k.width, k.height), 0)
    layer_draw = ImageDraw.Draw(layer)
    cu, cv = px(cloud.n, cloud.e)
    radius = cloud.radius_m * m2px
    layer_draw.ellipse(
        [cu - radius, cv - radius, cu + radius, cv + radius],
        fill=int(255 * cloud.opacity),
    )
    layer = layer.filter(ImageFilter.GaussianBlur(radius * 0.35 + 1))
    white = Image.new("RGB", (k.width, k.height), (236, 238, 240))
    return Image.composite(white, im, layer)


def render_view(
    world: WorldMap,
    state: VehicleState,
    intrinsics: CameraIntrinsics | None = None,
    cloud: Cloud | None = None,
    seed: int = 0,
    frame_id: str = "cam-0001",
) -> SyntheticView:
    k = intrinsics if intrinsics is not None else default_intrinsics()
    rng = np.random.default_rng(seed)
    h = state.altitude_m
    cn, ce = state.position_ned[0], state.position_ned[1]
    psi = state.heading_rad
    m2px = k.fx / h

    def px(n: float, e: float) -> tuple[float, float]:
        return ground_to_pixel(n, e, cn, ce, h, psi, k)

    im = _render_grass(k, rng)
    draw = ImageDraw.Draw(im)
    draw.line(
        [px(n, e) for n, e in RIVER_NE],
        fill=(92, 128, 150),
        width=max(2, int(_RIVER_WIDTH_M * m2px)),
        joint="curve",
    )
    _draw_trees(draw, world, px, m2px, k)

    gt: dict[str, Box] = {}
    vis: dict[str, float] = {}
    for obj in world.objects:
        ln, le = SHAPES.get(obj.kind, (2.0 * obj.radius_m, 2.0 * obj.radius_m))
        on, oe = obj.position_ned[0], obj.position_ned[1]
        corners = [
            px(on + sn * ln / 2.0, oe + se * le / 2.0)
            for sn, se in ((1, -1), (1, 1), (-1, 1), (-1, -1))
        ]
        _draw_object(draw, obj, corners, px, m2px, le)
        us = [c[0] for c in corners]
        vs = [c[1] for c in corners]
        cu, cv = px(on, oe)
        if 0 <= cu < k.width and 0 <= cv < k.height:
            gt[obj.object_id] = (
                max(0.0, min(us)),
                max(0.0, min(vs)),
                min(float(k.width), max(us)),
                min(float(k.height), max(vs)),
            )
            cover = 0.0
            if cloud is not None:
                dist = math.hypot(on - cloud.n, oe - cloud.e)
                cover = cloud.opacity * max(0.0, min(1.0, 1.5 - dist / cloud.radius_m))
            vis[obj.object_id] = 1.0 - cover

    im = im.filter(ImageFilter.GaussianBlur(_SCENE_BLUR_RADIUS))
    if cloud is not None:
        im = _apply_cloud(im, cloud, px, m2px, k)

    camera = CameraFrame(
        frame_id=frame_id,
        capture_time=state.time,
        image=np.asarray(im, dtype=np.uint8).copy(),
        position_ned=state.position_ned,
        attitude_rpy=state.attitude_rpy,
        intrinsics=k,
    )
    return SyntheticView(camera=camera, state=state, gt_boxes=gt, visible_fraction=vis)


DEFAULT_MISSION: Final[MissionCommand] = MissionCommand(
    mission_id="m-demo",
    text="Kırmızı çatılı depoyu gözlemle, sonra köprünün üzerinden geçip iniş bölgesine dön.",
    issued_at=0.0,
)

SCENES: Final[dict[str, tuple[float, float, float, Cloud | None]]] = {
    "start": (-90.0, -70.0, 35.0, None),
    "approach": (585.0, 262.0, 30.0, None),
    "cloud": (585.0, 262.0, 30.0, Cloud(620.0, 280.0, 70.0)),
    "bridge": (175.0, -455.0, 250.0, None),
}


def scene(name: str, seed: int = 0) -> SyntheticView:
    if name not in SCENES:
        msg = f"unknown scene '{name}', choose from {sorted(SCENES)}"
        raise KeyError(msg)
    n, e, hdg, cloud = SCENES[name]
    return render_view(
        demo_world(),
        make_state(n, e, hdg),
        cloud=cloud,
        seed=seed,
        frame_id=f"cam-{name}",
    )
