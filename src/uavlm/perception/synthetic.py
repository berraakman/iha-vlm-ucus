"""Synthetic top-down test scenes with exact ground truth (until Dilara's simulator renders real frames).

Camera model used here and in projection: pinhole camera pointing straight down (nadir), image top =
aircraft heading, aircraft level (roll/pitch ignored for the synthetic camera). For a ground point:
    fwd   =  dn*cos(psi) + de*sin(psi)
    right = -dn*sin(psi) + de*cos(psi)
    u = cx + fx * right / h,   v = cy - fy * fwd / h      (h = altitude above ground)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from uavlm.interfaces import (
    CameraFrame, CameraIntrinsics, Header, MissionCommand, VehicleState, WorldMap, WorldObject,
)

Box = tuple[float, float, float, float]

# footprint (along-north, along-east) in metres per object kind, for drawing and ground-truth boxes
SHAPES: dict[str, tuple[float, float]] = {"building": (28.0, 40.0), "bridge": (18.0, 76.0), "home": (44.0, 44.0), "tower": (14.0, 14.0)}
RIVER_NE = [(880, -580), (600, -520), (380, -500), (180, -478), (-60, -440), (-300, -470)]


def demo_world() -> WorldMap:
    """Same layout as the UI demo (ui/src/data/world.ts)."""
    return WorldMap(
        map_id="demo",
        objects=(
            WorldObject("home", "iniş bölgesi", "home", (0.0, 0.0, 0.0), radius_m=22.0, tags=("helipad_h",)),
            WorldObject("depot", "depo", "building", (620.0, 280.0, 0.0), radius_m=18.0, tags=("red_roof", "alias:bina", "alias:ambar")),
            WorldObject("bridge", "köprü", "bridge", (180.0, -478.0, 0.0), radius_m=30.0, tags=("over_river",)),
            WorldObject("tower", "kule", "tower", (330.0, 130.0, 0.0), radius_m=75.0, tags=("no_fly",)),
        ),
    )


def default_intrinsics(width: int = 1024, height: int = 768, hfov_deg: float = 77.0) -> CameraIntrinsics:
    fx = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return CameraIntrinsics(fx=fx, fy=fx, cx=width / 2.0, cy=height / 2.0, width=width, height=height)


def make_state(n: float, e: float, heading_deg: float, altitude_m: float = 100.0, airspeed_mps: float = 18.0,
               t: float = 0.0, msg_id: str = "state-0001") -> VehicleState:
    psi = math.radians(heading_deg)
    return VehicleState(
        header=Header(msg_id=msg_id, source="M23", stamp=t),
        time=t, last_measurement_time=t,
        position_ned=(n, e, -altitude_m),
        velocity_ned=(airspeed_mps * math.cos(psi), airspeed_mps * math.sin(psi), 0.0),
        attitude_rpy=(0.0, 0.0, psi),
        airspeed_mps=airspeed_mps,
    )


def ground_to_pixel(n: float, e: float, cam_n: float, cam_e: float, altitude_m: float, psi: float,
                    k: CameraIntrinsics) -> tuple[float, float]:
    dn, de = n - cam_n, e - cam_e
    fwd = dn * math.cos(psi) + de * math.sin(psi)
    right = -dn * math.sin(psi) + de * math.cos(psi)
    return k.cx + k.fx * right / altitude_m, k.cy - k.fy * fwd / altitude_m


@dataclass(frozen=True)
class SyntheticView:
    camera: CameraFrame
    state: VehicleState
    gt_boxes: dict[str, Box]  # object_id -> pixel bbox, only objects whose centre is inside the image
    visible_fraction: dict[str, float]  # object_id -> 1 - cloud cover over the object


@dataclass(frozen=True)
class Cloud:
    n: float
    e: float
    radius_m: float
    opacity: float = 0.85


def render_view(world: WorldMap, state: VehicleState, intrinsics: Optional[CameraIntrinsics] = None,
                cloud: Optional[Cloud] = None, seed: int = 0, frame_id: str = "cam-0001") -> SyntheticView:
    k = intrinsics or default_intrinsics()
    rng = np.random.default_rng(seed)
    h = state.altitude_m
    cn, ce = state.position_ned[0], state.position_ned[1]
    psi = state.heading_rad
    px = lambda n, e: ground_to_pixel(n, e, cn, ce, h, psi, k)  # noqa: E731
    m2px = k.fx / h

    # grass with low-frequency variation
    base = np.array([118, 140, 92], dtype=np.float32)
    noise = rng.normal(0, 1, (k.height // 16 + 1, k.width // 16 + 1, 1)).astype(np.float32)
    noise = np.array(Image.fromarray(((noise[..., 0] + 3) * 40).clip(0, 255).astype(np.uint8)).resize((k.width, k.height), Image.BILINEAR), dtype=np.float32)
    img = (base[None, None, :] + (noise[..., None] - 120) * 0.12 + rng.normal(0, 4, (k.height, k.width, 1))).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)

    d.line([px(n, e) for n, e in RIVER_NE], fill=(92, 128, 150), width=max(2, int(34 * m2px)), joint="curve")
    tree_rng = np.random.default_rng(1234)  # trees fixed in the world, independent of view seed
    for _ in range(600):
        n, e = tree_rng.uniform(-400, 1000), tree_rng.uniform(-800, 700)
        if any(math.hypot(n - o.position_ned[0], e - o.position_ned[1]) < 45 for o in world.objects):
            continue
        u, v = px(n, e)
        r = tree_rng.uniform(3, 7) * m2px
        if -20 < u < k.width + 20 and -20 < v < k.height + 20:
            d.ellipse([u - r, v - r, u + r, v + r], fill=(66, 92, 52))

    gt: dict[str, Box] = {}
    vis: dict[str, float] = {}
    for o in world.objects:
        ln, le = SHAPES.get(o.kind, (2 * o.radius_m, 2 * o.radius_m))
        on, oe = o.position_ned[0], o.position_ned[1]
        corners = [px(on + sn * ln / 2, oe + se * le / 2) for sn, se in ((1, -1), (1, 1), (-1, 1), (-1, -1))]
        if o.kind == "building":
            shadow = [(u + 0.25 * m2px * 6, v + 0.25 * m2px * 6) for u, v in corners]
            d.polygon(shadow, fill=(60, 70, 50))
            red = "red_roof" in o.tags
            d.polygon(corners, fill=(168, 58, 44) if red else (150, 150, 150), outline=(110, 35, 28) if red else (105, 105, 105))
            mid_a, mid_b = px(on, oe - le / 2), px(on, oe + le / 2)
            d.line([mid_a, mid_b], fill=(120, 40, 30) if red else (118, 118, 118), width=max(1, int(1.2 * m2px)))
        elif o.kind == "bridge":
            d.polygon(corners, fill=(140, 112, 80), outline=(90, 70, 50))
        elif o.kind == "home":
            d.polygon(corners, fill=(200, 200, 196))
            cu, cv = px(on, oe)
            r = 15 * m2px
            d.ellipse([cu - r, cv - r, cu + r, cv + r], outline=(250, 250, 250), width=max(2, int(1.5 * m2px)))
            s = 7 * m2px
            w = max(2, int(1.6 * m2px))
            d.line([(cu - s * 0.6, cv - s), (cu - s * 0.6, cv + s)], fill=(250, 250, 250), width=w)
            d.line([(cu + s * 0.6, cv - s), (cu + s * 0.6, cv + s)], fill=(250, 250, 250), width=w)
            d.line([(cu - s * 0.6, cv), (cu + s * 0.6, cv)], fill=(250, 250, 250), width=w)
        elif o.kind == "tower":
            shadow = [(u + 3 * m2px, v + 3 * m2px) for u, v in corners]
            d.polygon(shadow, fill=(55, 65, 48))
            d.polygon(corners, fill=(130, 132, 138), outline=(90, 90, 95))
        us = [c[0] for c in corners]
        vs = [c[1] for c in corners]
        cu, cv = px(on, oe)
        if 0 <= cu < k.width and 0 <= cv < k.height:
            gt[o.object_id] = (max(0.0, min(us)), max(0.0, min(vs)), min(float(k.width), max(us)), min(float(k.height), max(vs)))
            cover = 0.0
            if cloud is not None:
                dd = math.hypot(on - cloud.n, oe - cloud.e)
                cover = cloud.opacity * max(0.0, min(1.0, 1.5 - dd / cloud.radius_m))
            vis[o.object_id] = 1.0 - cover

    im = im.filter(ImageFilter.GaussianBlur(0.6))
    if cloud is not None:
        layer = Image.new("L", (k.width, k.height), 0)
        ld = ImageDraw.Draw(layer)
        cu, cv = px(cloud.n, cloud.e)
        r = cloud.radius_m * m2px
        ld.ellipse([cu - r, cv - r, cu + r, cv + r], fill=int(255 * cloud.opacity))
        layer = layer.filter(ImageFilter.GaussianBlur(r * 0.35 + 1))
        white = Image.new("RGB", (k.width, k.height), (236, 238, 240))
        im = Image.composite(white, im, layer)

    camera = CameraFrame(
        frame_id=frame_id, capture_time=state.time, image=np.asarray(im, dtype=np.uint8).copy(),
        position_ned=state.position_ned, attitude_rpy=state.attitude_rpy, intrinsics=k,
    )
    return SyntheticView(camera=camera, state=state, gt_boxes=gt, visible_fraction=vis)


DEFAULT_MISSION = MissionCommand(
    mission_id="m-demo", text="Kırmızı çatılı depoyu gözlemle, sonra köprünün üzerinden geçip iniş bölgesine dön.", issued_at=0.0,
)

# Named scenes for smoke tests: (north, east, heading_deg, cloud)
SCENES: dict[str, tuple[float, float, float, Optional[Cloud]]] = {
    "start": (-90.0, -70.0, 35.0, None),  # just took off, depot far ahead
    "approach": (585.0, 262.0, 30.0, None),  # depot ahead, inside the image
    "cloud": (585.0, 262.0, 30.0, Cloud(620.0, 280.0, 70.0)),  # same, depot under a cloud
    "bridge": (175.0, -455.0, 250.0, None),  # over the river, bridge in view
}


def scene(name: str, seed: int = 0) -> SyntheticView:
    if name not in SCENES:
        raise KeyError(f"unknown scene '{name}', choose from {sorted(SCENES)}")
    n, e, hdg, cloud = SCENES[name]
    return render_view(demo_world(), make_state(n, e, hdg), cloud=cloud, seed=seed, frame_id=f"cam-{name}")
