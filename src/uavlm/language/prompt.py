"""Build the VLM prompt from interface messages (template: configs/prompts/<name>.md)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import Iterable, Optional

from uavlm.interfaces import CameraFrame, MissionCommand, VehicleState, WorldMap, WorldObject

PROMPT_DIR = Path(__file__).resolve().parents[3] / "configs" / "prompts"


@dataclass(frozen=True)
class Prompt:
    name: str
    system: str
    user: str


def load_template(name: str) -> tuple[Template, Template]:
    path = PROMPT_DIR / f"{name}.md"
    if not path.is_file():
        raise FileNotFoundError(f"prompt template not found: {path}")
    text = path.read_text(encoding="utf-8")
    try:
        _, rest = text.split("\n## system\n", 1)
        system, user = rest.split("\n## user\n", 1)
    except ValueError as exc:
        raise ValueError(f"{path} must contain '## system' and '## user' sections") from exc
    return Template(system.strip()), Template(user.strip())


def relative_direction(state: VehicleState, obj: WorldObject) -> tuple[float, float]:
    """(bearing relative to heading in degrees, right positive, in (-180, 180]; horizontal distance in m)."""
    dn = obj.position_ned[0] - state.position_ned[0]
    de = obj.position_ned[1] - state.position_ned[1]
    bearing = math.degrees(math.atan2(de, dn) - state.heading_rad)
    bearing = (bearing + 180.0) % 360.0 - 180.0
    return bearing, math.hypot(dn, de)


def describe_direction(bearing_deg: float) -> str:
    a = abs(bearing_deg)
    if a < 10:
        return "straight ahead"
    if a > 170:
        return "behind"
    return f"{a:.0f} deg {'right' if bearing_deg > 0 else 'left'}"


# Map tags that describe how an object looks from above (prior map knowledge, not simulator truth).
LOOKS: dict[str, str] = {
    "red_roof": "red roof",
    "helipad_h": "grey square pad with a white H",
    "over_river": "brown deck across a river",
}


def looks_of(tags: Iterable[str]) -> str:
    return ", ".join(LOOKS[t] for t in tags if t in LOOKS)


NO_FLY_TAG = "no_fly"


def map_lines(state: VehicleState, world: WorldMap, with_looks: bool = False, with_restrictions: bool = False) -> str:
    lines = []
    for o in sorted(world.objects, key=lambda x: relative_direction(state, x)[1]):
        bearing, dist = relative_direction(state, o)
        looks = looks_of(o.tags) if with_looks else ""
        desc = f"{o.kind}; looks like: {looks}" if looks else o.kind
        if with_restrictions and NO_FLY_TAG in o.tags:
            desc += "; NO-FLY ZONE"
        lines.append(f'- {o.object_id} ("{o.name}", {desc}): {describe_direction(bearing)}, {dist:.0f} m')
    return "\n".join(lines) if lines else "- (no map objects)"


def footprint_width_m(camera: CameraFrame) -> float:
    altitude = -camera.position_ned[2]
    return 2.0 * altitude * math.tan(camera.intrinsics.hfov_rad / 2.0)


def build_prompt(
    name: str,
    mission: MissionCommand,
    camera: Optional[CameraFrame],
    state: VehicleState,
    world: WorldMap,
    completed: Iterable[str] = (),
) -> Prompt:
    system_t, user_t = load_template(name)
    done = list(completed)
    width = camera.intrinsics.width if camera else 0
    height = camera.intrinsics.height if camera else 0
    user = user_t.substitute(
        mission=mission.text,
        completed="; ".join(done) if done else "none",
        altitude_m=f"{state.altitude_m:.0f}",
        airspeed_mps=f"{state.airspeed_mps:.0f}",
        heading_deg=f"{math.degrees(state.heading_rad) % 360:.0f}",
        width=width,
        height=height,
        footprint_m=f"{footprint_width_m(camera):.0f}" if camera else "unknown",
        map_lines=map_lines(state, world),
        map_lines_looks=map_lines(state, world, with_looks=True),  # used by scene_v2, v3
        map_lines_full=map_lines(state, world, with_looks=True, with_restrictions=True),  # used by scene_v4+
    )
    return Prompt(name=name, system=system_t.substitute(), user=user)
