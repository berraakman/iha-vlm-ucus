import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import Final

from uavlm.grounding.projection import rotation_body_to_ned
from uavlm.interfaces import CameraFrame, MissionCommand, VehicleState, WorldMap, WorldObject

PROMPT_DIR: Final[Path] = Path(__file__).resolve().parents[3] / "configs" / "prompts"

LOOKS: Final[dict[str, str]] = {
    "red_roof": "red roof",
    "blue_roof": "blue roof",
    "green_roof": "green roof",
    "helipad_h": "grey square pad with a white H",
    "over_river": "brown deck across a river",
}

NO_FLY_TAG: Final[str] = "no_fly"
ALIAS_PREFIX: Final[str] = "alias:"

_AHEAD_THRESHOLD_DEG: Final[float] = 10.0
_BEHIND_THRESHOLD_DEG: Final[float] = 170.0
_MIN_SOFTEN_LEN: Final[int] = 3
_NADIR_TILT_THRESHOLD_DEG: Final[float] = 5.0
_MIN_COS_TILT: Final[float] = 0.1

_OBSERVE_VERBS: Final[tuple[str, ...]] = (
    "gözlemle",
    "gözlem yap",
    "incele",
    "gözetle",
    "kontrol e[td]",  # "kontrol et", "kontrol edip"
    "fotoğrafla",
    "izle",
    "tara",
)
_VERB_ENDINGS: Final[str] = r"(?:y?[ıiuü]p|y?[ıiuü]n(?:[ıiuü]z)?|y?[ae]r[ae]k|y?[ae]l[ıi]m)?(?!\w)"
_OBS_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:" + "|".join(_OBSERVE_VERBS) + r")" + _VERB_ENDINGS
)
_GOTO_RE: Final[re.Pattern[str]] = re.compile(r"\b(?:gi[td]|geç|uç|ulaş|dön)" + _VERB_ENDINGS)
# Exclude existential "var" ("yangın var"); require a command suffix.
_VAR_CMD_RE: Final[re.Pattern[str]] = re.compile(r"\bvar(?:[ıi]p|[ıi]n(?:[ıi]z)?|arak|alım)(?!\w)")
_TARGET_VERB: Final[re.Pattern[str]] = re.compile(
    r"\b(?:"
    + "|".join((*_OBSERVE_VERBS, "gi[td]", "geç", "uç", "ulaş"))
    + r")"
    + _VERB_ENDINGS
    + "|"
    + _VAR_CMD_RE.pattern
)
_CONDITION: Final[re.Pattern[str]] = re.compile(
    r"\b(?:eğer|veya|ya da)\b|\b(?:var|yok)sa\b|\w[ae]?rs[ae]\w*\b"
)
_CLAUSE_SPLIT: Final[re.Pattern[str]] = re.compile(r"[,;.!?]|\b(?:sonra|ardından|önce)\b")
_BETWEEN_OK: Final[frozenset[str]] = frozenset(
    {"ve", "ile", "de", "da", "üzerinden", "üstünden", "yakından", "tekrar", "dikkatlice"}
)
_NOT_A_TARGET: Final[re.Pattern[str]] = re.compile(
    r"\b(?:ev|evi|eve|üs|üsse|onu|ona|onun|oraya|orayı|orada|buraya|burayı|geri|etrafı|çevreyi)\b"
    r"|(?<!üzerin)(?<!üstün)[dt][ae]n$"
)
_SOFTEN_MAP: Final[dict[str, str]] = {"p": "b", "ç": "c", "t": "d", "k": "ğ"}


@dataclass(frozen=True, slots=True)
class Prompt:
    name: str
    system: str
    user: str


def load_template(name: str) -> tuple[Template, Template]:
    path = PROMPT_DIR / f"{name}.md"
    if not path.is_file():
        msg = f"prompt template not found: {path}"
        raise FileNotFoundError(msg)
    text = path.read_text(encoding="utf-8")
    try:
        _, rest = text.split("\n## system\n", 1)
        system, user = rest.split("\n## user\n", 1)
    except ValueError as exc:
        msg = f"{path} must contain '## system' and '## user' sections"
        raise ValueError(msg) from exc
    return Template(system.strip()), Template(user.strip())


def relative_direction(state: VehicleState, obj: WorldObject) -> tuple[float, float]:
    dn = obj.position_ned[0] - state.position_ned[0]
    de = obj.position_ned[1] - state.position_ned[1]
    bearing = math.degrees(math.atan2(de, dn) - state.heading_rad)
    bearing = (bearing + 180.0) % 360.0 - 180.0
    return bearing, math.hypot(dn, de)


def describe_direction(bearing_deg: float) -> str:
    angle = abs(bearing_deg)
    if angle < _AHEAD_THRESHOLD_DEG:
        return "straight ahead"
    if angle > _BEHIND_THRESHOLD_DEG:
        return "behind"
    return f"{angle:.0f} deg {'right' if bearing_deg > 0 else 'left'}"


def looks_of(tags: Iterable[str]) -> str:
    return ", ".join(LOOKS[t] for t in tags if t in LOOKS)


def normalize_tr(text: str) -> str:
    # Python's lower() turns 'İ' into 'i' + combining dot.
    return text.replace("İ", "i").replace("I", "ı").lower()


def names_of(obj: WorldObject) -> list[str]:
    return [obj.name, *(t[len(ALIAS_PREFIX) :] for t in obj.tags if t.startswith(ALIAS_PREFIX))]


def _name_pattern(name: str) -> str:
    norm = normalize_tr(name)
    escaped = re.escape(norm)
    soft = _SOFTEN_MAP.get(norm[-1])
    if len(norm) > _MIN_SOFTEN_LEN and soft is not None:
        return rf"(?<!\w)(?:{escaped}|{re.escape(norm[:-1])}{soft})"
    return rf"(?<!\w){escaped}"


def mentioned(obj: WorldObject, text: str) -> bool:
    norm = normalize_tr(text)
    return any(re.search(_name_pattern(name), norm) for name in names_of(obj))


def mention_pos(obj: WorldObject, text: str) -> int | None:
    norm = normalize_tr(text)
    ends = [m.end() for name in names_of(obj) if (m := re.search(_name_pattern(name), norm))]
    return min(ends) if ends else None


def mission_verb(obj: WorldObject, text: str) -> str | None:
    start = mention_pos(obj, text)
    if start is None:
        return None
    rest = normalize_tr(text)[start:]
    clause = _CLAUSE_SPLIT.split(rest, maxsplit=1)[0]
    hits = [
        *((m.start(), "observe") for m in _OBS_RE.finditer(clause)),
        *((m.start(), "goto") for m in _GOTO_RE.finditer(clause)),
        *((m.start(), "goto") for m in _VAR_CMD_RE.finditer(clause)),
    ]
    return min(hits)[1] if hits else None


def _commands(text: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for clause in _CLAUSE_SPLIT.split(normalize_tr(text)):
        if _CONDITION.search(clause):
            continue
        start = 0
        for match in _TARGET_VERB.finditer(clause):
            lead = re.match(r"\s*(?:ve\b\s*)?", clause[start : match.start()])
            begin = start + (lead.end() if lead is not None else 0)
            out.append((clause[begin : match.start()].strip(), clause[begin : match.end()].strip()))
            start = match.end()
    return out


def _target_form(obj: WorldObject) -> str:
    stems: list[str] = []
    for name in names_of(obj):
        escaped = re.escape(normalize_tr(name))
        soft = _SOFTEN_MAP.get(escaped[-1])
        stems.append(
            f"(?:{escaped}|{escaped[:-1]}{soft})"
            if soft is not None and len(escaped) > _MIN_SOFTEN_LEN
            else escaped
        )
    return (
        rf"\b(?:{'|'.join(stems)})"
        r"(?:'?[yn]?[ıiuüae]|n?[ıiuü]n (?:üzerinden|üstünden)|"
        r" (?:bölgesini|bölgesine|noktasını|noktasına|alanını|alanına))(?!\w)"
    )


def commanded_targets(world: WorldMap, text: str) -> list[WorldObject]:
    found: list[WorldObject] = []
    for head, _ in _commands(text):
        for obj in world.objects:
            for match in re.finditer(_target_form(obj), head):
                rest = head[match.end() :]
                for other in world.objects:
                    rest = re.sub(_target_form(other), " ", rest)
                if set(rest.split()) <= _BETWEEN_OK and obj not in found:
                    found.append(obj)
    return found


def unmapped_clauses(world: WorldMap, text: str) -> list[str]:
    out: list[str] = []
    for head, phrase in _commands(text):
        if (
            head
            and phrase not in out
            and not _NOT_A_TARGET.search(head)
            and not any(mentioned(obj, head) for obj in world.objects)
        ):
            out.append(phrase)
    return out


def map_lines(
    state: VehicleState,
    world: WorldMap,
    *,
    with_looks: bool = False,
    with_restrictions: bool = False,
    with_aliases: bool = False,
) -> str:
    lines: list[str] = []
    for obj in sorted(world.objects, key=lambda x: relative_direction(state, x)[1]):
        bearing, dist = relative_direction(state, obj)
        looks = looks_of(obj.tags) if with_looks else ""
        desc = f"{obj.kind}; looks like: {looks}" if looks else obj.kind
        if with_restrictions and NO_FLY_TAG in obj.tags:
            desc += "; NO-FLY ZONE"
        if with_aliases and len(names_of(obj)) > 1:
            desc += "; also called: " + ", ".join(names_of(obj)[1:])
        lines.append(
            f'- {obj.object_id} ("{obj.name}", {desc}): {describe_direction(bearing)}, {dist:.0f} m'
        )
    return "\n".join(lines) if lines else "- (no map objects)"


def footprint_width_m(camera: CameraFrame) -> float:
    altitude = -camera.position_ned[2]
    return 2.0 * altitude * math.tan(camera.intrinsics.hfov_rad / 2.0)


def camera_tilt_rad(camera: CameraFrame) -> float:
    return math.acos(max(-1.0, min(1.0, float(rotation_body_to_ned(*camera.attitude_rpy)[2, 2]))))


def camera_line(camera: CameraFrame | None, state: VehicleState) -> str:
    if camera is None:
        return "no image."
    rot = rotation_body_to_ned(*camera.attitude_rpy)

    def rel(axis: int) -> str:
        deg = math.degrees(math.atan2(float(rot[1, axis]), float(rot[0, axis])) - state.heading_rad)
        text = describe_direction((deg + 180.0) % 360.0 - 180.0)
        return {
            "straight ahead": "flight direction",
            "behind": "opposite to the flight direction",
        }.get(text, f"{text} of the flight direction")

    tilt = math.degrees(camera_tilt_rad(camera))
    if tilt < _NADIR_TILT_THRESHOLD_DEG:
        return f"points straight down, image top = {rel(0)}."
    return (
        f"tilted {tilt:.0f} deg from straight down, looking towards {rel(2)}; "
        f"image top = {rel(0)}. "
        "Objects near the image top are farther away and look smaller."
    )


def view_width_m(camera: CameraFrame) -> float:
    return footprint_width_m(camera) / max(_MIN_COS_TILT, math.cos(camera_tilt_rad(camera)))


def build_prompt(
    name: str,
    mission: MissionCommand,
    camera: CameraFrame | None,
    state: VehicleState,
    world: WorldMap,
    completed: Iterable[str] = (),
) -> Prompt:
    system_t, user_t = load_template(name)
    done = list(completed)
    width = camera.intrinsics.width if camera is not None else 0
    height = camera.intrinsics.height if camera is not None else 0
    user = user_t.substitute(
        mission=mission.text,
        completed="; ".join(done) if done else "none",
        altitude_m=f"{state.altitude_m:.0f}",
        airspeed_mps=f"{state.airspeed_mps:.0f}",
        heading_deg=f"{math.degrees(state.heading_rad) % 360:.0f}",
        width=width,
        height=height,
        footprint_m=f"{footprint_width_m(camera):.0f}" if camera is not None else "unknown",
        camera_line=camera_line(camera, state),
        view_width_m=f"{view_width_m(camera):.0f}" if camera is not None else "unknown",
        map_lines=map_lines(state, world),
        map_lines_looks=map_lines(state, world, with_looks=True),
        map_lines_full=map_lines(state, world, with_looks=True, with_restrictions=True),
        map_lines_v5=map_lines(
            state, world, with_looks=True, with_restrictions=True, with_aliases=True
        ),
    )
    return Prompt(name=name, system=system_t.substitute(), user=user)
