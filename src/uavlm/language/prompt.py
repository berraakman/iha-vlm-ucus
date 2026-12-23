"""Build the VLM prompt from interface messages (template: configs/prompts/<name>.md)."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import Iterable, Optional

from uavlm.grounding.projection import rotation_body_to_ned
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
    "blue_roof": "blue roof",
    "green_roof": "green roof",
    "helipad_h": "grey square pad with a white H",
    "over_river": "brown deck across a river",
}


def looks_of(tags: Iterable[str]) -> str:
    return ", ".join(LOOKS[t] for t in tags if t in LOOKS)


NO_FLY_TAG = "no_fly"
ALIAS_PREFIX = "alias:"  # extra names the mission may use for a map object, e.g. "alias:bina"


def normalize_tr(text: str) -> str:
    """Turkish-aware lower case (Python's lower() turns 'İ' into 'i' + combining dot)."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def names_of(obj) -> list[str]:  # noqa: ANN001  (WorldObject)
    return [obj.name] + [t[len(ALIAS_PREFIX):] for t in obj.tags if t.startswith(ALIAS_PREFIX)]


def _name_pattern(name: str) -> str:
    n = re.escape(normalize_tr(name))
    if len(name) > 3 and normalize_tr(name)[-1] in "pçtk":
        stem = re.escape(normalize_tr(name)[:-1])
        return rf"(?<!\w)(?:{n}|{stem}[bcçdgğptk]?)"
    return rf"(?<!\w){n}"


def mentioned(obj, text: str) -> bool:  # noqa: ANN001
    """Is the object named in the text? Suffixes are fine ('depoyu' names 'depo'); a final p/ç/t/k may soften
    ('ağaç' -> 'ağacı'), while word-start boundaries prevent false hits like 'ev' inside 'görev'."""
    t = normalize_tr(text)
    for name in names_of(obj):
        if re.search(_name_pattern(name), t):
            return True
    return False


_OBSERVE_VERBS = ("gözlemle", "gözlem yap", "incele", "gözetle", "kontrol et", "fotoğrafla", "izle", "tara")
_GOTO_VERBS = ("git", "geç", "uç", "ulaş", "dön", "var")
_VERB_ENDINGS = r"(?:y?[ıiuü]p|y?[ıiuü]n(?:[ıiuü]z)?|y?[ae]r[ae]k|y?[ae]l[ıi]m)?(?!\w)"


def mention_pos(obj, text: str) -> Optional[int]:  # noqa: ANN001
    """End index of the first mention of the object in the normalized text (same matching as mentioned())."""
    t = normalize_tr(text)
    ends = []
    for name in names_of(obj):
        m = re.search(_name_pattern(name), t)
        if m:
            ends.append(m.end())
    return min(ends) if ends else None


def mission_verb(obj, text: str) -> Optional[str]:  # noqa: ANN001
    """Turkish is verb-final: the first command verb in the same clause after the object's mention is its verb
    ('depoyu ve köprüyü gözlemle' -> both observe). Returns 'observe', 'goto' or None."""
    start = mention_pos(obj, text)
    if start is None:
        return None
    rest = normalize_tr(text)[start:]
    clause = _CLAUSE_SPLIT.split(rest, maxsplit=1)[0]
    obs_re = re.compile(r"\b(?:" + "|".join(_OBSERVE_VERBS) + r")" + _VERB_ENDINGS)
    goto_re = re.compile(r"\b(?:" + "|".join(("git", "geç", "uç", "ulaş", "dön")) + r")" + _VERB_ENDINGS)
    hits: list[tuple[int, str]] = []
    for m in obs_re.finditer(clause):
        hits.append((m.start(), "observe"))
    for m in goto_re.finditer(clause):
        hits.append((m.start(), "goto"))
    # existential "var" ("yangın var") is not a goto command; only accept "var" with command suffix or clause end
    for m in re.finditer(r"\bvar(?:[ıi]p|[ıi]n(?:[ıi]z)?|arak|alım)(?!\w)", clause):
        hits.append((m.start(), "goto"))
    return min(hits)[1] if hits else None


# Strict reading of the mission, used where a wrong match would reject a good plan: a doubt means "no match".
_TARGET_VERB = re.compile(r"\b(?:" + "|".join(_OBSERVE_VERBS + ("git", "geç", "uç", "ulaş"))
                          + r")(?:y?[ıiuü]p|y?[ıiuü]n(?:[ıiuü]z)?|y?[ae]r[ae]k|y?[ae]l[ıi]m)?(?!\w)")  # only command endings:
# geç, geçip, geçin, geçerek, geçelim; not geçme, geçemeyiz, gitmiyoruz, geçerse, geçici, uçuş
_CONDITION = re.compile(r"\b(?:eğer|veya|ya da)\b|\b(?:var|yok)sa\b|\w[ae]?rs[ae]\w*\b")
_CLAUSE_SPLIT = re.compile(r"[,;.!?]|\b(?:sonra|ardından|önce)\b")
_BETWEEN_OK = {"ve", "ile", "de", "da", "üzerinden", "üstünden", "yakından", "tekrar", "dikkatlice"}
_NOT_A_TARGET = re.compile(r"\b(?:ev|evi|eve|üs|üsse|onu|ona|onun|oraya|orayı|orada|buraya|burayı|geri|etrafı|çevreyi)\b"
                           r"|(?<!üzerin)(?<!üstün)[dt][ae]n$")  # last: a manner, not a target ('alçaktan uç')


def _commands(text: str) -> list[tuple[str, str]]:
    """(words before the verb, words with the verb) for every plain goto/observe command. Negated verbs and
    conditional clauses are left out; each verb only owns the words after the previous verb."""
    out: list[tuple[str, str]] = []
    for clause in _CLAUSE_SPLIT.split(normalize_tr(text)):
        if _CONDITION.search(clause):
            continue
        start = 0
        for m in _TARGET_VERB.finditer(clause):
            lead = re.match(r"\s*(?:ve\b\s*)?", clause[start: m.start()])
            begin = start + (lead.end() if lead else 0)
            out.append((clause[begin: m.start()].strip(), clause[begin: m.end()].strip()))
            start = m.end()
    return out


def _target_form(obj: WorldObject) -> str:
    """Regex for the object's name as a direct target: 'depoyu', 'köprüye', 'tarla bölgesini', 'wp1 noktasına'."""
    stems = []
    for name in names_of(obj):
        n = re.escape(normalize_tr(name))
        soft = {"p": "b", "ç": "c", "t": "d", "k": "ğ"}.get(n[-1])
        stems.append(f"(?:{n}|{n[:-1]}{soft})" if soft and len(n) > 3 else n)
    return (
        rf"\b(?:{'|'.join(stems)})"
        r"(?:'?[yn]?[ıiuüae]|n?[ıiuü]n (?:üzerinden|üstünden)| (?:bölgesini|bölgesine|noktasını|noktasına|alanını|alanına))(?!\w)"
    )


def commanded_targets(world: WorldMap, text: str) -> list[WorldObject]:
    """Objects the mission certainly sends the aircraft to. Only unambiguous wording counts: 'köprünün yanındaki
    depoyu gözlemle' and 'köprüye gitmeden depoyu gözlemle' name the bridge but do not command it."""
    found: list[WorldObject] = []
    for head, _ in _commands(text):
        for obj in world.objects:
            for m in re.finditer(_target_form(obj), head):
                rest = head[m.end():]
                for other in world.objects:
                    rest = re.sub(_target_form(other), " ", rest)
                if set(rest.split()) <= _BETWEEN_OK and obj not in found:
                    found.append(obj)
    return found


def unmapped_clauses(world: WorldMap, text: str) -> list[str]:
    """Mission clauses that command a goto/observe but name no map object ('hangarı gözlemle')."""
    out: list[str] = []
    for head, phrase in _commands(text):
        if head and phrase not in out and not _NOT_A_TARGET.search(head) \
                and not any(mentioned(o, head) for o in world.objects):
            out.append(phrase)
    return out


def map_lines(state: VehicleState, world: WorldMap, with_looks: bool = False, with_restrictions: bool = False,
              with_aliases: bool = False) -> str:
    lines = []
    for o in sorted(world.objects, key=lambda x: relative_direction(state, x)[1]):
        bearing, dist = relative_direction(state, o)
        looks = looks_of(o.tags) if with_looks else ""
        desc = f"{o.kind}; looks like: {looks}" if looks else o.kind
        if with_restrictions and NO_FLY_TAG in o.tags:
            desc += "; NO-FLY ZONE"
        if with_aliases and len(names_of(o)) > 1:
            desc += "; also called: " + ", ".join(names_of(o)[1:])
        lines.append(f'- {o.object_id} ("{o.name}", {desc}): {describe_direction(bearing)}, {dist:.0f} m')
    return "\n".join(lines) if lines else "- (no map objects)"


def footprint_width_m(camera: CameraFrame) -> float:
    altitude = -camera.position_ned[2]
    return 2.0 * altitude * math.tan(camera.intrinsics.hfov_rad / 2.0)


def camera_tilt_rad(camera: CameraFrame) -> float:
    """Angle between the optical axis and straight down."""
    return math.acos(max(-1.0, min(1.0, float(rotation_body_to_ned(*camera.attitude_rpy)[2, 2]))))


def camera_line(camera: Optional[CameraFrame], state: VehicleState) -> str:
    """Where the camera points and what 'up' in the image means, both relative to the flight direction. The two are
    computed separately: a banked, body-fixed camera looks sideways while image top is still ahead."""
    if camera is None:
        return "no image."
    r = rotation_body_to_ned(*camera.attitude_rpy)

    def rel(axis: int) -> str:
        deg = math.degrees(math.atan2(float(r[1, axis]), float(r[0, axis])) - state.heading_rad)
        text = describe_direction((deg + 180.0) % 360.0 - 180.0)
        return {"straight ahead": "flight direction", "behind": "opposite to the flight direction"}.get(
            text, f"{text} of the flight direction")

    tilt = math.degrees(camera_tilt_rad(camera))
    if tilt < 5.0:
        return f"points straight down, image top = {rel(0)}."
    return (f"tilted {tilt:.0f} deg from straight down, looking towards {rel(2)}; image top = {rel(0)}. "
            "Objects near the image top are farther away and look smaller.")


def view_width_m(camera: CameraFrame) -> float:
    """Ground width at the image centre (equals footprint_width_m for a camera pointing straight down)."""
    return footprint_width_m(camera) / max(0.1, math.cos(camera_tilt_rad(camera)))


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
        camera_line=camera_line(camera, state),  # used by scene_v7
        view_width_m=f"{view_width_m(camera):.0f}" if camera else "unknown",
        map_lines=map_lines(state, world),
        map_lines_looks=map_lines(state, world, with_looks=True),  # used by scene_v2, v3
        map_lines_full=map_lines(state, world, with_looks=True, with_restrictions=True),  # used by scene_v4
        map_lines_v5=map_lines(state, world, with_looks=True, with_restrictions=True, with_aliases=True),
    )
    return Prompt(name=name, system=system_t.substitute(), user=user)
