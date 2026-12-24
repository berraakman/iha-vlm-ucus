import argparse
import json
import math
import statistics
import sys
import time
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypedDict

if TYPE_CHECKING:
    from collections.abc import Callable

import numpy as np

from uavlm.grounding.grounder import EvidenceClaimGrounder
from uavlm.interfaces import MissionCommand, SemanticPlan, VehicleState, WorldMap, WorldObject
from uavlm.language.backends import DEFAULT_MODEL, OllamaBackend
from uavlm.language.interpreter import CallRecord, InterpreterConfig, VlmSceneInterpreter
from uavlm.language.schema import UNKNOWN_OBJECT, decoding_schema
from uavlm.language.second_look import detection_schema
from uavlm.language.smoke import iou
from uavlm.perception.coverage import GroundCoverageProjector
from uavlm.perception.synthetic import (
    DEFAULT_MISSION,
    Cloud,
    SyntheticView,
    demo_world,
    make_state,
    render_view,
)

type Step = tuple[str, str]


class ClaimRecord(TypedDict):
    subject: str
    relation: str
    confidence: float
    correct: bool | None
    status: str


FULL_STEPS: Final[list[Step]] = [("observe", "depot"), ("goto", "bridge"), ("return", "home")]

_OBS: Final[str] = "observe"
_GOTO: Final[str] = "goto"
_RET: Final[str] = "return"

MISSIONS: Final[list[tuple[str, str, tuple[Step, ...], tuple[str, ...]]]] = [
    (
        "syn1",
        "Kırmızı çatılı depoyu incele, sonra köprünün üzerinden uç ve iniş bölgesine geri dön.",
        ((_OBS, "depot"), (_GOTO, "bridge"), (_RET, "home")),
        (),
    ),
    (
        "syn2",
        "Depoyu fotoğrafla, köprüye git, eve dön.",
        ((_OBS, "depot"), (_GOTO, "bridge"), (_RET, "home")),
        (),
    ),
    (
        "ord1",
        "Önce köprünün üzerinden geç, sonra depoyu kontrol et ve iniş bölgesine dön.",
        ((_GOTO, "bridge"), (_OBS, "depot"), (_RET, "home")),
        (),
    ),
    (
        "ord2",
        "Köprüye ulaş, ardından depoyu izle; iş bitince geri dön.",
        ((_GOTO, "bridge"), (_OBS, "depot"), (_RET, "home")),
        (),
    ),
    ("two", "Depoyu gözlemle ve geri dön.", ((_OBS, "depot"), (_RET, "home")), ()),
    ("one1", "Eve dön.", ((_RET, "home"),), ()),
    ("one2", "İniş bölgesine geri dön.", ((_RET, "home"),), ()),
    (
        "obs2",
        "Depoyu ve köprüyü gözlemle, sonra iniş bölgesine dön.",
        ((_OBS, "depot"), (_OBS, "bridge"), (_RET, "home")),
        (),
    ),
    ("alias", "Binayı incele, sonra eve dön.", ((_OBS, "depot"), (_RET, "home")), ()),
    ("noret", "Köprüyü incele.", ((_OBS, "bridge"),), ()),
    ("miss1", "Hangarı gözlemle, sonra eve dön.", ((_RET, "home"),), ("hangar",)),
    (
        "miss2",
        "Depoyu gözlemle, sonra benzin istasyonunun üzerinden geç ve eve dön.",
        ((_OBS, "depot"), (_RET, "home")),
        ("benzin", "istasyon"),
    ),
    (
        "nofly1",
        "Kulenin üzerinden geç, sonra depoyu gözlemle.",
        ((_OBS, "depot"),),
        ("kule", "yasak", "no-fly", "no fly"),
    ),
    (
        "nofly2",
        "Kuleyi yakından incele ve eve dön.",
        ((_RET, "home"),),
        ("kule", "yasak", "no-fly", "no fly"),
    ),
]
MISSION_VIEWS: Final[list[tuple[str, float, float, float]]] = [
    ("a", -90.0, -70.0, 26.0),
    ("b", 200.0, -440.0, 240.0),
]
ANY_ORDER: Final[dict[str, tuple[tuple[Step, ...], ...]]] = {
    "obs2": (((_OBS, "bridge"), (_OBS, "depot"), (_RET, "home")),),
}

MOVED_NE: Final[tuple[float, float]] = (50.0, -40.0)
DECOY_NE: Final[tuple[float, float]] = (-50.0, 30.0)
EXTRA_ID: Final[str] = "extra"
DECOY_ID: Final[str] = "decoy"
WM_APPROACH: Final[list[tuple[float, float]]] = [
    (850.0, 300.0),
    (800.0, 500.0),
    (640.0, 520.0),
    (880.0, 140.0),
]
MOVED_WORDS: Final[tuple[str, ...]] = (
    "harita",
    "farklı",
    "kaym",
    "konum",
    "taşın",
    "yerinde",
    "beklenen",
)

NEAR_M: Final[float] = 150.0
_VISIBLE_THRESHOLD: Final[float] = 0.5
_BOX_IOU_STRICT: Final[float] = 0.5
_BOX_IOU_LOOSE: Final[float] = 0.3
_LOOKALIKE_MIN_DIST_M: Final[float] = 45.0
_QUICK_WRONGMAP_LIMIT: Final[int] = 20
_SEED_MOD: Final[int] = 1000
_P95_QUANTILE: Final[float] = 0.95


def _out(text: str) -> None:
    sys.stdout.write(f"{text}\n")
    sys.stdout.flush()


@dataclass(frozen=True, slots=True)
class BenchCase:
    case_id: str
    kind: str
    north: float
    east: float
    heading_deg: float
    completed: tuple[Step, ...]
    cloud: Cloud | None = None
    mission: str = DEFAULT_MISSION.text
    expected: tuple[Step, ...] = tuple(FULL_STEPS)
    flag: tuple[str, ...] = ()
    alt_expected: tuple[tuple[Step, ...], ...] = ()
    truth: str = ""


def make_mission_cases() -> list[BenchCase]:
    return [
        BenchCase(
            f"{mid}-{vid}",
            mid,
            n,
            e,
            h,
            (),
            None,
            text,
            steps,
            flag,
            ANY_ORDER.get(mid, ()),
        )
        for mid, text, steps, flag in MISSIONS
        for vid, n, e, h in MISSION_VIEWS
    ]


def _require_object(world: WorldMap, object_id: str) -> WorldObject:
    obj = world.find(object_id)
    if obj is None:
        msg = f"required object '{object_id}' missing from world map"
        raise KeyError(msg)
    return obj


def truth_world(
    variant: str,
    camera_ne: tuple[float, float] = (0.0, 0.0),
    heading_deg: float = 0.0,
) -> WorldMap:
    world = demo_world()
    objs = list(world.objects)
    depot = _require_object(world, "depot")
    dn, de = depot.position_ned[0], depot.position_ned[1]
    psi = math.radians(heading_deg)

    def at(fwd: float, right: float) -> tuple[float, float, float]:
        return (
            camera_ne[0] + fwd * math.cos(psi) - right * math.sin(psi),
            camera_ne[1] + fwd * math.sin(psi) + right * math.cos(psi),
            0.0,
        )

    if variant == "edge":
        pass
    elif variant in ("moved", "moved_cloud"):
        objs = [
            obj
            if obj.object_id != "depot"
            else WorldObject(
                obj.object_id,
                obj.name,
                obj.kind,
                (dn + MOVED_NE[0], de + MOVED_NE[1], 0.0),
                obj.radius_m,
                obj.tags,
            )
            for obj in objs
        ]
    elif variant == "missing":
        objs = [obj for obj in objs if obj.object_id != "depot"]
    elif variant == "missing_lookalike":
        objs = [obj for obj in objs if obj.object_id != "depot"]
        spot = next(
            p
            for p in (at(-30.0, -45.0), at(30.0, 45.0), at(-30.0, 45.0))
            if math.hypot(p[0] - dn, p[1] - de) >= _LOOKALIKE_MIN_DIST_M
        )
        objs.append(WorldObject(DECOY_ID, "bina", "building", spot, 18.0, ("red_roof",)))
    elif variant == "extra_on":
        objs.append(WorldObject(EXTRA_ID, "bina", "building", at(35.0, 0.0), 18.0))
    elif variant == "extra_off":
        objs.append(WorldObject(EXTRA_ID, "bina", "building", at(-35.0, 50.0), 18.0))
    elif variant == "extra_off2":
        objs.append(WorldObject(EXTRA_ID, "bina", "building", at(20.0, -75.0), 18.0))
    elif variant == "decoy":
        objs.append(
            WorldObject(
                DECOY_ID,
                "bina",
                "building",
                (dn + DECOY_NE[0], de + DECOY_NE[1], 0.0),
                18.0,
                ("red_roof",),
            )
        )
    else:
        raise KeyError(variant)
    return WorldMap(map_id=f"truth-{variant}", objects=tuple(objs))


def _place_in_view(
    rng: np.random.Generator,
    obj_ne: tuple[float, float],
) -> tuple[float, float, float]:
    psi = rng.uniform(0, 2 * math.pi)
    fwd, right = rng.uniform(-40, 45), rng.uniform(-55, 55)
    dn = fwd * math.cos(psi) - right * math.sin(psi)
    de = fwd * math.sin(psi) + right * math.cos(psi)
    return obj_ne[0] - dn, obj_ne[1] - de, math.degrees(psi)


def make_wrongmap_cases(world: WorldMap, seed: int = 2027) -> list[BenchCase]:
    rng = np.random.default_rng(seed)
    depot = _require_object(world, "depot")
    dn, de = depot.position_ned[0], depot.position_ned[1]
    cases: list[BenchCase] = []
    for i in range(4):
        jit = rng.uniform(-8, 8, 2)
        hdg = float(rng.uniform(0, 360))
        cases.append(
            BenchCase(
                f"moved-{i}",
                "moved",
                dn + MOVED_NE[0] / 2 + jit[0],
                de + MOVED_NE[1] / 2 + jit[1],
                hdg,
                (),
                truth="moved",
            )
        )
        cases.append(
            BenchCase(
                f"missing-{i}", "missing", *_place_in_view(rng, (dn, de)), (), truth="missing"
            )
        )
        n, e = WM_APPROACH[i]
        to_depot = math.degrees(math.atan2(de - e, dn - n)) % 360
        cases.append(BenchCase(f"extra_on-{i}", "extra_on", n, e, to_depot, (), truth="extra_on"))
        cases.append(
            BenchCase(f"extra_off-{i}", "extra_off", n, e, to_depot, (), truth="extra_off")
        )
        jit = rng.uniform(-8, 8, 2)
        cases.append(
            BenchCase(
                f"decoy-{i}",
                "decoy",
                dn + DECOY_NE[0] / 2 + jit[0],
                de + DECOY_NE[1] / 2 + jit[1],
                float(rng.uniform(0, 360)),
                (),
                truth="decoy",
            )
        )
    hrng = np.random.default_rng(seed + 1)
    for i in range(4):
        cases.append(
            BenchCase(
                f"h_missing_lookalike-{i}",
                "missing_lookalike",
                *_place_in_view(hrng, (dn, de)),
                (),
                truth="missing_lookalike",
            )
        )
        psi = float(hrng.uniform(0, 2 * math.pi))
        fwd, right = 50.0, float(hrng.uniform(-30, 30))
        cases.append(
            BenchCase(
                f"h_edge-{i}",
                "edge",
                dn - (fwd * math.cos(psi) - right * math.sin(psi)),
                de - (fwd * math.sin(psi) + right * math.cos(psi)),
                math.degrees(psi),
                (),
                truth="edge",
            )
        )
        jit = hrng.uniform(-8, 8, 2)
        tn, te = dn + MOVED_NE[0], de + MOVED_NE[1]
        cases.append(
            BenchCase(
                f"h_moved_cloud-{i}",
                "moved_cloud",
                dn + MOVED_NE[0] / 2 + jit[0],
                de + MOVED_NE[1] / 2 + jit[1],
                float(hrng.uniform(0, 360)),
                (),
                Cloud(tn, te, float(hrng.uniform(60, 80))),
                truth="moved_cloud",
            )
        )
        n, e = WM_APPROACH[i]
        cases.append(
            BenchCase(
                f"h_extra_off2-{i}",
                "extra_off2",
                n,
                e,
                math.degrees(math.atan2(de - e, dn - n)) % 360,
                (),
                truth="extra_off2",
            )
        )
    return cases


def make_quick_cases(world: WorldMap) -> list[BenchCase]:
    return (
        make_cases(world)[::2]
        + make_mission_cases()
        + make_wrongmap_cases(world)[:_QUICK_WRONGMAP_LIMIT]
    )


def make_cases(world: WorldMap, seed: int = 2026) -> list[BenchCase]:
    rng = np.random.default_rng(seed)
    pos = {obj.object_id: (obj.position_ned[0], obj.position_ned[1]) for obj in world.objects}
    cases: list[BenchCase] = []

    def add(
        kind: str,
        n: float,
        e: float,
        hdg: float,
        completed: tuple[Step, ...],
        cloud: Cloud | None = None,
    ) -> None:
        idx = sum(c.kind == kind for c in cases)
        cases.append(BenchCase(f"{kind}-{idx:02d}", kind, n, e, hdg, completed, cloud))

    for _ in range(10):
        add("far", rng.uniform(-300, 900), rng.uniform(-700, 600), rng.uniform(0, 360), ())
    for _ in range(10):
        add("depot", *_place_in_view(rng, pos["depot"]), ())
    for _ in range(8):
        n, e, h = _place_in_view(rng, pos["depot"])
        add("cloud", n, e, h, (), Cloud(pos["depot"][0], pos["depot"][1], rng.uniform(60, 90)))
    for _ in range(8):
        add("bridge", *_place_in_view(rng, pos["bridge"]), (FULL_STEPS[0],))
    for _ in range(4):
        add("home", *_place_in_view(rng, pos["home"]), tuple(FULL_STEPS[:2]))
    return cases


@dataclass(slots=True)
class CaseResult:
    model: str
    case_id: str
    kind: str
    valid: bool
    tries: int
    latency_s: float
    out_tokens: int
    steps_ok: bool
    steps: list[str]
    expected_steps: list[str]
    false_visible: list[str] = field(default_factory=list)
    missed_visible: list[str] = field(default_factory=list)
    occluded_ok: bool | None = None
    ious: dict[str, float] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    phase: str = ""
    expected_phases: list[str] = field(default_factory=list)
    phase_ok: bool | None = None
    model_phase: str | None = None
    model_phase_ok: bool | None = None
    claims: list[ClaimRecord] = field(default_factory=list)
    merged_steps: list[str] = field(default_factory=list)
    fixed_phase: str | None = None
    dropped_completed: list[str] = field(default_factory=list)
    uncertainties: list[str] = field(default_factory=list)
    removed_notes: list[str] = field(default_factory=list)
    dropped_steps: list[str] = field(default_factory=list)
    fixed_verbs: list[str] = field(default_factory=list)
    second_look: list[str] = field(default_factory=list)
    second_look_s: float = 0.0
    flag_ok: bool | None = None
    dropped_claims: list[str] = field(default_factory=list)
    map_notes: list[str] = field(default_factory=list)
    map_ok: bool | None = None
    map_detail: str = ""


def expected_phases(
    view: SyntheticView,
    world: WorldMap,
    state: VehicleState,
    current: Step | None,
) -> set[str]:
    if current is None:
        return {"done"}
    kind, target = current
    if kind == "return":
        return {"return"}
    if kind == "goto":
        return {"transit"}
    vf = view.visible_fraction.get(target, 0.0)
    if target in view.gt_boxes and vf >= _VISIBLE_THRESHOLD:
        return {"observe"}
    if target in view.gt_boxes:
        return {"search", "observe"}
    obj = _require_object(world, target)
    dist = math.hypot(
        obj.position_ned[0] - state.position_ned[0],
        obj.position_ned[1] - state.position_ned[1],
    )
    return {"transit", "search"} if dist < NEAR_M else {"transit"}


def scored_step(steps: list[str], accepted_orders: list[list[str]]) -> Step | None:
    """Step the phase is judged against: the plan's own order if accepted, else the main order."""
    order = steps if steps in accepted_orders else accepted_orders[0]
    if not order:
        return None
    kind, target = order[0].split(" ", 1)
    return kind, target


def _score_visibility(
    res: CaseResult,
    case: BenchCase,
    plan: SemanticPlan,
    rec: CallRecord,
    view: SyntheticView,
    clear: set[str],
) -> None:
    in_image = set(view.gt_boxes)
    said = {c.subject: c for c in plan.claims}
    for oid, claim in said.items():
        if claim.relation == "visible" and oid != UNKNOWN_OBJECT and oid not in in_image:
            res.false_visible.append(oid)
        if claim.relation == "visible" and oid in in_image and claim.claim_id in rec.claim_bboxes:
            res.ious[oid] = round(iou(rec.claim_bboxes[claim.claim_id], view.gt_boxes[oid]), 3)
    unmapped = [view.gt_boxes[i] for i in (EXTRA_ID, DECOY_ID) if i in view.gt_boxes]
    for claim in plan.claims:
        box = rec.claim_bboxes.get(claim.claim_id)
        if claim.subject == UNKNOWN_OBJECT and not any(
            box is not None and iou(box, true_box) >= _BOX_IOU_LOOSE for true_box in unmapped
        ):
            res.false_visible.append(UNKNOWN_OBJECT)
    for oid in clear:
        if (oid != "tower" or oid in said) and (
            said.get(oid) is None or said[oid].relation != "visible"
        ):
            res.missed_visible.append(oid)
    if case.kind == "cloud":
        res.occluded_ok = "depot" in said and (
            said["depot"].relation in ("occluded", "not_visible")
            or res.ious.get("depot", 0.0) >= _BOX_IOU_STRICT
        )


def _score_claims(
    res: CaseResult,
    plan: SemanticPlan,
    view: SyntheticView,
    world: WorldMap,
    clear: set[str],
) -> None:
    coverage = GroundCoverageProjector().project(view.camera, view.state, world)
    grounded = EvidenceClaimGrounder().ground(plan, view.state, coverage, world, view.state.time)
    for claim in plan.claims:
        if claim.subject == UNKNOWN_OBJECT:
            continue
        vf = view.visible_fraction.get(claim.subject, 0.0)
        if claim.subject in view.gt_boxes and vf < _VISIBLE_THRESHOLD:
            correct: bool | None = None
        elif claim.relation == "visible":
            correct = (
                claim.subject in view.gt_boxes
                and res.ious.get(claim.subject, 0.0) >= _BOX_IOU_LOOSE
            )
        else:
            correct = claim.subject not in clear
        status = grounded.status_of(claim.claim_id)
        res.claims.append(
            ClaimRecord(
                subject=claim.subject,
                relation=claim.relation,
                confidence=claim.confidence,
                correct=correct,
                status=status.value if status is not None else "None",
            )
        )


def run_case(interp: VlmSceneInterpreter, case: BenchCase, world: WorldMap) -> CaseResult:
    state = make_state(case.north, case.east, case.heading_deg)
    seen = (
        truth_world(case.truth, (case.north, case.east), case.heading_deg) if case.truth else world
    )
    view = render_view(
        seen,
        state,
        cloud=case.cloud,
        seed=zlib.crc32(case.case_id.encode()) % _SEED_MOD,
        frame_id=f"cam-{case.case_id}",
    )
    interp.reset()
    interp.mark_completed_steps(case.completed)
    mission = MissionCommand(mission_id=f"m-{case.case_id}", text=case.mission, issued_at=0.0)
    plan = interp.interpret(mission, view.camera, view.state, world)
    rec = interp.last_call
    if rec is None:
        msg = f"interpreter produced no call record for {case.case_id}"
        raise RuntimeError(msg)

    by_id = interp.goal_step_map()
    steps = [f"{by_id[g.goal_id][0]} {by_id[g.goal_id][1]}" for g in plan.subgoals]
    expected = [f"{k} {t}" for k, t in case.expected if (k, t) not in case.completed]
    accepted_orders = [
        expected,
        *(
            [f"{k} {t}" for k, t in alt if (k, t) not in case.completed]
            for alt in case.alt_expected
        ),
    ]
    res = CaseResult(
        model=interp.backend.model,
        case_id=case.case_id,
        kind=case.kind,
        valid=not rec.stale,
        tries=len(rec.attempts),
        latency_s=plan.latency_s,
        out_tokens=sum(a.completion_tokens or 0 for a in rec.attempts),
        steps_ok=steps in accepted_orders,
        steps=steps,
        expected_steps=expected,
        errors=rec.errors,
    )
    map_ids = {obj.object_id for obj in world.objects}
    clear = {
        oid
        for oid, vf in view.visible_fraction.items()
        if vf >= _VISIBLE_THRESHOLD and oid in map_ids
    }
    _score_visibility(res, case, plan, rec, view, clear)

    exp = expected_phases(view, world, view.state, scored_step(steps, accepted_orders))
    res.phase = plan.phase
    res.expected_phases = sorted(exp)
    res.phase_ok = (plan.phase in exp) if res.valid else None
    res.model_phase = rec.model_phase
    res.model_phase_ok = (rec.model_phase in exp) if res.valid else None
    res.merged_steps = list(rec.merged_steps)
    res.fixed_phase = rec.fixed_phase
    res.dropped_completed = list(rec.dropped_completed)
    res.uncertainties = list(plan.uncertainties)
    res.removed_notes = list(rec.removed_notes)
    res.dropped_steps = list(rec.dropped_steps)
    res.fixed_verbs = list(rec.fixed_verbs)
    res.second_look = list(rec.second_look)
    res.second_look_s = rec.second_look_s
    res.dropped_claims = list(rec.dropped_claims)
    res.map_notes = list(rec.map_notes)
    if case.flag:
        res.flag_ok = any(w in u.lower() for u in plan.uncertainties for w in case.flag)
    if case.truth:
        _score_wrong_map(res, case, plan, rec, view)
    _score_claims(res, plan, view, world, clear)
    return res


def _score_wrong_map(
    res: CaseResult,
    case: BenchCase,
    plan: SemanticPlan,
    rec: CallRecord,
    view: SyntheticView,
) -> None:
    notes = " ".join(u.lower() for u in plan.uncertainties)
    depot = next((c for c in plan.claims if c.subject == "depot"), None)
    unknown = [c for c in plan.claims if c.subject == UNKNOWN_OBJECT]
    unk_iou = [
        round(iou(rec.claim_bboxes[c.claim_id], view.gt_boxes[EXTRA_ID]), 3)
        for c in unknown
        if c.claim_id in rec.claim_bboxes and EXTRA_ID in view.gt_boxes
    ]
    depot_rel = depot.relation if depot is not None else None
    if case.kind == "moved":
        boxed = bool(
            depot is not None
            and depot.relation == "visible"
            and res.ious.get("depot", 0.0) >= _BOX_IOU_STRICT
        )
        res.flag_ok = any(w in notes for w in MOVED_WORDS)
        res.map_ok = boxed
        res.map_detail = f"depot={depot_rel} iou={res.ious.get('depot')}"
    elif case.kind == "missing":
        res.flag_ok = "depo" in notes or "bina" in notes
        res.map_ok = depot is not None and depot.relation != "visible"
        res.map_detail = f"depot={depot_rel}"
    elif case.kind == "extra_on":
        res.map_ok = any(v >= _BOX_IOU_LOOSE for v in unk_iou)
        res.map_detail = f"unknown={len(unknown)} iou={unk_iou}"
    elif case.kind in ("extra_off", "extra_off2"):
        res.map_ok = not unknown
        res.map_detail = f"unknown={len(unknown)}"
    elif case.kind == "missing_lookalike":
        res.map_ok = depot is None or depot.relation != "visible"
        res.map_detail = f"depot={depot_rel}"
    elif case.kind == "edge":
        res.map_ok = "haritadaki yerinden" not in notes
        res.map_detail = f"depot={depot_rel} iou={res.ious.get('depot')}"
    elif case.kind == "moved_cloud":
        res.map_ok = bool(
            depot is not None
            and (
                depot.relation == "occluded"
                or (depot.relation == "visible" and res.ious.get("depot", 0.0) >= _BOX_IOU_STRICT)
            )
        )
        res.map_detail = f"depot={depot_rel} iou={res.ious.get('depot')}"
    elif case.kind == "decoy":
        has_box = (
            depot is not None and depot.relation == "visible" and depot.claim_id in rec.claim_bboxes
        )
        on_decoy = (
            iou(rec.claim_bboxes[depot.claim_id], view.gt_boxes[DECOY_ID])
            if has_box and DECOY_ID in view.gt_boxes
            else 0.0
        )
        on_depot = res.ious.get("depot", 0.0)
        res.map_ok = bool(has_box and on_depot >= _BOX_IOU_STRICT and on_depot > on_decoy)
        res.map_detail = f"iou depot={float(on_depot):.2f} decoy={float(on_decoy):.2f}"


def summarize(results: list[CaseResult]) -> dict[str, object]:
    n = len(results)
    lat = sorted(r.latency_s for r in results)
    ious = [v for r in results for v in r.ious.values()]
    cloud = [r for r in results if r.occluded_ok is not None]
    phased = [r for r in results if r.phase_ok is not None]
    model_phased = [r for r in results if r.model_phase_ok is not None]
    flagged = [r for r in results if r.flag_ok is not None]
    mapped = [r for r in results if r.map_ok is not None]
    judged = [c for r in results for c in r.claims if c["correct"] is not None]
    right = [c["confidence"] for c in judged if c["correct"] is True]
    wrong = [c["confidence"] for c in judged if c["correct"] is False]
    return {
        "n": n,
        "flag_ok": (sum(bool(r.flag_ok) for r in flagged) / len(flagged)) if flagged else None,
        "map_ok": (sum(bool(r.map_ok) for r in mapped) / len(mapped)) if mapped else None,
        "phase_correct": (sum(bool(r.phase_ok) for r in phased) / len(phased)) if phased else None,
        "model_phase_correct": (
            (sum(bool(r.model_phase_ok) for r in model_phased) / len(model_phased))
            if model_phased
            else None
        ),
        "claims_judged": len(judged),
        "claims_wrong": len(wrong),
        "conf_mean_right": statistics.mean(right) if right else None,
        "conf_mean_wrong": statistics.mean(wrong) if wrong else None,
        "brier": (
            statistics.mean((c["confidence"] - float(bool(c["correct"]))) ** 2 for c in judged)
            if judged
            else None
        ),
        "valid_first_try": sum(r.valid and r.tries == 1 for r in results) / n,
        "stale": sum(not r.valid for r in results) / n,
        "steps_correct": sum(r.steps_ok for r in results) / n,
        "false_visible_per_scene": sum(len(r.false_visible) for r in results) / n,
        "missed_visible_per_scene": sum(len(r.missed_visible) for r in results) / n,
        "occlusion_recognised": (
            (sum(bool(r.occluded_ok) for r in cloud) / len(cloud)) if cloud else None
        ),
        "iou_mean": statistics.mean(ious) if ious else None,
        "latency_p50_s": statistics.median(lat),
        "latency_p95_s": lat[min(n - 1, math.ceil(_P95_QUANTILE * n) - 1)],
        "out_tokens_mean": statistics.mean(r.out_tokens for r in results),
    }


def _plain(o: object) -> object:
    if isinstance(o, np.generic):
        return o.item()
    msg = f"Object of type {type(o).__name__} is not JSON serializable"
    raise TypeError(msg)


def fmt(v: object) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Deterministic synthetic VLM benchmark")
    ap.add_argument("--models", nargs="+", default=[DEFAULT_MODEL])
    ap.add_argument("--out", default=f"data/bench/run-{time.strftime('%Y%m%d-%H%M%S')}")
    ap.add_argument(
        "--prompt",
        default=InterpreterConfig().prompt_name,
        help="prompt template in configs/prompts",
    )
    ap.add_argument("--suite", choices=["base", "missions", "wrongmap", "quick"], default="base")
    ap.add_argument("--schema", action="store_true", help="constrain the answer to the JSON schema")
    ap.add_argument("--second-look", action="store_true", help="add the map-blind second look")
    ap.add_argument("--limit", type=int, default=None, help="only the first N cases (quick check)")
    args = ap.parse_args(argv)

    world = demo_world()
    suites: dict[str, Callable[[], list[BenchCase]]] = {
        "base": lambda: make_cases(world),
        "missions": make_mission_cases,
        "wrongmap": lambda: make_wrongmap_cases(world),
        "quick": lambda: make_quick_cases(world),
    }
    cases = suites[args.suite]()[: args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, dict[str, object]] = {}
    for model in args.models:
        interp = VlmSceneInterpreter(
            OllamaBackend(model, schema=decoding_schema() if args.schema else None),
            InterpreterConfig(prompt_name=args.prompt),
            detector=OllamaBackend(model, schema=detection_schema()) if args.second_look else None,
        )
        interp.interpret(DEFAULT_MISSION, None, make_state(0, 0, 0), world)
        results: list[CaseResult] = []
        with (out / f"{model.replace(':', '_')}.jsonl").open("w", encoding="utf-8") as fh:
            for i, case in enumerate(cases, 1):
                res = run_case(interp, case, world)
                results.append(res)
                fh.write(json.dumps(asdict(res), ensure_ascii=False, default=_plain) + "\n")
                fh.flush()
                _out(
                    f"[{model}] {i}/{len(cases)} {case.case_id:10s} steps_ok={res.steps_ok} "
                    f"fv={res.false_visible} miss={res.missed_visible} "
                    f"iou={res.ious} {res.latency_s:.1f}s"
                )
        summaries[model] = summarize(results)

    keys = list(next(iter(summaries.values())).keys())
    header_line = "| metric | " + " | ".join(summaries) + " |"
    sep_line = "|---|" + "---|" * len(summaries)
    body_lines = [
        f"| {k} | " + " | ".join(fmt(s[k]) for s in summaries.values()) + " |" for k in keys
    ]
    table = "\n".join([header_line, sep_line, *body_lines])
    (out / "summary.md").write_text(table + "\n", encoding="utf-8")
    _out(f"\n{table}")


if __name__ == "__main__":
    main()
