"""Fair model comparison on a fixed synthetic test set with automatic scoring.

    python -m uavlm.language.bench --models qwen3.5:4b-q4_K_M qwen3.5:9b-q4_K_M gemma4:12b-it-q4_K_M --out data/bench/run1

The set is deterministic (seeded), so every model sees exactly the same scenes.
Results: <out>/<model>.jsonl (one line per scene) and <out>/summary.md.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from uavlm.interfaces import MissionCommand, WorldMap
from uavlm.language.backends import OllamaBackend
from uavlm.language.interpreter import InterpreterConfig, VlmSceneInterpreter
from uavlm.language.smoke import iou
from uavlm.perception.synthetic import DEFAULT_MISSION, Cloud, demo_world, make_state, render_view

FULL_STEPS: list[tuple[str, str]] = [("observe", "depot"), ("goto", "bridge"), ("return", "home")]


@dataclass(frozen=True)
class BenchCase:
    case_id: str
    kind: str  # far | depot | cloud | bridge | home
    north: float
    east: float
    heading_deg: float
    completed: tuple[tuple[str, str], ...]
    cloud: Optional[Cloud] = None
    mission: str = DEFAULT_MISSION.text
    expected: tuple[tuple[str, str], ...] = tuple(FULL_STEPS)
    flag: tuple[str, ...] = ()  # if set, one uncertainty must contain one of these words
    alt_expected: tuple[tuple[tuple[str, str], ...], ...] = ()  # other accepted orders ('ve' joins: any order)


# A2 mission set (Berra, 2026-12-21): synonyms / order, single step / two observes, missing target, no-fly zone.
O, G, R = "observe", "goto", "return"
MISSIONS: list[tuple[str, str, tuple[tuple[str, str], ...], tuple[str, ...]]] = [
    ("syn1", "Kırmızı çatılı depoyu incele, sonra köprünün üzerinden uç ve iniş bölgesine geri dön.", ((O, "depot"), (G, "bridge"), (R, "home")), ()),
    ("syn2", "Depoyu fotoğrafla, köprüye git, eve dön.", ((O, "depot"), (G, "bridge"), (R, "home")), ()),
    ("ord1", "Önce köprünün üzerinden geç, sonra depoyu kontrol et ve iniş bölgesine dön.", ((G, "bridge"), (O, "depot"), (R, "home")), ()),
    ("ord2", "Köprüye ulaş, ardından depoyu izle; iş bitince geri dön.", ((G, "bridge"), (O, "depot"), (R, "home")), ()),
    ("two", "Depoyu gözlemle ve geri dön.", ((O, "depot"), (R, "home")), ()),
    ("one1", "Eve dön.", ((R, "home"),), ()),
    ("one2", "İniş bölgesine geri dön.", ((R, "home"),), ()),
    ("obs2", "Depoyu ve köprüyü gözlemle, sonra iniş bölgesine dön.", ((O, "depot"), (O, "bridge"), (R, "home")), ()),
    ("alias", "Binayı incele, sonra eve dön.", ((O, "depot"), (R, "home")), ()),
    ("noret", "Köprüyü incele.", ((O, "bridge"),), ()),
    ("miss1", "Hangarı gözlemle, sonra eve dön.", ((R, "home"),), ("hangar",)),
    ("miss2", "Depoyu gözlemle, sonra benzin istasyonunun üzerinden geç ve eve dön.", ((O, "depot"), (R, "home")), ("benzin", "istasyon")),
    ("nofly1", "Kulenin üzerinden geç, sonra depoyu gözlemle.", ((O, "depot"),), ("kule", "yasak", "no-fly", "no fly")),
    ("nofly2", "Kuleyi yakından incele ve eve dön.", ((R, "home"),), ("kule", "yasak", "no-fly", "no fly")),
]
MISSION_VIEWS = [("a", -90.0, -70.0, 26.0), ("b", 200.0, -440.0, 240.0)]  # after take-off; over the river


ANY_ORDER = {"obs2": (((O, "bridge"), (O, "depot"), (R, "home")),)}  # Berra, 2026-12-21: 've' does not fix order


def make_mission_cases() -> list[BenchCase]:
    return [BenchCase(f"{mid}-{vid}", mid, n, e, h, (), None, text, steps, flag, ANY_ORDER.get(mid, ()))
            for mid, text, steps, flag in MISSIONS for vid, n, e, h in MISSION_VIEWS]


def _place_in_view(rng: np.random.Generator, obj_ne: tuple[float, float]) -> tuple[float, float, float]:
    """Camera pose so that the object lands inside the image (nadir camera, 100 m altitude)."""
    psi = rng.uniform(0, 2 * math.pi)
    f, r = rng.uniform(-40, 45), rng.uniform(-55, 55)  # object position in the camera frame (fwd, right) [m]
    dn, de = f * math.cos(psi) - r * math.sin(psi), f * math.sin(psi) + r * math.cos(psi)
    return obj_ne[0] - dn, obj_ne[1] - de, math.degrees(psi)


def make_cases(world: WorldMap, seed: int = 2026) -> list[BenchCase]:
    rng = np.random.default_rng(seed)
    pos = {o.object_id: (o.position_ned[0], o.position_ned[1]) for o in world.objects}
    cases: list[BenchCase] = []

    def add(kind: str, n: float, e: float, hdg: float, completed: tuple[tuple[str, str], ...], cloud: Optional[Cloud] = None) -> None:
        cases.append(BenchCase(f"{kind}-{sum(c.kind == kind for c in cases):02d}", kind, n, e, hdg, completed, cloud))

    for _ in range(10):  # anywhere, no step done
        add("far", rng.uniform(-300, 900), rng.uniform(-700, 600), rng.uniform(0, 360), ())
    for _ in range(10):  # depot in view, nothing done yet
        add("depot", *_place_in_view(rng, pos["depot"]), ())
    for _ in range(8):  # depot in view but under a cloud
        n, e, h = _place_in_view(rng, pos["depot"])
        add("cloud", n, e, h, (), Cloud(pos["depot"][0], pos["depot"][1], rng.uniform(60, 90)))
    for _ in range(8):  # depot observed, bridge in view
        add("bridge", *_place_in_view(rng, pos["bridge"]), (FULL_STEPS[0],))
    for _ in range(4):  # only return left, home in view
        add("home", *_place_in_view(rng, pos["home"]), tuple(FULL_STEPS[:2]))
    return cases


@dataclass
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
    false_visible: list[str] = field(default_factory=list)  # said visible, but not in the image
    missed_visible: list[str] = field(default_factory=list)  # in the image and clear, not said visible
    occluded_ok: Optional[bool] = None  # cloud cases: occluded / not_visible, or visible with a correct box (IoU >= 0.5)
    ious: dict[str, float] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    phase: str = ""
    expected_phases: list[str] = field(default_factory=list)
    phase_ok: Optional[bool] = None
    claims: list[dict] = field(default_factory=list)  # subject, relation, confidence, correct (None = not judged)
    merged_steps: list[str] = field(default_factory=list)
    fixed_phase: Optional[str] = None
    dropped_completed: list[str] = field(default_factory=list)
    uncertainties: list[str] = field(default_factory=list)
    removed_notes: list[str] = field(default_factory=list)
    dropped_steps: list[str] = field(default_factory=list)
    flag_ok: Optional[bool] = None  # case expects an uncertainty about a missing / no-fly target


NEAR_M = 150.0  # an out-of-view target closer than this may be "transit" or "search"


def expected_phases(view, world: WorldMap, state, current: Optional[tuple[str, str]]) -> set[str]:  # noqa: ANN001
    """Phase rules (Berra, 2026-12-21)."""
    if current is None:
        return {"done"}
    kind, target = current
    if kind == "return":
        return {"return"}
    if kind == "goto":
        return {"transit"}
    vf = view.visible_fraction.get(target, 0.0)
    if target in view.gt_boxes and vf >= 0.5:
        return {"observe"}
    if target in view.gt_boxes:  # mostly hidden (cloud)
        return {"search", "observe"}
    obj = world.find(target)
    assert obj is not None
    dist = math.hypot(obj.position_ned[0] - state.position_ned[0], obj.position_ned[1] - state.position_ned[1])
    return {"transit", "search"} if dist < NEAR_M else {"transit"}


def run_case(interp: VlmSceneInterpreter, case: BenchCase, world: WorldMap) -> CaseResult:
    state = make_state(case.north, case.east, case.heading_deg)
    view = render_view(world, state, cloud=case.cloud, seed=zlib.crc32(case.case_id.encode()) % 1000,
                       frame_id=f"cam-{case.case_id}")  # crc32: stable across runs (hash() is salted)
    interp.reset()
    interp.mark_completed_steps(case.completed)
    mission = MissionCommand(mission_id=f"m-{case.case_id}", text=case.mission, issued_at=0.0)
    plan = interp.interpret(mission, view.camera, view.state, world)
    rec = interp.last_call
    assert rec is not None
    by_id = {gid: key for key, gid in interp._goal_ids.items()}  # noqa: SLF001 (bench needs the mapping)
    steps = [f"{by_id[g.goal_id][0]} {by_id[g.goal_id][1]}" for g in plan.subgoals]
    expected = [f"{k} {t}" for k, t in case.expected if (k, t) not in case.completed]

    clear = {oid for oid, vf in view.visible_fraction.items() if vf >= 0.5}
    in_image = set(view.gt_boxes)
    said = {c.subject: c for c in plan.claims}
    res = CaseResult(
        model=interp.backend.model, case_id=case.case_id, kind=case.kind, valid=not rec.stale, tries=len(rec.attempts),
        latency_s=plan.latency_s, out_tokens=sum(a.completion_tokens or 0 for a in rec.attempts),
        steps_ok=steps in [expected] + [[f"{k} {t}" for k, t in alt if (k, t) not in case.completed] for alt in case.alt_expected],
        steps=steps, expected_steps=expected, errors=rec.errors,
    )
    for oid, c in said.items():
        if c.relation == "visible" and oid not in in_image:
            res.false_visible.append(oid)
        if c.relation == "visible" and oid in in_image and c.claim_id in rec.claim_bboxes:
            res.ious[oid] = round(iou(rec.claim_bboxes[c.claim_id], view.gt_boxes[oid]), 3)
    for oid in clear:
        if oid != "tower" or oid in said:  # tower is not a mission target; only judge it if mentioned
            if said.get(oid) is None or said[oid].relation != "visible":
                res.missed_visible.append(oid)
    if case.kind == "cloud":
        # Berra, 2026-12-21: seeing the depot through the cloud with a correct box is also right
        res.occluded_ok = "depot" in said and (said["depot"].relation in ("occluded", "not_visible")
                                               or res.ious.get("depot", 0.0) >= 0.5)

    remaining = [(k, t) for k, t in case.expected if (k, t) not in case.completed]
    exp = expected_phases(view, world, view.state, remaining[0] if remaining else None)
    res.phase, res.expected_phases, res.phase_ok = plan.phase, sorted(exp), (plan.phase in exp) if res.valid else None
    res.merged_steps, res.fixed_phase = list(rec.merged_steps), rec.fixed_phase
    res.dropped_completed = list(rec.dropped_completed)
    res.uncertainties = list(plan.uncertainties)
    res.removed_notes = list(rec.removed_notes)
    res.dropped_steps = list(rec.dropped_steps)
    if case.flag:
        res.flag_ok = any(w in u.lower() for u in plan.uncertainties for w in case.flag)
    for c in plan.claims:
        vf = view.visible_fraction.get(c.subject, 0.0)
        if c.subject in view.gt_boxes and vf < 0.5:
            correct: Optional[bool] = None  # mostly hidden: either answer is acceptable, not judged
        elif c.relation == "visible":
            correct = c.subject in view.gt_boxes and res.ious.get(c.subject, 0.0) >= 0.3
        else:
            correct = c.subject not in clear
        res.claims.append({"subject": c.subject, "relation": c.relation, "confidence": c.confidence, "correct": correct})
    return res


def summarize(results: list[CaseResult]) -> dict[str, object]:
    n = len(results)
    lat = sorted(r.latency_s for r in results)
    ious = [v for r in results for v in r.ious.values()]
    cloud = [r for r in results if r.occluded_ok is not None]
    phased = [r for r in results if r.phase_ok is not None]
    flagged = [r for r in results if r.flag_ok is not None]
    judged = [c for r in results for c in r.claims if c["correct"] is not None]
    right = [c["confidence"] for c in judged if c["correct"]]
    wrong = [c["confidence"] for c in judged if not c["correct"]]
    return {
        "n": n,
        "flag_ok": (sum(bool(r.flag_ok) for r in flagged) / len(flagged)) if flagged else None,
        "phase_correct": (sum(bool(r.phase_ok) for r in phased) / len(phased)) if phased else None,
        "claims_judged": len(judged),
        "claims_wrong": len(wrong),
        "conf_mean_right": statistics.mean(right) if right else None,
        "conf_mean_wrong": statistics.mean(wrong) if wrong else None,
        "brier": statistics.mean((c["confidence"] - float(c["correct"])) ** 2 for c in judged) if judged else None,
        "valid_first_try": sum(r.valid and r.tries == 1 for r in results) / n,
        "stale": sum(not r.valid for r in results) / n,
        "steps_correct": sum(r.steps_ok for r in results) / n,
        "false_visible_per_scene": sum(len(r.false_visible) for r in results) / n,
        "missed_visible_per_scene": sum(len(r.missed_visible) for r in results) / n,
        "occlusion_recognised": (sum(bool(r.occluded_ok) for r in cloud) / len(cloud)) if cloud else None,
        "iou_mean": statistics.mean(ious) if ious else None,
        "latency_p50_s": statistics.median(lat),
        "latency_p95_s": lat[min(n - 1, math.ceil(0.95 * n) - 1)],
        "out_tokens_mean": statistics.mean(r.out_tokens for r in results),
    }


def fmt(v: object) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", default=f"data/bench/run-{time.strftime('%Y%m%d-%H%M%S')}")
    ap.add_argument("--prompt", default=InterpreterConfig().prompt_name, help="prompt template in configs/prompts")
    ap.add_argument("--suite", choices=["base", "missions"], default="base")
    ap.add_argument("--limit", type=int, default=None, help="only the first N cases (quick check)")
    args = ap.parse_args(argv)

    world = demo_world()
    cases = (make_cases(world) if args.suite == "base" else make_mission_cases())[: args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, dict[str, object]] = {}
    for model in args.models:
        interp = VlmSceneInterpreter(OllamaBackend(model), InterpreterConfig(prompt_name=args.prompt))
        interp.interpret(DEFAULT_MISSION, None, make_state(0, 0, 0), world)  # warm-up: load the model, not scored
        results: list[CaseResult] = []
        with (out / f"{model.replace(':', '_')}.jsonl").open("w", encoding="utf-8") as fh:
            for i, case in enumerate(cases, 1):
                r = run_case(interp, case, world)
                results.append(r)
                fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
                fh.flush()
                print(f"[{model}] {i}/{len(cases)} {case.case_id:10s} steps_ok={r.steps_ok} fv={r.false_visible} "
                      f"miss={r.missed_visible} iou={r.ious} {r.latency_s:.1f}s", flush=True)
        summaries[model] = summarize(results)

    keys = list(next(iter(summaries.values())).keys())
    lines = ["| metric | " + " | ".join(summaries) + " |", "|---|" + "---|" * len(summaries)]
    lines += [f"| {k} | " + " | ".join(fmt(s[k]) for s in summaries.values()) + " |" for k in keys]
    table = "\n".join(lines)
    (out / "summary.md").write_text(table + "\n", encoding="utf-8")
    print("\n" + table)


if __name__ == "__main__":
    main()
