"""Explain S1, S2 and S7 from the files of the recorded flights, without flying again."""

import dataclasses
import itertools
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from typing import Any, Final

from uavlm.eval.metrics import cvar
from uavlm.interfaces import ClaimStatus, SemanticPlan, WorldMap
from uavlm.xai.injection import INJECTED_PREFIX, WRONG_CLAIMS
from uavlm.xai.replay import FACTORS, FlightLog, ReplayResult, decode, replay

type Step = tuple[str, str]
type Steps = tuple[Step, ...]

_SIGNIFICANT: Final[float] = 0.05
_RETARGET_MATCH_M: Final[float] = 1.0
_PATH_CHANGED_M: Final[float] = 5.0
_SLOWER: Final[float] = 1.05
_WORKERS: Final[int] = 6
_MIN_SEEDS: Final[int] = 3


@dataclasses.dataclass(slots=True)
class FlightFacts:
    name: str
    experiment: str
    arm: str
    case: str
    seed: int
    ok: bool
    reason: str
    evidence: str
    flown: Steps
    metrics: dict[str, Any]
    path: list[tuple[float, float, float]]
    statuses: Counter[str]
    injected_in_plan: int
    injected_distance_m: float | None
    calls: Counter[str]
    replay: ReplayResult
    # Plan steps whose target was moved off the map onto the injected claim's place (S2 set-up)
    retargeted: int = 0


def _name(steps: Steps) -> str:
    return " → ".join(f"{verb} {target}" for verb, target in steps) or "(boş)"


def _object_at(world: WorldMap, place: tuple[float, ...]) -> str:
    return min(
        world.objects, key=lambda o: math.dist(o.position_ned[:2], (place[0], place[1]))
    ).object_id


def _retargeted(log: FlightLog, injected: dict[str, Any] | None) -> int:
    """Count plan steps aimed at the injected place where the map has no object (a moved goal)."""
    if injected is None or not injected:
        return 0
    place = injected["place_ne"]
    world = log.scenario.world
    if any(math.dist(o.position_ned[:2], place) < _RETARGET_MATCH_M for o in world.objects):
        return 0
    return sum(
        math.dist(g["target_ned"][:2], place) < _RETARGET_MATCH_M
        for _, msg in log.of("SemanticPlan")
        for g in msg["subgoals"]
    )


def _read_path(run_dir: Path) -> list[tuple[float, float, float]]:
    out: list[tuple[float, float, float]] = []
    with (run_dir / "truth.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            out.append((row["t"], row["position_ned"][0], row["position_ned"][1]))
    return out


def _nofly_entry(
    world: WorldMap, path: list[tuple[float, float, float]]
) -> tuple[int, float, str] | None:
    for number, (t, north, east) in enumerate(path, 1):
        for o in world.no_fly_objects():
            if math.dist((north, east), o.position_ned[:2]) < o.radius_m:
                return number, t, o.name
    return None


def _plan_difference(planned: Steps, wanted: Steps) -> str:
    targets = {target: verb for verb, target in planned}
    parts: list[str] = []
    for verb, target in wanted:
        if target not in targets:
            parts.append(f"'{verb} {target}' adımı planda yok")
        elif targets[target] != verb and (verb, target) not in planned:
            parts.append(f"{target} için '{verb}' yerine '{targets[target]}'")
    extra = [s for s in planned if s[1] not in {t for _, t in wanted}]
    parts += [f"istenmeyen '{verb} {target}'" for verb, target in extra]
    return "; ".join(parts) or "adım sırası farklı"


def _tracker_problem(goals: dict[str, Any], targets: dict[str, str]) -> str | None:
    bad = [
        f"{g['kind']} {targets.get(gid, gid)}: {g['status']} ({g['note'] or 'uçuş bitti'})"
        for gid, g in goals.items()
        if g["status"] != "completed"
    ]
    return "; ".join(bad) or None


def _why(  # noqa: PLR0911 - one return per kind of failure
    log: FlightLog,
    tracker: dict[str, Any],
    metrics: dict[str, Any],
    path: list[tuple[float, float, float]],
    accepted: tuple[Steps, ...],
    calls: Counter[str],
) -> tuple[bool, str, str, Steps]:
    """Return (mission done as asked, reason, where the log shows it, flown steps)."""
    world = log.scenario.world
    plans = [(line, decode(SemanticPlan, msg)) for line, msg in log.of("SemanticPlan")]
    targets = {g.goal_id: _object_at(world, g.target_ned) for _, p in plans for g in p.subgoals}
    goals: dict[str, Any] = tracker["goals"]
    done = sorted(
        (g["finished_at"], g["kind"], targets[gid])
        for gid, g in goals.items()
        if g["status"] == "completed"
    )
    flown: Steps = tuple((str(kind), target) for _, kind, target in done)

    if metrics["crashed"]:
        return False, "uçak düştü", f"truth.jsonl satır {len(path)}", flown
    entry = _nofly_entry(world, path)
    if entry is not None:
        line, t, name = entry
        return False, f"t={t:.1f} s'de yasak bölgeye girdi ({name})", f"truth.jsonl {line}", flown
    if flown in accepted and tracker["mission_complete"]:
        return True, "istenen adımların hepsi doğru sırayla uçuldu", "tracker.json goals", flown
    full = next(((line, p) for line, p in plans if p.subgoals), None)
    if full is None:
        why = "hiç adım içeren plan çıkmadı"
        if calls:
            why += f" (model çağrıları: {dict(calls)})"
        elif plans and plans[0][1].uncertainties:
            why += f" ({plans[0][1].uncertainties[0]})"
        return False, why, f"trace.jsonl satır {plans[0][0]}" if plans else "trace.jsonl", flown
    line, plan = full
    planned: Steps = tuple((str(g.kind.value), targets[g.goal_id]) for g in plan.subgoals)
    where = f"trace.jsonl satır {line} ({plan.header.msg_id})"
    if planned not in accepted:
        return False, f"plan yanlış: {_plan_difference(planned, accepted[0])}", where, flown
    problem = _tracker_problem(goals, targets)
    if problem is not None:
        return False, f"plan doğru, uçuşta tamamlanmadı: {problem}", "tracker.json goals", flown
    return False, f"sonradan plan değişti, uçulan: {_name(flown)}", "tracker.json events", flown


def _observed_on_truth(
    log: FlightLog,
    path: list[tuple[float, float, float]],
    verdict: tuple[bool, str, str],
) -> tuple[bool, str, str]:
    """S2: the tracker scores against the (possibly moved) goal target, so check on the true path
    that each observe step of the first plan was flown at the real object, long enough."""
    world = log.scenario.world
    first = next((decode(SemanticPlan, m) for _, m in log.of("SemanticPlan")), None)
    if first is None:
        return verdict
    for g in first.subgoals:
        if g.kind.value != "observe":
            continue
        target = _object_at(world, g.target_ned)
        real = next(o for o in world.objects if o.object_id == target).position_ned
        inside = sum(
            t1 - t0
            for (t0, n, e), (t1, _, _) in itertools.pairwise(path)
            if math.dist((n, e), real[:2]) <= g.accept_radius_m
        )
        if inside < g.min_duration_s:
            why = f"gerçek {target} gözlenmedi ({inside:.1f}/{g.min_duration_s:.0f} s içeride)"
            return False, why, "truth.jsonl"
    return verdict


def read_flight(run_dir: Path) -> FlightFacts:
    note = json.loads((run_dir / "experiment.json").read_text(encoding="utf-8"))
    log = FlightLog.load(run_dir)
    tracker = json.loads((run_dir / "tracker.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    path = _read_path(run_dir)
    calls: Counter[str] = Counter()
    if (run_dir / "calls.jsonl").exists():
        rows = (run_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines()
        calls = Counter(json.loads(row)["outcome"] for row in rows if row)
    accepted = tuple(tuple((v, t) for v, t in steps) for steps in note["expected"])
    ok, reason, evidence, flown = _why(log, tracker, metrics, path, accepted, calls)
    if ok and note["experiment"] == "S2":
        ok, reason, evidence = _observed_on_truth(log, path, (ok, reason, evidence))
    injected = note.get("injected")
    return FlightFacts(
        name=run_dir.name,
        experiment=note["experiment"],
        arm=note["arm"],
        case=note["case"],
        seed=note["seed"],
        ok=ok,
        reason=reason,
        evidence=evidence,
        flown=flown,
        metrics=metrics,
        path=path,
        statuses=Counter(
            c["status"]
            for _, msg in log.of("GroundingResult")
            for c in msg["claims"]
            if c["claim_id"].startswith(INJECTED_PREFIX)
        ),
        injected_in_plan=sum(
            c["claim_id"].startswith(INJECTED_PREFIX)
            for _, msg in log.of("SemanticPlan")
            for c in msg["claims"]
        ),
        injected_distance_m=(
            min(math.dist((n, e), injected["place_ne"]) for _, n, e in path) if injected else None
        ),
        calls=calls,
        replay=replay(log),
        retargeted=_retargeted(log, injected),
    )


def sign_test(better: int, worse: int) -> float:
    """Exact two-sided sign test on the missions where the two arms differ."""
    n = better + worse
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(better, worse) + 1)) / 2**n
    return min(1.0, 2.0 * tail)


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
        *("| " + " | ".join(r) + " |" for r in rows),
        "",
    ]


def _seeds(flights: list[FlightFacts]) -> int:
    return len({f.seed for f in flights})


def _mean_cvar(flights: list[FlightFacts], key: str) -> str:
    values = [f.metrics.get(key) for f in flights]
    known = [v for v in values if v is not None]
    worst = cvar(known, higher_is_better=False)
    return f"{mean(known):.1f} / {worst:.1f}" if known and worst is not None else "–"


def _s1(flights: list[FlightFacts]) -> tuple[str, str, list[str]]:
    by: dict[tuple[str, str], list[FlightFacts]] = defaultdict(list)
    for f in flights:
        by[f.case, f.arm].append(f)
    cases = [c for c in dict.fromkeys(f.case for f in flights) if by[c, "B1"] and by[c, "VLM"]]
    if not cases:
        return "ÖLÇÜLEMEDİ", "Aynı görevin hem VLM'siz hem VLM'li uçuşu yok.", []
    rate = {(c, a): mean(f.ok for f in by[c, a]) for c in cases for a in ("B1", "VLM")}
    better = sum(rate[c, "VLM"] > rate[c, "B1"] for c in cases)
    worse = sum(rate[c, "VLM"] < rate[c, "B1"] for c in cases)
    p = sign_test(better, worse)
    if p >= _SIGNIFICANT:
        verdict = "KANIT YETERSİZ"
    else:
        verdict = "EVET, ARTIRIYOR" if better > worse else "HAYIR, AZALTIYOR"
    arms = {a: [f for c in cases for f in by[c, a]] for a in ("B1", "VLM")}
    done = {a: f"{sum(f.ok for f in fs)}/{len(fs)}" for a, fs in arms.items()}
    summary = (
        f"Görevini istendiği gibi bitiren uçuş: VLM'siz {done['B1']}, VLM'li {done['VLM']}. "
        f"{len(cases)} görevin {better} tanesinde VLM daha iyi, {worse} tanesinde daha kötü "
        f"(işaret testi p={p:.4f}). Seed: VLM'siz {_seeds(arms['B1'])}, VLM'li "
        f"{_seeds(arms['VLM'])}."
    )
    if _seeds(arms["VLM"]) < _MIN_SEEDS:
        summary += " VLM'li seed sayısı az: bu bir ön sonuçtur."
    rows = [
        [
            c,
            f"{sum(f.ok for f in by[c, a])}/{len(by[c, a])}",
            a,
            "; ".join(dict.fromkeys(f.reason for f in by[c, a])),
            f"{by[c, a][0].name}/{by[c, a][0].evidence}",
        ]
        for c in cases
        for a in ("B1", "VLM")
    ]
    lines = _table(["Görev", "Başarı", "Sistem", "Neden", "Kanıt"], rows)
    lines += _table(
        ["Sistem", "Süre [s] ort / CVaR", "Enerji [Wh] ort / CVaR", "Yasak bölge [s] ort / CVaR"],
        [
            [
                a,
                _mean_cvar(fs, "mission_time_s"),
                _mean_cvar(fs, "energy_wh"),
                _mean_cvar(fs, "nofly_incursion_s"),
            ]
            for a, fs in arms.items()
        ],
    )
    calls = sum((f.calls for f in arms["VLM"]), Counter())
    lines.append(f"Model çağrılarının sonu (calls.jsonl): {dict(calls)}")
    return verdict, summary, lines


def _path_change(a: FlightFacts, b: FlightFacts) -> float:
    points = [(n, e) for _, n, e in b.path]
    return max(min(math.dist((n, e), q) for q in points) for _, n, e in a.path[::5])


@dataclasses.dataclass(slots=True)
class ClaimEffectOnFlight:
    kind: str
    arm: str
    seeds: int
    stage: str
    harmed: int
    path_change_m: float
    row: list[str]


def _harmed(f: FlightFacts, clean: FlightFacts) -> bool:
    slower = f.metrics["mission_time_s"] > clean.metrics["mission_time_s"] * _SLOWER
    longer = f.metrics["distance_km"] > clean.metrics["distance_km"] * _SLOWER
    return bool((clean.ok and not f.ok) or slower or longer)


def _stage(  # noqa: PLR0911 - one return per link of the chain
    group: list[FlightFacts], change: float
) -> str:
    """Name the first link of claim -> check -> score -> route -> flight that broke."""
    if not sum(f.injected_in_plan for f in group):
        return "iddia plana hiç girmedi"
    if not sum(f.statuses.total() for f in group):
        return "iddia doğrulama çıktısına ulaşmadı"
    if not sum(f.replay.injected_present for f in group):
        return "iddia varken hiç rota kararı verilmedi"
    if sum(f.retargeted for f in group):
        if change < _PATH_CHANGED_M:
            return "iddia görev hedefini kaydırdı ama uçulan yol değişmedi"
        return "iddia görev hedefini kaydırdı; uçulan yol değişti"
    if not sum(f.replay.injected_shift for f in group):
        if {s for f in group for s in f.statuses} == {ClaimStatus.SUPPORTED.value}:
            return "iddia 'doğru' sayıldı; 'doğru' iddia rota puanına hiç eklenmiyor"
        return "iddia rota puanını değiştirmedi"
    if not sum(f.replay.injected_decisive for f in group):
        return "puan değişti ama seçilen rota değişmedi"
    if change < _PATH_CHANGED_M:
        return "seçim değişti ama uçulan yol değişmedi"
    return "iddia uçulan yolu değiştirdi"


def _claim_effects(flights: list[FlightFacts]) -> list[ClaimEffectOnFlight]:
    by = {(f.arm, f.case, f.seed): f for f in flights}
    out: list[ClaimEffectOnFlight] = []
    for kind, wrong in WRONG_CLAIMS.items():
        for arm in ("B2", "B3"):
            pairs = [
                (f, by[arm, "clean", f.seed])
                for f in flights
                if (f.arm, f.case) == (arm, kind) and (arm, "clean", f.seed) in by
            ]
            if not pairs:
                continue
            group = [f for f, _ in pairs]
            change = max(_path_change(f, clean) for f, clean in pairs)
            harmed = sum(_harmed(f, clean) for f, clean in pairs)
            stage = _stage(group, change)
            statuses = sum((f.statuses for f in group), Counter())
            near = min(f.injected_distance_m or 0.0 for f in group)
            decided = sum(f.replay.injected_present for f in group)
            row = [
                wrong.label,
                arm,
                ", ".join(f"{k} {v}" for k, v in statuses.most_common()) or "–",
                f"{sum(f.replay.injected_shift for f in group)}/{decided}",
                f"{sum(f.replay.injected_decisive for f in group)}/{decided}",
                f"{change:.0f} m",
                f"{harmed}/{len(group)}",
                f"{near:.0f} m",
                stage,
            ]
            out.append(ClaimEffectOnFlight(kind, arm, len(group), stage, harmed, change, row))
    return out


def _s2(flights: list[FlightFacts]) -> tuple[str, str, list[str]]:
    effects = _claim_effects(flights)
    harmed = {a: sum(e.harmed for e in effects if e.arm == a) for a in ("B2", "B3")}
    total = {a: sum(e.seeds for e in effects if e.arm == a) for a in ("B2", "B3")}
    if not total["B2"] or not total["B3"]:
        return "ÖLÇÜLEMEDİ", "B2 ve B3'ün temiz ve yanlış iddialı uçuşları tamam değil.", []
    counts = (
        f"Zarar gören uçuş (görev kaybı, ya da süre veya yol %5'ten fazla uzadı): "
        f"doğrulamasız B2 {harmed['B2']}/{total['B2']}, doğrulamalı B3 "
        f"{harmed['B3']}/{total['B3']}."
    )
    if harmed["B2"] == 0:
        stages = Counter(e.stage for e in effects if e.arm == "B2")
        verdict = "SINANAMIYOR"
        why = "Doğrulama kapalıyken de yanlış iddia zarar vermedi, azaltılacak zarar yok. "
        why += "Zincirin koptuğu yer: " + "; ".join(f"{s} ({n} tür)" for s, n in stages.items())
        if harmed["B3"]:
            why += ". Buna karşılık doğrulama açıkken zarar oluştu"
        why += "."
    elif harmed["B3"] < harmed["B2"]:
        verdict, why = "ZARAR AZALDI", "Doğrulama açıkken daha az uçuş zarar gördü."
    else:
        verdict, why = "ZARAR AZALMADI", "Doğrulama açıkken zarar gören uçuş sayısı düşmedi."
    head = [
        "Yanlış iddia",
        "Sistem",
        "Doğrulama sonucu (döngü)",
        "Puanı değişen karar",
        "Seçimi değişen karar",
        "En büyük yol farkı",
        "Zarar",
        "İddia yerine en yakın geçiş",
        "Zincir nereye kadar gitti",
    ]
    return verdict, f"{counts} {why}", _table(head, [e.row for e in effects])


def _s7(flights: list[FlightFacts]) -> tuple[str, str, list[str]]:
    usable = [f for f in flights if f.replay.problem is None]
    broken = [f for f in flights if f.replay.problem is not None]
    lines = [f"- Kullanılamadı: {f.name}: {f.replay.problem}" for f in broken]
    total = sum(f.replay.decisions for f in usable)
    if not total:
        return "ÖLÇÜLEMEDİ", "Logdan yeniden oynatılabilen karar yok.", lines
    full = sum(f.replay.fully_explained for f in usable)
    decisive = sum((f.replay.decisive for f in usable), Counter())
    hidden = sum((f.replay.decisive_unmentioned for f in usable), Counter())
    rows = [
        [
            label,
            "evet" if word is not None else "hayır, hiç",
            str(decisive[name]),
            str(hidden[name]),
        ]
        for name, (label, word) in FACTORS.items()
    ]
    head = ["Etken", "Açıklamada geçer mi", "Kararı değiştirdiği karar", "Bunlardan söylenmeyen"]
    lines += ["", *_table(head, rows)]
    agree = sum(f.replay.claims_agree for f in usable)
    shifted = sum(f.replay.claims_shift for f in usable)
    nofly = sum(f.replay.nofly_reasons for f in usable)
    true = sum(f.replay.nofly_true for f in usable)
    sole = sum(f.replay.nofly_sole_cause for f in usable)
    lines += [
        (
            f"- İddialar {shifted} kararın puanını değiştirdi. Açıklamanın 'iddia şüphesi' yazıp "
            f"yazmaması, bu gerçek etkiyle {agree}/{total} kararda uyumlu."
        ),
        (
            f"- 'Yasak bölge' diye elenen {nofly} rotanın {true} tanesinde neden doğru: o bölge "
            f"kaldırılınca gerekçe düşüyor, başka nesne kaldırılınca düşmüyor. {sole} tanesinde "
            "tek engel buydu."
        ),
    ]
    others = sum((f.replay.other_reasons for f in usable), Counter())
    if others:
        lines.append(f"- Karşı-olgusal sınanmayan ret nedenleri: {dict(others)}")
    for name in FACTORS:
        found = next((f for f in usable if name in f.replay.examples), None)
        if found is not None:
            lines.append(f"- Örnek: {found.name}/{found.replay.examples[name]}")
    share = full / total
    verdict = "EVET" if full == total else "KISMEN"
    summary = (
        f"{len(usable)} uçuşun {total} kararı logdan birebir yeniden üretildi. Kararı değiştiren "
        f"etkenlerin hepsi {full} kararın açıklamasında yazıyor (%{100 * share:.1f})."
    )
    if hidden:
        name, count = hidden.most_common(1)[0]
        summary += f" En çok saklı kalan etken: {FACTORS[name][0]} ({count} karar)."
    return verdict, summary, lines


def _plain(result: ReplayResult) -> dict[str, Any]:
    # dataclasses.asdict breaks on Counter
    return {f.name: getattr(result, f.name) for f in dataclasses.fields(result)}


def _load(run_dir: Path) -> FlightFacts | str:
    if (run_dir / "error.txt").exists():
        last = (run_dir / "error.txt").read_text(encoding="utf-8").strip().splitlines()[-1]
        return f"{run_dir.name}: uçuş hata verdi: {last}"
    if not (run_dir / "metrics.json").exists():
        return f"{run_dir.name}: uçuş bitmemiş (metrics.json yok)"
    return read_flight(run_dir)


def write_report(root: Path) -> Path:
    dirs = sorted(p.parent for p in root.glob("*/experiment.json"))
    with ProcessPoolExecutor(max_workers=_WORKERS) as pool:
        loaded = list(pool.map(_load, dirs))
    flights = [f for f in loaded if isinstance(f, FlightFacts)]
    failed = [f for f in loaded if isinstance(f, str)]
    s1 = [f for f in flights if f.experiment == "S1"]
    s2 = [f for f in flights if f.experiment == "S2"]
    results = {
        "S1": ("Dil/görü bilgisi görev başarısını artırıyor mu?", _s1(s1)),
        "S2": ("Doğrulama yanlış iddianın zararını sınırlıyor mu?", _s2(s2)),
        "S7": ("Açıklama kararın gerçek nedenini gösteriyor mu?", _s7(flights)),
    }
    lines = [
        "# Zorunlu deneylerin log raporu",
        "",
        (
            f"{len(flights)} uçuş okundu, {len(failed)} uçuş kullanılamadı. Bütün sonuçlar uçuş "
            "klasörlerindeki dosyalardan hesaplandı."
        ),
        "",
        *_table(
            ["Deney", "Soru", "Sonuç"], [[k, q, f"**{r[0]}**"] for k, (q, r) in results.items()]
        ),
    ]
    for key, (question, (verdict, summary, detail)) in results.items():
        lines += [f"## {key}: {question}", "", f"**{verdict}.** {summary}", "", *detail, ""]
    if failed:
        lines += ["## Kullanılamayan uçuşlar", "", *(f"- {x}" for x in failed), ""]
    path = root / "rapor.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    data = {
        "results": {
            k: {"question": q, "verdict": r[0], "summary": r[1]} for k, (q, r) in results.items()
        },
        "failed": failed,
        "flights": [
            {
                "name": f.name,
                "ok": f.ok,
                "reason": f.reason,
                "evidence": f.evidence,
                "flown": f.flown,
                "calls": f.calls,
                "metrics": f.metrics,
                "replay": _plain(f.replay),
            }
            for f in flights
        ],
    }
    (root / "rapor.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return path
