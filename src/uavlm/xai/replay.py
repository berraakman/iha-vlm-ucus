"""Repeat the logged route decisions from trace.jsonl alone and ask what changes them."""

import copy
import dataclasses
import json
import math
import types
import typing
from collections import Counter
from collections.abc import Callable
from enum import Enum
from pathlib import Path
from typing import Any, Final

from uavlm.interfaces import (
    CandidateSet,
    EvaluationSet,
    GroundingResult,
    PlatformLimits,
    Scenario,
    Selection,
    SemanticPlan,
    SubGoal,
    VehicleState,
    WorldMap,
)
from uavlm.planning.evaluator import FeasibilityRiskEvaluator
from uavlm.selection.rule_based import RuleBasedSelector, SelectorWeights
from uavlm.xai.injection import INJECTED_PREFIX

SKIPPED_TYPES: Final[tuple[str, ...]] = ("SensorFrame", "ControlSequence", "AuthorizedCommand")
_EPS: Final[float] = 1e-6
_CLAIM_WORDS: Final[str] = "iddia şüphesi"
_NOFLY_WORDS: Final[str] = "yasak bölge ("
# What the selector weighs, and the word its explanation uses for it (None: never mentioned).
FACTORS: Final[dict[str, tuple[str, str | None]]] = {
    "risk": ("risk", "risk"),
    "energy": ("enerji", "enerji"),
    "observation": ("gözlem", "gözlem"),
    "effort": ("manevra zorluğu", None),
    "hysteresis": ("önceki rotada kalma", None),
    "claims": ("VLM iddiaları", _CLAIM_WORDS),
}


def _decode_sequence(kind: Any, data: list[Any]) -> tuple[Any, ...]:  # noqa: ANN401
    args = typing.get_args(kind)
    if len(args) == 2 and args[1] is Ellipsis:  # noqa: PLR2004
        return tuple(decode(args[0], x) for x in data)
    return tuple(decode(a, x) for a, x in zip(args, data, strict=True))


def decode(kind: Any, data: Any) -> Any:  # noqa: ANN401, PLR0911
    """Turn logged JSON back into an interface message."""
    if isinstance(kind, typing.TypeAliasType):
        return decode(kind.__value__, data)
    if typing.get_origin(kind) in (types.UnionType, typing.Union):
        if data is None:
            return None
        return decode(next(a for a in typing.get_args(kind) if a is not type(None)), data)
    if typing.get_origin(kind) is tuple:
        return _decode_sequence(kind, data)
    if dataclasses.is_dataclass(kind) and isinstance(kind, type):
        hints = typing.get_type_hints(kind)
        return kind(
            **{f.name: decode(hints[f.name], data[f.name]) for f in dataclasses.fields(kind)}
        )
    if isinstance(kind, type) and issubclass(kind, Enum):
        return kind(data)
    if kind is float:
        return math.nan if data is None else float(data)
    return data


@dataclasses.dataclass(slots=True)
class FlightLog:
    scenario: Scenario
    platform: PlatformLimits
    # (line number in trace.jsonl, message type, message)
    messages: list[tuple[int, str, dict[str, Any]]]

    @classmethod
    def load(cls, run_dir: Path) -> "FlightLog":
        kept: list[tuple[int, str, dict[str, Any]]] = []
        skipped = tuple(f'{{"type": "{name}"' for name in SKIPPED_TYPES)
        with (run_dir / "trace.jsonl").open(encoding="utf-8") as fh:
            for number, line in enumerate(fh, 1):
                if not line.startswith(skipped):
                    row = json.loads(line)
                    kept.append((number, row["type"], row["msg"]))
        head = {name: msg for _, name, msg in kept if name in ("Scenario", "PlatformLimits")}
        return cls(
            decode(Scenario, head["Scenario"]),
            decode(PlatformLimits, head["PlatformLimits"]),
            kept,
        )

    def of(self, name: str) -> list[tuple[int, dict[str, Any]]]:
        return [(line, msg) for line, kind, msg in self.messages if kind == name]


@dataclasses.dataclass(frozen=True, slots=True)
class Decision:
    line: int
    candidates: CandidateSet
    evaluations: EvaluationSet
    grounding: GroundingResult
    state: VehicleState
    goal: SubGoal
    selection: Selection


def decisions(log: FlightLog) -> list[Decision]:
    out: list[Decision] = []
    seen: dict[str, dict[str, Any]] = {}
    goals: dict[str, SubGoal] = {}
    for line, kind, msg in log.messages:
        msg_id = (msg.get("header") or {}).get("msg_id")
        if msg_id is not None:
            seen[msg_id] = msg
        if kind == "SemanticPlan":
            goals |= {g.goal_id: g for g in decode(SemanticPlan, msg).subgoals}
        elif kind == "Selection":
            cands_id, evals_id, ground_id = msg["header"]["parent_ids"][:3]
            candidates = decode(CandidateSet, seen[cands_id])
            out.append(
                Decision(
                    line,
                    candidates,
                    decode(EvaluationSet, seen[evals_id]),
                    decode(GroundingResult, seen[ground_id]),
                    decode(VehicleState, seen[candidates.header.parent_ids[0]]),
                    goals[candidates.goal_id],
                    decode(Selection, msg),
                )
            )
    return out


@dataclasses.dataclass(slots=True)
class ReplayResult:
    """Counts over one flight. `problem` is set when the log cannot answer the question."""

    problem: str | None = None
    decisions: int = 0
    reproduced: int = 0
    decisive: Counter[str] = dataclasses.field(default_factory=Counter)
    decisive_unmentioned: Counter[str] = dataclasses.field(default_factory=Counter)
    fully_explained: int = 0
    claims_shift: int = 0
    claims_said: int = 0
    claims_agree: int = 0
    injected_present: int = 0
    injected_shift: int = 0
    injected_decisive: int = 0
    nofly_reasons: int = 0
    nofly_true: int = 0
    nofly_sole_cause: int = 0
    other_reasons: Counter[str] = dataclasses.field(default_factory=Counter)
    examples: dict[str, str] = dataclasses.field(default_factory=dict)


def _without_object(world: WorldMap, name: str) -> WorldMap:
    return dataclasses.replace(world, objects=tuple(o for o in world.objects if o.name != name))


def _shifted(a: Selection, b: Selection) -> bool:
    after = dict(b.scores)
    return any(abs(after[t] - s) > _EPS for t, s in a.scores)


class _Replayer:
    def __init__(self, log: FlightLog) -> None:
        self.world = log.scenario.world
        self.platform = log.platform
        self.evaluator = FeasibilityRiskEvaluator()
        self.selector = RuleBasedSelector()
        self.out = ReplayResult()

    def _choose(
        self,
        d: Decision,
        evals: EvaluationSet,
        grounding: GroundingResult,
        selector: RuleBasedSelector | None = None,
    ) -> Selection:
        used = copy.copy(self.selector) if selector is None else selector
        return used.select(d.candidates, evals, grounding, d.state, goal=d.goal)

    def _drop_claims(self, d: Decision, keep: Callable[[str], bool]) -> Selection:
        kept = tuple(c for c in d.grounding.claims if keep(c.claim_id))
        grounding = dataclasses.replace(d.grounding, claims=kept)
        evals = self.evaluator.evaluate(
            d.candidates, d.state, d.goal, grounding, self.platform, self.world
        )
        return self._choose(d, evals, grounding)

    def _alternatives(self, d: Decision, evals: EvaluationSet) -> dict[str, Selection]:
        found: dict[str, Selection] = {}
        for name in ("risk", "energy", "observation", "effort"):
            weaker = copy.copy(self.selector)
            weaker.w = dataclasses.replace(SelectorWeights(), **{name: 0.0})
            found[name] = self._choose(d, evals, d.grounding, weaker)
        fresh = RuleBasedSelector()
        found["hysteresis"] = self._choose(d, evals, d.grounding, fresh)
        return found

    def _check_rejections(self, d: Decision) -> None:
        by_id = {c.traj_id: c for c in d.candidates.candidates}
        for e in d.evaluations.evaluations:
            if e.first_violation is None:
                continue
            if _NOFLY_WORDS not in e.first_violation:
                self.out.other_reasons[e.first_violation.split(" (")[0]] += 1
                continue
            name = e.first_violation.split(_NOFLY_WORDS)[1].split(") @")[0]
            traj = by_id[e.traj_id]
            now = self.evaluator.check_trajectory(
                traj, d.state, self.platform, _without_object(self.world, name)
            )
            others = [o.name for o in self.world.objects if o.name != name]
            unchanged = all(
                self.evaluator.check_trajectory(
                    traj, d.state, self.platform, _without_object(self.world, other)
                )
                == e.first_violation
                for other in others
            )
            self.out.nofly_reasons += 1
            self.out.nofly_true += now != e.first_violation and unchanged
            self.out.nofly_sole_cause += now is None

    def step(self, d: Decision) -> None:
        out = self.out
        evals = self.evaluator.evaluate(
            d.candidates, d.state, d.goal, d.grounding, self.platform, self.world
        )
        base = self._choose(d, evals, d.grounding)
        out.decisions += 1
        out.reproduced += (
            base.selected_traj_id == d.selection.selected_traj_id
            and base.reason == d.selection.reason
        )
        reason = d.selection.reason
        said = _CLAIM_WORDS in reason
        found = self._alternatives(d, evals)
        if d.grounding.claims:
            found["claims"] = self._drop_claims(d, lambda _: False)
        shift = "claims" in found and _shifted(base, found["claims"])
        out.claims_said += said
        out.claims_shift += shift
        out.claims_agree += said == shift

        missing: list[str] = []
        for name, other in found.items():
            if other.selected_traj_id == base.selected_traj_id:
                continue
            out.decisive[name] += 1
            word = FACTORS[name][1]
            if word is None or word not in reason:
                missing.append(name)
                out.decisive_unmentioned[name] += 1
                out.examples.setdefault(
                    name,
                    f"trace.jsonl satır {d.line} ({d.selection.header.msg_id}, "
                    f"t={d.selection.header.stamp:.1f} s): {FACTORS[name][0]} olmasaydı "
                    f"{base.selected_traj_id} yerine {other.selected_traj_id} seçilirdi",
                )
        out.fully_explained += not missing

        if any(c.claim_id.startswith(INJECTED_PREFIX) for c in d.grounding.claims):
            clean = self._drop_claims(d, lambda cid: not cid.startswith(INJECTED_PREFIX))
            out.injected_present += 1
            out.injected_shift += _shifted(base, clean)
            out.injected_decisive += clean.selected_traj_id != base.selected_traj_id
        self._check_rejections(d)
        self._choose(d, evals, d.grounding, self.selector)


def replay(log: FlightLog) -> ReplayResult:
    policies = {msg["policy"] for _, msg in log.of("Selection")}
    if not policies:
        return ReplayResult(problem="logda hiç rota seçimi yok")
    if policies != {"rule_based"}:
        return ReplayResult(problem=f"seçici {sorted(policies)}: yalnız rule_based oynatılabiliyor")
    player = _Replayer(log)
    for d in decisions(log):
        player.step(d)
    out = player.out
    if out.reproduced < out.decisions:
        out.problem = (
            f"{out.decisions} kararın {out.decisions - out.reproduced} tanesi logdan birebir "
            "tekrar üretilemedi"
        )
    return out
