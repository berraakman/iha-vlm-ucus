r"""Fly the mandatory experiments with full logs, then report what happened and why.

uv run python -m uavlm.xai.experiments fly --only S1-B1 S2 --seeds 0 1 2 --workers 6
uv run python -m uavlm.xai.experiments fly --only S1-VLM --seeds 0 --workers 1
uv run python -m uavlm.xai.experiments report

A finished flight is not flown again, so an interrupted run can be continued.
"""

import argparse
import dataclasses
import json
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Final

from uavlm.eval.methods import build_method, try_register_team_methods
from uavlm.eval.metrics import compute_metrics
from uavlm.grounding.grounder import EvidenceClaimGrounder
from uavlm.language.bench import make_mission_cases
from uavlm.language.profiles import ProfiledInterpreter
from uavlm.perception.coverage import GroundCoverageProjector
from uavlm.runtime.fakes import KeywordSceneInterpreter
from uavlm.runtime.loop import LoopConfig, MissionLoop, ModuleSet
from uavlm.sim.config import (
    DEFAULT_PLATFORM,
    REPO_ROOT,
    load_platform,
    load_scenario,
    load_sim_config,
)
from uavlm.xai.injection import (
    WRONG_CLAIMS,
    RememberingGrounder,
    RetargetingInterpreter,
    RetargetMemory,
    TrustingClaimGrounder,
    WrongClaimInterpreter,
)
from uavlm.xai.report import write_report

PLANNER: Final[str] = "OURS-nmpc"
FULL_SYSTEM: Final[str] = "VLM-P3-V8-OURS"
SCENARIO: Final[Path] = REPO_ROOT / "configs" / "scenarios" / "depo_gozlem.yaml"
GUST_STD_MPS: Final[float] = 1.0
GROUPS: Final[tuple[str, ...]] = ("S1-B1", "S1-VLM", "S2", "S2-VLM")


@dataclasses.dataclass(frozen=True, slots=True)
class Flight:
    experiment: str
    arm: str
    case: str
    seed: int
    text: str
    # Accepted step orders as (verb, object id); empty when the mission is not scored
    expected: tuple[tuple[tuple[str, str], ...], ...]
    wrong_claim: str | None = None
    vlm: bool = False  # S2 only: the real VLM interprets instead of the keyword interpreter

    @property
    def run_id(self) -> str:
        return f"{self.experiment}__{self.arm}__{self.case}__s{self.seed}"


def plan_flights(only: list[str], seeds: list[int]) -> list[Flight]:
    missions = {c.kind: c for c in make_mission_cases()}
    out: list[Flight] = []
    for group, arm in (("S1-B1", "B1"), ("S1-VLM", "VLM")):
        if group in only:
            out += [
                Flight("S1", arm, kind, seed, c.mission, (c.expected, *c.alt_expected))
                for seed in seeds
                for kind, c in missions.items()
            ]
    text = load_scenario(SCENARIO).mission.text
    steps = (("observe", "depot"), ("goto", "bridge"), ("return", "home"))
    for group, vlm in (("S2", False), ("S2-VLM", True)):
        if group in only:
            out += [
                Flight("S2", arm, wrong or "clean", seed, text, (steps,), wrong, vlm)
                for seed in seeds
                for arm in ("B2", "B3")
                for wrong in (None, *WRONG_CLAIMS)
            ]
    return out


def _modules(flight: Flight) -> ModuleSet:
    platform, cfg = load_platform(DEFAULT_PLATFORM), load_sim_config(DEFAULT_PLATFORM)
    if flight.experiment == "S1":
        return build_method(FULL_SYSTEM if flight.arm == "VLM" else PLANNER, platform, cfg)
    base = build_method(FULL_SYSTEM if flight.vlm else PLANNER, platform, cfg)
    plain = base.interpreter if flight.vlm else KeywordSceneInterpreter()
    told = (
        plain
        if flight.wrong_claim is None
        else WrongClaimInterpreter(plain, WRONG_CLAIMS[flight.wrong_claim])
    )
    # Same in both arms: an accepted claim about a map object moves that goal's target
    memory = RetargetMemory()
    return dataclasses.replace(
        base,
        interpreter=RetargetingInterpreter(told, memory),
        coverage=GroundCoverageProjector(),
        grounder=RememberingGrounder(
            EvidenceClaimGrounder() if flight.arm == "B3" else TrustingClaimGrounder(), memory
        ),
    )


def _dump(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def fly(flight: Flight, run_dir: Path) -> str:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "error.txt").unlink(missing_ok=True)
    note: dict[str, Any] = dataclasses.asdict(flight)
    note["planner"] = PLANNER
    note["gust_std_mps"] = GUST_STD_MPS
    if flight.wrong_claim is not None:
        note["injected"] = dataclasses.asdict(WRONG_CLAIMS[flight.wrong_claim])
    _dump(run_dir / "experiment.json", note)
    started = time.perf_counter()
    try:
        try_register_team_methods()
        base = load_scenario(SCENARIO)
        scenario = dataclasses.replace(
            base,
            mission=dataclasses.replace(base.mission, text=flight.text),
            gust_std_mps=GUST_STD_MPS,
            seed=flight.seed,
        )
        modules = _modules(flight)
        platform = load_platform(DEFAULT_PLATFORM)
        record = MissionLoop(modules, platform, LoopConfig()).run(
            scenario, method=flight.arm, run_dir=run_dir
        )
        profiled: object = modules.interpreter
        while not isinstance(profiled, ProfiledInterpreter) and hasattr(profiled, "inner"):
            profiled = profiled.inner
        if isinstance(profiled, ProfiledInterpreter):
            lines = [json.dumps(c, ensure_ascii=False) for c in profiled.call_log]
            (run_dir / "calls.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        limit = load_sim_config(DEFAULT_PLATFORM).min_safe_altitude_m
        # metrics.json is written last: it marks the flight as finished
        _dump(run_dir / "metrics.json", compute_metrics(record, platform, scenario.world, limit))
    except Exception:  # noqa: BLE001 - a broken flight must show up in the report, not stop the rest
        (run_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        return f"HATA {flight.run_id}"
    return f"{flight.run_id} {time.perf_counter() - started:.0f} s"


def fly_all(flights: list[Flight], out: Path, workers: int) -> None:
    todo = [f for f in flights if not (out / f.run_id / "metrics.json").exists()]
    sys.stdout.write(f"{len(flights)} uçuş, {len(todo)} tanesi uçulacak\n")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fly, f, out / f.run_id) for f in todo]
        for i, done in enumerate(as_completed(futures), 1):
            sys.stdout.write(f"[{i}/{len(todo)}] {done.result()}\n")
            sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=("fly", "report"))
    parser.add_argument("--only", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "deneyler")
    args = parser.parse_args()
    if args.action == "fly":
        free_gb = shutil.disk_usage(REPO_ROOT).free / 1e9
        sys.stdout.write(f"boş disk {free_gb:.0f} GB\n")
        fly_all(plan_flights(args.only, args.seeds), args.out, args.workers)
    else:
        sys.stdout.write(f"{write_report(args.out)}\n")


if __name__ == "__main__":
    main()
