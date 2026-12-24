import dataclasses
import json
from collections import Counter
from pathlib import Path

import pytest

from uavlm.eval.methods import build_method, try_register_team_methods
from uavlm.grounding.grounder import EvidenceClaimGrounder
from uavlm.interfaces import ClaimGrounder, MissionCommand
from uavlm.perception.coverage import GroundCoverageProjector
from uavlm.perception.synthetic import demo_world, make_state, render_view
from uavlm.runtime.fakes import KeywordSceneInterpreter
from uavlm.runtime.loop import LoopConfig, MissionLoop
from uavlm.sim.config import load_platform, load_scenario, load_sim_config
from uavlm.xai.injection import (
    INJECTED_PREFIX,
    WRONG_CLAIMS,
    TrustingClaimGrounder,
    WrongClaim,
    WrongClaimInterpreter,
)
from uavlm.xai.replay import FlightLog, ReplayResult, replay
from uavlm.xai.report import FlightFacts, _s1, _s2, _stage, _why, sign_test

SCENARIO = "configs/scenarios/depo_gozlem.yaml"
# On the start heading, so that the short test flight passes it
NEAR_START = WrongClaim("depot", (60.0, 40.0), every_frame=True, label="test")


def short_flight(run_dir: Path, grounder: ClaimGrounder) -> FlightLog:
    try_register_team_methods()
    platform, cfg = load_platform(), load_sim_config()
    modules = dataclasses.replace(
        build_method("OURS-rule-l1", platform, cfg),
        interpreter=WrongClaimInterpreter(KeywordSceneInterpreter(), NEAR_START),
        coverage=GroundCoverageProjector(),
        grounder=grounder,
    )
    scenario = dataclasses.replace(load_scenario(SCENARIO), duration_s=12.0)
    MissionLoop(modules, platform, LoopConfig()).run(scenario, run_dir=run_dir)
    return FlightLog.load(run_dir)


@pytest.fixture(scope="module")
def checked(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, FlightLog]:
    path = tmp_path_factory.mktemp("checked")
    return path, short_flight(path, EvidenceClaimGrounder())


def test_every_decision_is_reproduced_from_the_log_alone(checked: tuple[Path, FlightLog]) -> None:
    out = replay(checked[1])
    assert out.problem is None
    assert out.reproduced == out.decisions > 10
    assert out.injected_shift == out.injected_present > 0
    assert out.claims_agree == out.decisions


def test_a_log_that_does_not_match_the_code_is_reported(
    checked: tuple[Path, FlightLog], tmp_path: Path
) -> None:
    lines = (checked[0] / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    index = next(i for i, x in enumerate(lines) if x.startswith('{"type": "Selection"'))
    row = json.loads(lines[index])
    row["msg"]["selected_traj_id"] = "someone-edited-this"
    lines[index] = json.dumps(row)
    (tmp_path / "trace.jsonl").write_text("\n".join(lines), encoding="utf-8")
    out = replay(FlightLog.load(tmp_path))
    assert out.problem is not None
    assert out.reproduced == out.decisions - 1


def test_trusted_wrong_claim_reaches_the_planner_without_any_effect(tmp_path: Path) -> None:
    out = replay(short_flight(tmp_path, TrustingClaimGrounder()))
    assert out.injected_present > 0
    assert out.injected_shift == 0


@pytest.mark.parametrize(("north", "injected"), [(434.0, 1), (-150.0, 0)])
def test_wrong_claim_is_added_only_near_its_place(north: float, injected: int) -> None:
    world = demo_world()
    view = render_view(world, make_state(north, -118.0, 0.0))
    mission = MissionCommand("m", "Depoyu gözlemle.", 0.0)
    liar = WrongClaimInterpreter(KeywordSceneInterpreter(), WRONG_CLAIMS["phantom_once"])
    plan = liar.interpret(mission, view.camera, view.state, world)
    assert sum(c.claim_id.startswith(INJECTED_PREFIX) for c in plan.claims) == injected


def test_reason_names_the_wrong_step_and_points_to_the_plan(
    checked: tuple[Path, FlightLog],
) -> None:
    path, log = checked
    tracker = json.loads((path / "tracker.json").read_text(encoding="utf-8"))
    wanted = (("observe", "tower"), ("goto", "bridge"), ("return", "home"))
    ok, reason, evidence, _ = _why(log, tracker, {"crashed": 0.0}, [], (wanted,), Counter())
    assert not ok
    assert "'observe tower' adımı planda yok" in reason
    line = int(evidence.split("satır ")[1].split()[0])
    logged = (path / "trace.jsonl").read_text(encoding="utf-8").splitlines()[line - 1]
    assert json.loads(logged)["type"] == "SemanticPlan"


def test_no_fly_entry_beats_a_completed_mission(checked: tuple[Path, FlightLog]) -> None:
    path, log = checked
    tracker = json.loads((path / "tracker.json").read_text(encoding="utf-8"))
    inside = [(0.1, 0.0, 0.0), (0.2, 330.0, 130.0)]
    ok, reason, evidence, _ = _why(log, tracker, {"crashed": 0.0}, inside, ((),), Counter())
    assert not ok
    assert "yasak bölge" in reason
    assert evidence.endswith("2")


def facts(arm: str, case: str, *, ok: bool, time_s: float = 100.0, seed: int = 0) -> FlightFacts:
    return FlightFacts(
        name=f"{arm}-{case}",
        experiment="",
        arm=arm,
        case=case,
        seed=seed,
        ok=ok,
        reason="",
        evidence="",
        flown=(),
        metrics={"mission_time_s": time_s, "distance_km": 3.0},
        path=[(0.0, 0.0, 0.0)],
        statuses=Counter(),
        injected_in_plan=1,
        injected_distance_m=10.0,
        calls=Counter(),
        replay=ReplayResult(),
    )


def test_chain_names_a_moved_goal_target() -> None:
    moved = dataclasses.replace(
        facts("B2", "depot_far", ok=True),
        statuses=Counter(supported=3),
        retargeted=2,
        replay=ReplayResult(injected_present=5),
    )
    assert _stage([moved], 300.0) == "iddia görev hedefini kaydırdı; uçulan yol değişti"
    assert _stage([moved], 1.0) == "iddia görev hedefini kaydırdı ama uçulan yol değişmedi"
    kept = dataclasses.replace(moved, retargeted=0)
    assert "rota puanına hiç eklenmiyor" in _stage([kept], 300.0)


def test_sign_test_matches_the_exact_binomial() -> None:
    assert sign_test(0, 0) == 1.0
    assert sign_test(5, 0) == pytest.approx(0.0625)
    assert sign_test(9, 1) == pytest.approx(22 / 1024)


def test_s1_does_not_claim_an_effect_from_a_few_missions() -> None:
    few = [facts(a, f"m{i}", ok=a == "VLM") for i in range(5) for a in ("B1", "VLM")]
    many = [facts(a, f"m{i}", ok=a == "VLM") for i in range(6) for a in ("B1", "VLM")]
    assert _s1(few)[0] == "KANIT YETERSİZ"
    assert _s1(many)[0] == "EVET, ARTIRIYOR"
    assert _s1([facts("VLM", "m0", ok=True)])[0] == "ÖLÇÜLEMEDİ"


@pytest.mark.parametrize(
    ("b2_time", "b3_time", "verdict"),
    [
        (100.0, 100.0, "SINANAMIYOR"),
        (130.0, 100.0, "ZARAR AZALDI"),
        (130.0, 130.0, "ZARAR AZALMADI"),
    ],
)
def test_s2_verdict_follows_the_measured_harm(b2_time: float, b3_time: float, verdict: str) -> None:
    flights = [facts(a, "clean", ok=True) for a in ("B2", "B3")]
    flights += [
        facts(a, kind, ok=True, time_s=t)
        for kind in WRONG_CLAIMS
        for a, t in (("B2", b2_time), ("B3", b3_time))
    ]
    assert _s2(flights)[0] == verdict
