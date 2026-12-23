import dataclasses
import math
from pathlib import Path
from typing import Final

import numpy as np
import pytest

from uavlm.control import CasadiNmpcController, KinematicMpcController
from uavlm.eval.methods import build_method, try_register_team_methods
from uavlm.eval.metrics import compute_metrics
from uavlm.interfaces import (
    CandidateEvaluator,
    CandidateGenerator,
    CandidateSet,
    ClaimStatus,
    Controller,
    GroundedClaim,
    GroundingResult,
    Header,
    PlatformLimits,
    ReferenceSupervisor,
    Scenario,
    Selector,
    SubGoal,
    SubGoalKind,
    Trajectory,
    VehicleState,
)
from uavlm.learning import (
    CvarRewardWrapper,
    DomainRandomization,
    UavSelectionEnv,
    load_ppo_model,
    load_supervised_model,
    pretrain_from_rule_selector,
    save_supervised_model,
    train_cvar_ppo,
)
from uavlm.planning import (
    BoundedReferenceSupervisor,
    CasadiTrajectoryOptimizer,
    CompositeCandidateGenerator,
    Dubins3DGenerator,
    FeasibilityRiskEvaluator,
    FlowMatchingConfig,
    FlowMatchingTrajectoryGenerator,
    KinodynamicSearchGenerator,
    solve_dubins_2d,
    train_flow_matching_generator,
)
from uavlm.runtime.loop import LoopConfig, MissionLoop
from uavlm.selection import LearnedPolicySelector, RuleBasedSelector
from uavlm.sim.config import (
    DEFAULT_PLATFORM,
    REPO_ROOT,
    SimConfig,
    load_platform,
    load_scenario,
    load_sim_config,
    wind_from,
)
from uavlm.xai.counterfactual import claim_effects

SCENARIOS: Final[Path] = REPO_ROOT / "configs" / "scenarios"


@pytest.fixture(scope="module")
def platform() -> PlatformLimits:
    return load_platform(DEFAULT_PLATFORM)


@pytest.fixture(scope="module")
def sim_cfg() -> SimConfig:
    return load_sim_config(DEFAULT_PLATFORM)


@pytest.fixture(scope="module")
def depo() -> Scenario:
    return load_scenario(SCENARIOS / "depo_gozlem.yaml")


def _state(
    n: float = 0.0,
    e: float = 0.0,
    alt: float = 100.0,
    hdg: float = 0.0,
    va: float = 25.0,
    t: float = 0.0,
) -> VehicleState:
    return VehicleState(
        header=Header("VS-1", "M23", t),
        time=t,
        last_measurement_time=t,
        position_ned=(n, e, -alt),
        velocity_ned=(va * math.cos(hdg), va * math.sin(hdg), 0.0),
        attitude_rpy=(0.0, 0.0, hdg),
        airspeed_mps=va,
        wind_ned=(0.0, 0.0, 0.0),
        position_std_m=(1.0, 1.0, 1.0),
    )


def _empty_grounding(t: float = 0.0) -> GroundingResult:
    return GroundingResult(Header("GR-0", "M06", t), ())


def test_dubins_2d_csc_and_ccc_paths() -> None:
    p1 = solve_dubins_2d((0.0, 0.0, 0.0), (500.0, 100.0, 0.3), radius_m=100.0)
    assert p1 is not None
    assert p1.word in {"LSL", "RSR", "LSR", "RSL"}
    assert p1.total_length_m >= 500.0

    p2 = solve_dubins_2d((0.0, 0.0, 0.0), (30.0, 0.0, math.pi), radius_m=100.0)
    assert p2 is not None
    assert p2.total_length_m > 200.0


def test_dubins3d_helix_enforces_climb_angle_and_detours_around_nofly(
    platform: PlatformLimits,
    depo: Scenario,
) -> None:
    gen = Dubins3DGenerator()
    assert isinstance(gen, CandidateGenerator)
    st = _state(n=0.0, e=0.0, alt=60.0)
    g_high = SubGoal("g-climb", SubGoalKind.GOTO, (300.0, 0.0, -280.0))
    cs = gen.generate(st, g_high, platform, depo.world)
    ev = FeasibilityRiskEvaluator().evaluate(
        cs, st, g_high, _empty_grounding(), platform, depo.world
    )
    assert any(e.feasible for e in ev.evaluations)
    assert all(c.generator == "dubins3d" for c in cs.candidates)

    st_depo = _state(n=-150.0, e=0.0, alt=100.0, hdg=math.atan2(280.0, 770.0))
    g_depot = SubGoal(
        "g1-depot",
        SubGoalKind.OBSERVE,
        (620.0, 280.0, -100.0),
        accept_radius_m=160.0,
        min_duration_s=10.0,
    )
    cs2 = gen.generate(st_depo, g_depot, platform, depo.world)
    ev2 = FeasibilityRiskEvaluator().evaluate(
        cs2, st_depo, g_depot, _empty_grounding(), platform, depo.world
    )
    assert any(e.feasible for e in ev2.evaluations)


def test_kinodynamic_hybrid_astar_and_casadi_optimizer_generate_feasible_paths(
    platform: PlatformLimits,
    depo: Scenario,
) -> None:
    st = _state(n=-150.0, e=0.0, alt=100.0, hdg=0.4)
    g = SubGoal(
        "g1-depot",
        SubGoalKind.OBSERVE,
        (620.0, 280.0, -100.0),
        accept_radius_m=160.0,
        min_duration_s=10.0,
    )

    ha = KinodynamicSearchGenerator()
    cs_ha = ha.generate(st, g, platform, depo.world)
    assert len(cs_ha.candidates) == 1
    assert cs_ha.candidates[0].generator == "hybrid_astar"

    comp = CompositeCandidateGenerator(enable_kinodynamic=True, enable_optimizer=True)
    cs_all = comp.generate(st, g, platform, depo.world)
    gens = {c.generator for c in cs_all.candidates}
    assert {"dubins3d", "hybrid_astar"} <= gens
    ev = FeasibilityRiskEvaluator().evaluate(
        cs_all, st, g, _empty_grounding(), platform, depo.world
    )
    assert any(e.feasible for e in ev.evaluations)

    opt = CasadiTrajectoryOptimizer()
    feasible_seeds = [
        c for c, e in zip(cs_all.candidates, ev.evaluations, strict=True) if e.feasible
    ]
    opt_traj = opt.optimize_seed(feasible_seeds[0], st, g, platform, depo.world)
    assert opt_traj is not None
    assert opt_traj.generator == "opt"


def test_evaluator_records_exact_first_violation_and_grounding_risk(
    platform: PlatformLimits,
    depo: Scenario,
) -> None:
    ev = FeasibilityRiskEvaluator()
    assert isinstance(ev, CandidateEvaluator)
    st = _state(n=0.0, e=0.0, alt=100.0)
    g = SubGoal("g1", SubGoalKind.GOTO, (620.0, 280.0, -100.0), claim_ids=("c1",))

    t_nofly = Trajectory(
        "bad-nfz",
        "test",
        (0.0, 15.0, 30.0),
        ((0.0, 0.0, -100.0), (330.0, 130.0, -100.0), (620.0, 280.0, -100.0)),
        (25.0, 25.0, 25.0),
    )
    t_low = Trajectory(
        "bad-alt",
        "test",
        (0.0, 10.0),
        ((0.0, 0.0, -20.0), (250.0, 0.0, -20.0)),
        (25.0, 25.0),
    )
    t_fast = Trajectory(
        "bad-spd",
        "test",
        (0.0, 10.0),
        ((0.0, 0.0, -100.0), (400.0, 0.0, -100.0)),
        (45.0, 45.0),
    )
    t_ok = Trajectory(
        "good",
        "test",
        (0.0, 10.0, 20.0),
        ((0.0, 0.0, -100.0), (250.0, 0.0, -100.0), (500.0, 0.0, -100.0)),
        (25.0, 25.0, 25.0),
    )

    cs = CandidateSet(Header("CS-1", "M09", 0.0), "g1", (t_nofly, t_low, t_fast, t_ok))
    res_clean = ev.evaluate(cs, st, g, _empty_grounding(), platform, depo.world)

    ev_nfz = res_clean.of("bad-nfz")
    assert ev_nfz is not None
    assert not ev_nfz.feasible
    assert "yasak bölge (kule)" in (ev_nfz.first_violation or "")

    ev_alt = res_clean.of("bad-alt")
    assert ev_alt is not None
    assert not ev_alt.feasible
    assert "irtifa sınırı" in (ev_alt.first_violation or "")

    ev_spd = res_clean.of("bad-spd")
    assert ev_spd is not None
    assert not ev_spd.feasible
    assert "hız sınırı" in (ev_spd.first_violation or "")

    ev_ok = res_clean.of("good")
    assert ev_ok is not None
    assert ev_ok.feasible
    assert ev_ok.first_violation is None

    gr_risky = GroundingResult(
        Header("GR-1", "M06", 0.0),
        (
            GroundedClaim(
                "c1",
                ClaimStatus.CONFLICT,
                0.4,
                (),
                1.0,
                0.5,
                "çatışma",
                subject="unknown_object",
                relation="visible",
                region_center_ne=(250.0, 0.0),
                region_radius_m=30.0,
            ),
        ),
    )
    res_risky = ev.evaluate(cs, st, g, gr_risky, platform, depo.world)
    ev_ok_risky = res_risky.of("good")
    assert ev_ok_risky is not None
    assert ev_ok_risky.risk > ev_ok.risk


def test_selector_and_supervisor_with_counterfactual_xai(
    platform: PlatformLimits,
    depo: Scenario,
) -> None:
    sel = RuleBasedSelector()
    sup = BoundedReferenceSupervisor()
    assert isinstance(sel, Selector)
    assert isinstance(sup, ReferenceSupervisor)

    st = _state(n=-150.0, e=0.0, alt=100.0)
    g = SubGoal(
        "g1-depot",
        SubGoalKind.OBSERVE,
        (620.0, 280.0, -100.0),
        accept_radius_m=160.0,
        min_duration_s=10.0,
    )
    cs = Dubins3DGenerator().generate(st, g, platform, depo.world)
    ev = FeasibilityRiskEvaluator()

    gr = GroundingResult(
        Header("GR-1", "M06", 0.0),
        (
            GroundedClaim(
                "c-ok",
                ClaimStatus.SUPPORTED,
                0.99,
                (),
                0.0,
                1.0,
                "ok",
                subject="depot",
                relation="visible",
                region_center_ne=(620.0, 280.0),
                region_radius_m=25.0,
            ),
            GroundedClaim(
                "c-bad",
                ClaimStatus.CONFLICT,
                0.4,
                (),
                1.0,
                0.5,
                "conflict",
                subject="unknown_object",
                relation="visible",
                region_center_ne=(250.0, 50.0),
                region_radius_m=30.0,
            ),
        ),
    )
    evals = ev.evaluate(cs, st, g, gr, platform, depo.world)
    choice = sel.select(cs, evals, gr, st, goal=g, platform=platform, world=depo.world)
    assert choice.selected_traj_id is not None
    assert choice.reason

    ref = sup.refine_and_check(choice, cs, st, platform, depo.world)
    assert ref.accepted
    assert ref.trajectory is not None
    assert ref.trajectory.parent_traj_id == choice.selected_traj_id

    effects = claim_effects(
        gr,
        lambda g_in: sel.select(
            cs,
            ev.evaluate(cs, st, g, g_in, platform, depo.world),
            g_in,
            st,
            goal=g,
            platform=platform,
            world=depo.world,
        ),
    )
    assert len(effects) == 2


def test_nmpc_and_kmpc_closed_loop_avoid_nofly_under_wind(
    platform: PlatformLimits,
    sim_cfg: SimConfig,
    depo: Scenario,
) -> None:
    try_register_team_methods()
    assert isinstance(CasadiNmpcController(platform), Controller)
    assert isinstance(KinematicMpcController(platform), Controller)

    sc_wind = dataclasses.replace(depo, wind_ned=wind_from(8.0, 60.0), gust_std_mps=1.0)
    for method in ("OURS-nmpc", "OURS-kmpc"):
        mods = build_method(method, platform, sim_cfg)
        rec = MissionLoop(mods, platform, LoopConfig()).run(sc_wind, method)
        m = compute_metrics(rec, platform, sc_wind.world)
        assert m["success"] == 1.0, (method, m)
        assert m["nofly_incursion_s"] == 0.0, (method, m["nofly_incursion_s"])
        assert m["envelope_violation_s"] == 0.0, (method, m["envelope_violation_s"])
        assert m["fallback_ratio"] == 0.0
        assert (m["latency_fast_p95_ms"] or 0.0) < 50.0


def test_rl_env_pretrain_and_cvar_ppo_smoke(
    platform: PlatformLimits,
    sim_cfg: SimConfig,
    depo: Scenario,
) -> None:
    short_sc = dataclasses.replace(depo, duration_s=40.0)
    env = UavSelectionEnv(
        scenarios=[short_sc],
        platform=platform,
        sim_config=sim_cfg,
        randomization=DomainRandomization(enabled=False),
    )
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    action_mask = info["action_mask"]
    assert isinstance(action_mask, np.ndarray)
    assert action_mask.shape == (env.fcfg.max_candidates,)
    obs2, reward, _terminated, _truncated, info2 = env.step(0)
    assert obs2.shape == obs.shape
    assert math.isfinite(reward)
    assert "cvar_cost" in info2

    pre = pretrain_from_rule_selector([short_sc], platform, sim_cfg, episodes=1, epochs=10, seed=0)
    assert pre.samples > 10
    assert pre.train_accuracy >= 0.5
    learned_sel = LearnedPolicySelector(pre.model, policy_name="supervised_mlp")
    assert isinstance(learned_sel, Selector)

    wrapped = CvarRewardWrapper(env, alpha=0.1, cvar_weight=0.5)
    ppo = train_cvar_ppo(
        wrapped,
        total_timesteps=32,
        n_steps=16,
        batch_size=16,
        seed=0,
        bc_dataset=pre.dataset,
        bc_epochs=2,
    )
    rl_sel = LearnedPolicySelector(ppo, policy_name="cvar_ppo")
    st = _state(n=-150.0, e=0.0, alt=100.0)
    g = SubGoal(
        "g1-depot",
        SubGoalKind.OBSERVE,
        (620.0, 280.0, -100.0),
        accept_radius_m=160.0,
        min_duration_s=10.0,
    )
    cs = Dubins3DGenerator().generate(st, g, platform, depo.world)
    evals = FeasibilityRiskEvaluator().evaluate(cs, st, g, _empty_grounding(), platform, depo.world)
    out = rl_sel.select(
        cs, evals, _empty_grounding(), st, goal=g, platform=platform, world=depo.world
    )
    assert out.selected_traj_id is not None
    selected_eval = evals.of(out.selected_traj_id)
    assert selected_eval is not None
    assert selected_eval.feasible


def test_checkpoint_roundtrip_and_s8_flow_matching_generator(
    platform: PlatformLimits,
    sim_cfg: SimConfig,
    depo: Scenario,
    tmp_path: Path,
) -> None:
    short_sc = dataclasses.replace(depo, duration_s=35.0)
    pre = pretrain_from_rule_selector([short_sc], platform, sim_cfg, episodes=1, epochs=4, seed=0)
    sup_p = save_supervised_model(pre.model, tmp_path / "sup.pt")
    loaded_sup = load_supervised_model(sup_p)
    assert loaded_sup is not None

    env = UavSelectionEnv(
        [short_sc],
        platform,
        sim_cfg,
        randomization=DomainRandomization(enabled=False),
    )
    ppo = train_cvar_ppo(
        env, total_timesteps=16, n_steps=16, batch_size=16, cvar_weight=0.5, seed=0
    )
    ppo_p = tmp_path / "ppo.zip"
    ppo.save(str(ppo_p))
    loaded_ppo = load_ppo_model(ppo_p)
    assert loaded_ppo is not None

    fm_cfg = FlowMatchingConfig(num_ctrl_pts=10, hidden_dim=64, num_ode_steps=6, num_samples=2)
    res = train_flow_matching_generator(
        [short_sc],
        platform,
        sim_cfg,
        episodes_per_scenario=1,
        epochs=10,
        config=fm_cfg,
        seed=0,
    )
    assert res.samples > 10
    assert math.isfinite(res.final_loss)
    fm_p = res.generator.save(tmp_path / "fm.pt")
    fm = FlowMatchingTrajectoryGenerator.load(fm_p)
    assert isinstance(fm, CandidateGenerator)

    st = _state(n=-150.0, e=0.0, alt=100.0)
    g = SubGoal(
        "g1-depot",
        SubGoalKind.OBSERVE,
        (620.0, 280.0, -100.0),
        accept_radius_m=160.0,
        min_duration_s=10.0,
    )
    cs = fm.generate(st, g, platform, depo.world)
    assert len(cs.candidates) == 2
    assert all(c.generator == "flow_matching" for c in cs.candidates)

    comp = CompositeCandidateGenerator(
        enable_kinodynamic=True,
        enable_optimizer=False,
        enable_flow_matching=True,
        flow_generator=fm,
    )
    cs_comp = comp.generate(st, g, platform, depo.world)
    assert {"dubins3d", "hybrid_astar", "flow_matching"} <= {
        c.generator for c in cs_comp.candidates
    }
