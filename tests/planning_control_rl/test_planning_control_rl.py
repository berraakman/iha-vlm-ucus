"""Unit and integration tests for Recep Kaan Karaman's modules:
uavlm.planning (M09/M10/M12-M13), uavlm.selection (M11), uavlm.control (M14), uavlm.learning (S4/S5).
"""
from __future__ import annotations

import dataclasses
import math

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
    ReferenceSupervisor,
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
from uavlm.sim.config import DEFAULT_PLATFORM, REPO_ROOT, load_platform, load_scenario, load_sim_config, wind_from
from uavlm.xai.counterfactual import claim_effects

SCENARIOS = REPO_ROOT / "configs" / "scenarios"


@pytest.fixture(scope="module")
def platform():
    return load_platform(DEFAULT_PLATFORM)


@pytest.fixture(scope="module")
def sim_cfg():
    return load_sim_config(DEFAULT_PLATFORM)


@pytest.fixture(scope="module")
def depo():
    return load_scenario(SCENARIOS / "depo_gozlem.yaml")


def _state(n: float = 0.0, e: float = 0.0, alt: float = 100.0, hdg: float = 0.0, va: float = 25.0, t: float = 0.0) -> VehicleState:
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


# ------------------------------------------------------------------ 3D Dubins & Generators
def test_dubins_2d_csc_and_ccc_paths() -> None:
    # Straight/CSC path
    p1 = solve_dubins_2d((0.0, 0.0, 0.0), (500.0, 100.0, 0.3), radius_m=100.0)
    assert p1 is not None and p1.word in ("LSL", "RSR", "LSR", "RSL") and p1.total_length_m >= 500.0
    # Close reverse pose exercises CCC or tight turnaround
    p2 = solve_dubins_2d((0.0, 0.0, 0.0), (30.0, 0.0, math.pi), radius_m=100.0)
    assert p2 is not None and p2.total_length_m > 200.0


def test_dubins3d_helix_enforces_climb_angle_and_detours_around_nofly(platform, depo) -> None:
    gen = Dubins3DGenerator()
    assert isinstance(gen, CandidateGenerator)
    # Steep climb (alt 60 -> 280 over 300 m) triggers helical climb so climb angle stays feasible
    st = _state(n=0.0, e=0.0, alt=60.0)
    g_high = SubGoal("g-climb", SubGoalKind.GOTO, (300.0, 0.0, -280.0))
    cs = gen.generate(st, g_high, platform, depo.world)
    ev = FeasibilityRiskEvaluator().evaluate(cs, st, g_high, _empty_grounding(), platform, depo.world)
    assert any(e.feasible for e in ev.evaluations)
    assert all(c.generator == "dubins3d" for c in cs.candidates)

    # Path directly across tower no-fly zone in depo_gozlem produces feasible detour candidates
    st_depo = _state(n=-150.0, e=0.0, alt=100.0, hdg=math.atan2(280.0, 770.0))
    g_depot = SubGoal("g1-depot", SubGoalKind.OBSERVE, (620.0, 280.0, -100.0), accept_radius_m=160.0, min_duration_s=10.0)
    cs2 = gen.generate(st_depo, g_depot, platform, depo.world)
    ev2 = FeasibilityRiskEvaluator().evaluate(cs2, st_depo, g_depot, _empty_grounding(), platform, depo.world)
    assert any(e.feasible for e in ev2.evaluations)


def test_kinodynamic_hybrid_astar_and_casadi_optimizer_generate_feasible_paths(platform, depo) -> None:
    st = _state(n=-150.0, e=0.0, alt=100.0, hdg=0.4)
    g = SubGoal("g1-depot", SubGoalKind.OBSERVE, (620.0, 280.0, -100.0), accept_radius_m=160.0, min_duration_s=10.0)

    ha = KinodynamicSearchGenerator()
    cs_ha = ha.generate(st, g, platform, depo.world)
    assert len(cs_ha.candidates) == 1 and cs_ha.candidates[0].generator == "hybrid_astar"

    comp = CompositeCandidateGenerator(enable_kinodynamic=True, enable_optimizer=True)
    cs_all = comp.generate(st, g, platform, depo.world)
    gens = {c.generator for c in cs_all.candidates}
    assert {"dubins3d", "hybrid_astar"} <= gens
    ev = FeasibilityRiskEvaluator().evaluate(cs_all, st, g, _empty_grounding(), platform, depo.world)
    assert any(e.feasible for e in ev.evaluations)

    # Direct CasADi optimizer call on a clean seed
    opt = CasadiTrajectoryOptimizer()
    feasible_seeds = [c for c, e in zip(cs_all.candidates, ev.evaluations) if e.feasible]
    opt_traj = opt.optimize_seed(feasible_seeds[0], st, g, platform, depo.world)
    assert opt_traj is not None and opt_traj.generator == "opt"


# ------------------------------------------------------------------ Evaluator, Supervisor & Selector
def test_evaluator_records_exact_first_violation_and_grounding_risk(platform, depo) -> None:
    ev = FeasibilityRiskEvaluator()
    assert isinstance(ev, CandidateEvaluator)
    st = _state(n=0.0, e=0.0, alt=100.0)
    g = SubGoal("g1", SubGoalKind.GOTO, (620.0, 280.0, -100.0), claim_ids=("c1",))

    # Straight line straight through tower (330, 130, r=75)
    t_nofly = Trajectory(
        "bad-nfz", "test", (0.0, 15.0, 30.0), ((0.0, 0.0, -100.0), (330.0, 130.0, -100.0), (620.0, 280.0, -100.0)), (25.0, 25.0, 25.0)
    )
    t_low = Trajectory("bad-alt", "test", (0.0, 10.0), ((0.0, 0.0, -20.0), (250.0, 0.0, -20.0)), (25.0, 25.0))
    t_fast = Trajectory("bad-spd", "test", (0.0, 10.0), ((0.0, 0.0, -100.0), (400.0, 0.0, -100.0)), (45.0, 45.0))
    t_ok = Trajectory("good", "test", (0.0, 10.0, 20.0), ((0.0, 0.0, -100.0), (250.0, 0.0, -100.0), (500.0, 0.0, -100.0)), (25.0, 25.0, 25.0))

    cs = CandidateSet(Header("CS-1", "M09", 0.0), "g1", (t_nofly, t_low, t_fast, t_ok))
    res_clean = ev.evaluate(cs, st, g, _empty_grounding(), platform, depo.world)
    assert not res_clean.of("bad-nfz").feasible and "yasak bölge (kule)" in (res_clean.of("bad-nfz").first_violation or "")
    assert not res_clean.of("bad-alt").feasible and "irtifa sınırı" in (res_clean.of("bad-alt").first_violation or "")
    assert not res_clean.of("bad-spd").feasible and "hız sınırı" in (res_clean.of("bad-spd").first_violation or "")
    assert res_clean.of("good").feasible and res_clean.of("good").first_violation is None

    # Spatial unverified claim right on t_ok raises its risk
    gr_risky = GroundingResult(
        Header("GR-1", "M06", 0.0),
        (GroundedClaim("c1", ClaimStatus.CONFLICT, 0.4, (), 1.0, 0.5, "çatışma", subject="unknown_object",
                       relation="visible", region_center_ne=(250.0, 0.0), region_radius_m=30.0),),
    )
    res_risky = ev.evaluate(cs, st, g, gr_risky, platform, depo.world)
    assert res_risky.of("good").risk > res_clean.of("good").risk


def test_selector_and_supervisor_with_counterfactual_xai(platform, depo) -> None:
    sel = RuleBasedSelector()
    sup = BoundedReferenceSupervisor()
    assert isinstance(sel, Selector) and isinstance(sup, ReferenceSupervisor)

    st = _state(n=-150.0, e=0.0, alt=100.0)
    g = SubGoal("g1-depot", SubGoalKind.OBSERVE, (620.0, 280.0, -100.0), accept_radius_m=160.0, min_duration_s=10.0)
    cs = Dubins3DGenerator().generate(st, g, platform, depo.world)
    ev = FeasibilityRiskEvaluator()

    gr = GroundingResult(
        Header("GR-1", "M06", 0.0),
        (
            GroundedClaim("c-ok", ClaimStatus.SUPPORTED, 0.99, (), 0.0, 1.0, "ok", subject="depot", relation="visible",
                          region_center_ne=(620.0, 280.0), region_radius_m=25.0),
            GroundedClaim("c-bad", ClaimStatus.CONFLICT, 0.4, (), 1.0, 0.5, "conflict", subject="unknown_object",
                          relation="visible", region_center_ne=(250.0, 50.0), region_radius_m=30.0),
        ),
    )
    evals = ev.evaluate(cs, st, g, gr, platform, depo.world)
    choice = sel.select(cs, evals, gr, st, goal=g, platform=platform, world=depo.world)
    assert choice.selected_traj_id is not None and choice.reason

    ref = sup.refine_and_check(choice, cs, st, platform, depo.world)
    assert ref.accepted and ref.trajectory is not None and ref.trajectory.parent_traj_id == choice.selected_traj_id

    # Counterfactual XAI check works cleanly with RuleBasedSelector
    effects = claim_effects(gr, lambda g_in: sel.select(cs, ev.evaluate(cs, st, g, g_in, platform, depo.world), g_in, st, goal=g, platform=platform, world=depo.world))
    assert len(effects) == 2


# ------------------------------------------------------------------ NMPC, KMPC & Closed-Loop 6DOF Flight
def test_nmpc_and_kmpc_closed_loop_avoid_nofly_under_wind(platform, sim_cfg, depo) -> None:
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


# ------------------------------------------------------------------ RL Env, Supervised Pretrain & CVaR-PPO
def test_rl_env_pretrain_and_cvar_ppo_smoke(platform, sim_cfg, depo) -> None:
    short_sc = dataclasses.replace(depo, duration_s=40.0)
    env = UavSelectionEnv(
        scenarios=[short_sc],
        platform=platform,
        sim_config=sim_cfg,
        randomization=DomainRandomization(enabled=False),
    )
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    assert info["action_mask"].shape == (env.fcfg.max_candidates,)
    obs2, reward, terminated, truncated, info2 = env.step(0)
    assert obs2.shape == obs.shape and math.isfinite(reward) and "cvar_cost" in info2

    # Supervised pretraining from RuleBasedSelector + LearnedPolicySelector inference
    pre = pretrain_from_rule_selector([short_sc], platform, sim_cfg, episodes=1, epochs=10, seed=0)
    assert pre.samples > 10 and pre.train_accuracy >= 0.5
    learned_sel = LearnedPolicySelector(pre.model, policy_name="supervised_mlp")
    assert isinstance(learned_sel, Selector)

    # CVaR reward wrapper + BC-warmstarted RecurrentPPO smoke training + save/load round-trip
    wrapped = CvarRewardWrapper(env, alpha=0.1, cvar_weight=0.5)
    ppo = train_cvar_ppo(wrapped, total_timesteps=32, n_steps=16, batch_size=16, seed=0, bc_dataset=pre.dataset, bc_epochs=2)
    rl_sel = LearnedPolicySelector(ppo, policy_name="cvar_ppo")
    st = _state(n=-150.0, e=0.0, alt=100.0)
    g = SubGoal("g1-depot", SubGoalKind.OBSERVE, (620.0, 280.0, -100.0), accept_radius_m=160.0, min_duration_s=10.0)
    cs = Dubins3DGenerator().generate(st, g, platform, depo.world)
    evals = FeasibilityRiskEvaluator().evaluate(cs, st, g, _empty_grounding(), platform, depo.world)
    out = rl_sel.select(cs, evals, _empty_grounding(), st, goal=g, platform=platform, world=depo.world)
    assert out.selected_traj_id is not None and evals.of(out.selected_traj_id).feasible


def test_checkpoint_roundtrip_and_s8_flow_matching_generator(platform, sim_cfg, depo, tmp_path) -> None:
    short_sc = dataclasses.replace(depo, duration_s=35.0)
    # 1. Supervised + PPO checkpoint persistence
    pre = pretrain_from_rule_selector([short_sc], platform, sim_cfg, episodes=1, epochs=4, seed=0)
    sup_p = save_supervised_model(pre.model, tmp_path / "sup.pt")
    loaded_sup = load_supervised_model(sup_p)
    assert loaded_sup is not None

    env = UavSelectionEnv([short_sc], platform, sim_cfg, randomization=DomainRandomization(enabled=False))
    ppo = train_cvar_ppo(env, total_timesteps=16, n_steps=16, batch_size=16, cvar_weight=0.5, seed=0)
    ppo_p = tmp_path / "ppo.zip"
    ppo.save(str(ppo_p))
    loaded_ppo = load_ppo_model(ppo_p)
    assert loaded_ppo is not None

    # 2. S8 Conditional Flow Matching train, save, load, and generate
    fm_cfg = FlowMatchingConfig(num_ctrl_pts=10, hidden_dim=64, num_ode_steps=6, num_samples=2)
    res = train_flow_matching_generator([short_sc], platform, sim_cfg, episodes_per_scenario=1, epochs=10, config=fm_cfg, seed=0)
    assert res.samples > 10 and math.isfinite(res.final_loss)
    fm_p = res.generator.save(tmp_path / "fm.pt")
    fm = FlowMatchingTrajectoryGenerator.load(fm_p)
    assert isinstance(fm, CandidateGenerator)

    st = _state(n=-150.0, e=0.0, alt=100.0)
    g = SubGoal("g1-depot", SubGoalKind.OBSERVE, (620.0, 280.0, -100.0), accept_radius_m=160.0, min_duration_s=10.0)
    cs = fm.generate(st, g, platform, depo.world)
    assert len(cs.candidates) == 2 and all(c.generator == "flow_matching" for c in cs.candidates)

    comp = CompositeCandidateGenerator(enable_kinodynamic=True, enable_optimizer=False, enable_flow_matching=True, flow_generator=fm)
    cs_comp = comp.generate(st, g, platform, depo.world)
    assert {"dubins3d", "hybrid_astar", "flow_matching"} <= {c.generator for c in cs_comp.candidates}
