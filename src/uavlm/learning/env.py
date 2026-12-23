"""Gymnasium RL environment wrapping MissionLoop for candidate selection (S4 / S5).

Each environment step corresponds to ONE mid-rate decision boundary (default 1.0 s = 10 fast
steps). The RL agent receives fixed-size candidate + grounding + state features and selects
which candidate trajectory index ``0..K_max-1`` to fly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Callable, Optional, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from uavlm.eval.methods import default_modules
from uavlm.interfaces import (
    CandidateSet,
    EvaluationSet,
    GroundingResult,
    Header,
    PlatformLimits,
    Scenario,
    Selection,
    SubGoal,
    VehicleState,
)
from uavlm.learning.features import FeatureConfig, extract_selection_features
from uavlm.planning.evaluator import FeasibilityRiskEvaluator
from uavlm.planning.generator import CompositeCandidateGenerator
from uavlm.planning.supervisor import BoundedReferenceSupervisor
from uavlm.runtime.loop import LoopConfig, MissionLoop, ModuleSet
from uavlm.sim.config import DEFAULT_PLATFORM, REPO_ROOT, SimConfig, load_platform, load_scenario, load_sim_config, wind_from


@dataclass(frozen=True)
class RewardConfig:
    progress_weight: float = 2.0
    goal_complete_bonus: float = 15.0
    mission_complete_bonus: float = 40.0
    nofly_penalty_per_step: float = 8.0
    envelope_penalty_per_step: float = 3.0
    fallback_penalty_per_step: float = 1.0
    infeasible_action_penalty: float = 5.0
    risk_weight: float = 1.5
    energy_weight: float = 0.2
    crash_penalty: float = 80.0


@dataclass(frozen=True)
class DomainRandomization:
    enabled: bool = True
    wind_mps_range: tuple[float, float] = (0.0, 10.0)
    gust_std_range: tuple[float, float] = (0.0, 1.5)
    delay_s_range: tuple[float, float] = (0.0, 0.2)
    mass_scale_range: tuple[float, float] = (0.85, 1.15)
    drag_scale_range: tuple[float, float] = (0.85, 1.25)


class UavSelectionEnv(gym.Env[np.ndarray, int]):
    """Fixed-wing candidate selection RL environment (Gymnasium API, S4 & S5)."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        scenarios: Optional[Sequence[Scenario]] = None,
        platform: Optional[PlatformLimits] = None,
        sim_config: Optional[SimConfig] = None,
        module_factory: Optional[Callable[[PlatformLimits, SimConfig], ModuleSet]] = None,
        loop_config: LoopConfig = LoopConfig(charge_compute_time=False, post_mission_s=0.0),
        feature_config: FeatureConfig = FeatureConfig(),
        reward_config: RewardConfig = RewardConfig(),
        randomization: DomainRandomization = DomainRandomization(enabled=False),
    ) -> None:
        super().__init__()
        self.platform = platform or load_platform(DEFAULT_PLATFORM)
        self.sim_cfg = sim_config or load_sim_config(DEFAULT_PLATFORM)
        self.scenarios = list(
            scenarios
            if scenarios is not None
            else [load_scenario(REPO_ROOT / "configs" / "scenarios" / "depo_gozlem.yaml")]
        )
        self.fcfg = feature_config
        self.rcfg = reward_config
        self.rand = randomization
        self.loop_cfg = loop_config

        if module_factory is None:
            def _default_rl_modules(p: PlatformLimits, cfg: SimConfig) -> ModuleSet:
                # Fast planning stack for RL training (Dubins3D + Hybrid A*, L1 inner tracker)
                return default_modules(
                    p,
                    cfg,
                    generator=CompositeCandidateGenerator(enable_optimizer=False),
                    evaluator=FeasibilityRiskEvaluator(),
                    supervisor=BoundedReferenceSupervisor(),
                )
            module_factory = _default_rl_modules

        self._modules = module_factory(self.platform, self.sim_cfg)
        self.loop = MissionLoop(self._modules, self.platform, self.loop_cfg)

        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(self.fcfg.obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(self.fcfg.max_candidates)

        self._rng = np.random.default_rng(0)
        self._chosen_action: int = 0
        self._action_was_infeasible = False
        self._last_obs = np.zeros(self.fcfg.obs_dim, dtype=np.float32)
        self._last_mask = np.zeros(self.fcfg.max_candidates, dtype=bool)
        self._last_eval_risk = 0.0
        self._sel_seq = 0
        self._prev_progress = 0.0
        self._prev_energy = 0.0
        self._prev_completed = 0
        self._decision_steps = 0

    def _select_hook(
        self,
        cands: CandidateSet,
        evals: EvaluationSet,
        grounding: GroundingResult,
        state: VehicleState,
        goal: SubGoal,
    ) -> Selection:
        self._sel_seq += 1
        hdr = Header(
            msg_id=f"SE-RL-{self._sel_seq:06d}",
            source="M11-rl-env",
            stamp=state.time,
            parent_ids=(cands.header.msg_id, evals.header.msg_id, grounding.header.msg_id),
        )
        obs, mask = extract_selection_features(cands, evals, grounding, state, goal, self.platform, self.fcfg)
        self._last_obs = obs
        self._last_mask = mask

        act = int(self._chosen_action)
        ev_list = evals.evaluations
        self._action_was_infeasible = False
        chosen = None
        if 0 <= act < len(ev_list) and ev_list[act].feasible:
            chosen = ev_list[act]
        else:
            self._action_was_infeasible = True
            feasible = [e for e in ev_list if e.feasible]
            chosen = feasible[0] if feasible else None

        self._last_eval_risk = chosen.risk if chosen is not None else 2.0
        scores = tuple(
            (e.traj_id, 1.0 if (chosen is not None and e.traj_id == chosen.traj_id) else (0.0 if e.feasible else -1e6))
            for e in ev_list
        )
        return Selection(
            header=hdr,
            selected_traj_id=chosen.traj_id if chosen is not None else None,
            scores=scores,
            policy="rl_env",
            reason=f"rl action={act}" if chosen else "no feasible candidate",
        )

    def _sample_scenario(self, seed: Optional[int]) -> Scenario:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        base = self.scenarios[int(self._rng.integers(0, len(self.scenarios)))]
        ep_seed = int(self._rng.integers(0, 100_000))
        if not self.rand.enabled:
            return replace(base, seed=ep_seed)
        w_spd = float(self._rng.uniform(*self.rand.wind_mps_range))
        w_dir = float(self._rng.uniform(0.0, 360.0))
        return replace(
            base,
            wind_ned=wind_from(w_spd, w_dir),
            gust_std_mps=float(self._rng.uniform(*self.rand.gust_std_range)),
            sensor_delay_s=float(self._rng.uniform(*self.rand.delay_s_range)),
            mass_scale=float(self._rng.uniform(*self.rand.mass_scale_range)),
            drag_scale=float(self._rng.uniform(*self.rand.drag_scale_range)),
            seed=ep_seed,
        )

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        sc = self._sample_scenario(seed)
        self._chosen_action = 0
        self._action_was_infeasible = False
        self._sel_seq = 0
        self._prev_progress = 0.0
        self._prev_energy = 0.0
        self._prev_completed = 0
        self._decision_steps = 0
        self.loop.selector_override = self._select_hook
        self.loop.start(sc, method="rl_env")

        # Peek initial candidate set at t=0 so the agent gets a real observation before its first action
        self._last_obs = np.zeros(self.fcfg.obs_dim, dtype=np.float32)
        self._last_mask = np.zeros(self.fcfg.max_candidates, dtype=bool)
        if self.loop.sc.world is not None:
            # Run one fast tick? Better: advance 0 steps and generate initial preview once plan exists
            done = self.loop.step()
            if done:
                self.loop.finish()
        return self._last_obs.copy(), {"action_mask": self._last_mask.copy(), "cvar_cost": 0.0}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._chosen_action = int(action)
        self._decision_steps += 1
        fast_per_mid = max(1, int(round(self.loop_cfg.mid_period_s / self.loop_cfg.fast_dt_s)))
        start_len = len(self.loop.rec.cols["t"])
        done = self.loop.done
        for _ in range(fast_per_mid):
            if done:
                break
            done = self.loop.step()

        # Compute step reward and tail-risk cost over the executed fast steps
        cols = self.loop.rec.cols
        end_len = len(cols["t"])
        nfz_hits = 0
        env_hits = 0
        fb_hits = 0
        nfz = self.loop.sc.world.no_fly_objects()
        p = self.platform
        for i in range(start_len, end_len):
            pos = cols["pos"][i]
            va = cols["airspeed"][i]
            bank = abs(cols["rpy"][i][0])
            gam = cols["gamma"][i]
            if any(math.hypot(pos[0] - o.position_ned[0], pos[1] - o.position_ned[1]) < o.radius_m for o in nfz):
                nfz_hits += 1
            if (
                va < p.v_min_mps
                or va > p.v_max_mps
                or bank > p.bank_max_rad + math.radians(1.0)
                or gam > p.climb_angle_max_rad + math.radians(0.5)
                or gam < -p.descent_angle_max_rad - math.radians(0.5)
                or -pos[2] < p.min_safe_altitude_m
            ):
                env_hits += 1
            if cols["mode"][i] == "fallback" and cols["goal_id"][i] is not None:
                fb_hits += 1

        prog = self.loop.tracker.progress()
        d_prog = max(0.0, prog - self._prev_progress)
        self._prev_progress = prog
        completed_now = len(self.loop.tracker.completed_ids())
        d_comp = max(0, completed_now - self._prev_completed)
        self._prev_completed = completed_now
        d_energy = max(0.0, self.loop.rec.energy_wh - self._prev_energy)
        self._prev_energy = self.loop.rec.energy_wh

        r = self.rcfg
        risk_cost = (
            r.nofly_penalty_per_step * nfz_hits
            + r.envelope_penalty_per_step * env_hits
            + r.fallback_penalty_per_step * fb_hits
            + r.risk_weight * self._last_eval_risk
            + (r.infeasible_action_penalty if self._action_was_infeasible else 0.0)
        )
        reward = (
            r.progress_weight * d_prog * 10.0
            + r.goal_complete_bonus * d_comp
            - r.energy_weight * d_energy
            - risk_cost
        )

        terminated = False
        truncated = False
        if done:
            rec = self.loop.finish()
            if rec.crashed:
                reward -= r.crash_penalty
                risk_cost += r.crash_penalty
                terminated = True
            elif rec.mission_complete:
                reward += r.mission_complete_bonus
                terminated = True
            else:
                truncated = True

        info = {
            "action_mask": self._last_mask.copy(),
            "cvar_cost": float(risk_cost),
            "nofly_steps": nfz_hits,
            "envelope_steps": env_hits,
            "fallback_steps": fb_hits,
            "progress": prog,
            "decision_steps": self._decision_steps,
        }
        return self._last_obs.copy(), float(reward), terminated, truncated, info
