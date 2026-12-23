"""Learned candidate selector (M11, Stage 4-5): supervised MLP or RecurrentPPO with feasibility masking."""
from __future__ import annotations

import itertools
from typing import Any, Optional

import numpy as np

from uavlm.interfaces import (
    CandidateSet,
    EvaluationSet,
    GroundingResult,
    Header,
    PlatformLimits,
    Selection,
    SubGoal,
    VehicleState,
    WorldMap,
)
from uavlm.learning.features import FeatureConfig, extract_selection_features
from uavlm.selection.rule_based import RuleBasedSelector


class LearnedPolicySelector:
    """M11 learned selector wrapping either a PyTorch logit model or an SB3/RecurrentPPO policy.

    Always enforces hard feasibility masking: infeasible candidates are masked to ``-inf`` so the
    learned selector can never select a trajectory that failed M10's feasibility filter.
    Falls back gracefully to ``RuleBasedSelector`` when no model is loaded.
    """

    source = "M11-rl"

    def __init__(
        self,
        model: Optional[Any] = None,
        *,
        policy_name: str = "cvar_ppo",
        feature_config: FeatureConfig = FeatureConfig(),
        fallback: Optional[RuleBasedSelector] = None,
    ) -> None:
        self.model = model
        self.policy_name = policy_name
        self.fcfg = feature_config
        self.fallback = fallback or RuleBasedSelector()
        self._ids = itertools.count(1)
        self._lstm_states: Any = None
        self._episode_start = np.ones((1,), dtype=bool)

    def reset(self) -> None:
        self._ids = itertools.count(1)
        self._lstm_states = None
        self._episode_start = np.ones((1,), dtype=bool)
        self.fallback.reset()

    def select(
        self,
        candidates: CandidateSet,
        evaluations: EvaluationSet,
        grounding: GroundingResult,
        state: VehicleState,
        goal: Optional[SubGoal] = None,
        platform: Optional[PlatformLimits] = None,
        world: Optional[WorldMap] = None,
    ) -> Selection:
        if self.model is None or not evaluations.evaluations:
            return self.fallback.select(candidates, evaluations, grounding, state, goal=goal, platform=platform, world=world)

        seq = next(self._ids)
        hdr = Header(
            msg_id=f"SE-{seq:06d}",
            source=self.source,
            stamp=state.time,
            parent_ids=(candidates.header.msg_id, evaluations.header.msg_id, grounding.header.msg_id),
        )
        obs, mask = extract_selection_features(
            candidates, evaluations, grounding, state, goal, platform, self.fcfg
        )
        if not np.any(mask):
            return self.fallback.select(candidates, evaluations, grounding, state, goal=goal, platform=platform, world=world)

        logits = self._score_actions(obs, mask)
        masked = np.where(mask, logits, -1e9)
        idx = int(np.argmax(masked))
        evals = evaluations.evaluations
        if idx >= len(evals) or not evals[idx].feasible:
            # Safety fallback to best feasible index
            idx = next(i for i, e in enumerate(evals) if e.feasible)

        chosen = evals[idx]
        scores = tuple(
            (e.traj_id, float(masked[i]) if i < len(masked) and e.feasible else -1e6)
            for i, e in enumerate(evals)
        )
        gen = next((c.generator for c in candidates.candidates if c.traj_id == chosen.traj_id), "aday")
        return Selection(
            header=hdr,
            selected_traj_id=chosen.traj_id,
            scores=scores,
            policy=self.policy_name,
            reason=f"{self.policy_name} ({gen}): risk {chosen.risk:.2f}, gözlem {chosen.observation_quality:.2f}",
        )

    def _score_actions(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        import platform as _platform
        import torch

        if _platform.system() == "Darwin" and hasattr(torch.backends, "mkldnn"):
            torch.backends.mkldnn.enabled = False

        # 1) Stable-Baselines3 / sb3-contrib RecurrentPPO policy (uses full masked distribution logits!)
        if hasattr(self.model, "policy") and hasattr(self.model, "predict"):
            policy = self.model.policy
            obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                if "Recurrent" in type(self.model).__name__:
                    ep_start = torch.as_tensor(self._episode_start, dtype=torch.float32)
                    if self._lstm_states is None:
                        n_lstm = policy.lstm_actor.num_layers
                        h_dim = policy.lstm_actor.hidden_size
                        zeros = torch.zeros((n_lstm, 1, h_dim), dtype=torch.float32)
                        self._lstm_states = (zeros, zeros.clone())
                    dist, self._lstm_states = policy.get_distribution(obs_t, self._lstm_states, ep_start)
                    self._episode_start = np.zeros((1,), dtype=bool)
                else:
                    dist = policy.get_distribution(obs_t)
                logits = dist.distribution.logits.squeeze(0).cpu().numpy()
            return np.asarray(logits, dtype=float)

        # 2) PyTorch module returning raw logits (K_max,)
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            out = self.model(x).squeeze(0).cpu().numpy()
        return np.asarray(out, dtype=float)
