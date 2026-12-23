"""Supervised pretraining + CVaR-sensitive Recurrent PPO training utilities (S4 / S5).

Implements:
  1. ``SupervisedSelectorNet`` + ``pretrain_from_rule_selector``: collects demonstrations from
     ``RuleBasedSelector`` and trains a PyTorch MLP selector with feasibility-masked cross-entropy.
  2. ``CvarRewardWrapper``: Rockafellar-Uryasev (2000) empirical tail-risk shaping wrapper
     penalizing excess risk ``max(0, c - nu_alpha) / alpha`` above the running ``(1 - alpha)``
     Value-at-Risk quantile.
  3. ``train_cvar_ppo``: trains ``sb3_contrib.RecurrentPPO`` on ``CvarRewardWrapper(UavSelectionEnv)``.
"""
from __future__ import annotations

import platform as _platform
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

from uavlm.interfaces import (
    CandidateSet,
    EvaluationSet,
    GroundingResult,
    PlatformLimits,
    Scenario,
    Selection,
    SubGoal,
    VehicleState,
)
from uavlm.learning.env import DomainRandomization, UavSelectionEnv
from uavlm.learning.features import FeatureConfig, extract_selection_features
from uavlm.selection.rule_based import RuleBasedSelector
from uavlm.sim.config import SimConfig


class SupervisedSelectorNet(nn.Module):
    """Lightweight MLP scoring up to ``max_candidates`` trajectory candidates."""

    def __init__(self, obs_dim: int, max_candidates: int = 8, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, max_candidates),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass(frozen=True)
class PretrainResult:
    model: SupervisedSelectorNet
    samples: int
    final_loss: float
    train_accuracy: float
    dataset: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None


def save_supervised_model(model: SupervisedSelectorNet, path: str | Path, feature_config: FeatureConfig = FeatureConfig()) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"obs_dim": feature_config.obs_dim, "max_candidates": feature_config.max_candidates, "state_dict": model.state_dict()}, p)
    return p


def load_supervised_model(path: str | Path) -> SupervisedSelectorNet:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = SupervisedSelectorNet(int(payload["obs_dim"]), int(payload["max_candidates"]))
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def load_ppo_model(path: str | Path) -> Any:
    from sb3_contrib import RecurrentPPO

    if _platform.system() == "Darwin" and hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.enabled = False
    return RecurrentPPO.load(str(path), device="cpu")


def pretrain_from_rule_selector(
    scenarios: Sequence[Scenario],
    platform: PlatformLimits,
    sim_config: SimConfig,
    *,
    episodes: int = 4,
    epochs: int = 25,
    lr: float = 3e-3,
    feature_config: FeatureConfig = FeatureConfig(),
    seed: int = 0,
) -> PretrainResult:
    """Collect (obs, mask, expert_idx) rollouts from RuleBasedSelector and train SupervisedSelectorNet."""
    torch.manual_seed(seed)
    env = UavSelectionEnv(
        scenarios=scenarios,
        platform=platform,
        sim_config=sim_config,
        feature_config=feature_config,
        randomization=DomainRandomization(enabled=True),
    )
    expert = RuleBasedSelector()

    xs: list[np.ndarray] = []
    ms: list[np.ndarray] = []
    ys: list[int] = []

    def _expert_hook(
        cands: CandidateSet,
        evals: EvaluationSet,
        grounding: GroundingResult,
        state: VehicleState,
        goal: SubGoal,
    ) -> Selection:
        sel = expert.select(cands, evals, grounding, state, goal=goal, platform=platform, world=env.loop.sc.world)
        obs, mask = extract_selection_features(cands, evals, grounding, state, goal, platform, feature_config)
        if sel.selected_traj_id is not None and np.any(mask):
            idx = next((i for i, e in enumerate(evals.evaluations) if e.traj_id == sel.selected_traj_id), -1)
            if 0 <= idx < feature_config.max_candidates and mask[idx]:
                xs.append(obs)
                ms.append(mask)
                ys.append(idx)
        return sel

    for ep in range(episodes):
        sc = env._sample_scenario(seed + ep)  # noqa: SLF001
        env.loop.selector_override = _expert_hook
        env.loop.run(sc, method="expert_collect")

    model = SupervisedSelectorNet(feature_config.obs_dim, feature_config.max_candidates)
    if not xs:
        return PretrainResult(model=model, samples=0, final_loss=float("nan"), train_accuracy=0.0)

    X = torch.as_tensor(np.stack(xs), dtype=torch.float32)
    M = torch.as_tensor(np.stack(ms), dtype=torch.bool)
    Y = torch.as_tensor(np.asarray(ys), dtype=torch.long)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    final_loss = 0.0
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(X).masked_fill(~M, -1e9)
        loss = loss_fn(logits, Y)
        loss.backward()
        opt.step()
        final_loss = float(loss.item())

    with torch.no_grad():
        preds = model(X).masked_fill(~M, -1e9).argmax(dim=1)
        acc = float((preds == Y).float().mean().item())
    model.eval()
    return PretrainResult(
        model=model,
        samples=len(xs),
        final_loss=final_loss,
        train_accuracy=acc,
        dataset=(np.stack(xs), np.stack(ms), np.asarray(ys, dtype=np.int64)),
    )


def pretrain_recurrent_ppo_bc(
    model: Any,
    dataset: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    epochs: int = 20,
    batch_size: int = 128,
    lr: float = 1e-3,
) -> float:
    """Behavioral cloning pretraining directly on a RecurrentPPO policy's actor before RL fine-tuning."""
    if _platform.system() == "Darwin" and hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.enabled = False
    xs, ms, ys = dataset
    if len(xs) == 0:
        return 0.0
    policy = model.policy
    policy.set_training_mode(True)
    X = torch.as_tensor(xs, dtype=torch.float32)
    M = torch.as_tensor(ms, dtype=torch.bool)
    Y = torch.as_tensor(ys, dtype=torch.long)
    n = len(X)
    n_lstm = policy.lstm_actor.num_layers
    h_dim = policy.lstm_actor.hidden_size

    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            bx, bm, by = X[idx], M[idx], Y[idx]
            b = len(bx)
            zeros = torch.zeros((n_lstm, b, h_dim), dtype=torch.float32)
            ep_starts = torch.ones((b,), dtype=torch.float32)
            dist, _ = policy.get_distribution(bx, (zeros, zeros.clone()), ep_starts)
            logits = dist.distribution.logits.masked_fill(~bm, -1e9)
            loss = loss_fn(logits, by)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

    policy.set_training_mode(False)
    with torch.no_grad():
        zeros = torch.zeros((n_lstm, n, h_dim), dtype=torch.float32)
        ep_starts = torch.ones((n,), dtype=torch.float32)
        dist, _ = policy.get_distribution(X, (zeros, zeros.clone()), ep_starts)
        preds = dist.distribution.logits.masked_fill(~M, -1e9).argmax(dim=1)
        return float((preds == Y).float().mean().item())


class CvarRewardWrapper(gym.Wrapper[np.ndarray, int, np.ndarray, int]):
    """Empirical CVaR_alpha tail-risk shaping wrapper (Rockafellar & Uryasev 2000).

    Maintains a sliding buffer of step risk costs ``c`` from ``info["cvar_cost"]``, estimates
    the ``(1 - alpha)`` VaR threshold ``nu``, and subtracts ``cvar_weight * max(0, c - nu) / alpha``
    from the scalar reward to push the policy away from heavy-tail failure events.
    """

    def __init__(
        self,
        env: gym.Env[np.ndarray, int],
        *,
        alpha: float = 0.1,
        cvar_weight: float = 0.5,
        window: int = 512,
    ) -> None:
        super().__init__(env)
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.alpha = alpha
        self.cvar_weight = cvar_weight
        self._costs: deque[float] = deque(maxlen=window)
        self.var_threshold: float = 0.0

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        cost = float(info.get("cvar_cost", 0.0))
        self._costs.append(cost)
        if len(self._costs) >= 10:
            self.var_threshold = float(np.quantile(self._costs, 1.0 - self.alpha))
        else:
            self.var_threshold = 0.0
        tail_excess = max(0.0, cost - self.var_threshold)
        cvar_pen = self.cvar_weight * (tail_excess / self.alpha)
        shaped_reward = float(reward) - cvar_pen
        info = dict(info)
        info["var_threshold"] = self.var_threshold
        info["cvar_penalty"] = cvar_pen
        return obs, shaped_reward, terminated, truncated, info


def train_cvar_ppo(
    env: gym.Env[np.ndarray, int],
    *,
    total_timesteps: int = 2048,
    alpha: float = 0.1,
    cvar_weight: float = 0.5,
    learning_rate: float = 3e-4,
    n_steps: int = 128,
    batch_size: int = 64,
    seed: int = 0,
    verbose: int = 0,
    bc_dataset: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    bc_epochs: int = 20,
) -> Any:
    """Train a RecurrentPPO agent with optional supervised BC warm-start and CVaR tail-risk shaping."""
    from sb3_contrib import RecurrentPPO

    if _platform.system() == "Darwin" and hasattr(torch.backends, "mkldnn"):
        # Work around PyTorch 2.16 macOS ARM64 oneDNN LSTM primitive error
        torch.backends.mkldnn.enabled = False

    if cvar_weight > 0.0 and not isinstance(env, CvarRewardWrapper):
        wrapped: gym.Env[np.ndarray, int] = CvarRewardWrapper(env, alpha=alpha, cvar_weight=cvar_weight)
    else:
        wrapped = env
    model = RecurrentPPO(
        "MlpLstmPolicy",
        wrapped,
        learning_rate=learning_rate,
        n_steps=min(n_steps, total_timesteps),
        batch_size=min(batch_size, min(n_steps, total_timesteps)),
        gamma=0.99,
        gae_lambda=0.95,
        seed=seed,
        verbose=verbose,
        device="cpu",
    )
    if bc_dataset is not None:
        pretrain_recurrent_ppo_bc(model, bc_dataset, epochs=bc_epochs)
    model.learn(total_timesteps=total_timesteps)
    return model
