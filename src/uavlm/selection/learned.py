import itertools
import platform as platform_mod
from typing import Final, Protocol, runtime_checkable

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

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

_MASKED_LOGIT: Final[float] = -1e9
_INFEASIBLE_SCORE: Final[float] = -1e6
_RECURRENT_OUT_LEN: Final[int] = 2


@runtime_checkable
class _TorchDist(Protocol):
    @property
    def logits(self) -> torch.Tensor: ...


@runtime_checkable
class _Sb3Dist(Protocol):
    @property
    def distribution(self) -> _TorchDist: ...


@runtime_checkable
class _LstmModule(Protocol):
    num_layers: int
    hidden_size: int


@runtime_checkable
class _Sb3Policy(Protocol):
    @property
    def lstm_actor(self) -> _LstmModule: ...

    def get_distribution(
        self,
        obs: torch.Tensor,
        *args: object,
    ) -> object: ...


@runtime_checkable
class _Sb3Model(Protocol):
    policy: _Sb3Policy

    def predict(self, observation: object, *args: object, **kwargs: object) -> object: ...


def _disable_macos_mkldnn() -> None:
    # Work around PyTorch 2.16 macOS ARM64 oneDNN LSTM primitive error
    if platform_mod.system() == "Darwin":
        torch.backends.mkldnn.set_flags(_enabled=False, _fp32_precision=None)


def _extract_lstm_states(states: object) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        isinstance(states, tuple)
        and len(states) == _RECURRENT_OUT_LEN
        and isinstance(states[0], torch.Tensor)
        and isinstance(states[1], torch.Tensor)
    ):
        return (states[0], states[1])
    msg = "Recurrent policy must return a pair of LSTM state tensors"
    raise TypeError(msg)


class LearnedPolicySelector:
    source: Final[str] = "M11-rl"

    def __init__(
        self,
        model: object = None,
        *,
        policy_name: str = "cvar_ppo",
        feature_config: FeatureConfig | None = None,
        fallback: RuleBasedSelector | None = None,
    ) -> None:
        self.model: object = model
        self.policy_name = policy_name
        self.fcfg = feature_config if feature_config is not None else FeatureConfig()
        self.fallback = fallback or RuleBasedSelector()
        self._ids = itertools.count(1)
        self._lstm_states: tuple[torch.Tensor, torch.Tensor] | None = None
        self._episode_start: NDArray[np.bool_] = np.ones((1,), dtype=bool)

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
        goal: SubGoal | None = None,
        platform: PlatformLimits | None = None,
        world: WorldMap | None = None,
    ) -> Selection:
        model = self.model
        if model is None or not evaluations.evaluations:
            return self.fallback.select(
                candidates, evaluations, grounding, state, goal=goal, platform=platform, world=world
            )

        seq = next(self._ids)
        hdr = Header(
            msg_id=f"SE-{seq:06d}",
            source=self.source,
            stamp=state.time,
            parent_ids=(
                candidates.header.msg_id,
                evaluations.header.msg_id,
                grounding.header.msg_id,
            ),
        )
        obs, mask = extract_selection_features(
            candidates, evaluations, grounding, state, goal, platform, self.fcfg
        )
        if not np.any(mask):
            return self.fallback.select(
                candidates, evaluations, grounding, state, goal=goal, platform=platform, world=world
            )

        logits = self._score_actions(model, obs)
        masked = np.where(mask, logits, _MASKED_LOGIT)
        idx = int(np.argmax(masked))
        evals = evaluations.evaluations
        if idx >= len(evals) or not evals[idx].feasible:
            idx = next(i for i, e in enumerate(evals) if e.feasible)

        chosen = evals[idx]
        scores = tuple(
            (e.traj_id, float(masked[i]) if i < len(masked) and e.feasible else _INFEASIBLE_SCORE)
            for i, e in enumerate(evals)
        )
        gen = next(
            (c.generator for c in candidates.candidates if c.traj_id == chosen.traj_id), "aday"
        )
        return Selection(
            header=hdr,
            selected_traj_id=chosen.traj_id,
            scores=scores,
            policy=self.policy_name,
            reason=(
                f"{self.policy_name} ({gen}): "
                f"risk {chosen.risk:.2f}, gözlem {chosen.observation_quality:.2f}"
            ),
        )

    def _score_actions(self, model: object, obs: NDArray[np.float32]) -> NDArray[np.float64]:
        _disable_macos_mkldnn()

        if isinstance(model, _Sb3Model):
            policy = model.policy
            obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                if "Recurrent" in type(model).__name__:
                    ep_start = torch.as_tensor(self._episode_start, dtype=torch.float32)
                    if self._lstm_states is None:
                        n_lstm = policy.lstm_actor.num_layers
                        h_dim = policy.lstm_actor.hidden_size
                        zeros = torch.zeros((n_lstm, 1, h_dim), dtype=torch.float32)
                        self._lstm_states = (zeros, zeros.clone())
                    out = policy.get_distribution(obs_t, self._lstm_states, ep_start)
                    if not isinstance(out, tuple) or len(out) != _RECURRENT_OUT_LEN:
                        msg = "Recurrent policy get_distribution must return (dist, states)"
                        raise TypeError(msg)
                    dist, raw_states = out
                    self._lstm_states = _extract_lstm_states(raw_states)
                    self._episode_start = np.zeros((1,), dtype=bool)
                else:
                    dist = policy.get_distribution(obs_t)
                if not isinstance(dist, _Sb3Dist):
                    msg = "SB3 policy did not return an action distribution"
                    raise TypeError(msg)
                logits = dist.distribution.logits.squeeze(0).cpu().numpy()
            return np.asarray(logits, dtype=float)

        if isinstance(model, nn.Module):
            with torch.no_grad():
                x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                raw = model(x)
                if not isinstance(raw, torch.Tensor):
                    msg = "Selector nn.Module must return a torch.Tensor"
                    raise TypeError(msg)
                out_arr = raw.squeeze(0).cpu().numpy()
            return np.asarray(out_arr, dtype=float)

        msg = f"Unsupported selector model type: {type(model).__name__}"
        raise TypeError(msg)
