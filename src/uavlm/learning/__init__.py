"""Learning package (Recep Kaan Karaman): S4/S5 Gymnasium RL env, supervised pretraining, CVaR-PPO."""
from uavlm.learning.cvar_ppo import (
    CvarRewardWrapper,
    PretrainResult,
    SupervisedSelectorNet,
    load_ppo_model,
    load_supervised_model,
    pretrain_from_rule_selector,
    pretrain_recurrent_ppo_bc,
    save_supervised_model,
    train_cvar_ppo,
)
from uavlm.learning.env import DomainRandomization, RewardConfig, UavSelectionEnv
from uavlm.learning.features import FeatureConfig, extract_selection_features

__all__ = [
    "CvarRewardWrapper",
    "DomainRandomization",
    "FeatureConfig",
    "PretrainResult",
    "RewardConfig",
    "SupervisedSelectorNet",
    "UavSelectionEnv",
    "extract_selection_features",
    "load_ppo_model",
    "load_supervised_model",
    "pretrain_from_rule_selector",
    "pretrain_recurrent_ppo_bc",
    "save_supervised_model",
    "train_cvar_ppo",
]
