"""Method registration for Recep's planning, selection, NMPC/MPC, RL, and S8 flow matching.

Auto-discovered by ``uavlm.eval.methods.try_register_team_methods()``.

Registered methods:
  * S1: ``B1`` (VLM-less planner + NMPC)
  * S3: ``OURS-rule-l1`` (L1/PID), ``OURS-kmpc`` (Kinematic MPC), ``OURS-nmpc`` (Dynamic NMPC)
  * S4: ``OURS-supervised`` (Supervised MLP selector), ``OURS-ppo`` (Standard RecurrentPPO)
  * S5: ``OURS-cvar-ppo`` (Supervised BC + CVaR-RecurrentPPO)
  * S8: ``OURS-s8-fm`` (Classical + Flow Matching candidates), ``OURS-fm-only`` (Flow Matching only)
  * Full: ``OURS`` (full planning + grounding + Dynamic NMPC)
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from uavlm.control import CasadiNmpcController, KinematicMpcController
from uavlm.eval.methods import default_modules, register_method
from uavlm.interfaces import PlatformLimits
from uavlm.learning import load_ppo_model, load_supervised_model
from uavlm.planning import (
    BoundedReferenceSupervisor,
    CompositeCandidateGenerator,
    FeasibilityRiskEvaluator,
    FlowMatchingTrajectoryGenerator,
)
from uavlm.runtime.fakes import GeometricCoverageProjector, MapClaimGrounder
from uavlm.runtime.loop import ModuleSet
from uavlm.selection import LearnedPolicySelector, RuleBasedSelector
from uavlm.sim.config import REPO_ROOT, SimConfig


def models_dir() -> Path:
    if "UAVLM_MODELS_DIR" in os.environ:
        return Path(os.environ["UAVLM_MODELS_DIR"])
    local_runs = REPO_ROOT / "runs" / "models"
    if local_runs.exists():
        return local_runs
    return REPO_ROOT / "models" / "planning"


def _resolve_model_path(filename: str) -> Optional[Path]:
    if "UAVLM_MODELS_DIR" in os.environ:
        p = Path(os.environ["UAVLM_MODELS_DIR"]) / filename
        return p if p.exists() else None
    for base in (REPO_ROOT / "runs" / "models", REPO_ROOT / "models" / "planning"):
        p = base / filename
        if p.exists():
            return p
    return None


@lru_cache(maxsize=8)
def _cached_model(kind: str, path_str: str) -> Any:
    p = Path(path_str)
    if not p.exists():
        return None
    if kind == "supervised":
        return load_supervised_model(p)
    if kind == "ppo":
        return load_ppo_model(p)
    if kind == "flow_matching":
        return FlowMatchingTrajectoryGenerator.load(p)
    return None


def _planning_modules(
    platform: PlatformLimits,
    cfg: SimConfig,
    *,
    controller_kind: str = "nmpc",
    selector_kind: str = "rule",
    enable_optimizer: bool = True,
    enable_flow_matching: bool = False,
    flow_only: bool = False,
    with_perception: bool = False,
    condition: Optional[dict[str, Any]] = None,
) -> ModuleSet:
    del condition
    fm_gen: Optional[FlowMatchingTrajectoryGenerator] = None
    if enable_flow_matching or flow_only:
        fm_p = _resolve_model_path("flow_matching.pt")
        loaded_fm = _cached_model("flow_matching", str(fm_p)) if fm_p is not None else None
        fm_gen = loaded_fm if loaded_fm is not None else FlowMatchingTrajectoryGenerator()

    if flow_only:
        assert fm_gen is not None
        generator: Any = fm_gen
    else:
        generator = CompositeCandidateGenerator(
            enable_optimizer=enable_optimizer,
            enable_flow_matching=enable_flow_matching,
            flow_generator=fm_gen,
        )

    if selector_kind == "rule":
        selector: Any = RuleBasedSelector()
    elif selector_kind == "supervised":
        sup_p = _resolve_model_path("selector_supervised.pt")
        model = _cached_model("supervised", str(sup_p)) if sup_p is not None else None
        selector = LearnedPolicySelector(model, policy_name="supervised_mlp")
    elif selector_kind == "ppo":
        ppo_p = _resolve_model_path("selector_ppo.zip")
        model = _cached_model("ppo", str(ppo_p)) if ppo_p is not None else None
        selector = LearnedPolicySelector(model, policy_name="recurrent_ppo")
    elif selector_kind == "cvar_ppo":
        cvar_p = _resolve_model_path("selector_cvar_ppo.zip")
        model = _cached_model("ppo", str(cvar_p)) if cvar_p is not None else None
        selector = LearnedPolicySelector(model, policy_name="cvar_ppo")
    else:
        raise ValueError(f"unknown selector_kind: {selector_kind}")

    overrides: dict[str, Any] = dict(
        generator=generator,
        evaluator=FeasibilityRiskEvaluator(),
        selector=selector,
        supervisor=BoundedReferenceSupervisor(),
    )
    if controller_kind == "nmpc":
        overrides["controller"] = CasadiNmpcController(platform)
    elif controller_kind == "kmpc":
        overrides["controller"] = KinematicMpcController(platform)
    elif controller_kind == "l1":
        pass
    else:
        raise ValueError(f"unknown controller_kind: {controller_kind}")

    if with_perception:
        overrides["coverage"] = GeometricCoverageProjector()
        overrides["grounder"] = MapClaimGrounder()

    return default_modules(platform, cfg, **overrides)


register_method(
    "OURS-rule-l1",
    lambda p, c, condition=None: _planning_modules(p, c, controller_kind="l1", enable_optimizer=True, condition=condition),
)
register_method(
    "OURS-kmpc",
    lambda p, c, condition=None: _planning_modules(p, c, controller_kind="kmpc", enable_optimizer=True, condition=condition),
)
register_method(
    "OURS-nmpc",
    lambda p, c, condition=None: _planning_modules(p, c, controller_kind="nmpc", enable_optimizer=True, condition=condition),
)
register_method(
    "OURS-supervised",
    lambda p, c, condition=None: _planning_modules(
        p, c, controller_kind="l1", selector_kind="supervised", enable_optimizer=False, condition=condition
    ),
)
register_method(
    "OURS-ppo",
    lambda p, c, condition=None: _planning_modules(
        p, c, controller_kind="l1", selector_kind="ppo", enable_optimizer=False, condition=condition
    ),
)
register_method(
    "OURS-cvar-ppo",
    lambda p, c, condition=None: _planning_modules(
        p, c, controller_kind="l1", selector_kind="cvar_ppo", enable_optimizer=False, condition=condition
    ),
)
register_method(
    "OURS-cvar-ppo-nmpc",
    lambda p, c, condition=None: _planning_modules(
        p, c, controller_kind="nmpc", selector_kind="cvar_ppo", enable_optimizer=False, condition=condition
    ),
)
register_method(
    "OURS-s8-fm",
    lambda p, c, condition=None: _planning_modules(
        p, c, controller_kind="nmpc", enable_optimizer=False, enable_flow_matching=True, condition=condition
    ),
)
register_method(
    "OURS-fm-only",
    lambda p, c, condition=None: _planning_modules(
        p, c, controller_kind="nmpc", enable_optimizer=False, flow_only=True, condition=condition
    ),
)
register_method(
    "B1",
    lambda p, c, condition=None: _planning_modules(p, c, controller_kind="nmpc", enable_optimizer=False, condition=condition),
)
register_method(
    "OURS",
    lambda p, c, condition=None: _planning_modules(
        p, c, controller_kind="nmpc", enable_optimizer=True, with_perception=True, condition=condition
    ),
)
