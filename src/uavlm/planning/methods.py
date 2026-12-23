import os
from functools import lru_cache
from pathlib import Path

from sb3_contrib import RecurrentPPO

from uavlm.control import CasadiNmpcController, KinematicMpcController
from uavlm.eval.methods import default_modules, register_method
from uavlm.interfaces import CandidateGenerator, Controller, PlatformLimits, Selector
from uavlm.learning import SupervisedSelectorNet, load_ppo_model, load_supervised_model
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


def _resolve_model_path(filename: str) -> Path | None:
    if "UAVLM_MODELS_DIR" in os.environ:
        p = Path(os.environ["UAVLM_MODELS_DIR"]) / filename
        return p if p.exists() else None
    for base in (REPO_ROOT / "runs" / "models", REPO_ROOT / "models" / "planning"):
        p = base / filename
        if p.exists():
            return p
    return None


@lru_cache(maxsize=4)
def _cached_supervised(path_str: str) -> SupervisedSelectorNet:
    return load_supervised_model(path_str)


@lru_cache(maxsize=4)
def _cached_ppo(path_str: str) -> RecurrentPPO:
    return load_ppo_model(path_str)


@lru_cache(maxsize=4)
def _cached_flow_matching(path_str: str) -> FlowMatchingTrajectoryGenerator:
    return FlowMatchingTrajectoryGenerator.load(path_str)


def _build_selector(selector_kind: str) -> Selector:
    if selector_kind == "rule":
        return RuleBasedSelector()
    if selector_kind == "supervised":
        sup_p = _resolve_model_path("selector_supervised.pt")
        model: object = _cached_supervised(str(sup_p)) if sup_p is not None else None
        return LearnedPolicySelector(model, policy_name="supervised_mlp")
    if selector_kind == "ppo":
        ppo_p = _resolve_model_path("selector_ppo.zip")
        model = _cached_ppo(str(ppo_p)) if ppo_p is not None else None
        return LearnedPolicySelector(model, policy_name="recurrent_ppo")
    if selector_kind == "cvar_ppo":
        cvar_p = _resolve_model_path("selector_cvar_ppo.zip")
        model = _cached_ppo(str(cvar_p)) if cvar_p is not None else None
        return LearnedPolicySelector(model, policy_name="cvar_ppo")
    msg = f"unknown selector_kind: {selector_kind}"
    raise ValueError(msg)


def _build_controller(controller_kind: str, platform: PlatformLimits) -> Controller | None:
    if controller_kind == "nmpc":
        return CasadiNmpcController(platform)
    if controller_kind == "kmpc":
        return KinematicMpcController(platform)
    if controller_kind == "l1":
        return None
    msg = f"unknown controller_kind: {controller_kind}"
    raise ValueError(msg)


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
    condition: dict[str, object] | None = None,
) -> ModuleSet:
    del condition
    fm_gen: FlowMatchingTrajectoryGenerator | None = None
    if enable_flow_matching or flow_only:
        fm_p = _resolve_model_path("flow_matching.pt")
        fm_gen = (
            _cached_flow_matching(str(fm_p))
            if fm_p is not None
            else FlowMatchingTrajectoryGenerator()
        )

    generator: CandidateGenerator
    if flow_only and fm_gen is not None:
        generator = fm_gen
    else:
        generator = CompositeCandidateGenerator(
            enable_optimizer=enable_optimizer,
            enable_flow_matching=enable_flow_matching,
            flow_generator=fm_gen,
        )

    return default_modules(
        platform,
        cfg,
        generator=generator,
        evaluator=FeasibilityRiskEvaluator(),
        selector=_build_selector(selector_kind),
        supervisor=BoundedReferenceSupervisor(),
        controller=_build_controller(controller_kind, platform),
        coverage=GeometricCoverageProjector() if with_perception else None,
        grounder=MapClaimGrounder() if with_perception else None,
    )


register_method(
    "OURS-rule-l1",
    lambda p, c, condition=None: _planning_modules(
        p, c, controller_kind="l1", enable_optimizer=True, condition=condition
    ),
)
register_method(
    "OURS-kmpc",
    lambda p, c, condition=None: _planning_modules(
        p, c, controller_kind="kmpc", enable_optimizer=True, condition=condition
    ),
)
register_method(
    "OURS-nmpc",
    lambda p, c, condition=None: _planning_modules(
        p, c, controller_kind="nmpc", enable_optimizer=True, condition=condition
    ),
)
register_method(
    "OURS-supervised",
    lambda p, c, condition=None: _planning_modules(
        p,
        c,
        controller_kind="l1",
        selector_kind="supervised",
        enable_optimizer=False,
        condition=condition,
    ),
)
register_method(
    "OURS-ppo",
    lambda p, c, condition=None: _planning_modules(
        p,
        c,
        controller_kind="l1",
        selector_kind="ppo",
        enable_optimizer=False,
        condition=condition,
    ),
)
register_method(
    "OURS-cvar-ppo",
    lambda p, c, condition=None: _planning_modules(
        p,
        c,
        controller_kind="l1",
        selector_kind="cvar_ppo",
        enable_optimizer=False,
        condition=condition,
    ),
)
register_method(
    "OURS-cvar-ppo-nmpc",
    lambda p, c, condition=None: _planning_modules(
        p,
        c,
        controller_kind="nmpc",
        selector_kind="cvar_ppo",
        enable_optimizer=False,
        condition=condition,
    ),
)
register_method(
    "OURS-s8-fm",
    lambda p, c, condition=None: _planning_modules(
        p,
        c,
        controller_kind="nmpc",
        enable_optimizer=False,
        enable_flow_matching=True,
        condition=condition,
    ),
)
register_method(
    "OURS-fm-only",
    lambda p, c, condition=None: _planning_modules(
        p,
        c,
        controller_kind="nmpc",
        enable_optimizer=False,
        flow_only=True,
        condition=condition,
    ),
)
register_method(
    "B1",
    lambda p, c, condition=None: _planning_modules(
        p, c, controller_kind="nmpc", enable_optimizer=False, condition=condition
    ),
)
register_method(
    "OURS",
    lambda p, c, condition=None: _planning_modules(
        p,
        c,
        controller_kind="nmpc",
        enable_optimizer=True,
        with_perception=True,
        condition=condition,
    ),
)
