import importlib
import inspect
import warnings
from collections.abc import Callable, Mapping
from typing import Final

from uavlm.estimation import WindEKF
from uavlm.eval.baseline_b0 import (
    AcceptAllSupervisor,
    FirstCandidateSelector,
    L1PidController,
    L1PidGains,
    PassThroughEvaluator,
    WaypointPathGenerator,
)
from uavlm.interfaces import (
    CandidateEvaluator,
    CandidateGenerator,
    ClaimGrounder,
    CommandGate,
    Controller,
    CoverageProjector,
    PlatformLimits,
    ReferenceSupervisor,
    SceneInterpreter,
    Selector,
    Simulator,
    StateEstimator,
)
from uavlm.runtime.command_gate import DeadlineCommandGate
from uavlm.runtime.fakes import (
    GeometricCoverageProjector,
    KeywordSceneInterpreter,
    MapClaimGrounder,
)
from uavlm.runtime.loop import ModuleSet
from uavlm.sim.config import SimConfig
from uavlm.sim.simulator import FixedWingSimulator

type MethodFactory = Callable[..., ModuleSet]

_REGISTRY: dict[str, MethodFactory] = {}
_IMPORT_ERRORS: dict[str, str] = {}
_TEAM_METHOD_MODULES: Final[tuple[str, ...]] = (
    "uavlm.planning.methods",
    "uavlm.language.methods",
    "uavlm.grounding.methods",
)
_MIN_ALT_MARGIN_M: Final[float] = 20.0


def register_method(name: str, factory: MethodFactory) -> None:
    _REGISTRY[name] = factory


def available_methods() -> list[str]:
    return sorted(_REGISTRY)


def build_method(
    name: str,
    platform: PlatformLimits,
    cfg: SimConfig,
    condition: Mapping[str, object] | None = None,
) -> ModuleSet:
    if name not in _REGISTRY:
        detail = ""
        if _IMPORT_ERRORS:
            errs = "; ".join(f"{m}: {e}" for m, e in sorted(_IMPORT_ERRORS.items()))
            detail = f" (team module import failures: {errs})"
        msg = f"unknown method '{name}'. Registered: {available_methods()}{detail}"
        raise KeyError(msg)
    factory = _REGISTRY[name]
    if condition is not None and len(condition) > 0:
        params = inspect.signature(factory).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if "condition" not in params and not has_var_kw:
            msg = (
                f"method '{name}' cannot apply condition factors {sorted(condition)}; "
                "give its factory a `condition` parameter"
            )
            raise ValueError(msg)
        return factory(platform, cfg, condition=dict(condition))
    return factory(platform, cfg)


def default_modules(
    platform: PlatformLimits,
    cfg: SimConfig,
    *,
    simulator: Simulator | None = None,
    estimator: StateEstimator | None = None,
    gate: CommandGate | None = None,
    interpreter: SceneInterpreter | None = None,
    generator: CandidateGenerator | None = None,
    evaluator: CandidateEvaluator | None = None,
    selector: Selector | None = None,
    supervisor: ReferenceSupervisor | None = None,
    controller: Controller | None = None,
    coverage: CoverageProjector | None = None,
    grounder: ClaimGrounder | None = None,
) -> ModuleSet:
    gains = L1PidGains(
        trim_throttle=cfg.nominal_trim_throttle,
        trim_pitch_rad=cfg.nominal_trim_pitch_rad,
    )
    return ModuleSet(
        simulator=simulator if simulator is not None else FixedWingSimulator(cfg),
        estimator=estimator if estimator is not None else WindEKF(),
        gate=(
            gate
            if gate is not None
            else DeadlineCommandGate(
                platform,
                trim_throttle=cfg.nominal_trim_throttle,
                trim_pitch_rad=cfg.nominal_trim_pitch_rad,
            )
        ),
        interpreter=interpreter if interpreter is not None else KeywordSceneInterpreter(),
        generator=(
            generator
            if generator is not None
            else WaypointPathGenerator(min_altitude_m=cfg.min_safe_altitude_m + _MIN_ALT_MARGIN_M)
        ),
        evaluator=evaluator if evaluator is not None else PassThroughEvaluator(),
        selector=selector if selector is not None else FirstCandidateSelector(),
        supervisor=supervisor if supervisor is not None else AcceptAllSupervisor(),
        controller=controller if controller is not None else L1PidController(gains),
        coverage=coverage,
        grounder=grounder,
    )


def _b0(platform: PlatformLimits, cfg: SimConfig) -> ModuleSet:
    return default_modules(platform, cfg)


def _b0_fake_perception(platform: PlatformLimits, cfg: SimConfig) -> ModuleSet:
    return default_modules(
        platform,
        cfg,
        coverage=GeometricCoverageProjector(),
        grounder=MapClaimGrounder(),
    )


register_method("B0", _b0)
register_method("B0+fake-perception", _b0_fake_perception)


def try_register_team_methods() -> list[str]:
    loaded: list[str] = []
    for mod in _TEAM_METHOD_MODULES:
        try:
            importlib.import_module(mod)
            _IMPORT_ERRORS.pop(mod, None)
            loaded.append(mod)
        except ModuleNotFoundError as exc:
            missing = exc.name or ""
            if missing == mod or mod.startswith(f"{missing}."):
                continue
            _IMPORT_ERRORS[mod] = str(exc)
            warnings.warn(
                f"Skipping {mod} due to missing dependency: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
    return loaded


def get_factory(name: str) -> MethodFactory | None:
    return _REGISTRY.get(name)
