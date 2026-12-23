"""Method registry: how each compared method (B0, B1, B2, B3, OURS, ...) is assembled.

A method is a factory ``(platform, sim_config) -> ModuleSet``. B0 is complete here. When
Recep's and Berra's modules land, they register their methods without editing this file:

    from uavlm.eval.methods import register_method, default_modules
    register_method("B3", lambda platform, cfg: default_modules(platform, cfg, generator=MyGen(), ...))

``default_modules`` keeps Dilara's slots (simulator, EKF, gate) and fills any slot that
is not given with the B0 / fake stand-in.
"""
from __future__ import annotations

import inspect
import warnings
from typing import Any, Callable, Optional

from uavlm.estimation import WindEKF
from uavlm.eval.baseline_b0 import (
    AcceptAllSupervisor,
    FirstCandidateSelector,
    L1PidController,
    L1PidGains,
    PassThroughEvaluator,
    WaypointPathGenerator,
)
from uavlm.interfaces import PlatformLimits
from uavlm.runtime.command_gate import DeadlineCommandGate
from uavlm.runtime.fakes import GeometricCoverageProjector, KeywordSceneInterpreter, MapClaimGrounder
from uavlm.runtime.loop import ModuleSet
from uavlm.sim.config import SimConfig
from uavlm.sim.simulator import FixedWingSimulator

MethodFactory = Callable[..., ModuleSet]  # (platform, cfg[, condition=dict]) -> ModuleSet
_REGISTRY: dict[str, MethodFactory] = {}
_IMPORT_ERRORS: dict[str, str] = {}


def register_method(name: str, factory: MethodFactory) -> None:
    _REGISTRY[name] = factory


def available_methods() -> list[str]:
    return sorted(_REGISTRY)


def build_method(name: str, platform: PlatformLimits, cfg: SimConfig,
                 condition: Optional[dict[str, Any]] = None) -> ModuleSet:
    """Build a method. ``condition`` holds matrix factors the runner does not apply itself
    (e.g. a wrong-claim injection); only factories with a ``condition`` parameter accept them."""
    if name not in _REGISTRY:
        detail = ""
        if _IMPORT_ERRORS:
            errs = "; ".join(f"{m}: {e}" for m, e in sorted(_IMPORT_ERRORS.items()))
            detail = f" (team module import failures: {errs})"
        raise KeyError(f"unknown method '{name}'. Registered: {available_methods()}{detail}")
    factory = _REGISTRY[name]
    if condition:
        params = inspect.signature(factory).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if "condition" not in params and not has_var_kw:
            raise ValueError(f"method '{name}' cannot apply condition factors {sorted(condition)}; "
                             "give its factory a `condition` parameter")
        return factory(platform, cfg, condition=condition)  # type: ignore[call-arg]
    return factory(platform, cfg)


def default_modules(platform: PlatformLimits, cfg: SimConfig, **overrides: Any) -> ModuleSet:
    gains = L1PidGains(trim_throttle=cfg.nominal_trim_throttle, trim_pitch_rad=cfg.nominal_trim_pitch_rad)
    slots: dict[str, Any] = dict(
        simulator=FixedWingSimulator(cfg),
        estimator=WindEKF(),
        gate=DeadlineCommandGate(platform, trim_throttle=cfg.nominal_trim_throttle,
                                 trim_pitch_rad=cfg.nominal_trim_pitch_rad),
        interpreter=KeywordSceneInterpreter(),
        generator=WaypointPathGenerator(min_altitude_m=cfg.min_safe_altitude_m + 20.0),
        evaluator=PassThroughEvaluator(),
        selector=FirstCandidateSelector(),
        supervisor=AcceptAllSupervisor(),
        controller=L1PidController(gains),
        coverage=None,
        grounder=None,
    )
    unknown = set(overrides) - set(slots)
    if unknown:
        raise TypeError(f"unknown module slots: {sorted(unknown)}")
    slots.update(overrides)
    return ModuleSet(**slots)


def _b0(platform: PlatformLimits, cfg: SimConfig) -> ModuleSet:
    """B0: waypoint + L1/PID, keyword mission parsing, no VLM, no grounding, no candidate scoring."""
    return default_modules(platform, cfg)


def _b0_fake_perception(platform: PlatformLimits, cfg: SimConfig) -> ModuleSet:
    """B0 + fake coverage/grounding: exercises the full slow loop until Berra's modules exist."""
    return default_modules(platform, cfg, coverage=GeometricCoverageProjector(), grounder=MapClaimGrounder())


register_method("B0", _b0)
register_method("B0+fake-perception", _b0_fake_perception)


def try_register_team_methods() -> list[str]:
    """Import optional team packages that self-register methods (no-op if not merged yet)."""
    loaded: list[str] = []
    for mod in ("uavlm.planning.methods", "uavlm.language.methods", "uavlm.grounding.methods"):
        try:
            __import__(mod)
            _IMPORT_ERRORS.pop(mod, None)
            loaded.append(mod)
        except ModuleNotFoundError as exc:
            missing = exc.name or ""
            if missing == mod or mod.startswith(f"{missing}."):
                continue
            _IMPORT_ERRORS[mod] = str(exc)
            warnings.warn(f"Skipping {mod} due to missing dependency: {exc}", RuntimeWarning, stacklevel=2)
    return loaded


def get_factory(name: str) -> Optional[MethodFactory]:
    return _REGISTRY.get(name)
