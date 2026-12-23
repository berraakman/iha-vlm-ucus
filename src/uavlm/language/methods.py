import math
import os
from dataclasses import replace
from typing import Final

from uavlm.eval.methods import default_modules, register_method
from uavlm.grounding.grounder import EvidenceClaimGrounder
from uavlm.interfaces import PlatformLimits
from uavlm.language.backends import OllamaBackend
from uavlm.language.interpreter import InterpreterConfig, VlmSceneInterpreter
from uavlm.language.profiles import Profile, ProfileConfig, ProfiledInterpreter
from uavlm.perception.coverage import GroundCoverageProjector
from uavlm.runtime.loop import ModuleSet
from uavlm.sim.camera import default_intrinsics
from uavlm.sim.config import SimConfig

VLM_IMAGE: Final[tuple[int, int]] = (640, 480)


def vlm_modules(
    platform: PlatformLimits,
    cfg: SimConfig,
    profile: Profile,
    *,
    grounding: bool = True,
) -> ModuleSet:
    camera = default_intrinsics(*VLM_IMAGE, hfov_deg=math.degrees(cfg.camera.hfov_rad))
    backend = OllamaBackend(
        os.environ.get("UAVLM_MODEL", "gemma4:12b"),
        host=os.environ.get("OLLAMA_HOST"),
    )
    inner = VlmSceneInterpreter(backend, InterpreterConfig(prompt_name="scene_v7"))
    return default_modules(
        platform,
        replace(cfg, camera=camera),
        interpreter=ProfiledInterpreter(inner, ProfileConfig(profile=profile)),
        coverage=GroundCoverageProjector(),
        grounder=EvidenceClaimGrounder() if grounding else None,
    )


register_method("VLM-P0", lambda p, c: vlm_modules(p, c, "P0"))
register_method("VLM-P1", lambda p, c: vlm_modules(p, c, "P1"))
register_method("VLM-P3", lambda p, c: vlm_modules(p, c, "P3"))
register_method("VLM-P1-no-grounding", lambda p, c: vlm_modules(p, c, "P1", grounding=False))
