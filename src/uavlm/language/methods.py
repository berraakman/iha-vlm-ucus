import math
from dataclasses import replace
from typing import Final

from uavlm.eval.methods import build_method, default_modules, register_method
from uavlm.grounding.grounder import EvidenceClaimGrounder
from uavlm.interfaces import PlatformLimits
from uavlm.language.backends import DEFAULT_MODEL, OllamaBackend
from uavlm.language.interpreter import InterpreterConfig, VlmSceneInterpreter
from uavlm.language.profiles import Profile, ProfileConfig, ProfiledInterpreter
from uavlm.language.second_look import detection_schema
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
    planner: str | None = None,
    prompt: str = "scene_v7",
    second_look: bool = False,
) -> ModuleSet:
    camera = default_intrinsics(*VLM_IMAGE, hfov_deg=math.degrees(cfg.camera.hfov_rad))
    cfg = replace(cfg, camera=camera)
    # planner: name of a registered method whose planning and control modules are used (None = B0)
    base = (
        default_modules(platform, cfg) if planner is None else build_method(planner, platform, cfg)
    )
    inner = VlmSceneInterpreter(
        OllamaBackend(DEFAULT_MODEL),
        InterpreterConfig(prompt_name=prompt, second_look_only_near_target=True),
        detector=OllamaBackend(DEFAULT_MODEL, schema=detection_schema()) if second_look else None,
    )
    return replace(
        base,
        interpreter=ProfiledInterpreter(inner, ProfileConfig(profile=profile)),
        coverage=GroundCoverageProjector(),
        grounder=EvidenceClaimGrounder() if grounding else None,
    )


register_method("VLM-P0", lambda p, c: vlm_modules(p, c, "P0"))
register_method("VLM-P1", lambda p, c: vlm_modules(p, c, "P1"))
register_method("VLM-P3", lambda p, c: vlm_modules(p, c, "P3"))
register_method("VLM-P1-OURS", lambda p, c: vlm_modules(p, c, "P1", planner="OURS-nmpc"))
register_method("VLM-P3-OURS", lambda p, c: vlm_modules(p, c, "P3", planner="OURS-nmpc"))
register_method("VLM-P1-no-grounding", lambda p, c: vlm_modules(p, c, "P1", grounding=False))
register_method(
    "VLM-P1-V8", lambda p, c: vlm_modules(p, c, "P1", prompt="scene_v8", second_look=True)
)
register_method(
    "VLM-P3-V8-OURS",
    lambda p, c: vlm_modules(p, c, "P3", planner="OURS-nmpc", prompt="scene_v8", second_look=True),
)
