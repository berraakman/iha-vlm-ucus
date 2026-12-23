"""ReferenceSupervisor (M12 + M13): bounded refinement followed by full-horizon feasibility re-check."""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Optional

from uavlm.interfaces import (
    CandidateSet,
    Header,
    PlatformLimits,
    Reference,
    Selection,
    Trajectory,
    Vec3,
    VehicleState,
    WorldMap,
)
from uavlm.planning.evaluator import EvaluatorConfig, FeasibilityRiskEvaluator


@dataclass(frozen=True)
class SupervisorConfig:
    max_lateral_shift_m: float = 8.0
    max_altitude_shift_m: float = 5.0
    speed_margin_mps: float = 1.0
    alt_buffer_m: float = 5.0
    smoothing_weight: float = 0.25  # Laplacian weight for interior points
    smoothing_passes: int = 2


class BoundedReferenceSupervisor:
    """M12 + M13 implementation: bounded speed/lateral/altitude refinement + full-horizon check."""

    source = "M12"

    def __init__(
        self,
        config: SupervisorConfig = SupervisorConfig(),
        evaluator: Optional[FeasibilityRiskEvaluator] = None,
    ) -> None:
        self.cfg = config
        self.evaluator = evaluator or FeasibilityRiskEvaluator(EvaluatorConfig(nofly_buffer_m=10.0))
        self._ids = itertools.count(1)

    def reset(self) -> None:
        self._ids = itertools.count(1)
        self.evaluator.reset()

    def refine_and_check(
        self,
        selection: Selection,
        candidates: CandidateSet,
        state: VehicleState,
        platform: PlatformLimits,
        world: Optional[WorldMap] = None,
    ) -> Reference:
        seq = next(self._ids)
        hdr = Header(
            msg_id=f"RF-{seq:06d}",
            source=self.source,
            stamp=state.time,
            parent_ids=(selection.header.msg_id, candidates.header.msg_id),
        )
        ref_id = f"ref-{seq:06d}"

        if selection.selected_traj_id is None:
            return Reference(
                header=hdr,
                ref_id=ref_id,
                trajectory=None,
                accepted=False,
                first_violation="uygun aday seçilmedi",
                fallback_requested=True,
            )

        raw = next((c for c in candidates.candidates if c.traj_id == selection.selected_traj_id), None)
        if raw is None:
            return Reference(
                header=hdr,
                ref_id=ref_id,
                trajectory=None,
                accepted=False,
                first_violation=f"seçilen aday bulunamadı ({selection.selected_traj_id})",
                fallback_requested=True,
            )

        refined = self._refine(raw, platform, seq)
        violation = self.evaluator.check_trajectory(refined, state, platform, world)
        if violation is None:
            return Reference(header=hdr, ref_id=ref_id, trajectory=refined, accepted=True)

        # If bounded smoothing introduced an edge violation, fall back to verifying the raw trajectory
        raw_violation = self.evaluator.check_trajectory(raw, state, platform, world)
        if raw_violation is None:
            return Reference(header=hdr, ref_id=ref_id, trajectory=raw, accepted=True)

        return Reference(
            header=hdr,
            ref_id=ref_id,
            trajectory=None,
            accepted=False,
            first_violation=raw_violation,
            fallback_requested=True,
        )

    def _refine(self, traj: Trajectory, platform: PlatformLimits, seq: int) -> Trajectory:
        cfg = self.cfg
        pts = [list(p) for p in traj.positions_ned]
        n_pts = len(pts)
        orig = traj.positions_ned

        # 1. Bounded Laplacian lateral & vertical smoothing on interior points
        if n_pts >= 4 and cfg.smoothing_passes > 0:
            w = max(0.0, min(0.5, cfg.smoothing_weight))
            for _ in range(cfg.smoothing_passes):
                nxt = [list(p) for p in pts]
                for i in range(1, n_pts - 1):
                    sn = (1.0 - w) * pts[i][0] + 0.5 * w * (pts[i - 1][0] + pts[i + 1][0])
                    se = (1.0 - w) * pts[i][1] + 0.5 * w * (pts[i - 1][1] + pts[i + 1][1])
                    sd = (1.0 - w) * pts[i][2] + 0.5 * w * (pts[i - 1][2] + pts[i + 1][2])
                    # Enforce bounded shift relative to original candidate
                    dn, de = sn - orig[i][0], se - orig[i][1]
                    lat = math.hypot(dn, de)
                    if lat > cfg.max_lateral_shift_m and lat > 1e-6:
                        scale = cfg.max_lateral_shift_m / lat
                        sn = orig[i][0] + dn * scale
                        se = orig[i][1] + de * scale
                    dd = max(-cfg.max_altitude_shift_m, min(cfg.max_altitude_shift_m, sd - orig[i][2]))
                    nxt[i] = [sn, se, orig[i][2] + dd]
                pts = nxt

        # 2. Enforce safe altitude floor and climb/descent rate bounds + speed clamping
        min_alt = platform.min_safe_altitude_m + cfg.alt_buffer_m
        v_lo = platform.v_min_mps + cfg.speed_margin_mps
        v_hi = platform.v_max_mps - cfg.speed_margin_mps
        speeds = [max(v_lo, min(v_hi, float(v))) for v in traj.airspeeds_mps]

        max_climb_slope = math.tan(0.85 * platform.climb_angle_max_rad)
        max_desc_slope = math.tan(0.85 * platform.descent_angle_max_rad)

        refined_pts: list[Vec3] = [(float(pts[0][0]), float(pts[0][1]), float(min(pts[0][2], -min_alt)))]
        refined_times: list[float] = [float(traj.times[0])]
        refined_speeds: list[float] = [speeds[0]]

        for i in range(1, n_pts):
            p_prev = refined_pts[-1]
            dn = pts[i][0] - p_prev[0]
            de = pts[i][1] - p_prev[1]
            horiz = math.hypot(dn, de)
            if horiz < 0.2:
                continue
            prev_alt = -p_prev[2]
            des_alt = max(-pts[i][2], min_alt)
            dh = des_alt - prev_alt
            if dh > horiz * max_climb_slope:
                des_alt = prev_alt + horiz * max_climb_slope
            elif dh < -horiz * max_desc_slope:
                des_alt = max(min_alt, prev_alt - horiz * max_desc_slope)
            seg_3d = math.sqrt(horiz * horiz + (des_alt - prev_alt) ** 2)
            v_seg = 0.5 * (refined_speeds[-1] + speeds[i])
            t_next = refined_times[-1] + max(seg_3d / max(v_seg, 1.0), 1e-3)
            refined_pts.append((float(pts[i][0]), float(pts[i][1]), float(-des_alt)))
            refined_times.append(float(t_next))
            refined_speeds.append(speeds[i])

        if len(refined_pts) < 2:
            return traj

        return Trajectory(
            traj_id=f"sup-{seq}-{traj.traj_id}",
            generator=traj.generator,
            times=tuple(refined_times),
            positions_ned=tuple(refined_pts),
            airspeeds_mps=tuple(refined_speeds),
            parent_traj_id=traj.traj_id,
        )
