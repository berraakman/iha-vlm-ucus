"""Conditional Flow Matching (CFM) 3D trajectory candidate generator (S8, optional M07/M08).

Learns a lightweight continuous-time velocity field ``v_theta(x_t, t, cond)`` in the vehicle's
heading-aligned local frame over ``M`` 3D trajectory control points using Optimal-Transport
Conditional Flow Matching (Lipman et al. 2023):

    x_t = (1 - t) * x_0 + t * x_1,   x_0 ~ N(0, I),   target u_t = x_1 - x_0

At inference time, integrates ``dx/dt = v_theta(x, t, cond)`` from multiple seeded Gaussian
noise draws using midpoint (RK2) steps in ~2-4 ms, generating diverse multi-modal 3D candidates
tagged with ``generator="flow_matching"`` that complement analytical Dubins and Hybrid A*.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from uavlm.interfaces import (
    CandidateSet,
    Header,
    PlatformLimits,
    Scenario,
    SubGoal,
    SubGoalKind,
    Trajectory,
    Vec2,
    Vec3,
    VehicleState,
    WorldMap,
)
from uavlm.planning.dubins3d import (
    _ORBIT_KINDS,
    _append_orbit_loop,
    _safe_orbit_radius,
    wrap_angle,
)

_NORM_XY = 600.0
_NORM_Z = 150.0
_NORM_V = 35.0


@dataclass(frozen=True)
class FlowMatchingConfig:
    num_ctrl_pts: int = 12  # control points along the initial ~24 s horizon
    horizon_s: float = 24.0
    cond_dim: int = 10  # [gx, gy, gz, nx, ny, nr, is_orbit, wx, wy, v_norm]
    hidden_dim: int = 128
    num_ode_steps: int = 8
    num_samples: int = 3
    noise_scale: float = 0.65


class VelocityFieldNet(nn.Module):
    """MLP predicting velocity ``dx/dt`` for Conditional Flow Matching."""

    def __init__(self, state_dim: int, cond_dim: int, hidden: int = 128) -> None:
        super().__init__()
        in_dim = state_dim + cond_dim + 4  # +4 sinusoidal time embedding
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, state_dim),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # t shape: (B, 1)
        t_emb = torch.cat(
            [
                t,
                torch.sin(math.pi * t),
                torch.cos(math.pi * t),
                torch.sin(2.0 * math.pi * t),
            ],
            dim=-1,
        )
        return self.net(torch.cat([x, t_emb, cond], dim=-1))


def _local_heading(state: VehicleState) -> float:
    vn, ve = state.velocity_ned[0], state.velocity_ned[1]
    return math.atan2(ve, vn) if math.hypot(vn, ve) > 5.0 else state.heading_rad


def _world_to_local(n: float, e: float, alt: float, p0: Vec3, h0: float) -> tuple[float, float, float]:
    dn = n - p0[0]
    de = e - p0[1]
    ch, sh = math.cos(h0), math.sin(h0)
    # x = forward along h0, y = right of h0, z = delta altitude (+up)
    lx = ch * dn + sh * de
    ly = -sh * dn + ch * de
    lz = alt - (-p0[2])
    return (lx, ly, lz)


def _local_to_world(lx: float, ly: float, lz: float, p0: Vec3, h0: float) -> Vec3:
    ch, sh = math.cos(h0), math.sin(h0)
    dn = ch * lx - sh * ly
    de = sh * lx + ch * ly
    alt = (-p0[2]) + lz
    return (p0[0] + dn, p0[1] + de, -alt)


def build_flow_condition(
    state: VehicleState,
    goal: SubGoal,
    platform: PlatformLimits,
    world: Optional[WorldMap] = None,
) -> np.ndarray:
    """10-D heading-invariant conditioning vector for flow matching."""
    h0 = _local_heading(state)
    p0 = state.position_ned
    gx, gy, gz = _world_to_local(goal.target_ned[0], goal.target_ned[1], -goal.target_ned[2], p0, h0)

    # Nearest no-fly obstacle in local frame (or far away if none)
    nx_l, ny_l, nr = 2.0, 0.0, 0.0
    nfz = world.no_fly_objects() if world is not None else ()
    if nfz:
        nearest = min(nfz, key=lambda o: math.hypot(o.position_ned[0] - p0[0], o.position_ned[1] - p0[1]))
        ox, oy, _ = _world_to_local(nearest.position_ned[0], nearest.position_ned[1], 0.0, p0, h0)
        nx_l = float(np.clip(ox / _NORM_XY, -2.5, 2.5))
        ny_l = float(np.clip(oy / _NORM_XY, -2.5, 2.5))
        nr = float(np.clip(nearest.radius_m / 200.0, 0.0, 2.0))

    ch, sh = math.cos(h0), math.sin(h0)
    wx = (ch * state.wind_ned[0] + sh * state.wind_ned[1]) / 15.0
    wy = (-sh * state.wind_ned[0] + ch * state.wind_ned[1]) / 15.0
    is_orbit = 1.0 if goal.kind in _ORBIT_KINDS else 0.0
    return np.array(
        [
            float(np.clip(gx / _NORM_XY, -2.5, 2.5)),
            float(np.clip(gy / _NORM_XY, -2.5, 2.5)),
            float(np.clip(gz / _NORM_Z, -2.0, 2.0)),
            nx_l,
            ny_l,
            nr,
            is_orbit,
            float(np.clip(wx, -1.5, 1.5)),
            float(np.clip(wy, -1.5, 1.5)),
            float(platform.v_cruise_mps / _NORM_V),
        ],
        dtype=np.float32,
    )


def encode_trajectory_local(
    traj: Trajectory,
    state: VehicleState,
    cfg: FlowMatchingConfig,
) -> np.ndarray:
    """Encode a feasible trajectory into normalized local control points of shape ``(3*M,)``."""
    M = cfg.num_ctrl_pts
    h0 = _local_heading(state)
    p0 = state.position_ned
    t_arr = np.asarray(traj.times, dtype=float)
    p_arr = np.asarray(traj.positions_ned, dtype=float)
    dur = min(cfg.horizon_s, max(2.0, float(t_arr[-1] - t_arr[0])))
    t_grid = np.linspace(float(t_arr[0]) + dur / M, float(t_arr[0]) + dur, M)
    ns = np.interp(t_grid, t_arr, p_arr[:, 0])
    es = np.interp(t_grid, t_arr, p_arr[:, 1])
    alts = -np.interp(t_grid, t_arr, p_arr[:, 2])

    out = np.zeros((M, 3), dtype=np.float32)
    for i in range(M):
        lx, ly, lz = _world_to_local(float(ns[i]), float(es[i]), float(alts[i]), p0, h0)
        out[i] = (lx / _NORM_XY, ly / _NORM_XY, lz / _NORM_Z)
    return out.reshape(-1)


def decode_trajectory_local(
    vec: np.ndarray,
    traj_id: str,
    state: VehicleState,
    goal: SubGoal,
    platform: PlatformLimits,
    cfg: FlowMatchingConfig,
) -> Trajectory:
    """Decode ``(3*M,)`` local control points into a smooth, strictly-increasing 3D Trajectory."""
    M = cfg.num_ctrl_pts
    pts_l = vec.reshape(M, 3)
    h0 = _local_heading(state)
    p0 = state.position_ned
    min_alt = platform.min_safe_altitude_m + 10.0
    v = platform.v_cruise_mps
    max_climb = math.tan(0.65 * platform.climb_angle_max_rad)
    max_desc = math.tan(0.65 * platform.descent_angle_max_rad)

    raw_world: list[Vec3] = [(float(p0[0]), float(p0[1]), float(min(p0[2], -min_alt)))]
    for i in range(M):
        wx, wy, wd = _local_to_world(
            float(pts_l[i, 0] * _NORM_XY),
            float(pts_l[i, 1] * _NORM_XY),
            float(pts_l[i, 2] * _NORM_Z),
            p0,
            h0,
        )
        raw_world.append((wx, wy, min(wd, -min_alt)))

    # 1-pass gentle smoothing + chord arc-length timestamps + climb/descent projection
    pts = [list(p) for p in raw_world]
    if len(pts) >= 4:
        sm = [list(p) for p in pts]
        for i in range(1, len(pts) - 1):
            sm[i][0] = 0.5 * pts[i][0] + 0.25 * (pts[i - 1][0] + pts[i + 1][0])
            sm[i][1] = 0.5 * pts[i][1] + 0.25 * (pts[i - 1][1] + pts[i + 1][1])
            sm[i][2] = 0.5 * pts[i][2] + 0.25 * (pts[i - 1][2] + pts[i + 1][2])
        pts = sm

    # If orbit-type goal and final point is close to orbit radius, append clean orbit tail
    if goal.kind in _ORBIT_KINDS and len(pts) >= 2:
        cn, ce = goal.target_ned[0], goal.target_ned[1]
        r_orb = _safe_orbit_radius(goal, platform, v, margin=1.2)
        end = pts[-1]
        prev = pts[-2]
        if math.hypot(end[0] - cn, end[1] - ce) < max(goal.accept_radius_m * 1.4, r_orb * 1.6):
            hdg_e = math.atan2(end[1] - prev[1], end[0] - prev[0])
            # Pick CW/CCW matching current angular momentum around center
            cross = (end[0] - cn) * math.sin(hdg_e) - (end[1] - ce) * math.cos(hdg_e)
            cw = cross >= 0.0
            orb = _append_orbit_loop((end[0], end[1], hdg_e), (cn, ce), r_orb, cw=cw, laps=1.0, step_m=22.0)
            alt_g = max(-goal.target_ned[2], min_alt)
            for on, oe, _ in orb:
                pts.append([on, oe, -alt_g])

    positions: list[Vec3] = [(float(pts[0][0]), float(pts[0][1]), float(min(pts[0][2], -min_alt)))]
    times: list[float] = [float(state.time)]
    for i in range(1, len(pts)):
        prev_p = positions[-1]
        dn = pts[i][0] - prev_p[0]
        de = pts[i][1] - prev_p[1]
        horiz = math.hypot(dn, de)
        if horiz < 1.0:
            continue
        prev_alt = -prev_p[2]
        des_alt = max(-pts[i][2], min_alt)
        dh = des_alt - prev_alt
        if dh > horiz * max_climb:
            des_alt = prev_alt + horiz * max_climb
        elif dh < -horiz * max_desc:
            des_alt = max(min_alt, prev_alt - horiz * max_desc)
        seg_3d = math.sqrt(horiz * horiz + (des_alt - prev_alt) ** 2)
        positions.append((float(pts[i][0]), float(pts[i][1]), float(-des_alt)))
        times.append(float(times[-1] + max(seg_3d / v, 1e-3)))

    if len(positions) < 2:
        positions.append((positions[0][0] + 25.0 * math.cos(h0), positions[0][1] + 25.0 * math.sin(h0), positions[0][2]))
        times.append(float(times[0] + 25.0 / v))

    return Trajectory(
        traj_id=traj_id,
        generator="flow_matching",
        times=tuple(times),
        positions_ned=tuple(positions),
        airspeeds_mps=tuple(float(v) for _ in times),
    )


@dataclass(frozen=True)
class FlowTrainResult:
    generator: "FlowMatchingTrajectoryGenerator"
    samples: int
    final_loss: float


class FlowMatchingTrajectoryGenerator:
    """S8 Conditional Flow Matching candidate generator (``generator="flow_matching"``)."""

    source = "M08-flow-matching"

    def __init__(
        self,
        config: FlowMatchingConfig = FlowMatchingConfig(),
        model: Optional[VelocityFieldNet] = None,
        seed: int = 0,
    ) -> None:
        self.cfg = config
        self.state_dim = 3 * config.num_ctrl_pts
        self.model = model or VelocityFieldNet(self.state_dim, config.cond_dim, config.hidden_dim)
        self.model.eval()
        self._seed = seed
        self._ids = itertools.count(1)

    def reset(self) -> None:
        self._ids = itertools.count(1)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": self.cfg.__dict__, "state_dict": self.model.state_dict()}, p)
        return p

    @classmethod
    def load(cls, path: str | Path, *, seed: int = 0) -> "FlowMatchingTrajectoryGenerator":
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        cfg = FlowMatchingConfig(**payload["config"])
        gen = cls(config=cfg, seed=seed)
        gen.model.load_state_dict(payload["state_dict"])
        gen.model.eval()
        return gen

    def generate(
        self,
        state: VehicleState,
        goal: SubGoal,
        platform: PlatformLimits,
        world: Optional[WorldMap] = None,
    ) -> CandidateSet:
        seq = next(self._ids)
        cands = self.generate_trajectories(state, goal, platform, world, prefix=f"fm-{goal.goal_id}-{seq}")
        return CandidateSet(
            header=Header(
                msg_id=f"CS-{seq:06d}",
                source=self.source,
                stamp=state.time,
                parent_ids=(state.header.msg_id,),
            ),
            goal_id=goal.goal_id,
            candidates=tuple(cands),
        )

    def generate_trajectories(
        self,
        state: VehicleState,
        goal: SubGoal,
        platform: PlatformLimits,
        world: Optional[WorldMap] = None,
        prefix: str = "fm",
    ) -> list[Trajectory]:
        cfg = self.cfg
        K = cfg.num_samples
        cond_np = build_flow_condition(state, goal, platform, world)
        cond = torch.as_tensor(cond_np, dtype=torch.float32).unsqueeze(0).repeat(K, 1)

        # Deterministic per-call noise draws (first sample = zero-mean mode, rest = diverse exploration)
        rng = np.random.default_rng(self._seed + int(round(state.time * 10.0)))
        z0 = rng.normal(0.0, cfg.noise_scale, size=(K, self.state_dim)).astype(np.float32)
        z0[0] *= 0.15  # low-variance near-mode trajectory
        x = torch.from_numpy(z0)

        dt = 1.0 / cfg.num_ode_steps
        self.model.eval()
        with torch.no_grad():
            for step in range(cfg.num_ode_steps):
                t_val = step * dt
                t_cur = torch.full((K, 1), t_val, dtype=torch.float32)
                v1 = self.model(x, t_cur, cond)
                x_mid = x + 0.5 * dt * v1
                t_mid = torch.full((K, 1), t_val + 0.5 * dt, dtype=torch.float32)
                v2 = self.model(x_mid, t_mid, cond)
                x = x + dt * v2

        samples = x.cpu().numpy()
        out: list[Trajectory] = []
        for i in range(K):
            if not np.all(np.isfinite(samples[i])):
                continue
            out.append(decode_trajectory_local(samples[i], f"{prefix}-s{i}", state, goal, platform, cfg))
        return out


def train_flow_matching_generator(
    scenarios: Sequence[Scenario],
    platform: PlatformLimits,
    sim_config: object,
    *,
    episodes_per_scenario: int = 3,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 2e-3,
    config: FlowMatchingConfig = FlowMatchingConfig(),
    seed: int = 0,
) -> FlowTrainResult:
    """Collect feasible classical trajectories from rollouts and train OT-CFM velocity field."""
    from dataclasses import replace

    from uavlm.eval.methods import default_modules
    from uavlm.planning.dubins3d import Dubins3DGenerator
    from uavlm.planning.evaluator import FeasibilityRiskEvaluator
    from uavlm.planning.generator import CompositeCandidateGenerator
    from uavlm.planning.supervisor import BoundedReferenceSupervisor
    from uavlm.runtime.loop import LoopConfig, MissionLoop
    from uavlm.selection.rule_based import RuleBasedSelector
    from uavlm.sim.config import SimConfig, wind_from

    assert isinstance(sim_config, SimConfig)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    xs_data: list[np.ndarray] = []
    cs_data: list[np.ndarray] = []

    comp_gen = CompositeCandidateGenerator(enable_kinodynamic=True, enable_optimizer=False)
    evaluator = FeasibilityRiskEvaluator()
    selector = RuleBasedSelector()

    class _RecorderSelector:
        source = "M11-fm-collect"

        def reset(self) -> None:
            selector.reset()

        def select(self, cands, evals, grounding, state, goal=None, platform=None, world=None):
            if goal is not None and platform is not None:
                cond = build_flow_condition(state, goal, platform, world)
                for tr, ev in zip(cands.candidates, evals.evaluations):
                    if ev.feasible:
                        xs_data.append(encode_trajectory_local(tr, state, config))
                        cs_data.append(cond)
            return selector.select(cands, evals, grounding, state, goal=goal, platform=platform, world=world)

    mods = default_modules(
        platform,
        sim_config,
        generator=comp_gen,
        evaluator=evaluator,
        selector=_RecorderSelector(),
        supervisor=BoundedReferenceSupervisor(),
    )
    loop = MissionLoop(mods, platform, LoopConfig(charge_compute_time=False, post_mission_s=0.0))

    for sc in scenarios:
        for ep in range(episodes_per_scenario):
            w_spd = float(rng.uniform(0.0, 9.0))
            w_dir = float(rng.uniform(0.0, 360.0))
            sc_ep = replace(sc, wind_ned=wind_from(w_spd, w_dir), gust_std_mps=float(rng.uniform(0.0, 1.2)), seed=seed + ep)
            loop.run(sc_ep, method="fm_collect")

    gen = FlowMatchingTrajectoryGenerator(config=config, seed=seed)
    if not xs_data:
        return FlowTrainResult(generator=gen, samples=0, final_loss=float("nan"))

    X1 = torch.as_tensor(np.stack(xs_data), dtype=torch.float32)
    C = torch.as_tensor(np.stack(cs_data), dtype=torch.float32)
    n_samples = len(X1)

    gen.model.train()
    opt = torch.optim.AdamW(gen.model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    final_loss = 0.0

    for _ in range(epochs):
        perm = torch.randperm(n_samples)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            x1 = X1[idx]
            cond = C[idx]
            x0 = torch.randn_like(x1)
            t = torch.rand((len(idx), 1), dtype=torch.float32)
            xt = (1.0 - t) * x0 + t * x1
            target_v = x1 - x0
            pred_v = gen.model(xt, t, cond)
            loss = loss_fn(pred_v, target_v)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gen.model.parameters(), 2.0)
            opt.step()
            epoch_loss += float(loss.item())
            n_batches += 1
        final_loss = epoch_loss / max(1, n_batches)

    gen.model.eval()
    return FlowTrainResult(generator=gen, samples=n_samples, final_loss=final_loss)
