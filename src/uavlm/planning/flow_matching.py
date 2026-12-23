import itertools
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Final, Self, cast, override

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from uavlm.eval.methods import default_modules
from uavlm.interfaces import (
    CandidateSet,
    EvaluationSet,
    GroundingResult,
    Header,
    PlatformLimits,
    Scenario,
    Selection,
    SubGoal,
    Trajectory,
    Vec3,
    VehicleState,
    WorldMap,
)
from uavlm.planning.dubins3d import (
    _ORBIT_KINDS,
    Dubins3DGenerator,
    _append_orbit_loop,
    _safe_orbit_radius,
)
from uavlm.planning.evaluator import FeasibilityRiskEvaluator
from uavlm.planning.kinodynamic import KinodynamicSearchGenerator
from uavlm.planning.supervisor import BoundedReferenceSupervisor
from uavlm.runtime.loop import LoopConfig, MissionLoop
from uavlm.selection.rule_based import RuleBasedSelector
from uavlm.sim.config import SimConfig, wind_from

_NORM_XY: Final[float] = 600.0
_NORM_Z: Final[float] = 150.0
_NORM_V: Final[float] = 35.0
_MIN_COURSE_SPEED_MPS: Final[float] = 5.0
_MIN_SMOOTH_PTS: Final[int] = 4
_MIN_DECODE_PTS: Final[int] = 2
_MIN_STEP_HORIZ_M: Final[float] = 1.0


@dataclass(frozen=True, slots=True)
class FlowMatchingConfig:
    num_ctrl_pts: int = 12
    horizon_s: float = 24.0
    cond_dim: int = 10
    hidden_dim: int = 128
    num_ode_steps: int = 8
    num_samples: int = 3
    noise_scale: float = 0.65


class VelocityFieldNet(nn.Module):
    def __init__(self, state_dim: int, cond_dim: int, hidden: int = 128) -> None:
        super().__init__()
        in_dim = state_dim + cond_dim + 4
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, state_dim),
        )

    @override
    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        t_emb = torch.cat(
            [
                t,
                torch.sin(math.pi * t),
                torch.cos(math.pi * t),
                torch.sin(2.0 * math.pi * t),
            ],
            dim=-1,
        )
        return cast("torch.Tensor", self.net(torch.cat([x, t_emb, cond], dim=-1)))


def _local_heading(state: VehicleState) -> float:
    vn, ve = state.velocity_ned[0], state.velocity_ned[1]
    return math.atan2(ve, vn) if math.hypot(vn, ve) > _MIN_COURSE_SPEED_MPS else state.heading_rad


def _world_to_local(n: float, e: float, alt: float, p0: Vec3, h0: float) -> Vec3:
    dn = n - p0[0]
    de = e - p0[1]
    ch, sh = math.cos(h0), math.sin(h0)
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
    world: WorldMap | None = None,
) -> NDArray[np.float32]:
    h0 = _local_heading(state)
    p0 = state.position_ned
    gx, gy, gz = _world_to_local(
        goal.target_ned[0], goal.target_ned[1], -goal.target_ned[2], p0, h0
    )

    nx_l, ny_l, nr = 2.0, 0.0, 0.0
    nfz = world.no_fly_objects() if world is not None else ()
    if nfz:
        nearest = min(
            nfz,
            key=lambda o: math.hypot(o.position_ned[0] - p0[0], o.position_ned[1] - p0[1]),
        )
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
) -> NDArray[np.float32]:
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
    vec: NDArray[np.float32],
    traj_id: str,
    state: VehicleState,
    goal: SubGoal,
    platform: PlatformLimits,
    cfg: FlowMatchingConfig,
) -> Trajectory:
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

    pts = [list(p) for p in raw_world]
    if len(pts) >= _MIN_SMOOTH_PTS:
        sm = [list(p) for p in pts]
        for i in range(1, len(pts) - 1):
            sm[i][0] = 0.5 * pts[i][0] + 0.25 * (pts[i - 1][0] + pts[i + 1][0])
            sm[i][1] = 0.5 * pts[i][1] + 0.25 * (pts[i - 1][1] + pts[i + 1][1])
            sm[i][2] = 0.5 * pts[i][2] + 0.25 * (pts[i - 1][2] + pts[i + 1][2])
        pts = sm

    if goal.kind in _ORBIT_KINDS and len(pts) >= _MIN_DECODE_PTS:
        cn, ce = goal.target_ned[0], goal.target_ned[1]
        r_orb = _safe_orbit_radius(goal, platform, v, margin=1.2)
        end = pts[-1]
        prev = pts[-2]
        if math.hypot(end[0] - cn, end[1] - ce) < max(goal.accept_radius_m * 1.4, r_orb * 1.6):
            hdg_e = math.atan2(end[1] - prev[1], end[0] - prev[0])
            cross = (end[0] - cn) * math.sin(hdg_e) - (end[1] - ce) * math.cos(hdg_e)
            orb = _append_orbit_loop(
                (end[0], end[1], hdg_e), (cn, ce), r_orb, cw=cross >= 0.0, laps=1.0, step_m=22.0
            )
            alt_g = max(-goal.target_ned[2], min_alt)
            pts.extend([on, oe, -alt_g] for on, oe, _ in orb)

    positions: list[Vec3] = [(float(pts[0][0]), float(pts[0][1]), float(min(pts[0][2], -min_alt)))]
    times: list[float] = [float(state.time)]
    for i in range(1, len(pts)):
        prev_p = positions[-1]
        horiz = math.hypot(pts[i][0] - prev_p[0], pts[i][1] - prev_p[1])
        if horiz < _MIN_STEP_HORIZ_M:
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

    if len(positions) < _MIN_DECODE_PTS:
        positions.append(
            (
                positions[0][0] + 25.0 * math.cos(h0),
                positions[0][1] + 25.0 * math.sin(h0),
                positions[0][2],
            )
        )
        times.append(float(times[0] + 25.0 / v))

    return Trajectory(
        traj_id=traj_id,
        generator="flow_matching",
        times=tuple(times),
        positions_ned=tuple(positions),
        airspeeds_mps=tuple(float(v) for _ in times),
    )


class FlowMatchingTrajectoryGenerator:
    source: Final[str] = "M08-flow-matching"

    def __init__(
        self,
        config: FlowMatchingConfig | None = None,
        model: VelocityFieldNet | None = None,
        seed: int = 0,
    ) -> None:
        self.cfg = config if config is not None else FlowMatchingConfig()
        self.state_dim = 3 * self.cfg.num_ctrl_pts
        self.model = model or VelocityFieldNet(
            self.state_dim, self.cfg.cond_dim, self.cfg.hidden_dim
        )
        self.model.eval()
        self._seed = seed
        self._ids = itertools.count(1)

    def reset(self) -> None:
        self._ids = itertools.count(1)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": asdict(self.cfg), "state_dict": self.model.state_dict()}, p)
        return p

    @classmethod
    def load(cls, path: str | Path, *, seed: int = 0) -> Self:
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
        world: WorldMap | None = None,
    ) -> CandidateSet:
        seq = next(self._ids)
        cands = self.generate_trajectories(
            state, goal, platform, world, prefix=f"fm-{goal.goal_id}-{seq}"
        )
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
        world: WorldMap | None = None,
        prefix: str = "fm",
    ) -> list[Trajectory]:
        cfg = self.cfg
        K = cfg.num_samples
        cond_np = build_flow_condition(state, goal, platform, world)
        cond = torch.as_tensor(cond_np, dtype=torch.float32).unsqueeze(0).repeat(K, 1)

        rng = np.random.default_rng(self._seed + round(state.time * 10.0))
        z0 = rng.normal(0.0, cfg.noise_scale, size=(K, self.state_dim)).astype(np.float32)
        z0[0] *= 0.15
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
        return [
            decode_trajectory_local(samples[i], f"{prefix}-s{i}", state, goal, platform, cfg)
            for i in range(K)
            if np.all(np.isfinite(samples[i]))
        ]


@dataclass(frozen=True, slots=True)
class FlowTrainResult:
    generator: FlowMatchingTrajectoryGenerator
    samples: int
    final_loss: float


class _ClassicalCollectorGenerator:
    source: Final[str] = "M09-fm-collect"

    def __init__(self) -> None:
        self._dubins = Dubins3DGenerator()
        self._kinodynamic = KinodynamicSearchGenerator()
        self._ids = itertools.count(1)

    def reset(self) -> None:
        self._ids = itertools.count(1)
        self._dubins.reset()
        self._kinodynamic.reset()

    def generate(
        self,
        state: VehicleState,
        goal: SubGoal,
        platform: PlatformLimits,
        world: WorldMap | None = None,
    ) -> CandidateSet:
        seq = next(self._ids)
        cands = self._dubins.generate_trajectories(
            state, goal, platform, world, prefix=f"d3d-{goal.goal_id}-{seq}"
        )
        cands.extend(
            self._kinodynamic.generate_trajectories(
                state, goal, platform, world, prefix=f"ha-{goal.goal_id}-{seq}"
            )
        )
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


def train_flow_matching_generator(
    scenarios: Sequence[Scenario],
    platform: PlatformLimits,
    sim_config: SimConfig,
    *,
    episodes_per_scenario: int = 3,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 2e-3,
    config: FlowMatchingConfig | None = None,
    seed: int = 0,
) -> FlowTrainResult:
    cfg = config if config is not None else FlowMatchingConfig()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    xs_data: list[NDArray[np.float32]] = []
    cs_data: list[NDArray[np.float32]] = []

    evaluator = FeasibilityRiskEvaluator()
    selector = RuleBasedSelector()

    class _RecorderSelector:
        source: Final[str] = "M11-fm-collect"

        def reset(self) -> None:
            selector.reset()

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
            if goal is not None and platform is not None:
                cond = build_flow_condition(state, goal, platform, world)
                for tr, ev in zip(candidates.candidates, evaluations.evaluations, strict=True):
                    if ev.feasible:
                        xs_data.append(encode_trajectory_local(tr, state, cfg))
                        cs_data.append(cond)
            return selector.select(
                candidates,
                evaluations,
                grounding,
                state,
                goal=goal,
                platform=platform,
                world=world,
            )

    mods = default_modules(
        platform,
        sim_config,
        generator=_ClassicalCollectorGenerator(),
        evaluator=evaluator,
        selector=_RecorderSelector(),
        supervisor=BoundedReferenceSupervisor(),
    )
    loop = MissionLoop(mods, platform, LoopConfig(charge_compute_time=False, post_mission_s=0.0))

    for sc in scenarios:
        for ep in range(episodes_per_scenario):
            w_spd = float(rng.uniform(0.0, 9.0))
            w_dir = float(rng.uniform(0.0, 360.0))
            sc_ep = replace(
                sc,
                wind_ned=wind_from(w_spd, w_dir),
                gust_std_mps=float(rng.uniform(0.0, 1.2)),
                seed=seed + ep,
            )
            loop.run(sc_ep, method="fm_collect")

    gen = FlowMatchingTrajectoryGenerator(config=cfg, seed=seed)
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
