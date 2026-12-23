"""Shared message contracts between modules (source of truth: docs/INTERFACES.md).

Changes only on an ``interface/*`` branch with approval from all three members.
Add fields with defaults; never remove fields or change their meaning.

Conventions: local NED frame in metres (altitude = -down), angles in radians,
simulation time in seconds. Every produced message carries a ``Header`` whose
``parent_ids`` list the messages it was computed from (decision trace / XAI).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional

Vec3 = tuple[float, float, float]  # (north, east, down)
Vec2 = tuple[float, float]  # (north, east)

G = 9.81


@dataclass(frozen=True)
class Header:
    msg_id: str
    source: str  # producing module id, e.g. "M06"
    stamp: float  # sim time when produced [s]
    parent_ids: tuple[str, ...] = ()


# =========================================================================== shared setup


@dataclass(frozen=True)
class PlatformLimits:
    """Flight envelope. Values come from configs/platform.yaml (owner: Dilara)."""

    name: str
    v_min_mps: float
    v_max_mps: float
    v_cruise_mps: float
    bank_max_rad: float
    climb_angle_max_rad: float
    descent_angle_max_rad: float  # positive number
    mass_kg: float
    battery_wh: float
    cruise_power_w: float
    min_safe_altitude_m: float = 30.0
    nominal_trim_throttle: float = 0.22
    nominal_trim_pitch_rad: float = 0.05235987755982989  # 3 deg
    motor_max_power_w: float = 1200.0
    prop_efficiency: float = 0.6
    avionics_power_w: float = 15.0

    def min_turn_radius_m(self, airspeed_mps: float) -> float:
        """R_min = V^2 / (g * tan(bank_max))."""
        return airspeed_mps**2 / (G * math.tan(self.bank_max_rad))


@dataclass(frozen=True)
class MissionCommand:
    mission_id: str
    text: str
    issued_at: float


@dataclass(frozen=True)
class WorldObject:
    object_id: str
    name: str  # name used in mission text, e.g. "depo"
    kind: str  # building, bridge, home, ...
    position_ned: Vec3
    radius_m: float = 10.0
    tags: tuple[str, ...] = ()


def _fold_key(s: str) -> str:
    return s.replace("İ", "i").replace("I", "ı").lower()


@dataclass(frozen=True)
class WorldMap:
    """Prior map; an allowed policy input."""

    map_id: str
    objects: tuple[WorldObject, ...]

    def find(self, name_or_id: str) -> Optional[WorldObject]:
        key = _fold_key(name_or_id)
        key_ascii = name_or_id.lower()
        return next(
            (
                o
                for o in self.objects
                if key in (_fold_key(o.object_id), _fold_key(o.name))
                or key_ascii in (o.object_id.lower(), o.name.lower())
            ),
            None,
        )

    def no_fly_objects(self) -> tuple[WorldObject, ...]:
        return tuple(o for o in self.objects if "no_fly" in o.tags)


@dataclass(frozen=True)
class Scenario:
    """One episode definition. Loaded from configs/scenarios/*.yaml (owner: Dilara)."""

    scenario_id: str
    world: WorldMap
    mission: MissionCommand
    initial_position_ned: Vec3
    initial_heading_rad: float
    initial_airspeed_mps: float
    wind_ned: Vec3 = (0.0, 0.0, 0.0)
    gust_std_mps: float = 0.0
    sensor_delay_s: float = 0.0
    mass_scale: float = 1.0  # model uncertainty
    drag_scale: float = 1.0  # model uncertainty
    duration_s: float = 300.0
    seed: int = 0


# =========================================================================== Dilara produces


@dataclass(frozen=True)
class ImuSample:
    accel_mps2: Vec3
    gyro_radps: Vec3


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @property
    def hfov_rad(self) -> float:
        return 2.0 * math.atan(self.width / (2.0 * self.fx))


@dataclass(frozen=True)
class CameraFrame:
    frame_id: str
    capture_time: float
    image: Optional[object]  # HxWx3 uint8 array
    position_ned: Vec3
    attitude_rpy: Vec3
    intrinsics: CameraIntrinsics


@dataclass(frozen=True)
class SensorFrame:
    header: Header
    capture_time: float
    imu: ImuSample
    airspeed_mps: float
    gnss_position_ned: Vec3
    ahrs_attitude_rpy: Vec3
    camera: Optional[CameraFrame]
    injected_delay_s: float = 0.0


@dataclass(frozen=True)
class VehicleState:
    header: Header
    time: float  # time the estimate refers to
    last_measurement_time: float  # capture time of newest measurement used
    position_ned: Vec3
    velocity_ned: Vec3
    attitude_rpy: Vec3
    airspeed_mps: float
    wind_ned: Vec3 = (0.0, 0.0, 0.0)
    position_std_m: Vec3 = (0.0, 0.0, 0.0)

    @property
    def altitude_m(self) -> float:
        return -self.position_ned[2]

    @property
    def heading_rad(self) -> float:
        return self.attitude_rpy[2]

    @property
    def age_s(self) -> float:
        """Evidence age = decision time - capture time."""
        return self.time - self.last_measurement_time


class CommandMode(str, Enum):
    NOMINAL = "nominal"
    FALLBACK = "fallback"


# =========================================================================== Berra produces


@dataclass(frozen=True)
class CoverageEvidence:
    header: Header
    frame_id: str
    capture_time: float
    footprint_ne: tuple[Vec2, ...]
    visible_object_ids: tuple[str, ...]
    visible_fraction: float = 1.0


class ClaimStatus(str, Enum):
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    UNKNOWN = "unknown"
    CONFLICT = "conflict"
    STALE = "stale"


@dataclass(frozen=True)
class Claim:
    claim_id: str
    subject: str  # world object name/id
    relation: str  # e.g. "located_at", "visible", "occluded"
    region_center_ne: Optional[Vec2]
    region_radius_m: float
    horizon_s: float  # 0 = now
    confidence: float  # uncalibrated, [0, 1]
    source_frame_id: Optional[str]


class SubGoalKind(str, Enum):
    GOTO = "goto"
    OBSERVE = "observe"
    ORBIT = "orbit"
    SURVEY = "survey"
    RETURN = "return"
    LOITER = "loiter"


@dataclass(frozen=True)
class SubGoal:
    goal_id: str  # must stay the same across interpret() calls for the same mission
    kind: SubGoalKind
    target_ned: Vec3
    accept_radius_m: float = 40.0
    min_duration_s: float = 0.0
    view_heading_rad: Optional[float] = None
    priority: int = 0
    claim_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class SemanticPlan:
    header: Header
    mission_id: str
    phase: str
    subgoals: tuple[SubGoal, ...]
    claims: tuple[Claim, ...]
    uncertainties: tuple[str, ...] = ()
    model_name: str = ""
    latency_s: float = 0.0


@dataclass(frozen=True)
class GroundedClaim:
    claim_id: str
    status: ClaimStatus
    calibrated_confidence: float
    evidence_ids: tuple[str, ...]
    evidence_age_s: float
    visible_fraction: float
    reason: str
    subject: str = ""
    relation: str = ""
    region_center_ne: Optional[Vec2] = None
    region_radius_m: float = 0.0
    horizon_s: float = 0.0


@dataclass(frozen=True)
class GroundingResult:
    header: Header
    claims: tuple[GroundedClaim, ...]

    def status_of(self, claim_id: str) -> Optional[ClaimStatus]:
        return next((c.status for c in self.claims if c.claim_id == claim_id), None)


# =========================================================================== Recep produces


@dataclass(frozen=True)
class Trajectory:
    traj_id: str
    generator: str  # "dubins3d" | "rrt_star" | "opt" | "flow_matching" | "diffusion" | ...
    times: tuple[float, ...]  # absolute sim time
    positions_ned: tuple[Vec3, ...]
    airspeeds_mps: tuple[float, ...]
    parent_traj_id: Optional[str] = None  # set by M12 refinement

    def __post_init__(self) -> None:
        n = len(self.times)
        if n < 2 or len(self.positions_ned) != n or len(self.airspeeds_mps) != n:
            raise ValueError("Trajectory needs >= 2 samples with equal-length fields")
        if any(t1 <= t0 for t0, t1 in zip(self.times, self.times[1:])):
            raise ValueError("Trajectory times must be strictly increasing")


@dataclass(frozen=True)
class CandidateSet:
    header: Header
    goal_id: str
    candidates: tuple[Trajectory, ...]


@dataclass(frozen=True)
class CandidateEvaluation:
    traj_id: str
    feasible: bool
    first_violation: Optional[str]  # e.g. "bank_limit@t=12.4"
    risk: float  # lower is better
    energy_wh: float
    observation_quality: float  # higher is better
    tracking_effort: float
    extra: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class EvaluationSet:
    header: Header
    evaluations: tuple[CandidateEvaluation, ...]

    def of(self, traj_id: str) -> Optional[CandidateEvaluation]:
        return next((e for e in self.evaluations if e.traj_id == traj_id), None)


@dataclass(frozen=True)
class Selection:
    header: Header
    selected_traj_id: Optional[str]  # None = no admissible candidate
    scores: tuple[tuple[str, float], ...]
    policy: str
    reason: str


@dataclass(frozen=True)
class Reference:
    header: Header
    ref_id: str
    trajectory: Optional[Trajectory]
    accepted: bool
    first_violation: Optional[str] = None
    fallback_requested: bool = False


@dataclass(frozen=True)
class ControlCommand:
    """Setpoints for the simulator's inner-loop autopilot."""

    roll_rad: float
    pitch_rad: float
    throttle: float  # 0..1


@dataclass(frozen=True)
class ControlSequence:
    header: Header
    ref_id: str
    start_time: float
    dt: float
    commands: tuple[ControlCommand, ...]
    solver_status: str  # "ok" | "failed" | "timeout"
    solve_time_s: float
    valid_until: float

    def command_at(self, t: float) -> ControlCommand:
        if not self.commands:
            raise ValueError("ControlSequence has no commands")
        if not math.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError(f"ControlSequence.dt must be finite and > 0, got {self.dt}")
        idx = int(max(0.0, t - self.start_time) / self.dt)
        return self.commands[min(idx, len(self.commands) - 1)]


# =========================================================================== Dilara produces (gate)


@dataclass(frozen=True)
class AuthorizedCommand:
    """The only message the simulator accepts."""

    header: Header
    command: ControlCommand
    mode: CommandMode
    source_seq_id: Optional[str]
    reason: str
