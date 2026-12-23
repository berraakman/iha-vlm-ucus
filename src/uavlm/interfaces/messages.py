import math
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise
from typing import Final

import numpy as np
from numpy.typing import NDArray

type Vec3 = tuple[float, float, float]
type Vec2 = tuple[float, float]

G: Final[float] = 9.81
MIN_TRAJECTORY_SAMPLES: Final[int] = 2


@dataclass(frozen=True, slots=True)
class Header:
    msg_id: str
    source: str
    stamp: float
    parent_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PlatformLimits:
    name: str
    v_min_mps: float
    v_max_mps: float
    v_cruise_mps: float
    bank_max_rad: float
    climb_angle_max_rad: float
    descent_angle_max_rad: float
    mass_kg: float
    battery_wh: float
    cruise_power_w: float
    min_safe_altitude_m: float = 30.0
    nominal_trim_throttle: float = 0.22
    nominal_trim_pitch_rad: float = math.radians(3.0)
    motor_max_power_w: float = 1200.0
    prop_efficiency: float = 0.6
    avionics_power_w: float = 15.0

    def min_turn_radius_m(self, airspeed_mps: float) -> float:
        return airspeed_mps**2 / (G * math.tan(self.bank_max_rad))


@dataclass(frozen=True, slots=True)
class MissionCommand:
    mission_id: str
    text: str
    issued_at: float


@dataclass(frozen=True, slots=True)
class WorldObject:
    object_id: str
    name: str
    kind: str
    position_ned: Vec3
    radius_m: float = 10.0
    tags: tuple[str, ...] = ()


def _fold_key(s: str) -> str:
    return s.replace("İ", "i").replace("I", "ı").lower()


@dataclass(frozen=True, slots=True)
class WorldMap:
    map_id: str
    objects: tuple[WorldObject, ...]

    def find(self, name_or_id: str) -> WorldObject | None:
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


@dataclass(frozen=True, slots=True)
class Scenario:
    scenario_id: str
    world: WorldMap
    mission: MissionCommand
    initial_position_ned: Vec3
    initial_heading_rad: float
    initial_airspeed_mps: float
    wind_ned: Vec3 = (0.0, 0.0, 0.0)
    gust_std_mps: float = 0.0
    sensor_delay_s: float = 0.0
    mass_scale: float = 1.0
    drag_scale: float = 1.0
    duration_s: float = 300.0
    seed: int = 0


@dataclass(frozen=True, slots=True)
class ImuSample:
    accel_mps2: Vec3
    gyro_radps: Vec3


@dataclass(frozen=True, slots=True)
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


@dataclass(frozen=True, slots=True)
class CameraFrame:
    frame_id: str
    capture_time: float
    image: NDArray[np.uint8] | None
    position_ned: Vec3
    attitude_rpy: Vec3
    intrinsics: CameraIntrinsics


@dataclass(frozen=True, slots=True)
class SensorFrame:
    header: Header
    capture_time: float
    imu: ImuSample
    airspeed_mps: float
    gnss_position_ned: Vec3
    ahrs_attitude_rpy: Vec3
    camera: CameraFrame | None
    injected_delay_s: float = 0.0


@dataclass(frozen=True, slots=True)
class VehicleState:
    header: Header
    time: float
    last_measurement_time: float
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
        return self.time - self.last_measurement_time


class CommandMode(StrEnum):
    NOMINAL = "nominal"
    FALLBACK = "fallback"


@dataclass(frozen=True, slots=True)
class CoverageEvidence:
    header: Header
    frame_id: str
    capture_time: float
    footprint_ne: tuple[Vec2, ...]
    visible_object_ids: tuple[str, ...]
    visible_fraction: float = 1.0


class ClaimStatus(StrEnum):
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    UNKNOWN = "unknown"
    CONFLICT = "conflict"
    STALE = "stale"


@dataclass(frozen=True, slots=True)
class Claim:
    claim_id: str
    subject: str
    relation: str
    region_center_ne: Vec2 | None
    region_radius_m: float
    horizon_s: float
    confidence: float
    source_frame_id: str | None


class SubGoalKind(StrEnum):
    GOTO = "goto"
    OBSERVE = "observe"
    ORBIT = "orbit"
    SURVEY = "survey"
    RETURN = "return"
    LOITER = "loiter"


@dataclass(frozen=True, slots=True)
class SubGoal:
    goal_id: str
    kind: SubGoalKind
    target_ned: Vec3
    accept_radius_m: float = 40.0
    min_duration_s: float = 0.0
    view_heading_rad: float | None = None
    priority: int = 0
    claim_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SemanticPlan:
    header: Header
    mission_id: str
    phase: str
    subgoals: tuple[SubGoal, ...]
    claims: tuple[Claim, ...]
    uncertainties: tuple[str, ...] = ()
    model_name: str = ""
    latency_s: float = 0.0


@dataclass(frozen=True, slots=True)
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
    region_center_ne: Vec2 | None = None
    region_radius_m: float = 0.0
    horizon_s: float = 0.0


@dataclass(frozen=True, slots=True)
class GroundingResult:
    header: Header
    claims: tuple[GroundedClaim, ...]

    def status_of(self, claim_id: str) -> ClaimStatus | None:
        return next((c.status for c in self.claims if c.claim_id == claim_id), None)


@dataclass(frozen=True, slots=True)
class Trajectory:
    traj_id: str
    generator: str
    times: tuple[float, ...]
    positions_ned: tuple[Vec3, ...]
    airspeeds_mps: tuple[float, ...]
    parent_traj_id: str | None = None

    def __post_init__(self) -> None:
        n = len(self.times)
        if (
            n < MIN_TRAJECTORY_SAMPLES
            or len(self.positions_ned) != n
            or len(self.airspeeds_mps) != n
        ):
            msg = "Trajectory needs >= 2 samples with equal-length fields"
            raise ValueError(msg)
        if any(t1 <= t0 for t0, t1 in pairwise(self.times)):
            msg = "Trajectory times must be strictly increasing"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class CandidateSet:
    header: Header
    goal_id: str
    candidates: tuple[Trajectory, ...]


@dataclass(frozen=True, slots=True)
class CandidateEvaluation:
    traj_id: str
    feasible: bool
    first_violation: str | None
    risk: float
    energy_wh: float
    observation_quality: float
    tracking_effort: float
    extra: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True, slots=True)
class EvaluationSet:
    header: Header
    evaluations: tuple[CandidateEvaluation, ...]

    def of(self, traj_id: str) -> CandidateEvaluation | None:
        return next((e for e in self.evaluations if e.traj_id == traj_id), None)


@dataclass(frozen=True, slots=True)
class Selection:
    header: Header
    selected_traj_id: str | None
    scores: tuple[tuple[str, float], ...]
    policy: str
    reason: str


@dataclass(frozen=True, slots=True)
class Reference:
    header: Header
    ref_id: str
    trajectory: Trajectory | None
    accepted: bool
    first_violation: str | None = None
    fallback_requested: bool = False


@dataclass(frozen=True, slots=True)
class ControlCommand:
    roll_rad: float
    pitch_rad: float
    throttle: float


@dataclass(frozen=True, slots=True)
class ControlSequence:
    header: Header
    ref_id: str
    start_time: float
    dt: float
    commands: tuple[ControlCommand, ...]
    solver_status: str
    solve_time_s: float
    valid_until: float

    def command_at(self, t: float) -> ControlCommand:
        if not self.commands:
            msg = "ControlSequence has no commands"
            raise ValueError(msg)
        if not math.isfinite(self.dt) or self.dt <= 0.0:
            msg = f"ControlSequence.dt must be finite and > 0, got {self.dt}"
            raise ValueError(msg)
        idx = int(max(0.0, t - self.start_time) / self.dt)
        return self.commands[min(idx, len(self.commands) - 1)]


@dataclass(frozen=True, slots=True)
class AuthorizedCommand:
    header: Header
    command: ControlCommand
    mode: CommandMode
    source_seq_id: str | None
    reason: str
