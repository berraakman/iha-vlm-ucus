/**
 * TypeScript mirror of src/uavlm/interfaces/messages.py (the messages the UI reads).
 * Source of truth is the Python file; keep field names identical (snake_case).
 * Conventions: NED metres, radians, sim seconds. Tuples arrive as JSON arrays.
 */

export type Vec3 = [number, number, number]; // north, east, down
export type Vec2 = [number, number]; // north, east

export interface Header {
  msg_id: string;
  source: string;
  stamp: number;
  parent_ids: string[];
}

export interface PlatformLimits {
  name: string;
  v_min_mps: number;
  v_max_mps: number;
  v_cruise_mps: number;
  bank_max_rad: number;
  climb_angle_max_rad: number;
  descent_angle_max_rad: number;
  mass_kg: number;
  battery_wh: number;
  cruise_power_w: number;
  min_safe_altitude_m?: number;
  nominal_trim_throttle?: number;
  nominal_trim_pitch_rad?: number;
  motor_max_power_w?: number;
  prop_efficiency?: number;
  avionics_power_w?: number;
}

export interface WorldObject {
  object_id: string;
  name: string;
  kind: string;
  position_ned: Vec3;
  radius_m: number;
  tags: string[];
}

export interface WorldMap {
  map_id: string;
  objects: WorldObject[];
}

export interface MissionCommand {
  mission_id: string;
  text: string;
  issued_at: number;
}

export interface Scenario {
  scenario_id: string;
  world: WorldMap;
  mission: MissionCommand;
  initial_position_ned: Vec3;
  initial_heading_rad: number;
  initial_airspeed_mps: number;
  wind_ned: Vec3;
  gust_std_mps: number;
  sensor_delay_s: number;
  mass_scale: number;
  drag_scale: number;
  duration_s: number;
  seed: number;
}

export interface ImuSample {
  accel_mps2: Vec3;
  gyro_radps: Vec3;
}

export interface CameraIntrinsics {
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  width: number;
  height: number;
}

export interface CameraFrame {
  frame_id: string;
  capture_time: number;
  image: string | null;
  position_ned: Vec3;
  attitude_rpy: Vec3;
  intrinsics: CameraIntrinsics;
}

export interface SensorFrame {
  header: Header;
  capture_time: number;
  imu: ImuSample;
  airspeed_mps: number;
  gnss_position_ned: Vec3;
  ahrs_attitude_rpy: Vec3;
  camera: CameraFrame | null;
  injected_delay_s: number;
}

export interface VehicleState {
  header: Header;
  time: number;
  last_measurement_time: number;
  position_ned: Vec3;
  velocity_ned: Vec3;
  attitude_rpy: Vec3;
  airspeed_mps: number;
  wind_ned: Vec3;
  position_std_m: Vec3;
}

export interface CoverageEvidence {
  header: Header;
  frame_id: string;
  capture_time: number;
  footprint_ne: Vec2[];
  visible_object_ids: string[];
  visible_fraction: number;
}

export type ClaimStatus = "supported" | "contradicted" | "unknown" | "conflict" | "stale";
export type SubGoalKind = "goto" | "observe" | "orbit" | "survey" | "return" | "loiter";

export interface Claim {
  claim_id: string;
  subject: string;
  relation: string;
  region_center_ne: Vec2 | null;
  region_radius_m: number;
  horizon_s: number;
  confidence: number;
  source_frame_id: string | null;
}

export interface SubGoal {
  goal_id: string;
  kind: SubGoalKind;
  target_ned: Vec3;
  accept_radius_m: number;
  min_duration_s: number;
  view_heading_rad: number | null;
  priority: number;
  claim_ids: string[];
}

export interface SemanticPlan {
  header: Header;
  mission_id: string;
  phase: string;
  subgoals: SubGoal[];
  claims: Claim[];
  uncertainties: string[];
  model_name: string;
  latency_s: number;
}

export interface GroundedClaim {
  claim_id: string;
  status: ClaimStatus;
  calibrated_confidence: number;
  evidence_ids: string[];
  evidence_age_s: number;
  visible_fraction: number;
  reason: string;
  subject?: string;
  relation?: string;
  region_center_ne?: Vec2 | null;
  region_radius_m?: number;
  horizon_s?: number;
}

export interface GroundingResult {
  header: Header;
  claims: GroundedClaim[];
}

export interface Trajectory {
  traj_id: string;
  generator: string;
  times: number[];
  positions_ned: Vec3[];
  airspeeds_mps: number[];
  parent_traj_id: string | null;
}

export interface CandidateSet {
  header: Header;
  goal_id: string;
  candidates: Trajectory[];
}

export interface CandidateEvaluation {
  traj_id: string;
  feasible: boolean;
  first_violation: string | null;
  risk: number;
  energy_wh: number;
  observation_quality: number;
  tracking_effort: number;
  extra: [string, number][];
}

export interface EvaluationSet {
  header: Header;
  evaluations: CandidateEvaluation[];
}

export interface Selection {
  header: Header;
  selected_traj_id: string | null;
  scores: [string, number][];
  policy: string;
  reason: string;
}

export interface Reference {
  header: Header;
  ref_id: string;
  trajectory: Trajectory | null;
  accepted: boolean;
  first_violation: string | null;
  fallback_requested: boolean;
}

export type CommandMode = "nominal" | "fallback";

export interface ControlCommand {
  roll_rad: number;
  pitch_rad: number;
  throttle: number;
}

export interface ControlSequence {
  header: Header;
  ref_id: string;
  start_time: number;
  dt: number;
  commands: ControlCommand[];
  solver_status: string;
  solve_time_s: number;
  valid_until: number;
}

export interface AuthorizedCommand {
  header: Header;
  command: ControlCommand;
  mode: CommandMode;
  source_seq_id: string | null;
  reason: string;
}
