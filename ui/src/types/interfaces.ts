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

export type CommandMode = "nominal" | "fallback";

export interface ControlCommand {
  roll_rad: number;
  pitch_rad: number;
  throttle: number;
}

export interface AuthorizedCommand {
  header: Header;
  command: ControlCommand;
  mode: CommandMode;
  source_seq_id: string | null;
  reason: string;
}
