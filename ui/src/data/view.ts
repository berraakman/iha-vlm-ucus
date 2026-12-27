import type { ClaimStatus, CommandMode, SubGoalKind } from "../types/interfaces";

export interface NE {
  n: number;
  e: number;
}

export interface MapObject extends NE {
  id: string;
  name: string;
  label: string;
  kind: "home" | "building" | "bridge" | "nofly";
  r: number;
}

export type GoalStatus = "pending" | "active" | "done" | "skipped";

export interface GoalView {
  id: string;
  kind: SubGoalKind;
  target: string;
  claim: string | null;
  status: GoalStatus;
}

export interface ClaimView {
  id: string;
  subject: string;
  region: NE;
  radius: number;
  text: string;
  conf: number;
}

export interface GroundedView {
  id: string;
  subject: string;
  status: ClaimStatus;
  conf: number;
  age: number | null;
  reason: string;
}

export interface TrajPoint extends NE {
  t: number;
  psi?: number;
}

export interface CandidateView {
  id: string;
  gen: string;
  pts: TrajPoint[];
}

export interface EvalView {
  id: string;
  feasible: boolean;
  violation: string | null;
  risk: number;
  energy: number;
  obsQ: number;
  progress: number;
  score: number | null;
}

export interface CameraView {
  id: string;
  capT: number;
  fp: NE & { R: number };
  poly: NE[];
  psi: number;
  vf: number;
  visible: string[];
  imageUrl: string | null;
}

export interface Counterfactual {
  claim: string;
  subj: string;
  status: ClaimStatus;
  alt: string;
  same: boolean;
}

export interface VlmView {
  latency: number;
  phase: string;
  modelName: string;
  unc: string[];
}

export interface LogEvent {
  t: number;
  kind: "sys" | "vlm" | "grd" | "plan" | "warn" | "ok";
  text: string;
}

export interface ViewFrame {
  t: number;
  n: number;
  e: number;
  psi: number;
  phi: number;
  V: number;
  alt: number;
  energy: number;
  windMps: number;
  world: MapObject[];
  trail: NE[];
  goals: GoalView[];
  claims: ClaimView[];
  grounded: GroundedView[];
  cands: CandidateView[];
  evals: EvalView[];
  sel: string | null;
  selectionReason: string | null;
  cf: Counterfactual | null;
  cam: CameraView | null;
  vlm: VlmView | null;
  mode: CommandMode | null;
  fallbacks: number;
  observed: number;
  chain: Record<string, string>;
  events: LogEvent[];
  done: boolean;
  timedOut: boolean;
}

export interface TestConditions {
  wind: number;
  delayMs: number;
  cloud: boolean;
  wrongClaim: boolean;
  grounding: boolean;
}

export interface RunSummaryItem {
  id: string;
  scenario: string;
  method: string;
  label: string;
}
