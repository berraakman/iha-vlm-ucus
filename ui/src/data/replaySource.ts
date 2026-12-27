import type {
  AuthorizedCommand,
  CandidateSet,
  CoverageEvidence,
  EvaluationSet,
  GroundingResult,
  Scenario,
  Selection,
  SemanticPlan,
  SensorFrame,
  SubGoal,
  VehicleState,
  WorldObject,
} from "../types/interfaces";
import type {
  CameraView,
  CandidateView,
  ClaimView,
  EvalView,
  GoalStatus,
  GoalView,
  GroundedView,
  LogEvent,
  MapObject,
  NE,
  RunSummaryItem,
  TestConditions,
  ViewFrame,
  VlmView,
} from "./view";
import { DEFAULT_WORLD, objLabel } from "./world";

export interface ReplaySession {
  runId: string;
  scenarioId: string;
  method: string;
  mission: string;
  windMps: number;
  delayMs: number;
  cloud: boolean;
  world: MapObject[];
  frames: ViewFrame[];
}

interface TraceRow {
  type: string;
  msg: Record<string, unknown>;
}

interface TruthRow {
  t: number;
  energy_wh?: number;
}

interface TrackerJson {
  goals?: Record<string, { status?: string; finished_at?: number | null }>;
}

function toMapObject(o: WorldObject): MapObject {
  const isNoFly = o.tags.includes("no_fly");
  const kind: MapObject["kind"] = isNoFly
    ? "nofly"
    : o.kind === "home" || o.kind === "bridge"
      ? o.kind
      : "building";
  const cap = o.name ? o.name.charAt(0).toUpperCase() + o.name.slice(1) : o.object_id;
  return {
    id: o.object_id,
    name: o.name,
    label: isNoFly ? `${cap} (yasak)` : cap,
    kind,
    n: o.position_ned[0],
    e: o.position_ned[1],
    r: o.radius_m,
  };
}

function nearestObjectId(world: MapObject[], n: number, e: number): string {
  let best = world[0]?.id ?? "home";
  let bestD = Infinity;
  for (const o of world) {
    const d = Math.hypot(o.n - n, o.e - e);
    if (d < bestD) {
      bestD = d;
      best = o.id;
    }
  }
  return best;
}

function interpolateEnergy(truth: TruthRow[], t: number): number | null {
  if (!truth.length) return null;
  let lo = 0;
  let hi = truth.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (truth[mid].t < t) lo = mid + 1;
    else hi = mid;
  }
  return truth[lo].energy_wh ?? null;
}

export function parseRealTrace(
  traceText: string,
  opts: {
    truthText?: string;
    trackerText?: string;
    cameraBaseUrl?: string | null;
    runId?: string;
    method?: string;
  } = {},
): ReplaySession {
  const truth: TruthRow[] = (opts.truthText ?? "")
    .split("\n")
    .filter(Boolean)
    .map((line) => JSON.parse(line) as TruthRow);

  let tracker: TrackerJson | null = null;
  if (opts.trackerText) {
    try {
      tracker = JSON.parse(opts.trackerText) as TrackerJson;
    } catch {
      tracker = null;
    }
  }

  let world: MapObject[] = DEFAULT_WORLD;
  let scenarioId = "depo_gozlem";
  let mission = "Görev kaydı";
  let windMps = 0;
  let delayMs = 0;
  let cloud = false;
  const method = opts.method ?? "OURS-nmpc";
  const runId = opts.runId ?? "trace";

  let goals: GoalView[] = [];
  let activeGoalId: string | null = null;
  const completedGoalIds = new Set<string>();
  let claims: ClaimView[] = [];
  let grounded: GroundedView[] = [];
  let cands: CandidateView[] = [];
  let evals: EvalView[] = [];
  let sel: string | null = null;
  let selectionReason: string | null = null;
  let vlm: VlmView | null = null;
  let cam: CameraView | null = null;
  let lastCamUrl: string | null = null;
  let lastCamId = "";
  let mode: ViewFrame["mode"] = null;
  let fallbacks = 0;
  let energyFallback = 0;
  let lastT = 0;
  let observed = 0;

  const trail: NE[] = [];
  const events: LogEvent[] = [];
  const chain: Record<string, string> = {};
  const frames: ViewFrame[] = [];

  const pushEvent = (t: number, kind: LogEvent["kind"], text: string) => {
    events.push({ t, kind, text });
  };

  for (const line of traceText.split("\n")) {
    if (!line.trim()) continue;
    let row: TraceRow;
    try {
      row = JSON.parse(line) as TraceRow;
    } catch {
      continue;
    }
    const { type, msg } = row;

    if (type === "Scenario") {
      const sc = msg as unknown as Scenario;
      scenarioId = sc.scenario_id ?? scenarioId;
      mission = sc.mission?.text ?? mission;
      if (sc.world?.objects?.length) {
        world = sc.world.objects.map(toMapObject);
      }
      if (sc.wind_ned) {
        windMps = Math.round(Math.hypot(sc.wind_ned[0], sc.wind_ned[1]) * 10) / 10;
      }
      delayMs = Math.round((sc.sensor_delay_s ?? 0) * 1000);
      cloud = Boolean((msg as { cloud_cover?: number }).cloud_cover);
      pushEvent(0, "sys", `Gerçek 6DOF kayıt yüklendi (${scenarioId}, ${method})`);
      pushEvent(0, "sys", `Görev: "${mission}"`);
      continue;
    }

    if (type === "SensorFrame") {
      const sf = msg as unknown as SensorFrame;
      if (sf.camera?.frame_id) {
        lastCamId = sf.camera.frame_id;
        chain.cam = sf.camera.frame_id;
        if (opts.cameraBaseUrl) {
          lastCamUrl = `${opts.cameraBaseUrl}/${sf.camera.frame_id}.png`;
        }
        const prevCam = cam as CameraView | null;
        if (prevCam !== null) {
          cam = { ...prevCam, id: lastCamId, imageUrl: lastCamUrl };
        } else {
          cam = {
            id: lastCamId,
            capT: sf.camera.capture_time,
            fp: { n: sf.camera.position_ned[0], e: sf.camera.position_ned[1], R: 70 },
            poly: [],
            psi: sf.camera.attitude_rpy[2],
            vf: 1,
            visible: [],
            imageUrl: lastCamUrl,
          };
        }
      }
      continue;
    }

    if (type === "CoverageEvidence") {
      const cov = msg as unknown as CoverageEvidence;
      const poly: NE[] = (cov.footprint_ne ?? []).map(([n, e]) => ({ n, e }));
      let cn = 0;
      let ce = 0;
      let rad = 70;
      if (poly.length) {
        for (const p of poly) {
          cn += p.n;
          ce += p.e;
        }
        cn /= poly.length;
        ce /= poly.length;
        rad = Math.max(
          25,
          ...poly.map((p) => Math.hypot(p.n - cn, p.e - ce)),
        );
      }
      cam = {
        id: cov.frame_id || lastCamId,
        capT: cov.capture_time,
        fp: { n: cn, e: ce, R: rad },
        poly,
        psi: cam?.psi ?? 0,
        vf: cov.visible_fraction ?? 1,
        visible: cov.visible_object_ids ?? [],
        imageUrl: lastCamUrl,
      };
      continue;
    }

    if (type === "SemanticPlan") {
      const sp = msg as unknown as SemanticPlan;
      chain.plan = sp.header.msg_id;
      vlm = {
        latency: sp.latency_s ?? 0,
        phase: sp.phase ?? "transit",
        modelName: sp.model_name || "SceneInterpreter",
        unc: sp.uncertainties ?? [],
      };
      if (sp.subgoals?.length) {
        goals = sp.subgoals.map((g) => {
          const target = nearestObjectId(world, g.target_ned[0], g.target_ned[1]);
          let status: GoalStatus = "pending";
          if (completedGoalIds.has(g.goal_id)) status = "done";
          else if (activeGoalId === g.goal_id) status = "active";
          return {
            id: g.goal_id,
            kind: g.kind,
            target,
            claim: g.claim_ids?.[0] ?? null,
            status,
          };
        });
      }
      claims = (sp.claims ?? []).map((c) => {
        const targetObj = world.find((o) => o.id === c.subject);
        const region: NE = c.region_center_ne
          ? { n: c.region_center_ne[0], e: c.region_center_ne[1] }
          : { n: targetObj?.n ?? 0, e: targetObj?.e ?? 0 };
        const name = objLabel(world, c.subject);
        return {
          id: c.claim_id,
          subject: c.subject,
          region,
          radius: c.region_radius_m || 25,
          text: `${name}: ${c.relation}`,
          conf: c.confidence ?? 0.5,
        };
      });
      if (events.length < 400 && sp.header.stamp < 1.5) {
        pushEvent(
          sp.header.stamp,
          "vlm",
          `Plan üretildi (${vlm.modelName}, ${goals.length} alt hedef)`,
        );
      }
      continue;
    }

    if (type === "GroundingResult") {
      const gr = msg as unknown as GroundingResult;
      chain.grd = gr.header.msg_id;
      grounded = (gr.claims ?? []).map((g) => ({
        id: g.claim_id,
        subject: g.subject ?? claims.find((c) => c.id === g.claim_id)?.subject ?? g.claim_id,
        status: g.status,
        conf: g.calibrated_confidence,
        age: g.evidence_age_s,
        reason: g.reason,
      }));
      continue;
    }

    if (type === "SubGoal") {
      const sg = msg as unknown as SubGoal;
      if (activeGoalId && activeGoalId !== sg.goal_id) {
        completedGoalIds.add(activeGoalId);
        pushEvent(lastT, "ok", `Alt hedef tamamlandı: ${activeGoalId}`);
      }
      activeGoalId = sg.goal_id;
      observed = 0;
      const target = nearestObjectId(world, sg.target_ned[0], sg.target_ned[1]);
      if (!goals.some((g) => g.id === sg.goal_id)) {
        goals = [
          ...goals,
          { id: sg.goal_id, kind: sg.kind, target, claim: sg.claim_ids?.[0] ?? null, status: "active" },
        ];
      }
      goals = goals.map((g) => ({
        ...g,
        status: completedGoalIds.has(g.id)
          ? "done"
          : g.id === activeGoalId
            ? "active"
            : "pending",
      }));
      pushEvent(lastT, "sys", `Aktif hedef: ${objLabel(world, target)} (${sg.kind})`);
      continue;
    }

    if (type === "CandidateSet") {
      const cs = msg as unknown as CandidateSet;
      cands = (cs.candidates ?? []).map((tr) => {
        const stride = Math.max(1, Math.floor(tr.positions_ned.length / 45));
        const pts = [];
        for (let i = 0; i < tr.positions_ned.length; i += stride) {
          pts.push({
            n: tr.positions_ned[i][0],
            e: tr.positions_ned[i][1],
            t: tr.times[i] ?? 0,
          });
        }
        const lastIdx = tr.positions_ned.length - 1;
        if (lastIdx > 0 && lastIdx % stride !== 0) {
          pts.push({
            n: tr.positions_ned[lastIdx][0],
            e: tr.positions_ned[lastIdx][1],
            t: tr.times[lastIdx] ?? 0,
          });
        }
        return { id: tr.traj_id, gen: tr.generator, pts };
      });
      continue;
    }

    if (type === "EvaluationSet") {
      const ev = msg as unknown as EvaluationSet;
      chain.evals = ev.header.msg_id;
      evals = (ev.evaluations ?? []).map((e) => ({
        id: e.traj_id,
        feasible: e.feasible,
        violation: e.first_violation,
        risk: e.risk,
        energy: e.energy_wh,
        obsQ: e.observation_quality,
        progress: e.tracking_effort,
        score: null,
      }));
      continue;
    }

    if (type === "Selection") {
      const sl = msg as unknown as Selection;
      chain.sel = sl.header.msg_id;
      sel = sl.selected_traj_id;
      selectionReason = sl.reason || null;
      const scoreMap = new Map<string, number>(sl.scores ?? []);
      evals = evals.map((e) => ({
        ...e,
        score: scoreMap.has(e.id) ? (scoreMap.get(e.id) ?? null) : e.score,
      }));
      if (sl.header.stamp < 2.0 || frames.length % 25 === 0) {
        pushEvent(sl.header.stamp, "plan", sl.reason || `Seçilen rota: ${sl.selected_traj_id}`);
      }
      continue;
    }

    if (type === "Reference") {
      const ref = msg as { header?: { msg_id?: string } };
      if (ref.header?.msg_id) chain.ref = ref.header.msg_id;
      continue;
    }

    if (type === "AuthorizedCommand") {
      const ac = msg as unknown as AuthorizedCommand;
      chain.cmd = ac.header.msg_id;
      if (ac.source_seq_id) chain.seq = ac.source_seq_id;
      mode = ac.mode;
      if (ac.mode === "fallback") {
        fallbacks += 1;
      }
      continue;
    }

    if (type === "VehicleState") {
      const st = msg as unknown as VehicleState;
      const dt = Math.max(0, st.time - lastT);
      lastT = st.time;
      const n = st.position_ned[0];
      const e = st.position_ned[1];
      const alt = -st.position_ned[2];
      trail.push({ n, e });

      const truthEnergy = interpolateEnergy(truth, st.time);
      if (truthEnergy !== null) {
        energyFallback = truthEnergy;
      } else {
        energyFallback += (285 * dt) / 3600;
      }

      const activeGoal = goals.find((g) => g.status === "active");
      if (activeGoal && activeGoal.kind === "observe" && cam?.visible.includes(activeGoal.target)) {
        observed = Math.min(4, observed + dt);
      }

      const frameGoals = goals.map((g) => ({ ...g }));
      frames.push({
        t: st.time,
        n,
        e,
        psi: st.attitude_rpy[2],
        phi: st.attitude_rpy[0],
        V: st.airspeed_mps,
        alt,
        energy: energyFallback,
        windMps,
        world,
        trail: trail.slice(),
        goals: frameGoals,
        claims: claims.slice(),
        grounded: grounded.slice(),
        cands: cands.slice(),
        evals: evals.slice(),
        sel,
        selectionReason,
        cf: null,
        cam: cam ? { ...cam } : null,
        vlm: vlm ? { ...vlm } : null,
        mode,
        fallbacks,
        observed,
        chain: { ...chain },
        events: events.slice(-60),
        done: false,
        timedOut: false,
      });
    }
  }

  if (frames.length > 0) {
    const last = frames[frames.length - 1];
    const finalGoals = last.goals.map((g) => {
      const trStatus = tracker?.goals?.[g.id]?.status;
      const status: GoalStatus =
        trStatus === "completed"
          ? "done"
          : trStatus === "skipped"
            ? "skipped"
            : g.status === "active"
              ? "done"
              : g.status;
      return { ...g, status };
    });
    frames[frames.length - 1] = {
      ...last,
      goals: finalGoals,
      done: true,
      timedOut: finalGoals.some((g) => g.status !== "done"),
    };
  }

  return {
    runId,
    scenarioId,
    method,
    mission,
    windMps,
    delayMs,
    cloud,
    world,
    frames,
  };
}

export async function loadSampleRun(): Promise<ReplaySession> {
  const [traceRes, truthRes, trackerRes] = await Promise.all([
    fetch("/sample_run/trace.jsonl"),
    fetch("/sample_run/truth.jsonl").catch(() => null),
    fetch("/sample_run/tracker.json").catch(() => null),
  ]);
  if (!traceRes.ok) {
    throw new Error(`Örnek uçuş kaydı okunamadı (${traceRes.status})`);
  }
  return parseRealTrace(await traceRes.text(), {
    truthText: truthRes?.ok ? await truthRes.text() : undefined,
    trackerText: trackerRes?.ok ? await trackerRes.text() : undefined,
    cameraBaseUrl: "/sample_run/camera",
    runId: "sample_depo_nmpc",
    method: "OURS-nmpc",
  });
}

export async function fetchBackendRuns(): Promise<RunSummaryItem[]> {
  try {
    const res = await fetch("/api/index.json");
    if (!res.ok) return [];
    const data = (await res.json()) as {
      runs?: Array<{ id: string; scenario_id?: string; method?: string }>;
    };
    return (data.runs ?? []).map((r) => ({
      id: r.id,
      scenario: r.scenario_id ?? "",
      method: r.method ?? "",
      label: `${r.scenario_id ?? r.id} (${r.method ?? "kayıt"})`,
    }));
  } catch {
    return [];
  }
}

export async function loadBackendRun(runId: string, method = "OURS-nmpc"): Promise<ReplaySession> {
  const base = `/runs/${runId}`;
  const [traceRes, truthRes, trackerRes] = await Promise.all([
    fetch(`${base}/trace.jsonl`),
    fetch(`${base}/truth.jsonl`).catch(() => null),
    fetch(`${base}/tracker.json`).catch(() => null),
  ]);
  if (!traceRes.ok) {
    throw new Error(`Kayıt okunamadı: ${runId}`);
  }
  return parseRealTrace(await traceRes.text(), {
    truthText: truthRes?.ok ? await truthRes.text() : undefined,
    trackerText: trackerRes?.ok ? await trackerRes.text() : undefined,
    cameraBaseUrl: `${base}/camera`,
    runId,
    method,
  });
}

export async function startBackendRun(
  cond: TestConditions,
  scenario = "depo_gozlem.yaml",
  method = "OURS-nmpc",
): Promise<string> {
  const res = await fetch("/api/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      scenario,
      method,
      wind_mps: cond.wind,
      sensor_delay_s: cond.delayMs / 1000,
      cloud_cover: cond.cloud ? 0.45 : 0.0,
      seed: 0,
    }),
  });
  const payload = (await res.json()) as { id?: string; error?: string };
  if (!res.ok || !payload.id) {
    throw new Error(payload.error || "Simülasyon başlatılamadı (scripts/view.py açık olmalı)");
  }
  return payload.id;
}
