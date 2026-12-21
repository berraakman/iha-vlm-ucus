/**
 * Fake end-to-end pipeline so the screen can be designed before the real modules exist.
 * It imitates: VLM (keyword parsing), coverage, 5-state grounding, candidate generation,
 * CVaR-style evaluation, selection, tracking, CommandGate fallback and a kinematic plant.
 * Replace with a trace.jsonl replay / WebSocket source (docs/UI.md). Nothing here is the real algorithm.
 */
import type { ClaimStatus, CommandMode } from "../types/interfaces";
import { D2R, G, STATUS, WORLD, dist, obj } from "./world";
import type {
  CameraView, CandidateView, ClaimView, Counterfactual, EvalView, GoalView, GroundedView,
  LogEvent, NE, TestConditions, TrajPoint, ViewFrame, VlmView,
} from "./view";

const P = { vc: 18, bankMax: 35 * D2R, power: 120, hfov: 77 * D2R, deadlineMs: 50 };
const CAND_SPECS = [
  { off: -260, frac: 0.8 }, { off: -130, frac: 0.85 }, { off: 0, frac: 0.85 },
  { off: 130, frac: 0.85 }, { off: 260, frac: 0.8 }, { off: 0, frac: 1.35 },
];
const GEN = ["dubins3d", "dubins3d", "dubins3d", "rrt_star", "rrt_star", "opt"];
const CONF_SCALE: Record<ClaimStatus, number> = { supported: 1, contradicted: 0.06, unknown: 0.43, conflict: 0.49, stale: 0.3 };
const STALE_AFTER_S = 0.8;
const OBSERVE_GIVE_UP_S = 40; // skip an observe goal after this long near the target without a clear view
const NEAR_TARGET_M = 200;
const MAX_FLIGHT_S = 400;

type Spec = (typeof CAND_SPECS)[number];
interface Pose extends NE { psi: number; alt: number; t: number }
interface Candidate extends CandidateView { spec: Spec; banks: number[] }

const clamp = (x: number, a: number, b: number): number => Math.max(a, Math.min(b, x));
const wrap = (a: number): number => ((((a + Math.PI) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)) - Math.PI;
export const shortName = (id: string): string => obj(id).label.split(" ·")[0];

function footprint(p: { n: number; e: number; psi: number; alt: number }): NE & { R: number } {
  return { n: p.n + 50 * Math.cos(p.psi), e: p.e + 50 * Math.sin(p.psi), R: p.alt * Math.tan(P.hfov / 2) };
}

export class MockSim {
  private seed = 7;
  private ids = 0;
  private t = 0;
  private n = -90;
  private e = -70;
  private psi = 35 * D2R;
  private phi = 0;
  private readonly V = 18;
  private readonly alt = 100;
  private energy = 0;
  private trail: NE[] = [];
  private hist: Pose[] = [];
  private goals: GoalView[] = [];
  private claims: ClaimView[] = [];
  private grounded: GroundedView[] = [];
  private prevStatus: Record<string, ClaimStatus> = {};
  private lastSeen: Record<string, number> = {};
  private observed = 0;
  private cands: Candidate[] = [];
  private evals: EvalView[] = [];
  private sel: string | null = null;
  private cf: Counterfactual | null = null;
  private cam: CameraView | null = null;
  private vlm: VlmView | null = null;
  private mode: CommandMode | null = null;
  private fallbacks = 0;
  private lastCam = -9;
  private lastSem = -9;
  private lastPlan = -9;
  private lastSnap = -9;
  private goalKey: string | null = null;
  private nearTargetS = 0;
  private chain: Record<string, string> = {};
  private unknownMission = false;
  events: LogEvent[] = [];
  snaps: ViewFrame[] = [];
  done = false;
  timedOut = false;

  private readonly mission: string;
  private cond: TestConditions;

  constructor(mission: string, cond: TestConditions) {
    this.mission = mission;
    this.cond = cond;
    this.parseMission();
    this.log("sys", "Simülasyon başladı · senaryo: demo · harita: 4 nesne");
    this.log("sys", `Görev: “${mission}”`);
  }

  setConditions(cond: TestConditions): void {
    this.cond = cond;
    this.lastSem = -9;
    this.lastPlan = -9;
  }

  log(kind: LogEvent["kind"], text: string): void {
    this.events.push({ t: this.t, kind, text });
  }

  private rnd(): number {
    this.seed = (this.seed * 16807) % 2147483647;
    return (this.seed - 1) / 2147483646;
  }

  private nid(p: string): string {
    this.ids += 1;
    return `${p}-${String(this.ids).padStart(4, "0")}`;
  }

  private pose(): Pose {
    return { n: this.n, e: this.e, psi: this.psi, alt: this.alt, t: this.t };
  }

  // ---------------------------------------------------------------- VLM stand-in
  private parseMission(): void {
    const txt = this.mission.toLocaleLowerCase("tr");
    const found = WORLD.filter((o) => o.kind !== "home" && o.kind !== "nofly" && txt.includes(o.name))
      .sort((a, b) => txt.indexOf(a.name) - txt.indexOf(b.name));
    this.goals = found.map((o, i) => ({
      id: `g${i}`, kind: o.kind === "building" ? "observe" : "goto", target: o.id, claim: `c${i}`, status: "pending",
    }));
    if (/dön|iniş|eve|return/.test(txt)) this.goals.push({ id: `g${this.goals.length}`, kind: "return", target: "home", claim: null, status: "pending" });
    if (this.goals.length) this.goals[0].status = "active";
    this.unknownMission = found.length === 0;
  }

  private dirWord(o: NE): string {
    const b = wrap(Math.atan2(o.e - this.e, o.n - this.n) - this.psi);
    const a = Math.abs(b) / D2R;
    if (a < 35) return "önde";
    if (a > 145) return "arkada";
    return b > 0 ? "sağda" : "solda";
  }

  private runVLM(): void {
    const latency = 0.55 + this.rnd() * 0.4;
    this.claims = this.goals.filter((g) => g.claim).map((g, i) => {
      const o = obj(g.target);
      const shifted = this.cond.wrongClaim && i === 0;
      const region = shifted ? { n: o.n - 230, e: o.e + 190 } : { n: o.n, e: o.e };
      return {
        id: g.claim as string, subject: o.id, region, radius: o.r + 40,
        text: `${shortName(o.id)} ${shifted ? "doğuda, yolun sağında" : this.dirWord(o)} · ~${Math.round(dist(this.pose(), region))} m`,
        conf: +(0.68 + this.rnd() * 0.12).toFixed(2),
      };
    });
    const active = this.goals.find((g) => g.status === "active");
    const phase = !active ? "tamamlandı" : active.kind === "observe" ? (this.observed > 0 ? "gözlem" : "hedefe geçiş") : active.kind === "return" ? "dönüş" : "geçiş";
    const unc: string[] = [];
    if (this.unknownMission) unc.push("görev metninde haritada bilinen bir hedef yok");
    if (this.cond.cloud) unc.push("depo çevresinde bulut: görüş kısıtlı olabilir");
    if (this.cond.wrongClaim) unc.push("depo konum tahmini tek kareye dayanıyor");
    const changed = this.vlm === null || this.vlm.phase !== phase;
    this.vlm = { latency, phase, unc };
    this.chain.plan = this.nid("plan");
    if (changed) this.log("vlm", `VLM (Qwen 3.5) ${Math.round(latency * 1000)} ms · aşama: ${phase} · ${this.claims.length} iddia`);
  }

  // ---------------------------------------------------------------- coverage + grounding stand-in
  private visFrac(fp: NE): number {
    if (!this.cond.cloud) return 1;
    const d = dist(fp, obj("depot"));
    return d < 170 ? 0.2 : d < 260 ? 0.55 : 1;
  }

  private capture(est: Pose): void {
    const fp = footprint(est);
    const vf = this.visFrac(fp);
    const visible = WORLD.filter((o) => dist(o, fp) <= fp.R + o.r * 0.5).map((o) => o.id);
    this.cam = { id: this.nid("cam"), capT: Math.max(0, this.t - this.cond.delayMs / 1000), fp, psi: est.psi, vf, visible };
    if (vf >= 0.35) for (const id of visible) this.lastSeen[id] = this.t;
    this.chain.cam = this.cam.id;
  }

  private ground(): void {
    const cov = this.cam;
    this.grounded = this.claims.map((c) => {
      const o = obj(c.subject);
      const age = cov ? this.t - cov.capT : Infinity;
      const vis = !!cov && cov.visible.includes(o.id);
      let status: ClaimStatus;
      let reason: string;
      if (!cov) { status = "unknown"; reason = "kamera verisi yok"; }
      else if (age > STALE_AFTER_S) { status = "stale"; reason = `kanıt yaşı ${age.toFixed(2)} s > ${STALE_AFTER_S} s`; }
      else if (vis && cov.vf < 0.35) { status = "unknown"; reason = `bulut: görünür oran ${cov.vf.toFixed(2)}`; }
      else if (vis && cov.vf < 0.7) { status = "conflict"; reason = "kısmi görüş: kamera zayıf, harita destekliyor"; }
      else if (vis) {
        const d = dist(c.region, o);
        if (d <= c.radius) { status = "supported"; reason = "kamera + harita tutarlı"; }
        else { status = "contradicted"; reason = `nesne iddia edilen yerden ${Math.round(d)} m uzakta görüldü`; }
      } else if (this.lastSeen[o.id] !== undefined) { status = "stale"; reason = `kadraj dışında · son görülme ${(this.t - this.lastSeen[o.id]).toFixed(0)} s önce`; }
      else { status = "unknown"; reason = "henüz kadraja girmedi"; }
      const prev = this.prevStatus[c.id];
      if (prev && prev !== status) this.log("grd", `İddia ${c.id} (${shortName(o.id)}): ${STATUS[prev].tr} → ${STATUS[status].tr} · ${reason}`);
      return { id: c.id, subject: o.id, status, conf: +(c.conf * CONF_SCALE[status]).toFixed(2), age: Number.isFinite(age) ? age : null, reason };
    });
    this.prevStatus = Object.fromEntries(this.grounded.map((g) => [g.id, g.status]));
    this.chain.grd = this.nid("grd");
  }

  private goalTarget(g: GoalView): NE {
    const o = obj(g.target);
    const claim = this.claims.find((c) => c.id === g.claim);
    // without grounding (baseline B2) the planner trusts the VLM's region blindly
    if (claim && !this.cond.grounding) return { ...claim.region };
    return { n: o.n, e: o.e };
  }

  // ---------------------------------------------------------------- planning stand-in (Recep's slots)
  private wind(): NE {
    return { n: 0, e: this.cond.wind };
  }

  private rollout(st: Pose, tgt: NE, spec: Spec, wind: NE, horizon = 26, dt = 0.5): { pts: TrajPoint[]; banks: number[] } {
    let { n, e, psi } = st;
    const dn = tgt.n - n, de = tgt.e - e, L = Math.hypot(dn, de) || 1;
    const via = spec.off === 0 || L < 160 ? null : { n: n + dn / 2 - (de / L) * spec.off, e: e + de / 2 + (dn / L) * spec.off };
    let useVia = via !== null;
    const pts: TrajPoint[] = [{ n, e, t: 0 }];
    const banks: number[] = [];
    for (let k = 1; k <= horizon / dt; k++) {
      const aim = useVia && via ? via : tgt;
      if (useVia && Math.hypot(aim.n - n, aim.e - e) < 70) useVia = false;
      const err = wrap(Math.atan2(aim.e - e, aim.n - n) - psi);
      const phi = clamp(1.6 * err, -spec.frac * P.bankMax, spec.frac * P.bankMax);
      psi += ((G * Math.tan(phi)) / P.vc) * dt;
      n += P.vc * Math.cos(psi) * dt + wind.n * dt;
      e += P.vc * Math.sin(psi) * dt + wind.e * dt;
      pts.push({ n, e, t: k * dt, psi });
      banks.push(phi);
    }
    return { pts, banks };
  }

  private evaluate(c: Candidate, g: GoalView, tgt: NE, est: Pose): Omit<EvalView, "id" | "score"> & { scoreCf?: number } {
    const tower = obj("tower");
    let violation: string | null = null;
    const bi = c.banks.findIndex((b) => Math.abs(b) > P.bankMax * 1.02);
    if (bi >= 0) violation = `yatış sınırı (${Math.round(Math.abs(c.banks[bi]) / D2R)}° > 35°) @t=+${c.pts[bi + 1].t.toFixed(1)} s`;
    const ti = c.pts.findIndex((p) => dist(p, tower) < tower.r);
    if (!violation && ti >= 0) violation = `yasak bölge (kule) @t=+${c.pts[ti].t.toFixed(1)} s`;
    // CVaR-like: mean of the 2 worst of 8 gust-perturbed rollouts
    const w = this.wind();
    const samples: number[] = [];
    for (let s = 0; s < 8; s++) {
      const gw = { n: w.n + 3 * Math.cos(s * 0.785), e: w.e + 3 * Math.sin(s * 0.785) };
      const r = this.rollout(est, tgt, c.spec, gw);
      const clr = Math.min(...r.pts.map((p) => dist(p, tower))) - tower.r;
      samples.push(Math.exp(-Math.max(clr, 0) / 70));
    }
    samples.sort((a, b) => b - a);
    const risk = (samples[0] + samples[1]) / 2;
    const meanBank = c.banks.reduce((a, b) => a + Math.abs(b), 0) / c.banks.length;
    const energy = (P.power * 26) / 3600 / Math.cos(meanBank);
    let obsQ: number;
    if (g.kind === "observe") {
      const o = obj(g.target);
      const R = footprint({ ...est, alt: this.alt }).R;
      obsQ = c.pts.filter((p) => p.psi !== undefined && dist(o, footprint({ n: p.n, e: p.e, psi: p.psi, alt: this.alt })) <= R).length * 0.5;
    } else {
      obsQ = clamp(6 - Math.min(...c.pts.map((p) => dist(p, tgt))) / 50, 0, 6);
    }
    const progress = (dist(c.pts[0], tgt) - dist(c.pts[c.pts.length - 1], tgt)) / 100;
    return { feasible: violation === null, violation, risk, energy, obsQ, progress };
  }

  private static score(ev: Omit<EvalView, "id" | "score">, wObs: number, effort: number): number {
    return wObs * ev.obsQ + 1.2 * ev.progress - 4 * ev.risk - 0.6 * ev.energy - 1.5 * effort;
  }

  private plan(): void {
    const g = this.goals.find((x) => x.status === "active");
    if (!g) return;
    const est = this.estimate();
    const tgt = this.goalTarget(g);
    const w = this.wind();
    this.cands = CAND_SPECS.map((spec, i) => ({ id: `c${i}`, gen: GEN[i], spec, ...this.rollout(est, tgt, spec, w) }));
    const gr = this.grounded.find((x) => x.id === g.claim);
    const wObs = 0.5 + 0.5 * (gr ? gr.conf : 0.5);
    const scoreCf: Record<string, number> = {};
    this.evals = this.cands.map((c) => {
      const ev = this.evaluate(c, g, tgt, est);
      const effort = c.banks.reduce((a, b) => a + Math.abs(b), 0) / c.banks.length;
      if (ev.feasible) scoreCf[c.id] = MockSim.score(ev, 0.75, effort);
      return { id: c.id, ...ev, score: ev.feasible ? MockSim.score(ev, wObs, effort) : null };
    });
    const feas = this.evals.filter((e) => e.feasible);
    const prevSel = this.sel;
    if (!feas.length) {
      this.sel = null;
      this.cf = null;
      this.log("warn", "Uygun aday yok → komut kapısı beklemeye geçecek");
    } else {
      const best = feas.reduce((a, b) => ((b.score ?? -1e9) > (a.score ?? -1e9) ? b : a));
      const bestCf = feas.reduce((a, b) => (scoreCf[b.id] > scoreCf[a.id] ? b : a));
      this.sel = best.id;
      this.cf = gr ? { claim: gr.id, subj: shortName(g.target), status: gr.status, alt: bestCf.id, same: bestCf.id === best.id } : null;
    }
    this.chain.evals = this.nid("evals");
    this.chain.sel = this.nid("sel");
    this.chain.ref = this.nid("ref");
    const rej = this.evals.filter((e) => !e.feasible);
    if (this.sel !== prevSel || this.goalKey !== g.id) {
      const why = rej.length ? ": " + rej.map((r) => `${r.id} ${(r.violation ?? "").split(" @")[0]}`).join(", ") : "";
      this.log("plan", `Seçim: ${this.sel ?? "yok"} (${this.cands.length} aday, ${rej.length} elendi${why})`);
      this.goalKey = g.id;
    }
  }

  // ---------------------------------------------------------------- estimation, control, gate, plant
  private estimate(): Pose {
    const tt = this.t - this.cond.delayMs / 1000;
    for (let i = this.hist.length - 1; i >= 0; i--) if (this.hist[i].t <= tt) return this.hist[i];
    return this.hist[0] ?? this.pose();
  }

  private control(dt: number): void {
    const sel = this.cands.find((c) => c.id === this.sel);
    const est = this.estimate();
    const ms = 8 + this.rnd() * 9 + (this.cond.delayMs >= 350 && this.rnd() < 0.08 ? 30 + this.rnd() * 25 : 0);
    let mode: CommandMode = "nominal";
    let reason = "ok";
    if (!sel) { mode = "fallback"; reason = "referans yok"; }
    else if (ms > P.deadlineMs) { mode = "fallback"; reason = `geç çözüm ${ms.toFixed(0)} ms > ${P.deadlineMs} ms`; }
    let cmd: number;
    if (mode === "nominal" && sel) {
      let ni = 0, nd = Infinity;
      sel.pts.forEach((p, i) => { const d = dist(p, est); if (d < nd) { nd = d; ni = i; } });
      const aim = sel.pts[Math.min(ni + 6, sel.pts.length - 1)];
      cmd = clamp(1.5 * wrap(Math.atan2(aim.e - est.e, aim.n - est.n) - est.psi), -P.bankMax, P.bankMax);
    } else {
      cmd = 0.35; // loiter
      this.fallbacks += 1;
      if (this.mode !== "fallback") this.log("warn", `Komut kapısı: bekleme (loiter) · ${reason}`);
    }
    this.mode = mode;
    this.chain.seq = this.nid("seq");
    this.chain.cmd = this.nid("cmd");
    const w = this.wind();
    const gust = { n: (this.rnd() - 0.5) * 1.2, e: (this.rnd() - 0.5) * 1.2 };
    this.phi += (cmd - this.phi) * Math.min(1, dt / 0.4);
    this.psi += ((G * Math.tan(this.phi)) / this.V) * dt;
    this.n += (this.V * Math.cos(this.psi) + w.n + gust.n) * dt;
    this.e += (this.V * Math.sin(this.psi) + w.e + gust.e) * dt;
    this.energy += (P.power * dt) / 3600 / Math.cos(this.phi);
  }

  private checkGoals(): void {
    const g = this.goals.find((x) => x.status === "active");
    if (!g) return;
    const o = obj(g.target);
    let reached: boolean;
    if (g.kind === "observe") {
      const fp = footprint(this.pose());
      if (dist(o, fp) <= fp.R && this.visFrac(fp) >= 0.35) this.observed += 0.1;
      reached = this.observed >= 4;
    } else reached = dist(this.pose(), o) < 45;
    if (dist(this.pose(), o) < NEAR_TARGET_M) this.nearTargetS += 0.1;
    const giveUp = !reached && g.kind === "observe" && this.nearTargetS > OBSERVE_GIVE_UP_S;
    if (!reached && !giveUp) return;
    if (reached) {
      g.status = "done";
      this.log("ok", `Alt hedef ${g.id} tamamlandı (${g.kind === "observe" ? "4 s gözlem" : "hedefe ulaşıldı"})`);
    } else {
      g.status = "skipped";
      this.log("warn", `Alt hedef ${g.id} atlandı: ${shortName(g.target)} yakınında ${OBSERVE_GIVE_UP_S} s dönüldü, net görülemedi`);
    }
    this.observed = 0;
    this.nearTargetS = 0;
    const next = this.goals.find((x) => x.status === "pending");
    if (next) { next.status = "active"; this.lastPlan = -9; this.lastSem = -9; }
    else { this.done = true; this.log("ok", `Görev bitti · ${this.t.toFixed(1)} s · ${this.energy.toFixed(1)} Wh · bekleme ${this.fallbacks} adım`); }
  }

  /** Advance 0.1 s of sim time. Rates: camera 2 Hz, VLM + grounding 1 Hz, planning 1 Hz, control 10 Hz. */
  step(dt = 0.1): void {
    if (this.done) return;
    this.hist.push({ t: this.t, n: this.n, e: this.e, psi: this.psi, alt: this.alt });
    if (this.hist.length > 80) this.hist.shift();
    if (this.t - this.lastCam >= 0.5 - 1e-9) { this.capture(this.estimate()); this.lastCam = this.t; }
    if (this.t - this.lastSem >= 1 - 1e-9) { this.runVLM(); this.ground(); this.lastSem = this.t; }
    if (this.t - this.lastPlan >= 1 - 1e-9) { this.plan(); this.lastPlan = this.t; }
    this.control(dt);
    this.checkGoals();
    this.t += dt;
    if (Math.round(this.t * 10) % 2 === 0) this.trail.push({ n: this.n, e: this.e });
    if (this.t - this.lastSnap >= 0.5) { this.snaps.push(this.frame()); this.lastSnap = this.t; }
    if (this.t > MAX_FLIGHT_S && !this.done) { this.done = true; this.timedOut = true; this.log("warn", `Süre doldu (${MAX_FLIGHT_S} s)`); }
  }

  frame(): ViewFrame {
    return {
      t: this.t, n: this.n, e: this.e, psi: this.psi, phi: this.phi, V: this.V, alt: this.alt, energy: this.energy,
      trail: this.trail.slice(), goals: this.goals.map((g) => ({ ...g })), claims: this.claims, grounded: this.grounded,
      cands: this.cands, evals: this.evals, sel: this.sel, cf: this.cf, cam: this.cam, vlm: this.vlm, mode: this.mode,
      fallbacks: this.fallbacks, observed: this.observed, chain: { ...this.chain }, events: this.events.slice(), done: this.done, timedOut: this.timedOut,
    };
  }
}
