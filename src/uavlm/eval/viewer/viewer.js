/* İHA-VLM results viewer. Plain JS, no build step. Reads only files under runs/ via the local server. */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const deg = (r) => (r * 180) / Math.PI;
const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(d));
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const SVGNS = "http://www.w3.org/2000/svg";

const STATUS = {
  supported: ["Doğrulandı", "#2f7d4a"],
  contradicted: ["Çelişiyor", "#b8402f"],
  unknown: ["Bilinmiyor", "#6b6f76"],
  conflict: ["Çatışmalı", "#7a5a9e"],
  stale: ["Eskimiş", "#a8661a"],
};
const KIND_TR = { observe: "gözlemle", goto: "git / üzerinden geç", return: "geri dön", survey: "tara",
  orbit: "etrafında tur at", loiter: "bekle" };
const GOAL_TR = { pending: "sırada", active: "aktif", completed: "tamamlandı", timeout: "süre doldu", skipped: "atlandı" };
const HIGHER = { success: 1, progress: 1, evidence_linked_ratio: 1 };
// tracker notes and gate reasons are English in the data files; show them in Turkish
function trNote(s) {
  return String(s ?? "")
    .replace(/^reached$/, "hedefe ulaşıldı")
    .replace(/([\d.]+) s inside radius/, "$1 s hedef çevresinde")
    .replace(/not completed by t=([\d.]+)/, "t=$1 s'ye kadar tamamlanamadı")
    .replace("all supporting claims contradicted", "dayandığı tüm iddialar çelişkili")
    .replace("removed from plan", "plandan çıkarıldı")
    .replace(/^loiter: /, "")
    .replace("no control sequence", "kontrol dizisi yok")
    .replace(/expired \(now=([\d.]+) > valid_until=([\d.]+)\)/, "çözüm geç kaldı (t=$1 > geçerlilik $2)")
    .replace(/^expired$/, "çözüm geç kaldı")
    .replace(/solver_status=(\w+)/, "çözücü durumu: $1")
    .replace(/bank_limit/, "yatış sınırı aşıldı")
    .replace(/throttle_range/, "gaz aralık dışı");
}

let INDEX = { runs: [], experiments: [] };
let R = null; // current run
let T = 0; // current time [s]
let playing = false;

/* ------------------------------------------------------------------ helpers */
async function getJSON(url) {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}
async function getText(url) {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) return null;
  return r.text();
}
function lastAt(arr, t) {
  // last element with .t <= t (arr sorted by t)
  let lo = 0, hi = arr.length - 1, ans = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid].t <= t + 1e-9) { ans = mid; lo = mid + 1; } else hi = mid - 1;
  }
  return ans < 0 ? null : arr[ans];
}
function idxAt(arr, t) {
  let lo = 0, hi = arr.length - 1, ans = 0;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid].t <= t + 1e-9) { ans = mid; lo = mid + 1; } else hi = mid - 1;
  }
  return ans;
}
function el(tag, attrs = {}, parent = null) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}
const pts = (arr) => arr.map((p) => `${p[1].toFixed(1)},${(-p[0]).toFixed(1)}`).join(" ");
function windFrom(w) {
  const sp = Math.hypot(w[0], w[1]);
  const from = (deg(Math.atan2(w[1], w[0])) + 180 + 360) % 360;
  return [sp, from];
}

/* ------------------------------------------------------------------ navigation */
function showView(name) {
  $$(".tab").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
  $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
}
$$(".tab").forEach((b) => b.addEventListener("click", () => { location.hash = b.dataset.view; }));
document.addEventListener("click", (e) => {
  const a = e.target.closest("[data-goto]");
  if (a) { e.preventDefault(); location.hash = a.dataset.goto; }
});
window.addEventListener("hashchange", route);

async function route() {
  const h = decodeURIComponent(location.hash.slice(1));
  if (h.startsWith("run=")) {
    const [id, tPart] = h.slice(4).split("&t=");
    showView("flights");
    await openRun(id);
    if (tPart !== undefined && R) seek(Number(tPart));
  }
  else if (h.startsWith("exp=")) { showView("experiments"); await openExperiment(h.slice(4)); }
  else if (h === "experiments") { showView("experiments"); if (INDEX.experiments[0]) await openExperiment(INDEX.experiments[0].id); else showExpEmpty(); }
  else if (h === "new") { showView("new"); }
  else {
    showView("flights");
    const first = INDEX.runs.find((r) => !r.experiment) ?? INDEX.runs[0];
    if (!R && first) location.hash = `run=${first.id}`;
  }
}

/* ------------------------------------------------------------------ run list */
function renderRunList() {
  const q = $("#run-filter").value.toLowerCase();
  const ul = $("#runs");
  ul.innerHTML = "";
  const ordered = [...INDEX.runs.filter((r) => !r.experiment), ...INDEX.runs.filter((r) => r.experiment)];
  for (const r of ordered) {
    const label = `${r.scenario_id ?? ""} ${r.method ?? ""} ${r.condition_id ?? ""} ${r.id}`.toLowerCase();
    if (q && !label.includes(q)) continue;
    const li = document.createElement("li");
    li.className = R && R.id === r.id ? "active" : "";
    const dot = r.success === 1 ? "ok" : r.success === 0 ? "bad" : "unk";
    const when = new Date(r.mtime * 1000).toLocaleString("tr-TR", { dateStyle: "short", timeStyle: "short" });
    li.innerHTML = `<div class="r1"><span><i class="dot ${dot}"></i>${esc(r.scenario_id ?? r.id)}</span><span class="muted small">${esc(r.method ?? "")}</span></div>
      <div class="r2">${esc(r.experiment ? `${r.experiment} · ${r.condition_id ?? ""} · seed ${r.seed}` : when)}</div>`;
    li.title = r.id;
    li.addEventListener("click", () => { location.hash = `run=${r.id}`; });
    ul.appendChild(li);
  }
  if (!ul.children.length) ul.innerHTML = `<li class="muted">Uçuş yok. "Yeni uçuş" sekmesinden başlat.</li>`;
}
$("#run-filter").addEventListener("input", renderRunList);

/* ------------------------------------------------------------------ load a run */
async function openRun(id) {
  if (R && R.id === id) return;
  playing = false;
  lastCam = null;
  $("#play").textContent = "▶";
  const base = `/runs/${id}`;
  const [traceTxt, truthTxt, metrics, tracker] = await Promise.all([
    getText(`${base}/trace.jsonl`), getText(`${base}/truth.jsonl`),
    getJSON(`${base}/metrics.json`).catch(() => null), getJSON(`${base}/tracker.json`).catch(() => null),
  ]);
  if (!traceTxt) { alert("trace.jsonl okunamadı"); return; }
  R = parseRun(id, traceTxt, truthTxt || "", metrics, tracker);
  $("#run-empty").classList.add("hidden");
  $("#run").classList.remove("hidden");
  renderRunList();
  buildStatic();
  seek(0);
}

function parseRun(id, traceTxt, truthTxt, metrics, tracker) {
  const run = { id, base: `/runs/${id}`, metrics, tracker, scenario: null, platform: null,
    states: [], cmds: [], refs: [], cands: [], evals: [], sels: [], plans: [], grounds: [], covs: [], cams: [], goals: [],
    truth: [] };
  let now = 0;
  for (const line of traceTxt.split("\n")) {
    if (!line) continue;
    const { type, msg } = JSON.parse(line);
    const t = msg && msg.header ? msg.header.stamp : now;
    if (msg && msg.header) now = t;
    switch (type) {
      case "Scenario": run.scenario = msg; break;
      case "PlatformLimits": run.platform = msg; break;
      case "VehicleState": run.states.push({ t, s: msg }); break;
      case "AuthorizedCommand": run.cmds.push({ t, c: msg }); break;
      case "Reference": run.refs.push({ t, r: msg }); break;
      case "CandidateSet": run.cands.push({ t, c: msg }); break;
      case "EvaluationSet": run.evals.push({ t, e: msg }); break;
      case "Selection": run.sels.push({ t, s: msg }); break;
      case "SemanticPlan": run.plans.push({ t, p: msg }); break;
      case "GroundingResult": run.grounds.push({ t, g: msg }); break;
      case "CoverageEvidence": run.covs.push({ t, c: msg }); break;
      case "SubGoal": run.goals.push({ t: now, g: msg }); break;
      case "SensorFrame":
        if (msg.camera) run.cams.push({ t, id: msg.camera.frame_id, capture: msg.camera.capture_time });
        break;
      default: break;
    }
  }
  for (const line of truthTxt.split("\n")) {
    if (!line) continue;
    const x = JSON.parse(line);
    const [vn, ve, vd] = x.velocity_ned;
    const w = x.wind_ned;
    const va = Math.max(x.airspeed_mps, 1e-3);
    run.truth.push({
      t: x.t, p: x.position_ned, v: x.velocity_ned, rpy: x.attitude_rpy, va: x.airspeed_mps, wind: w,
      alt: -x.position_ned[2], energy: x.energy_wh,
      gamma: deg(Math.asin(Math.max(-1, Math.min(1, -(vd - w[2]) / va)))),
    });
  }
  run.tEnd = run.truth.length ? run.truth[run.truth.length - 1].t : (run.states.at(-1)?.t ?? 0);
  return run;
}

/* ------------------------------------------------------------------ static parts of a run */
function buildStatic() {
  const sc = R.scenario, m = R.metrics || {};
  $("#mission-text").textContent = sc ? `“${sc.mission.text}”` : R.id;
  const [ws, wf] = windFrom(sc?.wind_ned ?? [0, 0, 0]);
  const chips = [
    ["Senaryo", sc?.scenario_id], ["Yöntem", m.method ?? "–"], ["Seed", sc?.seed],
    ["Rüzgâr", ws > 0.05 ? `${fmt(ws)} m/s · ${fmt(wf, 0)}°'den` : "yok"],
    ["Hamle", `${fmt(sc?.gust_std_mps)} m/s`], ["Gecikme", `${fmt((sc?.sensor_delay_s ?? 0) * 1000, 0)} ms`],
    ["Kütle", `×${fmt(sc?.mass_scale, 2)}`], ["Sürükleme", `×${fmt(sc?.drag_scale, 2)}`],
    ["Bulut", m.cond_cloud_cover !== undefined ? `%${fmt(m.cond_cloud_cover * 100, 0)}` : "yok"],
  ];
  $("#cond-chips").innerHTML = chips.map(([k, v]) => `<span class="chip">${k} <b>${esc(v)}</b></span>`).join("");

  const pct = (v) => (v === null || v === undefined ? "–" : `%${fmt(v * 100, 0)}`);
  const tiles = [
    ["Görev başarısı", m.success === 1 ? "Başarılı" : m.success === 0 ? "Başarısız" : "–",
      `ilerleme ${pct(m.progress)} · ${m.goals_completed ?? "–"}/${m.goals_total ?? "–"} adım`, m.success === 1 ? "good" : m.success === 0 ? "badv" : ""],
    ["Uçuş sınırlarına uyum", `${fmt(m.envelope_violation_s)} s`,
      `ihlal ${m.envelope_violations ?? "–"} kez · yasak bölge ${fmt(m.nofly_incursion_s)} s`,
      m.envelope_violation_s > 0 || m.nofly_incursion_s > 0 ? "badv" : "good"],
    ["Takip hatası (RMS)", `${fmt(m.tracking_rms_m)} m`, `en büyük ${fmt(m.tracking_max_m)} m`, ""],
    ["Enerji", `${fmt(m.energy_wh)} Wh`, `${fmt(m.energy_wh_per_km)} Wh/km · batarya ${pct(m.battery_used_frac)}`, ""],
    ["Hesaplama gecikmesi", `${fmt(m.latency_fast_p95_ms, 2)} ms`,
      `hızlı döngü p95 · süre aşımı ${m.deadline_overruns ?? "–"} · loiter ${pct(m.fallback_ratio)}`, ""],
    ["Açıklanabilirlik", pct(m.evidence_linked_ratio), "kanıta bağlanan karar oranı", ""],
  ];
  $("#tiles").innerHTML = tiles.map(([k, v, s, c]) =>
    `<div class="tile ${c}"><div class="k">${k}</div><div class="v">${esc(v)}</div><div class="s">${esc(s)}</div></div>`).join("");

  buildMap();
  buildCharts();
  buildLog();
  $("#metrics").innerHTML = `<div class="metrics-grid">${Object.entries(m)
    .map(([k, v]) => `<div><span>${esc(k)}</span><span>${esc(typeof v === "number" ? (Number.isInteger(v) ? v : v.toFixed(3)) : v)}</span></div>`)
    .join("")}</div>`;
  $("#flightpng").src = `${R.base}/flight.png`;
  $("#scrub").max = Math.round(R.tEnd * 10);
}

/* ------------------------------------------------------------------ map */
let MAP = null;
function buildMap() {
  const svg = $("#map");
  svg.innerHTML = "";
  const world = R.scenario?.world?.objects ?? [];
  const ns = [], es = [];
  for (const o of world) { ns.push(o.position_ned[0] - o.radius_m, o.position_ned[0] + o.radius_m); es.push(o.position_ned[1] - o.radius_m, o.position_ned[1] + o.radius_m); }
  for (const x of R.truth) { ns.push(x.p[0]); es.push(x.p[1]); }
  const pad = 120;
  let minN = Math.min(...ns) - pad, maxN = Math.max(...ns) + pad, minE = Math.min(...es) - pad, maxE = Math.max(...es) + pad;
  const span = Math.max(maxN - minN, maxE - minE);
  svg.setAttribute("viewBox", `${minE} ${-maxN} ${maxE - minE} ${maxN - minN}`);
  svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
  const fs = span / 70;
  const ns_ = { "vector-effect": "non-scaling-stroke" };

  const grid = el("g", { stroke: "#dde3d3", "stroke-width": 1, ...ns_ }, svg);
  for (let n = Math.ceil(minN / 100) * 100; n < maxN; n += 100) el("line", { x1: minE, x2: maxE, y1: -n, y2: -n, ...ns_ }, grid);
  for (let e = Math.ceil(minE / 100) * 100; e < maxE; e += 100) el("line", { y1: -maxN, y2: -minN, x1: e, x2: e, ...ns_ }, grid);
  // 200 m scale bar
  const sbx = maxE - 260, sby = -minN - 40;
  el("line", { x1: sbx, x2: sbx + 200, y1: sby, y2: sby, stroke: "#555", "stroke-width": 2, ...ns_ }, svg);
  el("text", { x: sbx + 100, y: sby - fs * 0.5, "font-size": fs * 0.9, "text-anchor": "middle", fill: "#555" }, svg).textContent = "200 m";
  el("text", { x: minE + fs, y: -maxN + fs * 1.6, "font-size": fs * 1.2, fill: "#555" }, svg).textContent = "K ↑";

  for (const o of world) {
    const [n, e] = o.position_ned;
    const nofly = (o.tags || []).includes("no_fly");
    const g = el("g", {}, svg);
    if (nofly) {
      el("circle", { cx: e, cy: -n, r: o.radius_m, fill: "rgba(184,64,47,.12)", stroke: "#b8402f", "stroke-width": 1.5, "stroke-dasharray": "5 4", ...ns_ }, g);
    } else if (["building", "warehouse", "tower"].includes(o.kind)) {
      const s = o.radius_m * 0.7;
      const fill = (o.tags || []).includes("red_roof") ? "#c8463a" : (o.tags || []).includes("blue_roof") ? "#3a5bb8" : "#8a8f96";
      el("rect", { x: e - s, y: -n - s, width: 2 * s, height: 2 * s, fill, stroke: "#333", "stroke-width": 0.8, ...ns_ }, g);
    } else if (o.kind === "bridge") {
      el("rect", { x: e - o.radius_m, y: -n - o.radius_m * 0.3, width: 2 * o.radius_m, height: o.radius_m * 0.6, fill: "#8a5a32", ...ns_ }, g);
    } else if (o.kind === "home" || o.kind === "landing") {
      el("circle", { cx: e, cy: -n, r: o.radius_m, fill: "#fff", stroke: "#333", "stroke-width": 1.2, ...ns_ }, g);
      el("text", { x: e, y: -n + fs * 0.35, "font-size": fs, "text-anchor": "middle", "font-weight": 700 }, g).textContent = "H";
    } else if (o.kind === "waypoint") {
      el("circle", { cx: e, cy: -n, r: fs * 0.5, fill: "#e0b43c", stroke: "#333", "stroke-width": 1, ...ns_ }, g);
    } else {
      el("circle", { cx: e, cy: -n, r: o.radius_m, fill: "rgba(120,140,90,.25)", stroke: "#7a8a5a", "stroke-width": 1, ...ns_ }, g);
    }
    el("text", { x: e + o.radius_m + fs * 0.4, y: -n - fs * 0.2, "font-size": fs, fill: "#333" }, g).textContent = o.name;
  }

  el("polyline", { points: pts(R.truth.map((x) => x.p)), fill: "none", stroke: "#284b7a", "stroke-opacity": 0.12, "stroke-width": 2, ...ns_ }, svg);
  const dyn = el("g", {}, svg);
  MAP = {
    fs,
    cam: el("polygon", { fill: "rgba(214,165,44,.18)", stroke: "#d6a52c", "stroke-width": 1.2, ...ns_ }, dyn),
    goal: el("circle", { fill: "none", stroke: "#284b7a", "stroke-width": 1, "stroke-dasharray": "2 4", ...ns_ }, dyn),
    cands: el("g", {}, dyn),
    ref: el("polyline", { fill: "none", stroke: "#284b7a", "stroke-width": 1.8, "stroke-dasharray": "7 5", ...ns_ }, dyn),
    path: el("polyline", { fill: "none", stroke: "#284b7a", "stroke-width": 3, "stroke-linejoin": "round", ...ns_ }, dyn),
    fb: el("g", {}, dyn),
    plane: el("g", {}, dyn),
    wind: el("g", {}, dyn),
    lastCands: null,
  };
  const s = fs * 1.1;
  el("polygon", { points: `0,${-s * 1.3} ${s * 0.8},${s} 0,${s * 0.45} ${-s * 0.8},${s}`, fill: "#284b7a", stroke: "#fff", "stroke-width": 1.5, ...ns_ }, MAP.plane);
  // fallback (loiter) segments in red, drawn once
  let seg = [], start = 0;
  const flush = () => {
    if (seg.length > 1) el("polyline", { points: pts(seg), "data-k": start, fill: "none", stroke: "#b8402f", "stroke-width": 3.5, ...ns_ }, MAP.fb);
    seg = [];
  };
  const modeAt = (t) => lastAt(R.cmds, t)?.c.mode;
  R.truth.forEach((x, i) => {
    if (modeAt(x.t - 0.1) === "fallback") { if (!seg.length) start = i; seg.push(x.p); } else flush();
  });
  flush();
  MAP.fbAll = [...MAP.fb.children];
  MAP.wpos = [maxE - 70, -maxN + 70];
}

function renderMap() {
  const i = idxAt(R.truth, T);
  const now = R.truth[i];
  if (!now) return;
  MAP.path.setAttribute("points", pts(R.truth.slice(0, i + 1).map((x) => x.p)));
  MAP.plane.setAttribute("transform", `translate(${now.p[1]},${-now.p[0]}) rotate(${deg(now.rpy[2])})`);
  // loiter (fallback) segments that have started by now
  for (const f of MAP.fbAll) f.style.display = Number(f.dataset.k) <= i ? "" : "none";
  // wind arrow
  const w = now.wind, [ws, wf] = windFrom(w);
  MAP.wind.innerHTML = "";
  if (ws > 0.3) {
    const [cx, cy] = MAP.wpos, L = MAP.fs * 3.2, ux = w[1] / ws, uy = -w[0] / ws;
    el("line", { x1: cx - ux * L / 2, y1: cy - uy * L / 2, x2: cx + ux * L / 2, y2: cy + uy * L / 2, stroke: "#555", "stroke-width": 2, "vector-effect": "non-scaling-stroke" }, MAP.wind);
    el("circle", { cx: cx + ux * L / 2, cy: cy + uy * L / 2, r: MAP.fs * 0.3, fill: "#555" }, MAP.wind);
    el("text", { x: cx, y: cy + MAP.fs * 2.4, "font-size": MAP.fs * 0.8, "text-anchor": "middle", fill: "#555" }, MAP.wind).textContent = `rüzgâr ${fmt(ws)} m/s`;
  }
  // camera footprint
  const cov = lastAt(R.covs, T);
  MAP.cam.setAttribute("points", cov && T - cov.t < 2.5 ? cov.c.footprint_ne.map((p) => `${p[1]},${-p[0]}`).join(" ") : "");
  // active goal
  const g = lastAt(R.goals, T);
  const st = goalStatusAt(g?.g.goal_id);
  if (g && st === "active") {
    MAP.goal.setAttribute("cx", g.g.target_ned[1]); MAP.goal.setAttribute("cy", -g.g.target_ned[0]);
    MAP.goal.setAttribute("r", g.g.accept_radius_m); MAP.goal.style.display = "";
  } else MAP.goal.style.display = "none";
  // candidates + selected reference
  const cs = lastAt(R.cands, T);
  if (cs !== MAP.lastCands) {
    MAP.lastCands = cs;
    MAP.cands.innerHTML = "";
    if (cs) {
      const ev = R.evals.find((e) => e.e.header.parent_ids.includes(cs.c.header.msg_id));
      const sel = R.sels.find((s) => s.s.header.parent_ids.includes(cs.c.header.msg_id));
      for (const c of cs.c.candidates) {
        if (sel && c.traj_id === sel.s.selected_traj_id) continue;
        const e = ev?.e.evaluations.find((x) => x.traj_id === c.traj_id);
        const bad = e && !e.feasible;
        el("polyline", { points: pts(c.positions_ned), fill: "none", stroke: bad ? "#b8402f" : "#9aa3ad",
          "stroke-width": 1.3, "stroke-dasharray": bad ? "5 4" : "", "vector-effect": "non-scaling-stroke" }, MAP.cands);
      }
    }
  }
  const ref = lastAt(R.refs, T);
  MAP.ref.setAttribute("points", ref && ref.r.accepted && ref.r.trajectory && st === "active" ? pts(ref.r.trajectory.positions_ned) : "");
  $("#map-time").textContent = `t = ${fmt(T)} s`;
}

/* ------------------------------------------------------------------ side panels */
function goalStatusAt(id) {
  const g = R.tracker?.goals?.[id];
  if (!g) return "pending";
  if (g.finished_at !== null && g.finished_at <= T + 1e-9) return g.status;
  if (g.activated_at !== null && g.activated_at <= T + 1e-9) return "active";
  return "pending";
}
function objName(id) {
  const o = R.scenario?.world?.objects?.find((x) => x.object_id === id);
  return o ? o.name : id;
}
function goalObjName(goalId, targetNed) {
  const suffix = String(goalId ?? "").split("-").slice(1).join("-");
  if (suffix) return objName(suffix);
  const objs = R.scenario?.world?.objects ?? [];
  let pos = targetNed;
  if (!pos) {
    const found = R.goals.find((x) => x.g.goal_id === goalId)?.g
      || R.plans.flatMap((x) => x.p.subgoals || []).find((g) => g.goal_id === goalId);
    pos = found?.target_ned;
  }
  if (pos && objs.length) {
    let best = null, bestD = Infinity;
    for (const o of objs) {
      const d = Math.hypot(o.position_ned[0] - pos[0], o.position_ned[1] - pos[1]);
      if (d < bestD) { bestD = d; best = o; }
    }
    if (best && bestD < 50) return best.name;
  }
  return goalId || "–";
}
let lastCam = null;
function renderSide() {
  // camera
  const cam = lastAt(R.cams, T);
  if (cam && cam.id !== lastCam) { $("#cam").src = `${R.base}/camera/${cam.id}.png`; lastCam = cam.id; }
  $("#cam").style.display = cam ? "" : "none";
  $("#cam-none").style.display = cam ? "none" : "";
  $("#cam-meta").textContent = cam ? `çekim t=${fmt(cam.capture)} s · ${fmt(T - cam.capture)} s önce` : "";
  const cov = lastAt(R.covs, T);
  $("#cam-visible").textContent = cov
    ? (cov.c.visible_object_ids.length ? `Kadrajda: ${cov.c.visible_object_ids.map(objName).join(", ")}` : "Kadrajda bilinen nesne yok")
    : "Kamera kapsamı hesaplanmıyor (bu yöntemde CoverageProjector yok)";

  // goals
  const plan = lastAt(R.plans, T)?.p;
  const order = plan ? plan.subgoals : Object.entries(R.tracker?.goals ?? {}).map(([goal_id, g]) => ({ goal_id, kind: g.kind }));
  $("#goals").innerHTML = order.map((sg, i) => {
    const st = goalStatusAt(sg.goal_id);
    const info = R.tracker?.goals?.[sg.goal_id] ?? {};
    const obj = goalObjName(sg.goal_id, sg.target_ned);
    let detail = GOAL_TR[st] ?? st;
    if (st === "active" && info.activated_at !== null) detail += ` · ${fmt(T - info.activated_at, 0)} s`;
    if (["completed", "timeout", "skipped"].includes(st)) detail += ` · t=${fmt(info.finished_at, 0)} s · ${trNote(info.note)}`;
    const bar = st === "completed" ? 100 : 0;
    return `<li class="${esc(st)}"><span class="n">${st === "completed" ? "✓" : i + 1}</span><div>
      <div class="t">${esc(obj)} — ${esc(KIND_TR[sg.kind] ?? sg.kind)}</div><div class="d">${esc(detail)}</div>
      ${bar ? `<div class="bar"><i style="width:${bar}%"></i></div>` : ""}</div></li>`;
  }).join("") || `<li class="muted">Plan yok</li>`;

  // claims
  const gr = lastAt(R.grounds, T)?.g;
  const claims = plan?.claims ?? [];
  $("#claims").innerHTML = claims.map((c) => {
    const g = gr?.claims.find((x) => x.claim_id === c.claim_id);
    const [label, color] = g ? STATUS[g.status] : ["doğrulama yok", "#9aa3ad"];
    return `<li><div><div>${esc(objName(c.subject))} · ${esc(c.relation)}</div>
      <div class="why">güven %${fmt(c.confidence * 100, 0)}${g ? ` · ${esc(g.reason)}` : ""}</div></div>
      <span class="badge" style="background:${color}">${label}</span></li>`;
  }).join("") || `<li class="muted">İddia yok</li>`;
}

function renderGauges() {
  const x = R.truth[idxAt(R.truth, T)];
  const s = lastAt(R.states, T)?.s;
  const c = lastAt(R.cmds, T - 1e-6)?.c;
  if (!x) return;
  const P = R.platform;
  const [ws, wf] = windFrom(x.wind);
  const [es, ef] = s ? windFrom(s.wind_ned) : [NaN, NaN];
  const epos = s ? Math.hypot(s.position_ned[0] - x.p[0], s.position_ned[1] - x.p[1], s.position_ned[2] - x.p[2]) : NaN;
  const g = [
    ["Hava hızı", `${fmt(x.va)} <small>m/s</small>`, s ? `EKF ${fmt(s.airspeed_mps)}` : ""],
    ["İrtifa", `${fmt(x.alt, 0)} <small>m</small>`, ""],
    ["Yatış", `${fmt(deg(x.rpy[0]), 0)}° <small>/ ${fmt(deg(P?.bank_max_rad ?? 0), 0)}°</small>`, ""],
    ["Uçuş yolu açısı", `${fmt(x.gamma)}°`, "havaya göre"],
    ["Harcanan enerji", `${fmt(x.energy, 2)} <small>Wh</small>`, P ? `batarya %${fmt((100 * x.energy) / P.battery_wh)}` : ""],
    ["Kontrol modu", c ? `<span class="mode-${esc(c.mode)}">${c.mode === "nominal" ? "Normal" : "Bekleme (loiter)"}</span>` : "–",
      c && c.mode === "fallback" ? esc(trNote(c.reason)) : ""],
    ["Rüzgâr (gerçek / EKF)", `${fmt(ws)} <small>/ ${fmt(es)} m/s</small>`, `${fmt(wf, 0)}° / ${fmt(ef, 0)}°'den`],
    ["EKF", `${fmt(epos)} <small>m hata</small>`, s ? `kanıt yaşı ${fmt((s.time - s.last_measurement_time) * 1000, 0)} ms` : ""],
  ];
  $("#gauges").innerHTML = g.map(([k, v, sub]) => `<div class="gauge"><div class="k">${k}</div><div class="v">${v}</div><div class="muted small">${sub}</div></div>`).join("");
}

/* ------------------------------------------------------------------ charts */
let CHARTS = [];
function buildCharts() {
  const P = R.platform || {};
  const defs = [
    ["İrtifa [m]", (x) => x.alt, []],
    ["Hava hızı [m/s]", (x) => x.va, [P.v_min_mps, P.v_max_mps]],
    ["Yatış [°]", (x) => deg(x.rpy[0]), [-deg(P.bank_max_rad || 0), deg(P.bank_max_rad || 0)]],
    ["Uçuş yolu açısı [°]", (x) => x.gamma, [-deg(P.descent_angle_max_rad || 0), deg(P.climb_angle_max_rad || 0)]],
  ];
  const box = $("#charts");
  box.innerHTML = "";
  CHARTS = defs.map(([label, f, lim]) => {
    const d = document.createElement("div");
    d.className = "chart";
    d.innerHTML = `<div class="k">${label}</div><canvas></canvas>`;
    box.appendChild(d);
    const cv = $("canvas", d);
    const ys = R.truth.map(f);
    const all = ys.concat(lim.filter((v) => v !== undefined && !Number.isNaN(v)));
    let lo = Math.min(...all), hi = Math.max(...all);
    if (hi - lo < 1) { hi += 0.5; lo -= 0.5; }
    const padv = (hi - lo) * 0.08;
    cv.addEventListener("click", (e) => {
      const r = cv.getBoundingClientRect();
      seek(((e.clientX - r.left) / r.width) * R.tEnd);
    });
    return { cv, ys, lim, lo: lo - padv, hi: hi + padv };
  });
}
function renderCharts() {
  for (const ch of CHARTS) {
    const { cv, ys, lim, lo, hi } = ch;
    const dpr = window.devicePixelRatio || 1;
    const W = cv.clientWidth, H = cv.clientHeight;
    if (cv.width !== W * dpr) { cv.width = W * dpr; cv.height = H * dpr; }
    const g = cv.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    const X = (t) => (t / Math.max(R.tEnd, 1e-6)) * W, Y = (v) => H - ((v - lo) / (hi - lo)) * H;
    g.strokeStyle = "#b8402f"; g.setLineDash([4, 3]); g.lineWidth = 1;
    for (const v of lim) { if (v === undefined || Number.isNaN(v)) continue; g.beginPath(); g.moveTo(0, Y(v)); g.lineTo(W, Y(v)); g.stroke(); }
    g.setLineDash([]);
    g.strokeStyle = "#c9d2dd"; g.lineWidth = 1.2; g.beginPath();
    R.truth.forEach((x, i) => (i ? g.lineTo(X(x.t), Y(ys[i])) : g.moveTo(X(x.t), Y(ys[i]))));
    g.stroke();
    const k = idxAt(R.truth, T);
    g.strokeStyle = "#284b7a"; g.lineWidth = 1.6; g.beginPath();
    for (let i = 0; i <= k; i++) (i ? g.lineTo(X(R.truth[i].t), Y(ys[i])) : g.moveTo(X(R.truth[i].t), Y(ys[i])));
    g.stroke();
    g.strokeStyle = "#1d2329"; g.lineWidth = 1; g.beginPath(); g.moveTo(X(T), 0); g.lineTo(X(T), H); g.stroke();
    g.fillStyle = "#6b6f76"; g.font = "11px Segoe UI, sans-serif";
    g.fillText(fmt(ys[k]), Math.min(X(T) + 4, W - 34), 12);
  }
}

/* ------------------------------------------------------------------ log + tabs */
function buildLog() {
  const ev = [];
  const tr = R.tracker || {};
  for (const e of tr.events ?? []) {
    const label = goalObjName(e.goal_id);
    const txt = e.note === "activated" ? `${label}: adım başladı`
      : `${label}: ${GOAL_TR[e.status] ?? e.status} (${trNote(e.note)})`;
    ev.push([e.t, txt]);
  }
  for (const m of tr.mode_changes ?? []) ev.push([m.t, m.mode === "fallback" ? `Komut kapısı yedek komuta (loiter) geçti: ${trNote(m.reason)}` : "Komut kapısı: normal komut"]);
  const rej = tr.rejected_candidates ?? [];
  for (const r of rej.slice(0, 200)) ev.push([r.t, `Aday elendi ${r.traj_id}: ${r.first_violation}`]);
  if (R.plans[0]) ev.push([R.plans[0].t, `Plan geldi: ${R.plans[0].p.subgoals.length} alt hedef (${R.plans[0].p.model_name || "model"})`]);
  ev.sort((a, b) => a[0] - b[0]);
  $("#log").innerHTML = ev.map(([t, s]) => `<li data-t="${esc(t)}"><span class="tt">${fmt(t)} s</span><span>${esc(s)}</span></li>`).join("")
    || `<li class="muted">Olay yok</li>`;
}
function renderLog() {
  for (const li of $$("#log li[data-t]")) li.classList.toggle("future", Number(li.dataset.t) > T + 1e-9);
}
function renderTabs() {
  const plan = lastAt(R.plans, T)?.p;
  $("#plan").textContent = plan ? JSON.stringify(plan, null, 2) : "Plan yok";
  const cs = lastAt(R.cands, T);
  if (!cs) { $("#cands").innerHTML = `<p class="muted">Aday yok</p>`; return; }
  const ev = R.evals.find((e) => e.e.header.parent_ids.includes(cs.c.header.msg_id))?.e;
  const sel = R.sels.find((s) => s.s.header.parent_ids.includes(cs.c.header.msg_id))?.s;
  const score = Object.fromEntries(sel?.scores ?? []);
  const rows = cs.c.candidates.map((c) => {
    const e = ev?.evaluations.find((x) => x.traj_id === c.traj_id) ?? {};
    const chosen = sel && sel.selected_traj_id === c.traj_id;
    return `<tr><td class="l">${chosen ? "● " : ""}${esc(c.traj_id)}</td><td class="l">${esc(c.generator)}</td>
      <td>${e.feasible === undefined ? "–" : e.feasible ? "uygun" : "elendi"}</td><td class="l">${esc(e.first_violation ?? "")}</td>
      <td>${fmt(e.risk, 2)}</td><td>${fmt(e.energy_wh, 2)}</td><td>${fmt(e.observation_quality, 2)}</td><td>${fmt(score[c.traj_id], 2)}</td></tr>`;
  }).join("");
  $("#cands").innerHTML = `<p><b>Seçim:</b> ${esc(sel?.reason ?? "–")} <span class="muted">(politika: ${esc(sel?.policy ?? "–")}, t=${fmt(cs.t)} s, alt hedef ${esc(cs.c.goal_id)})</span></p>
    <div class="table-wrap"><table><thead><tr><th>Aday</th><th>Üreteç</th><th>Durum</th><th class="l">İlk ihlal</th><th>Risk</th><th>Enerji [Wh]</th><th>Gözlem</th><th>Skor</th></tr></thead>
    <tbody>${rows}</tbody></table></div>`;
}
$$(".subtab").forEach((b) => b.addEventListener("click", () => {
  $$(".subtab").forEach((x) => x.classList.toggle("active", x === b));
  $$(".sub").forEach((x) => x.classList.toggle("active", x.id === `sub-${b.dataset.sub}`));
}));

/* ------------------------------------------------------------------ playback */
let lastRender = 0;
function seek(t) {
  T = Math.max(0, Math.min(t, R.tEnd));
  render();
}
function render() {
  if (!R) return;
  $("#scrub").value = Math.round(T * 10);
  $("#clock").textContent = `${fmt(T)} / ${fmt(R.tEnd)} s`;
  renderMap(); renderSide(); renderGauges(); renderCharts(); renderLog(); renderTabs();
}
$("#scrub").addEventListener("input", (e) => seek(Number(e.target.value) / 10));
$("#play").addEventListener("click", () => {
  if (!R) return;
  if (T >= R.tEnd) T = 0;
  playing = !playing;
  $("#play").textContent = playing ? "❚❚" : "▶";
  lastRender = performance.now();
  if (playing) requestAnimationFrame(tick);
});
function tick(now) {
  if (!playing || !R) return;
  const dt = (now - lastRender) / 1000;
  lastRender = now;
  T = Math.min(R.tEnd, T + dt * Number($("#speed").value));
  render();
  if (T >= R.tEnd) { playing = false; $("#play").textContent = "▶"; return; }
  requestAnimationFrame(tick);
}
document.addEventListener("keydown", (e) => {
  if (!R || e.target.matches("input, select, textarea")) return;
  if (e.key === " ") { e.preventDefault(); $("#play").click(); }
  if (e.key === "ArrowRight") seek(T + 5);
  if (e.key === "ArrowLeft") seek(T - 5);
});
window.addEventListener("resize", () => R && renderCharts());

/* ------------------------------------------------------------------ experiments */
function parseCSV(txt) {
  const rows = [];
  let row = [], cur = "", q = false;
  for (let i = 0; i < txt.length; i++) {
    const ch = txt[i];
    if (q) { if (ch === '"' && txt[i + 1] === '"') { cur += '"'; i++; } else if (ch === '"') q = false; else cur += ch; }
    else if (ch === '"') q = true;
    else if (ch === ",") { row.push(cur); cur = ""; }
    else if (ch === "\n" || ch === "\r") { if (ch === "\r" && txt[i + 1] === "\n") i++; row.push(cur); rows.push(row); row = []; cur = ""; }
    else cur += ch;
  }
  if (cur || row.length) { row.push(cur); rows.push(row); }
  const head = rows.shift() || [];
  return rows.filter((r) => r.length === head.length).map((r) => Object.fromEntries(head.map((h, i) => [h, r[i]])));
}
const EXP_COLS = [
  ["success", "Başarı", 2], ["progress", "İlerleme", 2], ["envelope_violation_s", "Zarf ihlali [s]", 1],
  ["nofly_incursion_s", "Yasak bölge [s]", 1], ["tracking_rms_m", "Takip RMS [m]", 2], ["energy_wh", "Enerji [Wh]", 2],
  ["latency_fast_p95_ms", "Hızlı döngü p95 [ms]", 2], ["fallback_ratio", "Loiter oranı", 3],
  ["evidence_linked_ratio", "Kanıta bağlı", 2], ["ekf_pos_rms_m", "EKF konum [m]", 2], ["ekf_wind_rms_mps", "EKF rüzgâr [m/s]", 2],
  ["mission_time_s", "Süre [s]", 0],
];
let EXP = null;
function showExpEmpty() {
  $("#exp-empty").classList.remove("hidden");
  $$("#view-experiments > .card, #exp-plots").forEach((x) => x.classList.add("hidden"));
}
async function openExperiment(id) {
  const sel = $("#exp-select");
  sel.innerHTML = INDEX.experiments.map((e) => `<option value="${esc(e.id)}">${esc(e.id)}</option>`).join("");
  if (!INDEX.experiments.length) { showExpEmpty(); return; }
  $("#exp-empty").classList.add("hidden");
  $$("#view-experiments > .card, #exp-plots").forEach((x) => x.classList.remove("hidden"));
  sel.value = id;
  const meta = INDEX.experiments.find((e) => e.id === id);
  const txt = await getText(`/runs/${id}/summary.csv`);
  const rows = parseCSV(txt || "");
  EXP = { id, rows, meta };
  const scen = [...new Set(rows.map((r) => r.scenario_id))];
  const ss = $("#exp-scen");
  const prev = ss.value;
  ss.innerHTML = scen.map((s) => `<option>${esc(s)}</option>`).join("");
  if (scen.includes(prev)) ss.value = prev;
  $("#exp-csv").href = `/runs/${id}/results.csv`;
  renderExperiment();
}
function renderExperiment() {
  if (!EXP) return;
  const sc = $("#exp-scen").value;
  const rows = EXP.rows.filter((r) => r.scenario_id === sc)
    .sort((a, b) => (a.method + (a.condition_id === "nominal" ? "" : "~" + a.condition_id))
      .localeCompare(b.method + (b.condition_id === "nominal" ? "" : "~" + b.condition_id)));
  const n = rows.reduce((a, r) => a + Number(r.n || 0), 0);
  $("#exp-meta").textContent = `${rows.length} yöntem×koşul · ${n} koşu`;
  const nominal = {};
  for (const r of rows) if (r.condition_id === "nominal") nominal[r.method] = r;
  const num = (v) => (v === "" || v === undefined ? NaN : Number(v));
  const body = rows.map((r) => {
    const cells = EXP_COLS.map(([k, , d]) => {
      const m = num(r[`${k}_mean`]), s = num(r[`${k}_std`]), cv = num(r[`${k}_cvar10`]);
      let cls = "";
      const nm = nominal[r.method] ? num(nominal[r.method][`${k}_mean`]) : NaN;
      if (r.condition_id !== "nominal" && !Number.isNaN(m) && !Number.isNaN(nm)) {
        // only flag differences larger than 5 % AND than the seed-to-seed spread of both cells
        const ns = num(nominal[r.method][`${k}_std`]) || 0;
        const diff = m - nm, tol = Math.max(Math.abs(nm) * 0.05, (s || 0) + ns, 1e-6);
        if (Math.abs(diff) > tol) cls = (diff > 0) === Boolean(HIGHER[k]) ? "better" : "worse";
      }
      return `<td class="${cls}">${Number.isNaN(m) ? "–" : `${fmt(m, d)} ± ${fmt(s, d)}`}<span class="cv">${Number.isNaN(cv) ? "" : `CVaR ${fmt(cv, d)}`}</span></td>`;
    }).join("");
    return `<tr><td class="l">${esc(r.method)}</td><td class="l">${esc(r.condition_id)}</td><td>${esc(r.n)}</td>${cells}</tr>`;
  }).join("");
  $("#exp-table").innerHTML = `<table><thead><tr><th class="l">Yöntem</th><th class="l">Koşul</th><th>n</th>${EXP_COLS.map(([, h]) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table>`;
  const plots = (EXP.meta?.plots ?? []).filter((p) => p.split("/").pop().startsWith(`${sc}__`));
  $("#exp-plots").innerHTML = plots.map((p) => `<figure><img src="/runs/${esc(p)}" alt="${esc(p)}" loading="lazy"><figcaption>${esc(p.split("/").pop())}</figcaption></figure>`).join("");
  const runs = INDEX.runs.filter((r) => r.experiment === EXP.id && r.scenario_id === sc);
  $("#exp-runs-card").classList.toggle("hidden", !runs.length);
  $("#exp-runs").innerHTML = runs.map((r) => `<li><a href="#run=${encodeURIComponent(r.id)}">${esc(r.method)} · ${esc(r.condition_id)} · seed ${r.seed}</a> <i class="dot ${r.success === 1 ? "ok" : "bad"}"></i></li>`).join("");
}
$("#exp-select").addEventListener("change", (e) => { location.hash = `exp=${e.target.value}`; });
$("#exp-scen").addEventListener("change", renderExperiment);

/* ------------------------------------------------------------------ new run */
async function setupForm() {
  const opt = await getJSON("/api/options.json");
  $("#f-scenario").innerHTML = opt.scenarios.map((s) => `<option value="${esc(s.file)}">${esc(s.scenario_id)}</option>`).join("");
  $("#f-method").innerHTML = opt.methods.map((m) => `<option ${m === "B0+fake-perception" ? "selected" : ""}>${esc(m)}</option>`).join("");
  const showText = () => { $("#f-mission").textContent = `“${opt.scenarios.find((s) => s.file === $("#f-scenario").value)?.text ?? ""}”`; };
  $("#f-scenario").addEventListener("change", showText);
  showText();
}
$("#new-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const body = Object.fromEntries(new FormData(e.target).entries());
  $("#f-submit").disabled = true;
  $("#f-status").textContent = "Uçuyor… (simülasyon çalışıyor)";
  try {
    const r = await fetch("/api/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.status);
    $("#f-status").textContent = j.success === 1 ? "Görev tamamlandı." : "Uçuş bitti (görev tamamlanamadı).";
    await loadIndex();
    R = null;
    location.hash = `run=${j.id}`;
  } catch (err) {
    $("#f-status").textContent = `Hata: ${err.message}`;
  } finally {
    $("#f-submit").disabled = false;
  }
});

/* ------------------------------------------------------------------ boot */
async function loadIndex() {
  INDEX = await getJSON("/api/index.json");
  renderRunList();
}
(async () => {
  await loadIndex();
  await setupForm().catch(() => {});
  await route();
})();
