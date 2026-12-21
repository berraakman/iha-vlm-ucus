import type { NE, TestConditions, ViewFrame } from "../data/view";
import { D2R, RIVER, STATUS, TREES, WORLD, dist, obj } from "../data/world";

// map: north up, east right -> svg x = east, y = -north
const path = (pts: NE[]): string => pts.map((p, i) => `${i ? "L" : "M"}${p.e.toFixed(1)} ${(-p.n).toFixed(1)}`).join(" ");
const C = { accent: "#284b7a", gray: "#a3a6aa", bad: "#b8402f", ok: "#2f7d4a", warn: "#a8661a", ink: "#1f2328", text: "#3d4148", mute: "#5b5f66" };

export function MapView({ v, cond }: { v: ViewFrame; cond: TestConditions }) {
  const depot = obj("depot");
  const sel = v.cands.find((c) => c.id === v.sel);
  return (
    <div className="mapbox">
      <svg viewBox="-760 -870 1400 1140" preserveAspectRatio="xMidYMid meet" style={{ width: "100%", height: "100%", display: "block" }}>
        {Array.from({ length: 14 }, (_, i) => -700 + i * 100).map((x) => <line key={`x${x}`} x1={x} y1={-860} x2={x} y2={260} stroke="#e2e5d9" strokeWidth={1.5} />)}
        {Array.from({ length: 11 }, (_, i) => -800 + i * 100).map((y) => <line key={`y${y}`} x1={-750} y1={y} x2={630} y2={y} stroke="#e2e5d9" strokeWidth={1.5} />)}
        <path d={path(RIVER)} stroke="#a9c7dc" strokeWidth={34} fill="none" strokeLinecap="round" />
        {TREES.map((t, i) => <circle key={i} cx={t.e} cy={-t.n} r={t.r} fill="#d3dcc4" />)}
        {cond.cloud && (
          <g>
            <circle cx={depot.e} cy={-depot.n} r={230} fill="#fff" opacity={0.55} />
            <text x={depot.e + 140} y={-depot.n - 180} fill="#8b8f95" fontSize={22}>bulut</text>
          </g>
        )}
        {WORLD.map((o) => (
          <g key={o.id}>
            {o.kind === "nofly" && (
              <>
                <circle cx={o.e} cy={-o.n} r={o.r} fill="rgba(184,64,47,.07)" stroke={C.bad} strokeDasharray="10 8" strokeWidth={2} />
                <rect x={o.e - 7} y={-o.n - 7} width={14} height={14} fill="#8b8f95" />
              </>
            )}
            {o.kind === "home" && (
              <>
                <circle cx={o.e} cy={-o.n} r={24} fill="#fff" stroke={C.ink} strokeWidth={2.5} />
                <text x={o.e} y={-o.n + 9} textAnchor="middle" fill={C.ink} fontSize={25} fontWeight={700}>H</text>
              </>
            )}
            {o.kind === "building" && <rect x={o.e - 20} y={-o.n - 14} width={40} height={28} rx={2} fill="#b5483a" />}
            {o.kind === "bridge" && <rect x={o.e - 38} y={-o.n - 9} width={76} height={18} rx={2} fill="#8a6d4b" />}
            <text x={o.e + 32} y={-o.n - 20} fill={C.text} fontSize={22}>{o.label}</text>
          </g>
        ))}
        {/* model's claimed region, only when it disagrees with the map */}
        {v.claims.map((c) => {
          const gr = v.grounded.find((g) => g.id === c.id);
          if (!gr || dist(c.region, obj(c.subject)) < 5) return null;
          const col = STATUS[gr.status].color;
          return (
            <g key={c.id}>
              <circle cx={c.region.e} cy={-c.region.n} r={c.radius} fill="none" stroke={col} strokeWidth={2.5} strokeDasharray="4 6" />
              <text x={c.region.e - c.radius} y={-c.region.n + c.radius + 24} fill={col} fontSize={19}>modelin tahmini</text>
            </g>
          );
        })}
        {v.cands.filter((c) => c.id !== v.sel).map((c) => {
          const bad = v.evals.find((e) => e.id === c.id)?.feasible === false;
          return <path key={c.id} d={path(c.pts)} stroke={bad ? C.bad : C.gray} strokeWidth={bad ? 2.5 : 3} fill="none" opacity={bad ? 0.65 : 0.6} strokeDasharray={bad ? "9 7" : undefined} />;
        })}
        {sel && <path d={path(sel.pts)} stroke={C.accent} strokeWidth={7} fill="none" strokeLinecap="round" />}
        {v.goals.map((g, i) => {
          const o = obj(g.target);
          const col = g.status === "done" ? C.ok : g.status === "active" ? C.accent : g.status === "skipped" ? C.warn : C.gray;
          return (
            <g key={g.id}>
              <circle cx={o.e - 46} cy={-o.n - 44} r={16} fill={col} />
              <text x={o.e - 46} y={-o.n - 38} textAnchor="middle" fill="#fff" fontSize={18} fontWeight={700}>{g.status === "done" ? "✓" : g.status === "skipped" ? "!" : i + 1}</text>
            </g>
          );
        })}
        {v.trail.length > 1 && <path d={path(v.trail)} stroke={C.accent} strokeWidth={3} strokeDasharray="2 7" strokeLinecap="round" fill="none" opacity={0.75} />}
        {v.cam && <circle cx={v.cam.fp.e} cy={-v.cam.fp.n} r={v.cam.fp.R} fill="rgba(40,75,122,.07)" stroke="rgba(40,75,122,.35)" strokeWidth={2} />}
        <g transform={`translate(${v.e} ${-v.n}) rotate(${v.psi / D2R})`}>
          <polygon points="0,-30 20,18 0,8 -20,18" fill={C.ink} stroke="#fff" strokeWidth={3} />
        </g>
        <line x1={400} y1={230} x2={600} y2={230} stroke={C.mute} strokeWidth={3} />
        <text x={500} y={218} textAnchor="middle" fill={C.mute} fontSize={19}>200 m</text>
        <text x={-720} y={-820} fill={C.mute} fontSize={22}>K ↑</text>
      </svg>
      <div className="legend">
        <div><i style={{ borderColor: C.accent }} />Planlanan rota</div>
        <div><i style={{ borderColor: C.accent, borderTopStyle: "dotted" }} />Uçulan yol</div>
        <div><i style={{ borderColor: C.gray }} />Diğer seçenekler</div>
        <div><i style={{ borderColor: C.bad, borderTopStyle: "dashed" }} />Güvensiz, elendi</div>
      </div>
      <div className="windchip">{cond.wind ? `Rüzgâr ${cond.wind} m/s → doğuya` : "Rüzgâr yok"}</div>
    </div>
  );
}
