import type { NE, TestConditions, ViewFrame } from "../data/view";
import { D2R, RIVER, STATUS, TREES, dist, findObj } from "../data/world";

const path = (pts: NE[]): string =>
  pts.map((p, i) => `${i ? "L" : "M"}${p.e.toFixed(1)} ${(-p.n).toFixed(1)}`).join(" ");

const C = {
  accent: "#008B8B",
  gray: "#a3a6aa",
  bad: "#b8402f",
  ok: "#2f7d4a",
  warn: "#a8661a",
  ink: "#1f2328",
  text: "#3d4148",
  mute: "#5b5f66",
};

export function MapView({ v, cond }: { v: ViewFrame; cond: TestConditions }) {
  const depot = findObj(v.world, "depot");
  const sel = v.cands.find((c) => c.id === v.sel);
  const hasRiver = v.world.some((o) => o.kind === "bridge");

  return (
    <div className="mapbox">
      <svg
        viewBox="-760 -1060 1560 1320"
        preserveAspectRatio="xMidYMid meet"
        style={{ width: "100%", height: "100%", display: "block" }}
      >
        {Array.from({ length: 16 }, (_, i) => -700 + i * 100).map((x) => (
          <line key={`x${x}`} x1={x} y1={-1040} x2={x} y2={250} stroke="#e2e5d9" strokeWidth={1.5} />
        ))}
        {Array.from({ length: 13 }, (_, i) => -1000 + i * 100).map((y) => (
          <line key={`y${y}`} x1={-750} y1={y} x2={790} y2={y} stroke="#e2e5d9" strokeWidth={1.5} />
        ))}
        {hasRiver && (
          <path d={path(RIVER)} stroke="#a9c7dc" strokeWidth={34} fill="none" strokeLinecap="round" />
        )}
        {TREES.map((t, i) => (
          <circle key={i} cx={t.e} cy={-t.n} r={t.r} fill="#d3dcc4" />
        ))}
        {cond.cloud && depot && (
          <g>
            <circle cx={depot.e} cy={-depot.n} r={230} fill="#fff" opacity={0.55} />
            <text x={depot.e + 140} y={-depot.n - 180} fill="#8b8f95" fontSize={22}>
              bulut
            </text>
          </g>
        )}
        {v.world.map((o) => (
          <g key={o.id}>
            {o.kind === "nofly" && (
              <>
                <circle
                  cx={o.e}
                  cy={-o.n}
                  r={o.r}
                  fill="rgba(184,64,47,.08)"
                  stroke={C.bad}
                  strokeDasharray="10 8"
                  strokeWidth={2.5}
                />
                <rect x={o.e - 7} y={-o.n - 7} width={14} height={14} fill="#8b8f95" />
              </>
            )}
            {o.kind === "home" && (
              <>
                <circle cx={o.e} cy={-o.n} r={24} fill="#fff" stroke={C.ink} strokeWidth={2.5} />
                <text x={o.e} y={-o.n + 9} textAnchor="middle" fill={C.ink} fontSize={25} fontWeight={700}>
                  H
                </text>
              </>
            )}
            {o.kind === "building" && (
              <rect x={o.e - 20} y={-o.n - 14} width={40} height={28} rx={2} fill="#b5483a" />
            )}
            {o.kind === "bridge" && (
              <rect x={o.e - 38} y={-o.n - 9} width={76} height={18} rx={2} fill="#8a6d4b" />
            )}
            <text x={o.e + 32} y={-o.n - 20} fill={C.text} fontSize={22}>
              {o.label}
            </text>
          </g>
        ))}
        {v.claims.map((c) => {
          const gr = v.grounded.find((g) => g.id === c.id);
          const subj = findObj(v.world, c.subject);
          if (!gr || !subj || dist(c.region, subj) < 5) return null;
          const col = STATUS[gr.status].color;
          return (
            <g key={c.id}>
              <circle
                cx={c.region.e}
                cy={-c.region.n}
                r={c.radius}
                fill="none"
                stroke={col}
                strokeWidth={2.5}
                strokeDasharray="4 6"
              />
              <text x={c.region.e - c.radius} y={-c.region.n + c.radius + 24} fill={col} fontSize={19}>
                model tahmini
              </text>
            </g>
          );
        })}
        {v.cands
          .filter((c) => c.id !== v.sel)
          .map((c) => {
            const bad = v.evals.find((e) => e.id === c.id)?.feasible === false;
            return (
              <path
                key={c.id}
                d={path(c.pts)}
                stroke={bad ? C.bad : C.gray}
                strokeWidth={bad ? 2.5 : 3}
                fill="none"
                opacity={bad ? 0.65 : 0.55}
                strokeDasharray={bad ? "9 7" : undefined}
              />
            );
          })}
        {sel && (
          <path d={path(sel.pts)} stroke={C.accent} strokeWidth={7} fill="none" strokeLinecap="round" />
        )}
        {v.goals.map((g, i) => {
          const o = findObj(v.world, g.target);
          if (!o) return null;
          const col =
            g.status === "done"
              ? C.ok
              : g.status === "active"
                ? C.accent
                : g.status === "skipped"
                  ? C.warn
                  : C.gray;
          return (
            <g key={g.id}>
              <circle cx={o.e - 46} cy={-o.n - 44} r={16} fill={col} />
              <text
                x={o.e - 46}
                y={-o.n - 38}
                textAnchor="middle"
                fill="#fff"
                fontSize={18}
                fontWeight={700}
              >
                {g.status === "done" ? "✓" : g.status === "skipped" ? "!" : i + 1}
              </text>
            </g>
          );
        })}
        {v.trail.length > 1 && (
          <path
            d={path(v.trail)}
            stroke={C.accent}
            strokeWidth={3.5}
            strokeDasharray="2 7"
            strokeLinecap="round"
            fill="none"
            opacity={0.85}
          />
        )}
        {v.cam && v.cam.poly.length >= 3 && (
          <polygon
            points={v.cam.poly.map((p) => `${p.e.toFixed(1)},${(-p.n).toFixed(1)}`).join(" ")}
            fill="rgba(0,139,139,.10)"
            stroke="rgba(0,139,139,.45)"
            strokeWidth={2}
          />
        )}
        {v.cam && v.cam.poly.length < 3 && (
          <circle
            cx={v.cam.fp.e}
            cy={-v.cam.fp.n}
            r={v.cam.fp.R}
            fill="rgba(0,139,139,.08)"
            stroke="rgba(0,139,139,.4)"
            strokeWidth={2}
          />
        )}
        <g transform={`translate(${v.e} ${-v.n}) rotate(${v.psi / D2R})`}>
          <polygon points="0,-30 20,18 0,8 -20,18" fill={C.ink} stroke="#fff" strokeWidth={3} />
        </g>
        <line x1={520} y1={220} x2={720} y2={220} stroke={C.mute} strokeWidth={3} />
        <text x={620} y={208} textAnchor="middle" fill={C.mute} fontSize={19}>
          200 m
        </text>
        <text x={-720} y={-1000} fill={C.mute} fontSize={22}>
          K ↑
        </text>
      </svg>
      <div className="legend">
        <div>
          <i style={{ borderColor: C.accent }} />
          Planlanan rota
        </div>
        <div>
          <i style={{ borderColor: C.accent, borderTopStyle: "dotted" }} />
          Uçulan yol
        </div>
        <div>
          <i style={{ borderColor: C.gray }} />
          Diğer seçenekler
        </div>
        <div>
          <i style={{ borderColor: C.bad, borderTopStyle: "dashed" }} />
          Güvensiz, elendi
        </div>
      </div>
      <div className="windchip">
        {v.windMps > 0 ? `Rüzgâr ${v.windMps.toFixed(1)} m/s` : "Rüzgâr yok"}
      </div>
    </div>
  );
}
