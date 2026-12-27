import { useState } from "react";
import type { LogEvent, ViewFrame } from "../data/view";

const TABS = [
  { id: "cands", label: "Rota seçenekleri" },
  { id: "vlm", label: "Model çıktısı" },
  { id: "log", label: "Kayıt" },
] as const;
type TabId = (typeof TABS)[number]["id"];

const LOG_COLOR: Record<LogEvent["kind"], string> = {
  sys: "#6b6f76",
  vlm: "#a8661a",
  grd: "#7a5a9e",
  plan: "#008B8B",
  warn: "#b8402f",
  ok: "#2f7d4a",
};

export function DetailTabs({ v, initial = "cands" }: { v: ViewFrame; initial?: TabId }) {
  const [tab, setTab] = useState<TabId>(initial);
  return (
    <div className="card">
      <div className="tabs">
        {TABS.map((t) => (
          <button key={t.id} className={t.id === tab ? "on" : ""} onClick={() => setTab(t.id)}>
            {t.label}
          </button>
        ))}
      </div>
      <div className="tabbody">
        {tab === "cands" && <Candidates v={v} />}
        {tab === "vlm" && <ModelOutput v={v} />}
        {tab === "log" && <EventLog events={v.events} />}
      </div>
    </div>
  );
}

function Candidates({ v }: { v: ViewFrame }) {
  if (!v.evals.length) return <div className="empty">Henüz rota seçeneği yok.</div>;
  const ch = v.chain;
  return (
    <>
      <table>
        <thead>
          <tr>
            <th>Rota</th>
            <th>Yöntem</th>
            <th>Durum</th>
            <th>Risk</th>
            <th>Wh</th>
            <th>Puan</th>
          </tr>
        </thead>
        <tbody>
          {v.evals.map((e) => (
            <tr key={e.id} className={e.id === v.sel ? "sel" : ""}>
              <td>{e.id === v.sel ? <b>Seçildi</b> : e.id.slice(0, 14)}</td>
              <td>{v.cands.find((c) => c.id === e.id)?.gen}</td>
              <td>
                {e.feasible ? (
                  "uygun"
                ) : (
                  <span style={{ color: "var(--bad)" }}>{e.violation}</span>
                )}
              </td>
              <td>{e.risk.toFixed(2)}</td>
              <td>{e.energy.toFixed(2)}</td>
              <td>{e.score === null ? "–" : e.score.toFixed(2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="trace">
        karar izi:{" "}
        {[ch.cmd, ch.seq, ch.ref, ch.sel, ch.evals, ch.grd, ch.plan, ch.cam]
          .filter(Boolean)
          .join(" ← ")}
      </div>
    </>
  );
}

function ModelOutput({ v }: { v: ViewFrame }) {
  if (!v.vlm) return <div className="empty">Plan mesajı henüz gelmedi.</div>;
  const json = {
    asama: v.vlm.phase,
    alt_hedefler: v.goals.map((g) => ({ id: g.id, tip: g.kind, hedef: g.target })),
    iddialar: v.claims.map((c) => ({
      id: c.id,
      konu: c.subject,
      bolge: [Math.round(c.region.n), Math.round(c.region.e)],
      guven: c.conf,
    })),
    belirsizlikler: v.vlm.unc,
  };
  return (
    <>
      <div className="camcap" style={{ margin: "0 0 8px" }}>
        {v.vlm.modelName}, yanıt süresi {Math.round(v.vlm.latency * 1000)} ms
      </div>
      <pre>{JSON.stringify(json, null, 2)}</pre>
    </>
  );
}

function EventLog({ events }: { events: LogEvent[] }) {
  return (
    <div id="log">
      {events
        .slice(-60)
        .reverse()
        .map((e, i) => (
          <div key={`${e.t}-${i}`}>
            <span className="tt">{e.t.toFixed(0)} s</span>
            <span style={{ color: LOG_COLOR[e.kind] }}>{e.text}</span>
          </div>
        ))}
    </div>
  );
}
