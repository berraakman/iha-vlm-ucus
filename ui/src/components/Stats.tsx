import type { ViewFrame } from "../data/view";
import { D2R } from "../data/world";

export function Stats({ v }: { v: ViewFrame }) {
  return (
    <div className="stats">
      <Stat k="Hız" value={v.V.toFixed(0)} unit="m/s" />
      <Stat k="İrtifa" value={v.alt.toFixed(0)} unit="m" />
      <Stat k="Yatış" value={`${Math.abs(v.phi / D2R).toFixed(0)}°`} unit="/ 35°" />
      <Stat k="Harcanan enerji" value={v.energy.toFixed(1)} unit="Wh" />
      <div className="stat">
        <div className="k">Kontrol</div>
        <div className="v">
          {v.mode === "fallback" ? <span style={{ color: "var(--bad)" }}>Bekleme</span> : v.mode === "nominal" ? <span style={{ color: "var(--ok)" }}>Normal</span> : "–"}
        </div>
      </div>
    </div>
  );
}

function Stat({ k, value, unit }: { k: string; value: string; unit: string }) {
  return (
    <div className="stat">
      <div className="k">{k}</div>
      <div className="v">{value} <small>{unit}</small></div>
    </div>
  );
}
