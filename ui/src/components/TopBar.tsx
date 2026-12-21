import { useEffect, useRef, useState } from "react";
import type { TestConditions } from "../data/view";

interface Props {
  mission: string;
  onMissionChange: (text: string) => void;
  onStart: () => void;
  running: boolean;
  onTogglePlay: () => void;
  onReset: () => void;
  speed: number;
  onSpeed: (s: number) => void;
  cond: TestConditions;
  onCond: (c: TestConditions) => void;
}

const SPEEDS = [1, 2, 4];

export function TopBar(p: Props) {
  return (
    <div className="top">
      <div className="brand">
        İHA Görev Ekranı<span>Sabit kanatlı İHA · görsel-dil destekli</span>
      </div>
      <div className="mission">
        <label htmlFor="mission">Görev</label>
        <input
          id="mission"
          type="text"
          value={p.mission}
          onChange={(e) => p.onMissionChange(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && p.onStart()}
        />
        <button className="btn primary" onClick={p.onStart}>Başlat</button>
      </div>
      <button className="btn icon" title="Duraklat / devam" onClick={p.onTogglePlay}>{p.running ? "❚❚" : "▶"}</button>
      <button className="btn icon" title="Baştan al" onClick={p.onReset}>↺</button>
      <div className="seg">
        {SPEEDS.map((s) => (
          <button key={s} className={s === p.speed ? "on" : ""} onClick={() => p.onSpeed(s)}>{s}×</button>
        ))}
      </div>
      <TestDrawer cond={p.cond} onCond={p.onCond} />
      <span className="pill draft">Tasarım · sahte veri</span>
    </div>
  );
}

function TestDrawer({ cond, onCond }: { cond: TestConditions; onCond: (c: TestConditions) => void }) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const close = (e: MouseEvent) => { if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("click", close);
    return () => document.removeEventListener("click", close);
  }, []);
  const set = <K extends keyof TestConditions>(k: K, v: TestConditions[K]) => onCond({ ...cond, [k]: v });

  return (
    <div className="drawer-wrap" ref={ref}>
      <button className="btn" onClick={() => setOpen((o) => !o)}>Test koşulları ▾</button>
      {open && (
        <div className="drawer">
          <h4>Test koşulları</h4>
          <p>Sistemi zorlamak için ortamı değiştir. Değişiklik hemen uygulanır.</p>
          <div className="field">
            <div className="lbl">Rüzgâr<small>{cond.wind} m/s, batıdan</small></div>
            <input type="range" min={0} max={10} step={1} value={cond.wind} onChange={(e) => set("wind", +e.target.value)} />
          </div>
          <div className="field">
            <div className="lbl">Sensör gecikmesi<small>{cond.delayMs} ms</small></div>
            <input type="range" min={0} max={500} step={50} value={cond.delayMs} onChange={(e) => set("delayMs", +e.target.value)} />
          </div>
          <Switch label="Bulut" hint="Depo çevresini örter" checked={cond.cloud} onChange={(v) => set("cloud", v)} />
          <Switch label="Yanlış iddia" hint="VLM depoyu yanlış yerde sanır" checked={cond.wrongClaim} onChange={(v) => set("wrongClaim", v)} />
          <Switch label="İddia doğrulama" hint="Kapalıysa VLM'e körü körüne güvenir" checked={cond.grounding} onChange={(v) => set("grounding", v)} />
        </div>
      )}
    </div>
  );
}

function Switch({ label, hint, checked, onChange }: { label: string; hint: string; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <div className="field">
      <div className="lbl">{label}<small>{hint}</small></div>
      <label className="switch">
        <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
        <span />
      </label>
    </div>
  );
}
