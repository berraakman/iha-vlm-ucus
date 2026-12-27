import { useEffect, useRef, useState } from "react";
import type { RunSummaryItem, TestConditions } from "../data/view";

interface Props {
  mission: string;
  method: string;
  runs: RunSummaryItem[];
  selectedRunId: string;
  onSelectRun: (runId: string) => void;
  onLoadFile: (file: File) => void;
  onRunNew: () => void;
  busy: boolean;
  running: boolean;
  onTogglePlay: () => void;
  onReset: () => void;
  speed: number;
  onSpeed: (s: number) => void;
  cond: TestConditions;
  onCond: (c: TestConditions) => void;
  hasBackend: boolean;
}

const SPEEDS = [1, 2, 4];

export function TopBar(p: Props) {
  const fileRef = useRef<HTMLInputElement>(null);
  return (
    <div className="top">
      <div className="brand">
        İHA Görev Ekranı<span>Sabit kanatlı İHA, gerçek 6DOF trace oynatıcı</span>
      </div>
      <div className="mission">
        <label htmlFor="run-select">Kayıt</label>
        <select
          id="run-select"
          value={p.selectedRunId}
          onChange={(e) => p.onSelectRun(e.target.value)}
          style={{
            flex: 1,
            minWidth: 160,
            padding: "6px 8px",
            borderRadius: 6,
            border: "1px solid var(--line)",
            background: "#fff",
            fontSize: 13,
          }}
        >
          <option value="sample_depo_nmpc">depo_gozlem (OURS-nmpc, 8 m/s rüzgâr)</option>
          {p.runs.map((r) => (
            <option key={r.id} value={r.id}>
              {r.label}
            </option>
          ))}
        </select>
        <input
          ref={fileRef}
          type="file"
          accept=".jsonl,.json"
          style={{ display: "none" }}
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) p.onLoadFile(f);
          }}
        />
        <button className="btn" onClick={() => fileRef.current?.click()}>
          Trace aç
        </button>
        {p.hasBackend && (
          <button className="btn primary" disabled={p.busy} onClick={p.onRunNew}>
            {p.busy ? "Uçuluyor..." : "Yeni uçuş"}
          </button>
        )}
      </div>
      <button className="btn icon" title="Duraklat / devam" onClick={p.onTogglePlay}>
        {p.running ? "❚❚" : "▶"}
      </button>
      <button className="btn icon" title="Baştan al" onClick={p.onReset}>
        ↺
      </button>
      <div className="seg">
        {SPEEDS.map((s) => (
          <button key={s} className={s === p.speed ? "on" : ""} onClick={() => p.onSpeed(s)}>
            {s}×
          </button>
        ))}
      </div>
      {p.hasBackend && <TestDrawer cond={p.cond} onCond={p.onCond} />}
      <span
        className="pill"
        style={{ background: "rgba(0,163,163,.12)", color: "#007a7a", borderColor: "rgba(0,163,163,.35)" }}
      >
        Gerçek 6DOF ({p.method})
      </span>
    </div>
  );
}

function TestDrawer({
  cond,
  onCond,
}: {
  cond: TestConditions;
  onCond: (c: TestConditions) => void;
}) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const close = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("click", close);
    return () => document.removeEventListener("click", close);
  }, []);
  const set = <K extends keyof TestConditions>(k: K, v: TestConditions[K]) =>
    onCond({ ...cond, [k]: v });

  return (
    <div className="drawer-wrap" ref={ref}>
      <button className="btn" onClick={() => setOpen((o) => !o)}>
        Disturbance ▾
      </button>
      {open && (
        <div className="drawer">
          <h4>Yeni uçuş koşulları</h4>
          <p>Yeni uçuş başlatıldığında 6DOF simülatöre gönderilir.</p>
          <div className="field">
            <div className="lbl">
              Rüzgâr<small>{cond.wind} m/s</small>
            </div>
            <input
              type="range"
              min={0}
              max={10}
              step={1}
              value={cond.wind}
              onChange={(e) => set("wind", +e.target.value)}
            />
          </div>
          <div className="field">
            <div className="lbl">
              Sensör gecikmesi<small>{cond.delayMs} ms</small>
            </div>
            <input
              type="range"
              min={0}
              max={300}
              step={50}
              value={cond.delayMs}
              onChange={(e) => set("delayMs", +e.target.value)}
            />
          </div>
          <Switch
            label="Bulut"
            hint="Kamera görüntüsüne bulut ekler"
            checked={cond.cloud}
            onChange={(v) => set("cloud", v)}
          />
        </div>
      )}
    </div>
  );
}

function Switch({
  label,
  hint,
  checked,
  onChange,
}: {
  label: string;
  hint: string;
  checked: boolean;
  onChange: (v: boolean) => void;
}) {
  return (
    <div className="field">
      <div className="lbl">
        {label}
        <small>{hint}</small>
      </div>
      <label className="switch">
        <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
        <span />
      </label>
    </div>
  );
}
