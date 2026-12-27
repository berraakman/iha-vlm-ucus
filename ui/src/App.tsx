import { useCallback, useEffect, useState } from "react";
import {
  type ReplaySession,
  fetchBackendRuns,
  loadBackendRun,
  loadSampleRun,
  parseRealTrace,
  startBackendRun,
} from "./data/replaySource";
import type { RunSummaryItem, TestConditions } from "./data/view";
import { CameraView } from "./components/CameraView";
import { DetailTabs } from "./components/DetailTabs";
import { MapView } from "./components/MapView";
import { Claims, NowPanel, Steps } from "./components/SidePanels";
import { Stats } from "./components/Stats";
import { TopBar } from "./components/TopBar";

const hash = typeof location !== "undefined" ? location.hash : "";
const initialTab = (/tab=(vlm|log)/.exec(hash)?.[1] ?? "cands") as "cands" | "vlm" | "log";
const initialFf = Number(/ff=(\d+)/.exec(hash)?.[1] ?? 0);

export function App() {
  const [session, setSession] = useState<ReplaySession | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [runs, setRuns] = useState<RunSummaryItem[]>([]);
  const [selectedRunId, setSelectedRunId] = useState("sample_depo_nmpc");
  const [idx, setIdx] = useState(0);
  const [speed, setSpeed] = useState(2);
  const [running, setRunning] = useState(initialFf === 0);
  const [busy, setBusy] = useState(false);
  const [cond, setCond] = useState<TestConditions>({
    wind: 8,
    delayMs: 100,
    cloud: false,
    wrongClaim: false,
    grounding: true,
  });

  const applySession = useCallback((s: ReplaySession, ffSec = 0) => {
    setSession(s);
    setError(null);
    setCond((c) => ({ ...c, wind: s.windMps, delayMs: s.delayMs, cloud: s.cloud }));
    if (ffSec > 0 && s.frames.length > 0) {
      const target = s.frames.findIndex((f) => f.t >= ffSec);
      setIdx(target >= 0 ? target : s.frames.length - 1);
      setRunning(false);
    } else {
      setIdx(0);
      setRunning(true);
    }
  }, []);

  useEffect(() => {
    let active = true;
    loadSampleRun()
      .then((s) => {
        if (active) applySession(s, initialFf);
      })
      .catch((e: unknown) => {
        if (active) setError(e instanceof Error ? e.message : String(e));
      });
    fetchBackendRuns().then((list) => {
      if (active) setRuns(list);
    });
    return () => {
      active = false;
    };
  }, [applySession]);

  useEffect(() => {
    if (!running || !session || session.frames.length <= 1) return;
    let raf = 0;
    let last = performance.now();
    let accMs = 0;
    const stepMs = 500;
    const tick = (now: number) => {
      accMs += (now - last) * speed;
      last = now;
      if (accMs >= stepMs) {
        const adv = Math.floor(accMs / stepMs);
        accMs -= adv * stepMs;
        setIdx((cur) => {
          const next = cur + adv;
          if (next >= session.frames.length - 1) {
            setRunning(false);
            return session.frames.length - 1;
          }
          return next;
        });
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [running, session, speed]);

  const handleSelectRun = useCallback(
    async (runId: string) => {
      setSelectedRunId(runId);
      try {
        const s =
          runId === "sample_depo_nmpc"
            ? await loadSampleRun()
            : await loadBackendRun(
                runId,
                runs.find((r) => r.id === runId)?.method || "OURS-nmpc",
              );
        applySession(s);
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      }
    },
    [applySession, runs],
  );

  const handleLoadFile = useCallback(
    async (file: File) => {
      try {
        const text = await file.text();
        const s = parseRealTrace(text, { runId: file.name, method: "trace.jsonl" });
        setSelectedRunId("custom");
        applySession(s);
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      }
    },
    [applySession],
  );

  const handleRunNew = useCallback(async () => {
    setBusy(true);
    try {
      const id = await startBackendRun(cond);
      const list = await fetchBackendRuns();
      setRuns(list);
      setSelectedRunId(id);
      const s = await loadBackendRun(id, "OURS-nmpc");
      applySession(s);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }, [applySession, cond]);

  if (error) {
    return (
      <div style={{ padding: 32, fontFamily: "sans-serif" }}>
        <h3>Kayıt yüklenemedi</h3>
        <p>{error}</p>
      </div>
    );
  }

  if (!session || !session.frames.length) {
    return (
      <div style={{ padding: 32, fontFamily: "sans-serif" }}>
        Gerçek 6DOF uçuş kaydı yükleniyor...
      </div>
    );
  }

  const v = session.frames[Math.min(idx, session.frames.length - 1)];
  const minutes = `${Math.floor(v.t / 60)}:${String(Math.floor(v.t % 60)).padStart(2, "0")}`;

  return (
    <>
      <TopBar
        mission={session.mission}
        method={session.method}
        runs={runs}
        selectedRunId={selectedRunId}
        onSelectRun={(id) => void handleSelectRun(id)}
        onLoadFile={(f) => void handleLoadFile(f)}
        onRunNew={() => void handleRunNew()}
        busy={busy}
        running={running}
        onTogglePlay={() => {
          if (idx >= session.frames.length - 1) setIdx(0);
          setRunning((r) => !r);
        }}
        onReset={() => {
          setIdx(0);
          setRunning(false);
        }}
        speed={speed}
        onSpeed={setSpeed}
        cond={cond}
        onCond={setCond}
        hasBackend={runs.length > 0}
      />
      <main>
        <section className="card mapcard">
          <div className="maphead">
            <b>Harita</b>
            <span className="meta">
              {session.mission} ({minutes})
            </span>
          </div>
          <MapView v={v} cond={cond} />
          <Stats v={v} />
          <div className="replay">
            <span>Zaman</span>
            <input
              type="range"
              min={0}
              max={Math.max(0, session.frames.length - 1)}
              value={idx}
              onChange={(e) => {
                setIdx(+e.target.value);
                setRunning(false);
              }}
            />
            <span style={{ minWidth: 68 }}>{v.t.toFixed(1)} s</span>
            <button
              className="btn"
              onClick={() => {
                setIdx(0);
                setRunning(true);
              }}
            >
              Oynat
            </button>
          </div>
        </section>
        <aside className="side">
          <CameraView v={v} />
          <Steps v={v} />
          <NowPanel v={v} cond={cond} live={idx === session.frames.length - 1} />
          <Claims v={v} />
          <DetailTabs v={v} initial={initialTab} />
        </aside>
      </main>
    </>
  );
}
