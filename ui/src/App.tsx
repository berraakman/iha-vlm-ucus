import { useCallback, useEffect, useRef, useState } from "react";
import { MockSim } from "./data/mockSim";
import type { TestConditions, ViewFrame } from "./data/view";
import { CameraView } from "./components/CameraView";
import { DetailTabs } from "./components/DetailTabs";
import { MapView } from "./components/MapView";
import { Claims, NowPanel, Steps } from "./components/SidePanels";
import { Stats } from "./components/Stats";
import { TopBar } from "./components/TopBar";

const DEFAULT_MISSION = "Kırmızı çatılı depoyu gözlemle, sonra köprünün üzerinden geçip iniş bölgesine dön.";
const STEP_S = 0.1;

// Test aids in the URL hash: #ff=60 (fast-forward 60 s), #cloud, #wrong, #tab=vlm|log
const hash = typeof location !== "undefined" ? location.hash : "";
const initialCond: TestConditions = {
  wind: 4, delayMs: 100, cloud: /cloud/.test(hash), wrongClaim: /wrong/.test(hash), grounding: !/nogrounding/.test(hash),
};
const initialTab = (/tab=(vlm|log)/.exec(hash)?.[1] ?? "cands") as "cands" | "vlm" | "log";

function newSim(mission: string, cond: TestConditions, fastForwardS = 0): MockSim {
  const sim = new MockSim(mission, cond);
  for (let i = 0; i < fastForwardS / STEP_S && !sim.done; i++) sim.step(STEP_S);
  return sim;
}

export function App() {
  const [mission, setMission] = useState(DEFAULT_MISSION);
  const [cond, setCond] = useState<TestConditions>(initialCond);
  const [speed, setSpeed] = useState(2);
  const [running, setRunning] = useState(true);
  const [replayIdx, setReplayIdx] = useState<number | null>(null);
  const simRef = useRef<MockSim>(newSim(DEFAULT_MISSION, initialCond, Number(/ff=(\d+)/.exec(hash)?.[1] ?? 0)));
  const [frame, setFrame] = useState<ViewFrame>(() => simRef.current.frame());

  // animation loop: advance sim time at `speed`x real time
  useEffect(() => {
    if (!running || replayIdx !== null) return;
    let raf = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const sim = simRef.current;
      const steps = Math.min(40, Math.max(1, Math.round(((now - last) / 1000) * (speed / STEP_S))));
      last = now;
      for (let i = 0; i < steps && !sim.done; i++) sim.step(STEP_S);
      setFrame(sim.frame());
      if (sim.done) setRunning(false);
      else raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [running, replayIdx, speed]);

  const start = useCallback(() => {
    simRef.current = newSim(mission, cond);
    setReplayIdx(null);
    setFrame(simRef.current.frame());
    setRunning(true);
  }, [mission, cond]);

  const reset = useCallback(() => {
    simRef.current = newSim(mission, cond);
    setReplayIdx(null);
    setFrame(simRef.current.frame());
    setRunning(false);
  }, [mission, cond]);

  const changeCond = (c: TestConditions) => {
    setCond(c);
    simRef.current.setConditions(c);
    simRef.current.log("sys", "Test koşulları değişti");
  };

  const sim = simRef.current;
  const v = replayIdx !== null && sim.snaps[replayIdx] ? sim.snaps[replayIdx] : frame;
  const live = replayIdx === null;
  const minutes = `${Math.floor(v.t / 60)}:${String(Math.floor(v.t % 60)).padStart(2, "0")}`;

  return (
    <>
      <TopBar
        mission={mission} onMissionChange={setMission} onStart={start}
        running={running && live}
        onTogglePlay={() => { if (sim.done) return; setReplayIdx(null); setRunning((r) => !r); }}
        onReset={reset} speed={speed} onSpeed={setSpeed} cond={cond} onCond={changeCond}
      />
      <main>
        <section className="card mapcard">
          <div className="maphead"><b>Harita</b><span className="meta">Uçuş süresi {minutes}</span></div>
          <MapView v={v} cond={cond} />
          <Stats v={v} />
          <div className="replay">
            <span>Geri sar</span>
            <input
              type="range" min={0} max={Math.max(0, sim.snaps.length - 1)}
              value={replayIdx ?? Math.max(0, sim.snaps.length - 1)}
              onChange={(e) => { setReplayIdx(+e.target.value); setRunning(false); }}
            />
            <span style={{ minWidth: 64 }}>{live ? "canlı" : `${v.t.toFixed(0)}. saniye`}</span>
            <button className="btn" onClick={() => setReplayIdx(null)}>Canlı</button>
          </div>
        </section>
        <aside className="side">
          <CameraView v={v} />
          <Steps v={v} />
          <NowPanel v={v} cond={cond} live={live} />
          <Claims v={v} />
          <DetailTabs v={v} initial={initialTab} />
        </aside>
      </main>
    </>
  );
}
