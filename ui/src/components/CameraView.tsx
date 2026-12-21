import { useEffect, useRef } from "react";
import type { NE, ViewFrame } from "../data/view";
import { RIVER, STATUS, TREES, WORLD, obj } from "../data/world";
import { shortName } from "../data/mockSim";

const W = 760, H = 400;

/** Synthetic downward camera. With real data this becomes CameraFrame.image + boxes from CoverageEvidence. */
export function CameraView({ v }: { v: ViewFrame }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const c = v.cam;

  useEffect(() => {
    const ctx = ref.current?.getContext("2d");
    if (!ctx) return;
    ctx.fillStyle = "#a8b48e";
    ctx.fillRect(0, 0, W, H);
    if (!c) return;
    const k = (H * 0.95) / (2 * c.fp.R);
    const toC = (p: NE): [number, number] => {
      const dn = p.n - c.fp.n, de = p.e - c.fp.e;
      return [W / 2 + (-dn * Math.sin(c.psi) + de * Math.cos(c.psi)) * k, H / 2 - (dn * Math.cos(c.psi) + de * Math.sin(c.psi)) * k];
    };
    ctx.strokeStyle = "#7f9fb6";
    ctx.lineWidth = 34 * k;
    ctx.lineCap = "round";
    ctx.beginPath();
    RIVER.forEach((p, i) => { const [x, y] = toC(p); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); });
    ctx.stroke();
    ctx.fillStyle = "#7f8f66";
    for (const t of TREES) { const [x, y] = toC(t); ctx.beginPath(); ctx.arc(x, y, t.r * k * 1.4, 0, 7); ctx.fill(); }
    for (const o of WORLD) {
      const [x, y] = toC(o);
      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(-c.psi);
      if (o.kind === "building") { ctx.fillStyle = "#a3402f"; ctx.fillRect(-20 * k, -14 * k, 40 * k, 28 * k); }
      if (o.kind === "bridge") { ctx.fillStyle = "#7b5f40"; ctx.fillRect(-38 * k, -9 * k, 76 * k, 18 * k); }
      if (o.kind === "nofly") { ctx.fillStyle = "#8b8f95"; ctx.fillRect(-7 * k, -7 * k, 14 * k, 14 * k); }
      if (o.kind === "home") { ctx.strokeStyle = "#f4f3ef"; ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(0, 0, 22 * k, 0, 7); ctx.stroke(); }
      ctx.restore();
    }
    for (const id of c.visible) {
      const o = obj(id);
      if (o.kind === "nofly") continue;
      const [x, y] = toC(o);
      const gr = v.grounded.find((g) => g.subject === id);
      const s = Math.max(40, (o.r + 18) * k * 2);
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 2.5;
      ctx.strokeRect(x - s / 2, y - s / 2, s, s);
      const label = shortName(id) + (gr ? " · " + STATUS[gr.status].tr : "");
      ctx.font = "600 20px -apple-system, Segoe UI, sans-serif";
      const tw = ctx.measureText(label).width;
      ctx.fillStyle = "rgba(31,35,40,.8)";
      ctx.fillRect(x - s / 2, y - s / 2 - 30, tw + 14, 26);
      ctx.fillStyle = "#fff";
      ctx.fillText(label, x - s / 2 + 7, y - s / 2 - 11);
    }
    if (c.vf < 1) { ctx.fillStyle = `rgba(248,248,246,${(1 - c.vf) * 0.85})`; ctx.fillRect(0, 0, W, H); }
  }, [c, v.grounded]);

  const targetInView = !!c && c.visible.some((id) => obj(id).kind !== "nofly");
  return (
    <div className="card sec camsec">
      <h2>Kamera {targetInView && <span>● hedef görüşte</span>}</h2>
      <canvas ref={ref} width={W} height={H} style={{ width: "100%", display: "block", borderRadius: 8 }} />
      <div className="camcap">
        {c ? `Uçağın altındaki görüntü · yukarısı uçuş yönü${c.vf < 1 ? ` · görüş %${Math.round(c.vf * 100)}` : ""}` : "Kamera görüntüsü bekleniyor"}
      </div>
    </div>
  );
}
