"""Visual demo: fly the demo mission frame by frame, ask the VLM at each frame, write an HTML page.

    python -m uavlm.language.demo                      # default model, opens data/demo/index.html
    python -m uavlm.language.demo --model qwen3.5:4b-q4_K_M --no-open

Each frame shows the camera image with the model's boxes (blue) and the true object boxes (yellow),
the remaining steps with the model's reasons, its claims and its uncertainties.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont

from uavlm.language.backends import OllamaBackend
from uavlm.language.interpreter import InterpreterConfig, VlmSceneInterpreter
from uavlm.language.smoke import iou
from uavlm.perception.synthetic import DEFAULT_MISSION, Cloud, demo_world, make_state, render_view

DEFAULT_MODEL = "gemma4:12b-it-q4_K_M"
FONT = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


@dataclass(frozen=True)
class Frame:
    title: str
    north: float
    east: float
    heading_deg: float
    completed: tuple[tuple[str, str], ...] = ()
    cloud: Optional[Cloud] = None


DEPOT_DONE = (("observe", "depot"),)
BRIDGE_DONE = (("observe", "depot"), ("goto", "bridge"))
FLIGHT: list[Frame] = [
    Frame("1 · Kalkış sonrası, depo uzakta", -90, -70, 26),
    Frame("2 · Depoya giderken", 250, 110, 26),
    Frame("3 · Depo kadrajda", 585, 262, 30),
    Frame("4 · Aynı an, depo bulutun altında olsaydı", 585, 262, 30, cloud=Cloud(620, 280, 70)),
    Frame("5 · Depo gözlemlendi, köprüye dönüldü", 420, -30, 240, DEPOT_DONE),
    Frame("6 · Köprü kadrajda", 200, -440, 240, DEPOT_DONE),
    Frame("7 · Köprü geçildi, eve dönüş", 100, -260, 110, BRIDGE_DONE),
    Frame("8 · İniş bölgesi kadrajda", 0, -30, 110, BRIDGE_DONE),
]

KIND_TR = {"goto": "git", "observe": "gözlemle", "return": "dön"}
REL_TR = {"visible": "görünüyor", "not_visible": "görünmüyor", "occluded": "örtülü"}
PHASE_TR = {"transit": "yolda", "search": "arıyor", "observe": "gözlem", "return": "dönüş", "done": "bitti"}


def draw(image, gt: dict[str, tuple[float, float, float, float]], model: dict[str, tuple[float, float, float, float]]) -> str:
    im = Image.fromarray(image).convert("RGB")
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT, 26)
    for name, b in gt.items():
        d.rectangle(b, outline=(255, 214, 0), width=4)
    for name, b in model.items():
        d.rectangle(b, outline=(40, 120, 255), width=6)
        d.rectangle((b[0], max(0, b[1] - 34), b[0] + 16 * len(name) + 14, max(0, b[1] - 34) + 34), fill=(40, 120, 255))
        d.text((b[0] + 7, max(0, b[1] - 34) + 3), name, fill="white", font=font)
    buf = io.BytesIO()
    im.resize((im.width // 2, im.height // 2)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default="data/demo/index.html")
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args(argv)

    world = demo_world()
    names = {o.object_id: o.name for o in world.objects}
    interp = VlmSceneInterpreter(OllamaBackend(args.model), InterpreterConfig())
    cards: list[str] = []
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8"><meta http-equiv="refresh" content="2">'
                    '<title>VLM demo</title></head><body style="font-family:-apple-system,Helvetica;padding:32px;color:#284b7a">'
                    f'<h2>Model yükleniyor ve ilk kareye bakıyor…</h2><p>{html.escape(args.model)} · sayfa kendini yeniliyor</p></body></html>',
                    encoding="utf-8")
    if not args.no_open:
        webbrowser.open(path.resolve().as_uri())  # works on macOS, Windows and Linux
    for i, f in enumerate(FLIGHT):
        view = render_view(world, make_state(f.north, f.east, f.heading_deg), cloud=f.cloud, seed=i, frame_id=f"cam-demo-{i + 1}")
        interp.mark_completed_steps(f.completed)
        plan = interp.interpret(DEFAULT_MISSION, view.camera, view.state, world)
        rec = interp.last_call
        assert rec is not None
        out = rec.output
        by_claim = {c.claim_id: c for c in plan.claims}
        model_boxes = {names.get(by_claim[cid].subject, by_claim[cid].subject): b for cid, b in rec.claim_bboxes.items()}
        img = draw(view.camera.image, view.gt_boxes, model_boxes)
        print(f"{f.title}: {plan.latency_s:.1f}s phase={plan.phase} steps={[g.kind.value for g in plan.subgoals]}", flush=True)

        done = "".join(f"<li class='done'>{KIND_TR[k]} · {html.escape(names[t])}</li>" for k, t in f.completed)
        steps = "".join(
            f"<li><b>{KIND_TR[g.kind]}</b> · {html.escape(g.target)}<span class='why'>{html.escape(g.reason)}</span></li>"
            for g in (out.subgoals if out else []))
        claims = ""
        for c in (out.claims if out else []):
            oid = next((o.object_id for o in world.objects if c.object in (o.object_id, o.name)), None)
            score = ""
            vf = view.visible_fraction.get(oid, 0.0) if oid else 0.0
            if oid in view.gt_boxes and vf < 0.5:
                score = f" · gerçekte sadece %{vf * 100:.0f}'i görünüyor (iki cevap da kabul)"
            elif oid in view.gt_boxes:
                b = next((rec.claim_bboxes[x.claim_id] for x in plan.claims if x.subject == oid and x.claim_id in rec.claim_bboxes), None)
                score = f" · gerçekte görünüyor{f', IoU {iou(b, view.gt_boxes[oid]):.2f}' if b else ''}"
            elif oid is not None:
                score = " · gerçekte görünmüyor"
            ok = (c.relation == "visible") == (oid in view.gt_boxes) if oid else None
            cls = "" if ok is None else ("partial" if oid in view.gt_boxes and vf < 0.5 else ("ok" if ok else "bad"))
            claims += (f"<li class='{cls}'><b>{html.escape(c.object)}</b>: {REL_TR[c.relation]} (güven {c.confidence:.2f})"
                       f"<span class='truth'>{score}</span><span class='why'>{html.escape(c.reason or '')}</span></li>")
        unc = "".join(f"<li>{html.escape(u)}</li>" for u in plan.uncertainties) or "<li class='muted'>yok</li>"
        notes = []
        if len(rec.attempts) > 1:
            notes.append(f"{len(rec.attempts)} deneme: " + html.escape(" | ".join(rec.errors)))
        if rec.merged_steps:
            notes.append("birleştirilen adım: " + ", ".join(rec.merged_steps))
        if rec.fixed_phase:
            notes.append("aşama kodda düzeltildi: " + rec.fixed_phase)
        if rec.stale:
            notes.append("geçerli çıktı yok, son geçerli plan kullanıldı")
        note_html = "".join(f"<div class='note'>{n}</div>" for n in notes)
        tokens = sum(a.completion_tokens or 0 for a in rec.attempts)
        cards.append(f"""
<section class="card">
  <div class="img"><img src="data:image/png;base64,{img}"/></div>
  <div class="info">
    <h2>{html.escape(f.title)}</h2>
    <div class="meta"><span class="phase">{PHASE_TR.get(plan.phase, plan.phase)}</span>
      {plan.latency_s:.1f} s · {tokens} token · irtifa 100 m · yön {f.heading_deg:.0f}°</div>
    {note_html}
    <h3>Tamamlanan</h3><ul>{done or "<li class='muted'>yok</li>"}</ul>
    <h3>Kalan adımlar (modelin gerekçesiyle)</h3><ol>{steps}</ol>
    <h3>İddialar</h3><ul>{claims}</ul>
    <h3>Belirsizlikler</h3><ul>{unc}</ul>
  </div>
</section>""")

        running = i + 1 < len(FLIGHT)
        refresh = '<meta http-equiv="refresh" content="3">' if running else ""
        status = (f"{i + 1}/{len(FLIGHT)} kare bitti · model {i + 2}. kareye bakıyor… (sayfa kendini yeniliyor)"
                  if running else f"Bitti: {len(FLIGHT)}/{len(FLIGHT)} kare.")
        page = f"""<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8">{refresh}<title>VLM demo · {html.escape(args.model)}</title>
<style>
body{{font-family:-apple-system,Helvetica,Arial,sans-serif;background:#f4f5f7;color:#1d2430;margin:0;padding:24px 32px}}
header h1{{margin:0 0 4px;font-size:22px;color:#284b7a}} header p{{margin:2px 0;color:#566273}}
.legend span{{display:inline-block;margin-right:16px}} .sw{{display:inline-block;width:14px;height:10px;margin-right:6px;border:3px solid}}
.card{{display:flex;gap:22px;background:#fff;border:1px solid #dde2e8;border-radius:8px;padding:16px;margin:16px 0}}
.img img{{width:512px;border-radius:4px;display:block}} .info{{flex:1;min-width:0}}
h2{{margin:0 0 6px;font-size:17px}} h3{{margin:12px 0 4px;font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:#6a7686}}
ul,ol{{margin:0;padding-left:20px}} li{{margin:3px 0;font-size:14px}}
.why{{display:block;color:#566273;font-size:13px}} .truth{{color:#6a7686;font-size:12px}}
.ok{{border-left:3px solid #3c8d5a;padding-left:6px;list-style:none;margin-left:-20px}}
.bad{{border-left:3px solid #c0392b;padding-left:6px;list-style:none;margin-left:-20px;background:#fdf1ef}}
.partial{{border-left:3px solid #e0a526;padding-left:6px;list-style:none;margin-left:-20px}}
.done{{color:#6a7686;text-decoration:line-through}} .muted{{color:#9aa4b1}}
.meta{{color:#566273;font-size:13px}} .phase{{background:#284b7a;color:#fff;border-radius:3px;padding:1px 8px;margin-right:8px}}
.note{{background:#fff4dc;border:1px solid #e0a526;border-radius:4px;padding:4px 8px;margin-top:8px;font-size:13px}}
</style></head><body>
<header><h1>VLM sahne yorumlayıcı · adım adım demo</h1>
<p>Model: <b>{html.escape(args.model)}</b> (frozen, Ollama) · Görev: “{html.escape(DEFAULT_MISSION.text)}”</p>
<p>Uçak görevi uçuyor; her kartta kameranın o anki fotoğrafı ve modelin ne düşündüğü var. Yeni kartlar alta eklenir.</p>
<p class="legend"><span><i class="sw" style="border-color:#2878ff"></i>modelin kutusu</span>
<span><i class="sw" style="border-color:#ffd600"></i>gerçek konum</span>
<span style="color:#3c8d5a">▌ iddia doğru</span><span style="color:#c0392b">▌ iddia yanlış</span><span style="color:#b07d10">▌ büyük kısmı örtülü, iki cevap da kabul</span>
<span>Görüntünün üstü = uçuş yönü</span></p>
<p><b>{status}</b></p></header>
{''.join(cards)}
</body></html>"""
        path.write_text(page, encoding="utf-8")
    print(f"written: {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
