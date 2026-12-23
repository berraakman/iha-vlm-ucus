import argparse
import base64
import html
import io
import sys
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from uavlm.interfaces import SemanticPlan, WorldMap
from uavlm.language.backends import OllamaBackend
from uavlm.language.interpreter import CallRecord, InterpreterConfig, VlmSceneInterpreter
from uavlm.language.smoke import Box, iou
from uavlm.perception.synthetic import (
    DEFAULT_MISSION,
    Cloud,
    SyntheticView,
    demo_world,
    make_state,
    render_view,
)

DEFAULT_MODEL: Final[str] = "gemma4:12b-it-q4_K_M"
FONT: Final[str] = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
_VISIBLE_THRESHOLD: Final[float] = 0.5
_MIN_RETRIES_TO_NOTE: Final[int] = 2


@dataclass(frozen=True, slots=True)
class Frame:
    title: str
    north: float
    east: float
    heading_deg: float
    completed: tuple[tuple[str, str], ...] = ()
    cloud: Cloud | None = None


DEPOT_DONE: Final[tuple[tuple[str, str], ...]] = (("observe", "depot"),)
BRIDGE_DONE: Final[tuple[tuple[str, str], ...]] = (("observe", "depot"), ("goto", "bridge"))
FLIGHT: Final[list[Frame]] = [
    Frame("1 · Kalkış sonrası, depo uzakta", -90, -70, 26),
    Frame("2 · Depoya giderken", 250, 110, 26),
    Frame("3 · Depo kadrajda", 585, 262, 30),
    Frame("4 · Aynı an, depo bulutun altında olsaydı", 585, 262, 30, cloud=Cloud(620, 280, 70)),
    Frame("5 · Depo gözlemlendi, köprüye dönüldü", 420, -30, 240, DEPOT_DONE),
    Frame("6 · Köprü kadrajda", 200, -440, 240, DEPOT_DONE),
    Frame("7 · Köprü geçildi, eve dönüş", 100, -260, 110, BRIDGE_DONE),
    Frame("8 · İniş bölgesi kadrajda", 0, -30, 110, BRIDGE_DONE),
]

KIND_TR: Final[dict[str, str]] = {"goto": "git", "observe": "gözlemle", "return": "dön"}
REL_TR: Final[dict[str, str]] = {
    "visible": "görünüyor",
    "not_visible": "görünmüyor",
    "occluded": "örtülü",
}
PHASE_TR: Final[dict[str, str]] = {
    "transit": "yolda",
    "search": "arıyor",
    "observe": "gözlem",
    "return": "dönüş",
    "done": "bitti",
}


def _out(text: str) -> None:
    sys.stdout.write(f"{text}\n")
    sys.stdout.flush()


def draw(image: NDArray[np.uint8], gt: dict[str, Box], model: dict[str, Box]) -> str:
    im = Image.fromarray(image).convert("RGB")
    canvas = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT, 26)
    for box in gt.values():
        canvas.rectangle(box, outline=(255, 214, 0), width=4)
    for name, box in model.items():
        canvas.rectangle(box, outline=(40, 120, 255), width=6)
        top = max(0.0, box[1] - 34)
        canvas.rectangle(
            (box[0], top, box[0] + 16 * len(name) + 14, top + 34),
            fill=(40, 120, 255),
        )
        canvas.text((box[0] + 7, top + 3), name, fill="white", font=font)
    buf = io.BytesIO()
    im.resize((im.width // 2, im.height // 2)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _render_claims_html(
    world: WorldMap,
    view: SyntheticView,
    plan: SemanticPlan,
    rec: CallRecord,
) -> str:
    if rec.output is None:
        return ""
    items: list[str] = []
    for claim in rec.output.claims:
        oid = next(
            (obj.object_id for obj in world.objects if claim.object in (obj.object_id, obj.name)),
            None,
        )
        score = ""
        in_gt = oid is not None and oid in view.gt_boxes
        vf = view.visible_fraction.get(oid, 0.0) if oid is not None else 0.0
        if in_gt and vf < _VISIBLE_THRESHOLD:
            score = f" · gerçekte sadece %{vf * 100:.0f}'i görünüyor (iki cevap da kabul)"
        elif in_gt:
            box = next(
                (
                    rec.claim_bboxes[x.claim_id]
                    for x in plan.claims
                    if x.subject == oid and x.claim_id in rec.claim_bboxes
                ),
                None,
            )
            iou_text = f", IoU {iou(box, view.gt_boxes[oid]):.2f}" if box is not None else ""
            score = f" · gerçekte görünüyor{iou_text}"
        elif oid is not None:
            score = " · gerçekte görünmüyor"
        ok = (claim.relation == "visible") == in_gt if oid is not None else None
        if ok is None:
            css = ""
        elif in_gt and vf < _VISIBLE_THRESHOLD:
            css = "partial"
        else:
            css = "ok" if ok else "bad"
        items.append(
            f"<li class='{css}'><b>{html.escape(claim.object)}</b>: "
            f"{REL_TR[claim.relation]} (güven {claim.confidence:.2f})"
            f"<span class='truth'>{score}</span>"
            f"<span class='why'>{html.escape(claim.reason or '')}</span></li>"
        )
    return "".join(items)


def _render_notes_html(rec: CallRecord) -> str:
    notes: list[str] = []
    if len(rec.attempts) >= _MIN_RETRIES_TO_NOTE:
        notes.append(f"{len(rec.attempts)} deneme: " + html.escape(" | ".join(rec.errors)))
    if rec.merged_steps:
        notes.append("birleştirilen adım: " + ", ".join(rec.merged_steps))
    if rec.fixed_phase is not None and rec.fixed_phase != "":
        notes.append("aşama kodda düzeltildi: " + rec.fixed_phase)
    if rec.stale:
        notes.append("geçerli çıktı yok, son geçerli plan kullanıldı")
    return "".join(f"<div class='note'>{note}</div>" for note in notes)


def _render_card(
    frame: Frame,
    names: dict[str, str],
    world: WorldMap,
    view: SyntheticView,
    plan: SemanticPlan,
    rec: CallRecord,
    img_b64: str,
) -> str:
    done = "".join(
        f"<li class='done'>{KIND_TR[k]} · {html.escape(names[t])}</li>" for k, t in frame.completed
    )
    out = rec.output
    steps = "".join(
        f"<li><b>{KIND_TR[g.kind]}</b> · {html.escape(g.target)}"
        f"<span class='why'>{html.escape(g.reason)}</span></li>"
        for g in (out.subgoals if out is not None else [])
    )
    claims = _render_claims_html(world, view, plan, rec)
    unc = (
        "".join(f"<li>{html.escape(u)}</li>" for u in plan.uncertainties)
        or "<li class='muted'>yok</li>"
    )
    note_html = _render_notes_html(rec)
    tokens = sum(a.completion_tokens or 0 for a in rec.attempts)
    return f"""
<section class="card">
  <div class="img"><img src="data:image/png;base64,{img_b64}"/></div>
  <div class="info">
    <h2>{html.escape(frame.title)}</h2>
    <div class="meta"><span class="phase">{PHASE_TR.get(plan.phase, plan.phase)}</span>
      {plan.latency_s:.1f} s · {tokens} token · irtifa 100 m · yön {frame.heading_deg:.0f}°</div>
    {note_html}
    <h3>Tamamlanan</h3><ul>{done or "<li class='muted'>yok</li>"}</ul>
    <h3>Kalan adımlar (modelin gerekçesiyle)</h3><ol>{steps}</ol>
    <h3>İddialar</h3><ul>{claims}</ul>
    <h3>Belirsizlikler</h3><ul>{unc}</ul>
  </div>
</section>"""


def _render_page(model: str, cards: list[str], frame_index: int) -> str:
    running = frame_index + 1 < len(FLIGHT)
    refresh = '<meta http-equiv="refresh" content="3">' if running else ""
    status = (
        f"{frame_index + 1}/{len(FLIGHT)} kare bitti · "
        f"model {frame_index + 2}. kareye bakıyor… (sayfa kendini yeniliyor)"
        if running
        else f"Bitti: {len(FLIGHT)}/{len(FLIGHT)} kare."
    )
    return (
        f'<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8">{refresh}'
        f"<title>VLM demo · {html.escape(model)}</title>\n<style>\n"
        "body{font-family:-apple-system,Helvetica,Arial,sans-serif;background:#f4f5f7;"
        "color:#1d2430;margin:0;padding:24px 32px}\n"
        "header h1{margin:0 0 4px;font-size:22px;color:#284b7a} "
        "header p{margin:2px 0;color:#566273}\n"
        ".legend span{display:inline-block;margin-right:16px} "
        ".sw{display:inline-block;width:14px;height:10px;margin-right:6px;border:3px solid}\n"
        ".card{display:flex;gap:22px;background:#fff;border:1px solid #dde2e8;"
        "border-radius:8px;padding:16px;margin:16px 0}\n"
        ".img img{width:512px;border-radius:4px;display:block} .info{flex:1;min-width:0}\n"
        "h2{margin:0 0 6px;font-size:17px} h3{margin:12px 0 4px;font-size:12px;"
        "text-transform:uppercase;letter-spacing:.04em;color:#6a7686}\n"
        "ul,ol{margin:0;padding-left:20px} li{margin:3px 0;font-size:14px}\n"
        ".why{display:block;color:#566273;font-size:13px} "
        ".truth{color:#6a7686;font-size:12px}\n"
        ".ok{border-left:3px solid #3c8d5a;padding-left:6px;list-style:none;margin-left:-20px}\n"
        ".bad{border-left:3px solid #c0392b;padding-left:6px;list-style:none;"
        "margin-left:-20px;background:#fdf1ef}\n"
        ".partial{border-left:3px solid #e0a526;padding-left:6px;"
        "list-style:none;margin-left:-20px}\n"
        ".done{color:#6a7686;text-decoration:line-through} .muted{color:#9aa4b1}\n"
        ".meta{color:#566273;font-size:13px} .phase{background:#284b7a;color:#fff;"
        "border-radius:3px;padding:1px 8px;margin-right:8px}\n"
        ".note{background:#fff4dc;border:1px solid #e0a526;border-radius:4px;"
        "padding:4px 8px;margin-top:8px;font-size:13px}\n"
        "</style></head><body>\n"
        "<header><h1>VLM sahne yorumlayıcı · adım adım demo</h1>\n"
        f"<p>Model: <b>{html.escape(model)}</b> (frozen, Ollama) · "
        f"Görev: “{html.escape(DEFAULT_MISSION.text)}”</p>\n"
        "<p>Uçak görevi uçuyor; her kartta kameranın o anki fotoğrafı ve modelin ne düşündüğü var."
        " Yeni kartlar alta eklenir.</p>\n"
        '<p class="legend"><span><i class="sw" style="border-color:#2878ff"></i>'
        "modelin kutusu</span>\n"
        '<span><i class="sw" style="border-color:#ffd600"></i>gerçek konum</span>\n'
        '<span style="color:#3c8d5a">▌ iddia doğru</span>'
        '<span style="color:#c0392b">▌ iddia yanlış</span>'
        '<span style="color:#b07d10">▌ büyük kısmı örtülü, iki cevap da kabul</span>\n'
        "<span>Görüntünün üstü = uçuş yönü</span></p>\n"
        f"<p><b>{status}</b></p></header>\n"
        f"{''.join(cards)}\n"
        "</body></html>"
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Visual step-by-step VLM demo HTML generator")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default="data/demo/index.html")
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args(argv)

    world = demo_world()
    names = {obj.object_id: obj.name for obj in world.objects}
    interp = VlmSceneInterpreter(OllamaBackend(args.model), InterpreterConfig())
    cards: list[str] = []
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    loading_html = (
        '<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8">'
        '<meta http-equiv="refresh" content="2"><title>VLM demo</title></head>'
        '<body style="font-family:-apple-system,Helvetica;padding:32px;color:#284b7a">'
        "<h2>Model yükleniyor ve ilk kareye bakıyor…</h2>"
        f"<p>{html.escape(args.model)} · sayfa kendini yeniliyor</p></body></html>"
    )
    path.write_text(loading_html, encoding="utf-8")
    if not args.no_open:
        webbrowser.open(path.resolve().as_uri())

    for i, frame in enumerate(FLIGHT):
        view = render_view(
            world,
            make_state(frame.north, frame.east, frame.heading_deg),
            cloud=frame.cloud,
            seed=i,
            frame_id=f"cam-demo-{i + 1}",
        )
        interp.mark_completed_steps(frame.completed)
        plan = interp.interpret(DEFAULT_MISSION, view.camera, view.state, world)
        rec = interp.last_call
        if rec is None or view.camera.image is None:
            msg = "demo frame did not produce a call record and image"
            raise RuntimeError(msg)
        by_claim = {c.claim_id: c for c in plan.claims}
        model_boxes = {
            names.get(by_claim[cid].subject, by_claim[cid].subject): box
            for cid, box in rec.claim_bboxes.items()
        }
        img_b64 = draw(view.camera.image, view.gt_boxes, model_boxes)
        _out(
            f"{frame.title}: {plan.latency_s:.1f}s phase={plan.phase} "
            f"steps={[g.kind.value for g in plan.subgoals]}"
        )
        cards.append(_render_card(frame, names, world, view, plan, rec, img_b64))
        path.write_text(_render_page(args.model, cards, i), encoding="utf-8")
    _out(f"written: {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
