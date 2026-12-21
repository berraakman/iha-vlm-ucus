"""One real VLM call on a synthetic scene, printed in full. Local exploration tool, not a test.

    python -m uavlm.language.smoke --model gemma4:12b-it-q4_K_M --scene approach --save /tmp/approach.png
"""
from __future__ import annotations

import argparse
import json
from typing import Optional

from PIL import Image

from uavlm.language.backends import OllamaBackend
from uavlm.language.interpreter import InterpreterConfig, VlmSceneInterpreter
from uavlm.language.prompt import build_prompt
from uavlm.perception.synthetic import DEFAULT_MISSION, SCENES, demo_world, scene

Box = tuple[float, float, float, float]


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="gemma4:12b-it-q4_K_M")
    ap.add_argument("--scene", default="approach", choices=sorted(SCENES))
    ap.add_argument("--save", help="save the input image here")
    ap.add_argument("--think", action="store_true", help="enable the model's thinking mode")
    ap.add_argument("--show-prompt", action="store_true")
    ap.add_argument("--max-side", type=int, default=None, help="downscale the image sent to the VLM")
    ap.add_argument("--quiet", action="store_true", help="one summary line only")
    args = ap.parse_args(argv)

    view = scene(args.scene)
    world = demo_world()
    if args.save:
        Image.fromarray(view.camera.image).save(args.save)  # type: ignore[arg-type]
    if args.show_prompt:
        p = build_prompt("scene_v1", DEFAULT_MISSION, view.camera, view.state, world)
        print("=== SYSTEM ===\n" + p.system + "\n=== USER ===\n" + p.user + "\n")

    interp = VlmSceneInterpreter(OllamaBackend(args.model, think=args.think), InterpreterConfig(max_image_side=args.max_side))
    plan = interp.interpret(DEFAULT_MISSION, view.camera, view.state, world)
    rec = interp.last_call
    assert rec is not None

    if args.quiet:
        best = {c.subject: iou(rec.claim_bboxes[c.claim_id], view.gt_boxes[c.subject])
                for c in plan.claims if c.claim_id in rec.claim_bboxes and c.subject in view.gt_boxes}
        steps = " ".join(f"{g.kind.value}:{[k for k, v in interp._goal_ids.items() if v == g.goal_id][0][1]}" for g in plan.subgoals)
        out_tok = sum(a.completion_tokens or 0 for a in rec.attempts)
        print(f"{args.model:20s} {args.scene:9s} side={args.max_side or 1024:<5} {plan.latency_s:6.1f}s tries={len(rec.attempts)} "
              f"stale={rec.stale} phase={plan.phase:8s} steps=[{steps}] claims={[(c.subject, c.relation) for c in plan.claims]} "
              f"iou={ {k: round(v, 2) for k, v in best.items()} } out_tok={out_tok}")
        return
    for i, a in enumerate(rec.attempts):
        print(f"=== RAW ANSWER (attempt {i + 1}, {a.latency_s:.2f} s, in={a.prompt_tokens} out={a.completion_tokens} tokens) ===")
        print(a.text)
    for e in rec.errors:
        print(f"!!! invalid: {e}")
    print(f"\n=== PLAN {plan.header.msg_id} · phase={plan.phase} · stale={rec.stale} · {plan.latency_s:.2f} s ===")
    for g in plan.subgoals:
        print(f"  {g.goal_id} {g.kind.value:8s} target_ned={g.target_ned} claims={g.claim_ids}")
    for c in plan.claims:
        print(f"  {c.claim_id} {c.subject:15s} {c.relation:12s} conf={c.confidence:.2f} bbox={rec.claim_bboxes.get(c.claim_id)}")
    for u in plan.uncertainties:
        print(f"  ? {u}")

    w, h = view.camera.intrinsics.width, view.camera.intrinsics.height
    print(f"\n=== GROUND TRUTH (image {w}x{h}) ===")
    print("  boxes:", json.dumps({k: [round(x) for x in v] for k, v in view.gt_boxes.items()}))
    print("  visible fraction:", view.visible_fraction)
    for c in plan.claims:
        box = rec.claim_bboxes.get(c.claim_id)
        gt = view.gt_boxes.get(c.subject)
        if box and gt:
            print(f"  {c.subject}: IoU={iou(box, gt):.2f}")


if __name__ == "__main__":
    main()
