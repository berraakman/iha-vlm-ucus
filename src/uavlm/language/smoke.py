import argparse
import json
import sys

from PIL import Image

from uavlm.language.backends import DEFAULT_MODEL, OllamaBackend
from uavlm.language.interpreter import InterpreterConfig, VlmSceneInterpreter
from uavlm.language.prompt import build_prompt
from uavlm.perception.synthetic import DEFAULT_MISSION, SCENES, demo_world, scene

type Box = tuple[float, float, float, float]


def _out(text: str = "") -> None:
    sys.stdout.write(f"{text}\n")
    sys.stdout.flush()


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Single VLM smoke call on a synthetic scene")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--scene", default="approach", choices=sorted(SCENES))
    ap.add_argument("--save", help="save the input image here")
    ap.add_argument("--think", action="store_true", help="enable the model's thinking mode")
    ap.add_argument("--show-prompt", action="store_true")
    ap.add_argument(
        "--max-side", type=int, default=None, help="downscale the image sent to the VLM"
    )
    ap.add_argument("--quiet", action="store_true", help="one summary line only")
    args = ap.parse_args(argv)

    view = scene(args.scene)
    world = demo_world()
    if args.save and view.camera.image is not None:
        Image.fromarray(view.camera.image).save(args.save)
    if args.show_prompt:
        prompt = build_prompt("scene_v1", DEFAULT_MISSION, view.camera, view.state, world)
        _out(f"=== SYSTEM ===\n{prompt.system}\n=== USER ===\n{prompt.user}\n")

    interp = VlmSceneInterpreter(
        OllamaBackend(args.model, think=args.think),
        InterpreterConfig(max_image_side=args.max_side),
    )
    plan = interp.interpret(DEFAULT_MISSION, view.camera, view.state, world)
    rec = interp.last_call
    if rec is None:
        msg = "interpreter produced no call record"
        raise RuntimeError(msg)

    if args.quiet:
        best = {
            c.subject: iou(rec.claim_bboxes[c.claim_id], view.gt_boxes[c.subject])
            for c in plan.claims
            if c.claim_id in rec.claim_bboxes and c.subject in view.gt_boxes
        }
        by_id = interp.goal_step_map()
        steps = " ".join(f"{g.kind.value}:{by_id[g.goal_id][1]}" for g in plan.subgoals)
        out_tok = sum(a.completion_tokens or 0 for a in rec.attempts)
        rounded_ious = {k: round(v, 2) for k, v in best.items()}
        claims_summary = [(c.subject, c.relation) for c in plan.claims]
        _out(
            f"{args.model:20s} {args.scene:9s} side={args.max_side or 1024:<5} "
            f"{plan.latency_s:6.1f}s tries={len(rec.attempts)} stale={rec.stale} "
            f"phase={plan.phase:8s} steps=[{steps}] claims={claims_summary} "
            f"iou={rounded_ious} out_tok={out_tok}"
        )
        return

    for i, attempt in enumerate(rec.attempts):
        _out(
            f"=== RAW ANSWER (attempt {i + 1}, {attempt.latency_s:.2f} s, "
            f"in={attempt.prompt_tokens} out={attempt.completion_tokens} tokens) ==="
        )
        _out(attempt.text)
    for err in rec.errors:
        _out(f"!!! invalid: {err}")
    _out(
        f"\n=== PLAN {plan.header.msg_id} · phase={plan.phase} · "
        f"stale={rec.stale} · {plan.latency_s:.2f} s ==="
    )
    for g in plan.subgoals:
        _out(f"  {g.goal_id} {g.kind.value:8s} target_ned={g.target_ned} claims={g.claim_ids}")
    for c in plan.claims:
        _out(
            f"  {c.claim_id} {c.subject:15s} {c.relation:12s} "
            f"conf={c.confidence:.2f} bbox={rec.claim_bboxes.get(c.claim_id)}"
        )
    for u in plan.uncertainties:
        _out(f"  ? {u}")

    width, height = view.camera.intrinsics.width, view.camera.intrinsics.height
    _out(f"\n=== GROUND TRUTH (image {width}x{height}) ===")
    _out("  boxes: " + json.dumps({k: [round(x) for x in v] for k, v in view.gt_boxes.items()}))
    _out(f"  visible fraction: {view.visible_fraction}")
    for c in plan.claims:
        box = rec.claim_bboxes.get(c.claim_id)
        gt = view.gt_boxes.get(c.subject)
        if box is not None and gt is not None:
            _out(f"  {c.subject}: IoU={iou(box, gt):.2f}")


if __name__ == "__main__":
    main()
