"""Decision trace: ``runs/<run_id>/trace.jsonl``, one interface message per line.

Line format (docs/UI.md): ``{"type": "<MessageClass>", "msg": <dataclass fields>}``.
Enums become their value, tuples become lists, images are written as ``null`` in the JSON and
saved next to it as ``camera/<frame_id>.png`` (the UI's camera panel replays these).
Ground truth never goes into this file; it is written to ``truth.jsonl`` for evaluation.
"""
from __future__ import annotations

import dataclasses
import json
import math
from enum import Enum
from pathlib import Path
from typing import Any, Optional, TextIO


def to_jsonable(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        out = {}
        for f in dataclasses.fields(obj):
            v = getattr(obj, f.name)
            out[f.name] = None if f.name == "image" else to_jsonable(v)
        return out
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if hasattr(obj, "tolist"):  # numpy scalars / arrays other than images
        return obj.tolist()
    return obj


class TraceWriter:
    def __init__(self, run_dir: str | Path) -> None:
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._trace: Optional[TextIO] = open(self.dir / "trace.jsonl", "w", encoding="utf-8")
        self._truth: Optional[TextIO] = open(self.dir / "truth.jsonl", "w", encoding="utf-8")

    def write(self, msg: Any, type_name: Optional[str] = None) -> None:
        if self._trace is None:
            return
        cam = msg if type(msg).__name__ == "CameraFrame" else getattr(msg, "camera", None)
        if cam is not None and getattr(cam, "image", None) is not None:
            self._save_image(cam.frame_id, cam.image)
        line = {"type": type_name or type(msg).__name__, "msg": to_jsonable(msg)}
        self._trace.write(json.dumps(line, ensure_ascii=False) + "\n")

    def _save_image(self, frame_id: str, image: Any) -> None:
        """Camera images go next to the trace as camera/<frame_id>.png (the JSON line keeps image=null)."""
        path = self.dir / "camera" / f"{frame_id}.png"
        if path.exists():
            return
        try:
            import cv2
            import numpy as np

            path.parent.mkdir(exist_ok=True)
            cv2.imwrite(str(path), cv2.cvtColor(np.asarray(image, dtype=np.uint8), cv2.COLOR_RGB2BGR))
        except ImportError:  # opencv is in requirements/sim.txt; without it only the images are skipped
            pass

    def write_truth(self, record: dict[str, Any]) -> None:
        if self._truth is not None:
            self._truth.write(json.dumps(to_jsonable(record), ensure_ascii=False) + "\n")

    def close(self) -> None:
        for f in (self._trace, self._truth):
            if f is not None:
                f.close()
        self._trace = self._truth = None

    def __enter__(self) -> "TraceWriter":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
