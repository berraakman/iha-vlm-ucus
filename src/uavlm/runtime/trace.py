import dataclasses
import json
import math
from collections.abc import Mapping
from contextlib import ExitStack
from enum import Enum
from pathlib import Path
from typing import Self, TextIO

import cv2
import numpy as np

from uavlm.interfaces import CameraFrame


def _to_json_scalar(obj: object) -> object:
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.generic, np.ndarray)):
        return obj.tolist()
    return obj


def to_jsonable(obj: object) -> object:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {
            f.name: None if f.name == "image" else to_jsonable(getattr(obj, f.name))
            for f in dataclasses.fields(obj)
        }
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    return _to_json_scalar(obj)


class TraceWriter:
    def __init__(self, run_dir: str | Path) -> None:
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._stack = ExitStack()
        try:
            self._trace: TextIO | None = self._stack.enter_context(
                (self.dir / "trace.jsonl").open("w", encoding="utf-8")
            )
            self._truth: TextIO | None = self._stack.enter_context(
                (self.dir / "truth.jsonl").open("w", encoding="utf-8")
            )
        except Exception:
            self._stack.close()
            raise

    def write(self, msg: object, type_name: str | None = None) -> None:
        if self._trace is None:
            return
        cam = msg if isinstance(msg, CameraFrame) else getattr(msg, "camera", None)
        if isinstance(cam, CameraFrame) and cam.image is not None:
            self._save_image(cam.frame_id, cam.image)
        line = {"type": type_name or type(msg).__name__, "msg": to_jsonable(msg)}
        self._trace.write(json.dumps(line, ensure_ascii=False) + "\n")

    def _save_image(self, frame_id: str, image: object) -> None:
        path = self.dir / "camera" / f"{frame_id}.png"
        if path.exists():
            return
        path.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(path), cv2.cvtColor(np.asarray(image, dtype=np.uint8), cv2.COLOR_RGB2BGR))

    def write_truth(self, record: Mapping[str, object]) -> None:
        if self._truth is not None:
            self._truth.write(json.dumps(to_jsonable(dict(record)), ensure_ascii=False) + "\n")

    def close(self) -> None:
        self._stack.close()
        self._trace = None
        self._truth = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
