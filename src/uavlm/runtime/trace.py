"""Decision trace: ``runs/<run_id>/trace.jsonl``, one interface message per line.

Line format (docs/UI.md): ``{"type": "<MessageClass>", "msg": <dataclass fields>}``.
Enums become their value, tuples become lists, images are not written (``null``).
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
        line = {"type": type_name or type(msg).__name__, "msg": to_jsonable(msg)}
        self._trace.write(json.dumps(line, ensure_ascii=False) + "\n")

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
