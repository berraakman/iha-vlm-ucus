"""VLM backends. The interpreter only depends on the VlmBackend protocol, so Ollama (local),
transformers or vLLM (server) can be swapped without touching prompt or parsing code."""
from __future__ import annotations

import io
import time
from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class VlmReply:
    text: str
    model: str
    latency_s: float
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None


class VlmBackend(Protocol):
    model: str

    def generate(self, system: str, user: str, image: Optional[np.ndarray]) -> VlmReply: ...


def image_to_png(image: np.ndarray) -> bytes:
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(f"expected HxWx3 uint8 image, got shape={image.shape} dtype={image.dtype}")
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG")
    return buf.getvalue()


class BackendError(RuntimeError):
    """The backend could not produce an answer (not a bad answer: no answer at all)."""

    def __init__(self, message: str, latency_s: float) -> None:
        super().__init__(message)
        self.latency_s = latency_s


class OllamaBackend:
    """Local backend through the Ollama server (default http://localhost:11434)."""

    def __init__(
        self,
        model: str,
        host: Optional[str] = None,
        temperature: float = 0.0,
        num_ctx: Optional[int] = None,  # sent only when set: a different value makes a shared server reload the model
        think: bool = False,
        timeout_s: float = 120.0,
        max_tokens: int = 1024,  # normal answers are 200-400 tokens; stops runaway generation
    ) -> None:
        import ollama  # local import: only needed when this backend is used

        self.model = model
        self._client = ollama.Client(host=host, timeout=timeout_s)
        self._options: dict[str, float] = {"temperature": temperature, "num_predict": max_tokens}
        if num_ctx is not None:
            self._options["num_ctx"] = num_ctx
        self._think = think

    def generate(self, system: str, user: str, image: Optional[np.ndarray]) -> VlmReply:
        user_msg: dict[str, object] = {"role": "user", "content": user}
        if image is not None:
            user_msg["images"] = [image_to_png(image)]
        t0 = time.perf_counter()
        try:
            resp = self._client.chat(
                model=self.model,
                messages=[{"role": "system", "content": system}, user_msg],
                options=self._options,
                think=self._think,
            )
        except Exception as exc:  # timeout, connection refused, model not found, ...
            raise BackendError(f"{type(exc).__name__}: {exc}", time.perf_counter() - t0) from exc
        latency = time.perf_counter() - t0
        return VlmReply(
            text=resp.message.content or "",
            model=self.model,
            latency_s=latency,
            prompt_tokens=getattr(resp, "prompt_eval_count", None),
            completion_tokens=getattr(resp, "eval_count", None),
        )
