import io
import os
import time
from dataclasses import dataclass
from typing import Any, Final, Protocol

import numpy as np
import ollama
from numpy.typing import NDArray
from PIL import Image

# Local Ollama by default; UAVLM_MODEL and OLLAMA_HOST select another model or machine.
DEFAULT_MODEL: Final[str] = os.environ.get("UAVLM_MODEL") or "gemma4:12b"

_RGB_NDIM: Final[int] = 3
_RGB_CHANNELS: Final[int] = 3


@dataclass(frozen=True, slots=True)
class VlmReply:
    text: str
    model: str
    latency_s: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class VlmBackend(Protocol):
    model: str

    def generate(self, system: str, user: str, image: NDArray[np.uint8] | None) -> VlmReply: ...


def image_to_png(image: NDArray[np.uint8]) -> bytes:
    if image.ndim != _RGB_NDIM or image.shape[2] != _RGB_CHANNELS or image.dtype != np.uint8:
        msg = f"expected HxWx3 uint8 image, got shape={image.shape} dtype={image.dtype}"
        raise ValueError(msg)
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG")
    return buf.getvalue()


class BackendError(RuntimeError):
    def __init__(self, message: str, latency_s: float) -> None:
        super().__init__(message)
        self.latency_s = latency_s


class OllamaBackend:
    def __init__(
        self,
        model: str,
        host: str | None = None,
        temperature: float = 0.0,
        num_ctx: int | None = None,
        *,
        think: bool = False,
        timeout_s: float = 120.0,
        max_tokens: int = 1024,
        schema: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self._client = ollama.Client(host=host, timeout=timeout_s)
        self._options: dict[str, float] = {
            "temperature": temperature,
            "num_predict": max_tokens,
        }
        # Only set num_ctx when requested; changing it forces a shared server to reload the model.
        if num_ctx is not None:
            self._options["num_ctx"] = num_ctx
        self._think = think
        self._schema = schema

    def generate(self, system: str, user: str, image: NDArray[np.uint8] | None) -> VlmReply:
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
                format=self._schema,
            )
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            raise BackendError(msg, time.perf_counter() - t0) from exc
        latency = time.perf_counter() - t0
        content = resp.message.content
        return VlmReply(
            text=content if content is not None else "",
            model=self.model,
            latency_s=latency,
            prompt_tokens=resp.prompt_eval_count,
            completion_tokens=resp.eval_count,
        )
