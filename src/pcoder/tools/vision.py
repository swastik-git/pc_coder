"""analyze_image: ask a vision-capable model about a screenshot, diagram or photo.

The main coding model may not accept images, so this makes one separate, small request to
PCODER_VISION_MODEL and returns its text answer.
"""

from __future__ import annotations

import base64
import io
import mimetypes
from collections.abc import Callable
from pathlib import Path
from typing import Any

import openai

from pcoder.tools.workspace import WorkspaceError

DEFAULT_VISION_MODEL = "anthropic/claude-haiku-5.5"
DEFAULT_QUESTION = ("Describe this image in detail. Transcribe any visible text, code, error "
                    "messages or UI labels exactly, and note anything that looks wrong.")
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
               ".gif": "image/gif", ".webp": "image/webp", ".bmp": "image/bmp"}
MAX_IMAGE_BYTES = 12 * 1024 * 1024
SEND_LIMIT_BYTES = 4 * 1024 * 1024
MAX_SIDE = 2000
ANSWER_TOKENS = 1500
TIMEOUT_SECONDS = 90

UsageHook = Callable[[int, int, int, int], None]


def prepare_image(path: Path) -> tuple[str, bytes]:
    """Read an image and shrink it if it is large. Returns (mime type, bytes)."""
    ext = path.suffix.lower()
    if ext not in IMAGE_TYPES:
        raise WorkspaceError(f"unsupported image type {ext or path.name!r}; use "
                             + ", ".join(sorted(IMAGE_TYPES)))
    size = path.stat().st_size
    if size > MAX_IMAGE_BYTES:
        raise WorkspaceError(f"{path.name} is {size // (1024 * 1024)} MB; the limit is "
                             f"{MAX_IMAGE_BYTES // (1024 * 1024)} MB")
    data = path.read_bytes()
    mime = IMAGE_TYPES[ext] or mimetypes.guess_type(path.name)[0] or "image/png"
    try:
        from PIL import Image
    except ImportError:
        return mime, data  # without Pillow the original is sent as is
    try:
        with Image.open(io.BytesIO(data)) as img:
            needs_resize = max(img.size) > MAX_SIDE
            needs_convert = mime == "image/bmp" or len(data) > SEND_LIMIT_BYTES
            if not (needs_resize or needs_convert):
                return mime, data
            img.load()
            work = img.copy()
    except Exception as exc:
        raise WorkspaceError(f"{path.name} is not a readable image: {exc}") from exc
    if max(work.size) > MAX_SIDE:
        work.thumbnail((MAX_SIDE, MAX_SIDE))
    out = io.BytesIO()
    if work.mode in ("RGBA", "LA", "P") and mime != "image/jpeg":
        work.save(out, "PNG", optimize=True)
        return "image/png", out.getvalue()
    work.convert("RGB").save(out, "JPEG", quality=88)
    return "image/jpeg", out.getvalue()


class ImageAnalyzer:
    def __init__(self, base_url: str, api_key: str, model: str, on_usage: UsageHook | None = None,
                 client: Any = None) -> None:
        self.model = model
        self._on_usage = on_usage
        self._given_client = client
        self._settings = (base_url, api_key)
        self._made: Any = None

    @property
    def _client(self) -> Any:
        """Built on first use: most sessions never look at an image."""
        if self._given_client is not None:
            return self._given_client
        if self._made is None:
            base_url, api_key = self._settings
            self._made = openai.OpenAI(base_url=base_url, api_key=api_key,
                                       timeout=TIMEOUT_SECONDS, max_retries=1)
        return self._made

    def analyze(self, path: Path, question: str | None = None) -> str:
        mime, data = prepare_image(path)
        url = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                max_tokens=ANSWER_TOKENS,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": (question or DEFAULT_QUESTION).strip()},
                    {"type": "image_url", "image_url": {"url": url}},
                ]}],
            )
        except openai.OpenAIError as exc:
            raise WorkspaceError(f"the vision model ({self.model}) failed: {exc}. Set "
                                 "PCODER_VISION_MODEL to a model that accepts images.") from exc
        usage = getattr(response, "usage", None)
        if usage is not None and self._on_usage:
            details = getattr(usage, "prompt_tokens_details", None)
            extra = getattr(usage, "model_extra", None) or {}
            cost = extra.get("cost")
            self._on_usage(getattr(usage, "prompt_tokens", 0) or 0,
                           getattr(usage, "completion_tokens", 0) or 0,
                           getattr(details, "cached_tokens", 0) or 0,
                           round(float(cost) * 1_000_000) if isinstance(cost, int | float) else 0)
        choices = getattr(response, "choices", None) or []
        text = (choices[0].message.content or "").strip() if choices else ""
        if not text:
            raise WorkspaceError(f"the vision model ({self.model}) returned no text; it may not "
                                 "accept images. Set PCODER_VISION_MODEL to one that does.")
        return text
