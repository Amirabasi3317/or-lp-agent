"""Media helpers for loading image inputs (PNG, JPG, WEBP, etc.) for multimodal LP modeling."""

from __future__ import annotations

import base64
import mimetypes
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}


@dataclass(frozen=True)
class ImageInput:
    """Loaded image payload ready for OpenAI-compatible or native Gemini clients."""

    path: Path
    mime_type: str
    raw_bytes: bytes
    base64_data: str

    @property
    def data_url(self) -> str:
        """Return an RFC 2397 data URL (`data:<mime>;base64,...`)."""
        return f"data:{self.mime_type};base64,{self.base64_data}"


def load_image_input(image_path: str | Path) -> ImageInput:
    """Read and base64-encode a local image file."""
    path = Path(image_path).expanduser().resolve()
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_IMAGE_EXTENSIONS))
        raise ValueError(
            f"Unsupported image extension '{ext}' for {path.name}. Supported: {supported}"
        )

    mime_type, _ = mimetypes.guess_type(str(path))
    if not mime_type:
        mime_type = "image/jpeg" if ext in (".jpg", ".jpeg") else f"image/{ext.lstrip('.')}"

    raw_bytes = path.read_bytes()
    base64_data = base64.b64encode(raw_bytes).decode("ascii")
    return ImageInput(
        path=path,
        mime_type=mime_type,
        raw_bytes=raw_bytes,
        base64_data=base64_data,
    )


def build_multimodal_content(text: str, images: list[ImageInput] | None = None) -> str | list[dict]:
    """Build either a plain text content string or an OpenAI-compatible multimodal content list."""
    if not images:
        return text

    parts: list[dict] = [{"type": "text", "text": text}]
    for img in images:
        parts.append(
            {
                "type": "image_url",
                "image_url": {"url": img.data_url},
            }
        )
    return parts
