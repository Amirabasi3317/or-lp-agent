"""Utilities for robustly extracting and validating JSON from LLM outputs."""

from __future__ import annotations

import json
import re
from typing import TypeVar
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def extract_json_text(raw_text: str) -> str:
    """Strip markdown code fences or surrounding prose to isolate a JSON object."""
    text = raw_text.strip()
    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    if text.startswith("{") and text.endswith("}"):
        return text

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]

    raise ValueError(f"No JSON object found in model output:\n{raw_text[:400]}")


def parse_pydantic_json(raw_text: str, schema_cls: type[T]) -> T:
    """Parse raw LLM text into a validated Pydantic model instance."""
    json_str = extract_json_text(raw_text)
    data = json.loads(json_str)
    return schema_cls.model_validate(data)
