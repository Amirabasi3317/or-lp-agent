"""Model-agnostic LLM client interface, provider implementations, and auto-fallback router."""

from __future__ import annotations

import base64
import time
from abc import ABC, abstractmethod
from typing import Any, Sequence
from agnostic_agent.config import LLMConfig


def _messages_have_images(messages: list[dict[str, Any]]) -> bool:
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    return True
    return False


class BaseLLMClient(ABC):
    """Minimal interface any LLM backend must implement."""

    last_used_config: LLMConfig | None = None

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.1,
        json_mode: bool = True,
    ) -> str:
        """Send chat messages (text or multimodal content lists) and return assistant text."""


class OpenAICompatibleClient(BaseLLMClient):
    """Works with OpenAI, Gemini (OpenAI endpoint), OpenRouter, Groq, DeepSeek, AvalAI, and Ollama."""

    def __init__(self, config: LLMConfig) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "The `openai` package is required for OpenAI-compatible providers. "
                "Install it with: pip install openai"
            ) from exc

        if not config.api_key:
            raise ValueError(
                "Missing API key. Set LLM_API_KEY (or GEMINI_API_KEY / OPENAI_API_KEY) in agnostic_agent/.env."
            )

        self.config = config
        self.last_used_config = config
        self._client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout,
            max_retries=1,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.1,
        json_mode: bool = True,
    ) -> str:
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
        }
        if self.config.reasoning_effort:
            kwargs["reasoning_effort"] = self.config.reasoning_effort
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            # Only retry without optional params if the server rejected the request format (400/422),
            # not on rate-limits (429), timeouts, or server errors (5xx) so failover stays fast.
            status_code = getattr(exc, "status_code", None)
            if status_code in (400, 422) and (json_mode or "reasoning_effort" in kwargs):
                kwargs.pop("response_format", None)
                kwargs.pop("reasoning_effort", None)
                response = self._client.chat.completions.create(**kwargs)
            else:
                raise

        content = response.choices[0].message.content
        if not content:
            raise RuntimeError("LLM returned an empty response.")
        self.last_used_config = self.config
        return content


class GeminiNativeClient(BaseLLMClient):
    """Direct Google GenAI SDK (`google-genai`) client for Gemini models."""

    def __init__(self, config: LLMConfig) -> None:
        try:
            from google import genai
        except ImportError as exc:
            raise ImportError(
                "The `google-genai` package is required for provider='gemini_native'. "
                "Install it with: pip install google-genai"
            ) from exc

        if not config.api_key:
            raise ValueError(
                "Missing GEMINI_API_KEY or LLM_API_KEY in agnostic_agent/.env."
            )

        self.config = config
        self.last_used_config = config
        self._client = genai.Client(api_key=config.api_key)

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.1,
        json_mode: bool = True,
    ) -> str:
        from google.genai import types

        system_parts: list[str] = []
        contents: list[Any] = []

        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                if isinstance(content, str):
                    system_parts.append(content)
                continue

            if isinstance(content, str):
                contents.append(f"{role.upper()}:\n{content}")
            elif isinstance(content, list):
                for part in content:
                    if part.get("type") == "text":
                        contents.append(part["text"])
                    elif part.get("type") == "image_url":
                        url = part["image_url"]["url"]
                        if url.startswith("data:") and ";base64," in url:
                            header, b64_data = url.split(";base64,", 1)
                            mime_type = header.replace("data:", "", 1)
                            contents.append(
                                types.Part.from_bytes(
                                    data=base64.b64decode(b64_data),
                                    mime_type=mime_type,
                                )
                            )

        gen_config = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction="\n\n".join(system_parts) if system_parts else None,
            response_mime_type="application/json" if json_mode else None,
        )

        response = self._client.models.generate_content(
            model=self.config.model,
            contents=contents,
            config=gen_config,
        )
        if not response.text:
            raise RuntimeError("Gemini returned an empty response.")
        self.last_used_config = self.config
        return response.text


class FallbackLLMClient(BaseLLMClient):
    """Automatically fails over across multiple LLM providers/models on rate limits or errors.

    Includes a lightweight circuit-breaker cooldown: any provider that returns HTTP 429
    is skipped for `cooldown_seconds` (default 60s) so consecutive requests go straight to
    healthy providers without wasting latency.
    """

    def __init__(
        self,
        entries: Sequence[tuple[LLMConfig, BaseLLMClient]],
        *,
        verbose: bool = True,
        cooldown_seconds: float = 60.0,
    ) -> None:
        if not entries:
            raise ValueError("FallbackLLMClient requires at least one (LLMConfig, BaseLLMClient) entry.")
        self.entries = list(entries)
        self.verbose = verbose
        self.cooldown_seconds = cooldown_seconds
        self.last_used_config = self.entries[0][0]
        self._cooldown_until: dict[str, float] = {}

    def _is_in_cooldown(self, cfg: LLMConfig, now: float) -> bool:
        return self._cooldown_until.get(cfg.label, 0.0) > now

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.1,
        json_mode: bool = True,
    ) -> str:
        needs_vision = _messages_have_images(messages)
        now = time.monotonic()

        eligible: list[tuple[LLMConfig, BaseLLMClient]] = []
        for cfg, client in self.entries:
            if needs_vision and not cfg.supports_vision:
                if self.verbose:
                    print(
                        f"[FallbackLLM] Skipping '{cfg.label}' (text-only model; request contains image)"
                    )
                continue
            eligible.append((cfg, client))

        if not eligible:
            raise RuntimeError(
                "No configured provider supports vision/image inputs. "
                "Enable at least one provider with `supports_vision: true`."
            )

        active = [(c, cl) for c, cl in eligible if not self._is_in_cooldown(c, now)]
        if active:
            if self.verbose and len(active) < len(eligible):
                skipped = [
                    f"{c.label} ({int(self._cooldown_until[c.label] - now)}s)"
                    for c, _ in eligible
                    if self._is_in_cooldown(c, now)
                ]
                print(f"[FallbackLLM] Cooldown active, skipping: {', '.join(skipped)}")
            candidates = active
        else:
            # All eligible providers are cooling down; try the one expiring soonest
            candidates = sorted(
                eligible, key=lambda pair: self._cooldown_until.get(pair[0].label, 0.0)
            )
            if self.verbose:
                print(
                    f"[FallbackLLM] All eligible providers are in cooldown; trying '{candidates[0][0].label}' first."
                )

        errors: list[str] = []
        for idx, (cfg, client) in enumerate(candidates):
            remaining_candidates = [c for c, _ in candidates[idx + 1 :]]
            has_more = bool(remaining_candidates)

            try:
                result = client.chat(
                    messages,
                    temperature=temperature,
                    json_mode=json_mode,
                )
                self._cooldown_until.pop(cfg.label, None)
                self.last_used_config = cfg
                return result
            except Exception as exc:
                err_name = type(exc).__name__
                err_msg = str(exc).splitlines()[0][:140]
                errors.append(f"{cfg.label}: {err_name}: {err_msg}")
                is_rate_limit = (
                    getattr(exc, "status_code", None) == 429
                    or "429" in err_msg
                    or "RateLimit" in err_name
                )
                if is_rate_limit and self.cooldown_seconds > 0:
                    self._cooldown_until[cfg.label] = time.monotonic() + self.cooldown_seconds
                if self.verbose:
                    cd_note = (
                        f" [cooldown {int(self.cooldown_seconds)}s]"
                        if is_rate_limit and self.cooldown_seconds > 0
                        else ""
                    )
                    action = (
                        "switching to next provider..."
                        if has_more
                        else "no more eligible providers left."
                    )
                    print(
                        f"[FallbackLLM] '{cfg.label}' failed ({err_name}: {err_msg}){cd_note} -> {action}"
                    )
                if has_more and is_rate_limit:
                    next_cfg = remaining_candidates[0]
                    if next_cfg.provider == cfg.provider and next_cfg.api_key == cfg.api_key:
                        time.sleep(2.0)

        joined = "\n  - ".join(errors)
        raise RuntimeError(f"All LLM providers failed:\n  - {joined}")


def create_llm_client(config: LLMConfig) -> BaseLLMClient:
    """Factory that builds a single LLM client from `LLMConfig`."""
    provider = config.provider.lower()
    if provider == "gemini_native":
        return GeminiNativeClient(config)
    if provider in ("gemini", "openai_compatible", "openai", "ollama"):
        return OpenAICompatibleClient(config)
    raise ValueError(
        f"Unsupported LLM_PROVIDER='{config.provider}'. "
        "Supported values: gemini, gemini_native, openai_compatible, ollama."
    )


def create_fallback_client(
    configs: Sequence[LLMConfig], *, verbose: bool = True
) -> BaseLLMClient:
    """Build a single client or a `FallbackLLMClient` across multiple configs."""
    if not configs:
        raise ValueError("No LLM configs available.")
    if len(configs) == 1:
        return create_llm_client(configs[0])

    entries = [(cfg, create_llm_client(cfg)) for cfg in configs]
    return FallbackLLMClient(entries, verbose=verbose)
