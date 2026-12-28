"""Model-agnostic LLM client interface and provider implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any
from agnostic_agent.config import LLMConfig


class BaseLLMClient(ABC):
    """Minimal interface any LLM backend must implement."""

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        json_mode: bool = True,
    ) -> str:
        """Send chat messages and return the assistant text response."""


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
        self._client = OpenAI(api_key=config.api_key, base_url=config.base_url)

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        json_mode: bool = True,
    ) -> str:
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = self._client.chat.completions.create(**kwargs)
        except Exception:
            if json_mode:
                kwargs.pop("response_format", None)
                response = self._client.chat.completions.create(**kwargs)
            else:
                raise

        content = response.choices[0].message.content
        if not content:
            raise RuntimeError("LLM returned an empty response.")
        return content


class GeminiNativeClient(BaseLLMClient):
    """Direct Google GenAI SDK (`google-genai`) client for Gemini models (e.g., gemini-helium)."""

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
        self._client = genai.Client(api_key=config.api_key)

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        json_mode: bool = True,
    ) -> str:
        from google.genai import types

        system_parts = [m["content"] for m in messages if m["role"] == "system"]
        conversation = [
            f"{m['role'].upper()}:\n{m['content']}"
            for m in messages
            if m["role"] != "system"
        ]
        prompt = "\n\n".join(conversation)

        gen_config = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction="\n\n".join(system_parts) if system_parts else None,
            response_mime_type="application/json" if json_mode else None,
        )

        response = self._client.models.generate_content(
            model=self.config.model,
            contents=prompt,
            config=gen_config,
        )
        if not response.text:
            raise RuntimeError("Gemini returned an empty response.")
        return response.text


def create_llm_client(config: LLMConfig) -> BaseLLMClient:
    """Factory that builds the appropriate LLM client from `LLMConfig`."""
    provider = config.provider.lower()
    if provider == "gemini_native":
        return GeminiNativeClient(config)
    if provider in ("gemini", "openai_compatible", "openai", "ollama"):
        return OpenAICompatibleClient(config)
    raise ValueError(
        f"Unsupported LLM_PROVIDER='{config.provider}'. "
        "Supported values: gemini, gemini_native, openai_compatible, ollama."
    )
