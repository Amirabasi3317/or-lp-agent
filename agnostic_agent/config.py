"""Configuration loader for the model-agnostic LP agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
OLLAMA_DEFAULT_BASE_URL = "http://localhost:11434/v1"
AGENT_DIR = Path(__file__).resolve().parent


@dataclass
class LLMConfig:
    """Provider-agnostic LLM configuration loaded from environment variables."""

    provider: str = "gemini"  # gemini | gemini_native | openai_compatible | ollama
    model: str = "gemini-helium"
    api_key: str = ""
    base_url: str | None = None
    temperature: float = 0.1
    max_iterations: int = 3

    @classmethod
    def from_env(cls, env_file: str | None = None) -> "LLMConfig":
        """Load configuration from `agnostic_agent/.env` (or custom path) and environment."""
        default_env = AGENT_DIR / ".env"
        load_dotenv(dotenv_path=env_file or default_env, override=False)

        provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
        model = os.getenv("LLM_MODEL", "").strip()
        api_key = os.getenv("LLM_API_KEY", "").strip()
        base_url = os.getenv("LLM_BASE_URL", "").strip() or None
        temperature = float(os.getenv("LLM_TEMPERATURE", "0.1"))
        max_iterations = int(os.getenv("AGENT_MAX_ITERATIONS", "3"))

        if provider in ("gemini", "gemini_native"):
            if not api_key:
                api_key = os.getenv("GEMINI_API_KEY", "").strip()
            if not model:
                model = "gemini-helium"
            if provider == "gemini" and not base_url:
                base_url = GEMINI_OPENAI_BASE_URL
        elif provider == "ollama":
            if not api_key:
                api_key = "ollama"
            if not model:
                model = "qwen2.5:7b"
            if not base_url:
                base_url = OLLAMA_DEFAULT_BASE_URL
        else:
            if not api_key:
                api_key = os.getenv("OPENAI_API_KEY", "").strip()
            if not model:
                model = "gpt-4o-mini"

        return cls(
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            max_iterations=max_iterations,
        )
