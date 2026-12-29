"""Configuration loader for the model-agnostic LP agent (single `.env` or multi-provider `providers.json`)."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path
from dotenv import load_dotenv

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
OLLAMA_DEFAULT_BASE_URL = "http://localhost:11434/v1"
AGENT_DIR = Path(__file__).resolve().parent
_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand_env_vars(value: str) -> str:
    """Expand `${VAR_NAME}` placeholders using environment variables."""
    return _ENV_VAR_PATTERN.sub(lambda m: os.getenv(m.group(1), ""), value)


@dataclass
class LLMConfig:
    """Provider-agnostic LLM configuration."""

    provider: str = "gemini"  # gemini | gemini_native | openai_compatible | ollama
    model: str = "gemini-3.1-flash-lite"
    api_key: str = ""
    base_url: str | None = None
    temperature: float = 0.1
    max_iterations: int = 3
    timeout: float = 90.0
    reasoning_effort: str | None = None
    supports_vision: bool = True
    name: str = ""

    @property
    def label(self) -> str:
        return self.name or f"{self.provider}/{self.model}"

    @classmethod
    def from_env(cls, env_file: str | None = None) -> "LLMConfig":
        """Load primary configuration from `agnostic_agent/.env` and process environment."""
        default_env = AGENT_DIR / ".env"
        load_dotenv(dotenv_path=env_file or default_env, override=False)

        provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
        model = os.getenv("LLM_MODEL", "").strip()
        api_key = os.getenv("LLM_API_KEY", "").strip()
        base_url = os.getenv("LLM_BASE_URL", "").strip() or None
        temperature = float(os.getenv("LLM_TEMPERATURE", "0.1"))
        max_iterations = int(os.getenv("AGENT_MAX_ITERATIONS", "3"))
        timeout = float(os.getenv("LLM_TIMEOUT", "90.0"))
        reasoning_effort = os.getenv("LLM_REASONING_EFFORT", "").strip() or None
        supports_vision = os.getenv("LLM_SUPPORTS_VISION", "true").strip().lower() not in (
            "0",
            "false",
            "no",
        )

        if provider in ("gemini", "gemini_native"):
            if not api_key:
                api_key = os.getenv("GEMINI_API_KEY", "").strip()
            if not model:
                model = "gemini-3.1-flash-lite"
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
            timeout=timeout,
            reasoning_effort=reasoning_effort,
            supports_vision=supports_vision,
        )


def load_provider_configs(
    providers_file: str | Path | None = None,
    env_file: str | None = None,
) -> list[LLMConfig]:
    """Load an ordered list of LLM providers for automatic failover.

    Priority:
      1. `agnostic_agent/providers.json` (if present) — supports multiple free APIs
         (Gemini, Groq, OpenRouter, Ollama, etc.) with `${ENV_VAR}` expansion.
      2. Primary `.env` config + optional comma-separated `LLM_FALLBACK_MODELS`.
    """
    primary = LLMConfig.from_env(env_file=env_file)
    path = Path(providers_file) if providers_file else (AGENT_DIR / "providers.json")

    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        entries = raw if isinstance(raw, list) else raw.get("providers", [])
        configs: list[LLMConfig] = []
        for entry in entries:
            if not entry.get("enabled", True):
                continue
            provider = str(entry.get("provider", "openai_compatible")).strip().lower()
            api_key = _expand_env_vars(str(entry.get("api_key", ""))).strip()
            base_url = entry.get("base_url")
            if isinstance(base_url, str):
                base_url = _expand_env_vars(base_url).strip() or None

            if provider in ("gemini", "gemini_native"):
                if not api_key:
                    api_key = os.getenv("GEMINI_API_KEY", "").strip()
                if provider == "gemini" and not base_url:
                    base_url = GEMINI_OPENAI_BASE_URL
            elif provider == "ollama":
                if not api_key:
                    api_key = "ollama"
                if not base_url:
                    base_url = OLLAMA_DEFAULT_BASE_URL

            # Skip entries with missing/placeholder API keys so misconfigured backups don't break startup
            if provider != "ollama" and (
                not api_key or api_key.startswith("your_") or api_key.endswith("_here")
            ):
                continue

            configs.append(
                LLMConfig(
                    name=str(entry.get("name", "")).strip(),
                    provider=provider,
                    model=str(entry["model"]).strip(),
                    api_key=api_key,
                    base_url=base_url,
                    temperature=float(entry.get("temperature", primary.temperature)),
                    max_iterations=int(entry.get("max_iterations", primary.max_iterations)),
                    timeout=float(entry.get("timeout", primary.timeout)),
                    reasoning_effort=entry.get("reasoning_effort", primary.reasoning_effort) or None,
                    supports_vision=bool(entry.get("supports_vision", True)),
                )
            )
        if configs:
            return configs

    configs = [primary]
    fallback_models_raw = os.getenv("LLM_FALLBACK_MODELS", "").strip()
    if fallback_models_raw:
        for model_name in [m.strip() for m in fallback_models_raw.split(",") if m.strip()]:
            if model_name != primary.model:
                configs.append(replace(primary, model=model_name, name=""))
    return configs
