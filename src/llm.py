"""Lazy OpenRouter-backed ChatOpenAI configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable


DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_RETRIES = 1
DEFAULT_MAX_TOKENS = 600


@dataclass(frozen=True)
class LLMConfig:
    """Validated configuration required to construct a chat model."""

    api_key: str
    base_url: str
    model: str
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES
    max_tokens: int = DEFAULT_MAX_TOKENS


def load_llm_config(*, load_dotenv_file: bool = True) -> LLMConfig:
    """Load and validate configuration only when an LLM is actually needed.

    Existing environment variables take precedence over values in a local `.env`.
    """

    if load_dotenv_file:
        from dotenv import load_dotenv

        load_dotenv(override=False)

    values = {
        "api_key": os.getenv("OPENROUTER_API_KEY", "").strip(),
        "base_url": os.getenv("OPENROUTER_BASE_URL", "").strip(),
        "model": os.getenv("OPENROUTER_DEFAULT_MODEL", "").strip(),
    }
    environment_names = {
        "api_key": "OPENROUTER_API_KEY",
        "base_url": "OPENROUTER_BASE_URL",
        "model": "OPENROUTER_DEFAULT_MODEL",
    }
    missing = [environment_names[name] for name, value in values.items() if not value]
    if missing:
        raise ValueError(f"Missing required LLM configuration: {', '.join(missing)}.")
    return LLMConfig(**values)


def create_chat_model(
    config: LLMConfig | None = None,
    *,
    factory: Callable[..., Any] | None = None,
) -> Any:
    """Construct ChatOpenAI lazily with bounded request settings.

    ``factory`` supports offline tests and alternative runtime injection.
    """

    resolved_config = config or load_llm_config()
    if factory is None:
        from langchain_openai import ChatOpenAI

        factory = ChatOpenAI
    return factory(
        model=resolved_config.model,
        api_key=resolved_config.api_key,
        base_url=resolved_config.base_url,
        max_tokens=resolved_config.max_tokens,
        timeout=resolved_config.timeout_seconds,
        max_retries=resolved_config.max_retries,
    )
