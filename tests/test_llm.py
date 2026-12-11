"""Offline tests for lazy LLM configuration."""

import pytest

from src.llm import LLMConfig, create_chat_model, load_llm_config


def test_load_llm_config_requires_all_values(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "OPENROUTER_API_KEY",
        "OPENROUTER_BASE_URL",
        "OPENROUTER_DEFAULT_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        load_llm_config(load_dotenv_file=False)


def test_create_chat_model_uses_injected_factory_with_bounds() -> None:
    captured: dict[str, object] = {}

    def factory(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return captured

    model = create_chat_model(
        LLMConfig(api_key="test-key", base_url="https://example.invalid/v1", model="test-model"),
        factory=factory,
    )

    assert model is captured
    assert captured["model"] == "test-model"
    assert captured["max_tokens"] == 600
    assert captured["timeout"] == 30.0
    assert captured["max_retries"] == 1
