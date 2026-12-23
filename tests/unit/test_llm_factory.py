from __future__ import annotations

import subprocess
import sys
from typing import Any

import pytest

from customer_support.config import Settings
from customer_support.exceptions import ConfigurationError, ModelError
from customer_support.llm.factory import (
    LLM_MAX_RETRIES,
    LLM_TEMPERATURE,
    LLM_TIMEOUT_SECONDS,
    create_chat_model,
)

GROQ_KEY = "gsk_dummy_factory_key_1234567890"
GOOGLE_KEY = "AIzaDummyFactoryKey_1234567890abcdef"


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "llm_provider": "groq",
        "groq_api_key": GROQ_KEY,
        "groq_model": "groq-test-model",
        "google_api_key": GOOGLE_KEY,
        "gemini_model": "gemini-test-model",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


class RecordingModel:
    """Stand-in for a provider chat class; records constructor kwargs."""

    instances: list[RecordingModel]

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        type(self).instances.append(self)


@pytest.fixture
def fake_groq(monkeypatch: pytest.MonkeyPatch) -> type[RecordingModel]:
    cls = type("FakeChatGroq", (RecordingModel,), {"instances": []})
    monkeypatch.setattr("langchain_groq.ChatGroq", cls)
    return cls


@pytest.fixture
def fake_gemini(monkeypatch: pytest.MonkeyPatch) -> type[RecordingModel]:
    cls = type("FakeChatGemini", (RecordingModel,), {"instances": []})
    monkeypatch.setattr("langchain_google_genai.ChatGoogleGenerativeAI", cls)
    return cls


def test_groq_selection_uses_configured_model_and_key(
    fake_groq: type[RecordingModel], fake_gemini: type[RecordingModel]
) -> None:
    model = create_chat_model(make_settings(llm_provider="groq"))

    assert isinstance(model, fake_groq)
    assert not fake_gemini.instances  # only the selected provider is instantiated
    kwargs = fake_groq.instances[0].kwargs
    assert kwargs["model"] == "groq-test-model"
    assert kwargs["api_key"].get_secret_value() == GROQ_KEY
    assert kwargs["temperature"] == LLM_TEMPERATURE == 0.0
    assert kwargs["timeout"] == LLM_TIMEOUT_SECONDS
    assert kwargs["max_retries"] == LLM_MAX_RETRIES


def test_gemini_selection_uses_configured_model_and_key(
    fake_groq: type[RecordingModel], fake_gemini: type[RecordingModel]
) -> None:
    model = create_chat_model(make_settings(llm_provider="gemini"))

    assert isinstance(model, fake_gemini)
    assert not fake_groq.instances
    kwargs = fake_gemini.instances[0].kwargs
    assert kwargs["model"] == "gemini-test-model"
    assert kwargs["api_key"].get_secret_value() == GOOGLE_KEY
    assert kwargs["temperature"] == 0.0
    assert kwargs["max_retries"] == LLM_MAX_RETRIES


@pytest.mark.parametrize(
    ("provider", "overrides", "missing"),
    [
        ("groq", {"groq_api_key": None}, "GROQ_API_KEY"),
        ("groq", {"groq_model": None}, "GROQ_MODEL"),
        ("gemini", {"google_api_key": None}, "GOOGLE_API_KEY"),
        ("gemini", {"gemini_model": None}, "GEMINI_MODEL"),
    ],
)
def test_missing_key_or_model_raises_configuration_error(
    fake_groq: type[RecordingModel],
    fake_gemini: type[RecordingModel],
    provider: str,
    overrides: dict[str, Any],
    missing: str,
) -> None:
    with pytest.raises(ConfigurationError, match=missing):
        create_chat_model(make_settings(llm_provider=provider, **overrides))

    assert not fake_groq.instances
    assert not fake_gemini.instances


def test_other_providers_key_is_not_used_as_fallback(fake_gemini: type[RecordingModel]) -> None:
    settings = make_settings(llm_provider="gemini", google_api_key=None)  # groq key is set

    with pytest.raises(ConfigurationError, match="GOOGLE_API_KEY"):
        create_chat_model(settings)


def test_invalid_provider_is_rejected_by_settings() -> None:
    with pytest.raises(ValueError, match="llm_provider"):
        make_settings(llm_provider="openai")


@pytest.mark.parametrize("provider", ["groq", "gemini"])
def test_provider_initialization_failure_becomes_model_error_without_secrets(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    class Exploding:
        def __init__(self, **kwargs: Any) -> None:
            raise RuntimeError(f"bad config {kwargs['api_key'].get_secret_value()}")

    target = (
        "langchain_groq.ChatGroq"
        if provider == "groq"
        else "langchain_google_genai.ChatGoogleGenerativeAI"
    )
    monkeypatch.setattr(target, Exploding)

    with pytest.raises(ModelError) as excinfo:
        create_chat_model(make_settings(llm_provider=provider))

    message = str(excinfo.value)
    assert provider in message
    assert "RuntimeError" in message
    assert GROQ_KEY not in message
    assert GOOGLE_KEY not in message


def test_missing_provider_package_gives_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "langchain_groq", None)  # makes the import raise ImportError

    with pytest.raises(ModelError, match="--extra groq"):
        create_chat_model(make_settings(llm_provider="groq"))


def test_real_provider_classes_construct_without_network() -> None:
    """Real integrations accept our kwargs; construction must not send any request."""
    groq = create_chat_model(make_settings(llm_provider="groq"))
    gemini = create_chat_model(make_settings(llm_provider="gemini"))

    assert type(groq).__name__ == "ChatGroq"
    assert type(gemini).__name__ == "ChatGoogleGenerativeAI"
    assert GROQ_KEY not in repr(groq)
    assert GOOGLE_KEY not in repr(gemini)


def test_provider_packages_are_imported_lazily() -> None:
    code = (
        "import sys\n"
        "from customer_support.config import Settings\n"
        "from customer_support.llm import factory\n"
        "assert 'langchain_groq' not in sys.modules\n"
        "assert 'langchain_google_genai' not in sys.modules\n"
        "s = Settings(_env_file=None, llm_provider='groq',\n"
        "             groq_api_key='gsk_dummy_lazy_1234567890', groq_model='m')\n"
        "factory.create_chat_model(s)\n"
        "assert 'langchain_groq' in sys.modules\n"
        "assert 'langchain_google_genai' not in sys.modules\n"
    )
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert completed.returncode == 0, completed.stderr
