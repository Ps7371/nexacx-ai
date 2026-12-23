"""Provider-independent chat-model factory.

``create_chat_model`` returns a LangChain chat model for the provider selected in
settings. Only the selected provider's integration is imported, and constructing
the model performs no network request.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from customer_support.config import Settings, load_settings
from customer_support.exceptions import ConfigurationError, ModelError
from customer_support.logging_config import get_logger

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel

logger = get_logger(__name__)

# Classification should be as deterministic as the providers allow.
LLM_TEMPERATURE = 0.0
LLM_TIMEOUT_SECONDS = 30.0
# Bounded retries (the provider SDKs back off between attempts); never infinite.
LLM_MAX_RETRIES = 2


def create_chat_model(settings: Settings | None = None) -> BaseChatModel:
    """Build the chat model for ``settings.llm_provider``.

    Raises:
        ConfigurationError: the selected provider's API key or model name is missing.
        ModelError: the provider integration is not installed or failed to initialize.
    """
    settings = settings or load_settings()
    provider = settings.llm_provider

    api_key = settings.active_api_key
    key_var = "GROQ_API_KEY" if provider == "groq" else "GOOGLE_API_KEY"
    model_var = "GROQ_MODEL" if provider == "groq" else "GEMINI_MODEL"
    if api_key is None:
        raise ConfigurationError(f"{key_var} is required when LLM_PROVIDER={provider}.")
    if not settings.active_model:
        raise ConfigurationError(f"{model_var} is required when LLM_PROVIDER={provider}.")

    if provider == "groq":
        model = _create_groq(settings)
    elif provider == "gemini":
        model = _create_gemini(settings)
    else:  # pragma: no cover - Settings already restricts the value
        raise ConfigurationError(f"Unsupported LLM provider: {provider!r}")

    logger.info("Initialized %s chat model %s", provider, settings.active_model)
    return model


def _create_groq(settings: Settings) -> BaseChatModel:
    try:
        from langchain_groq import ChatGroq
    except ImportError as exc:
        raise ModelError(_missing_extra_message("groq")) from exc

    assert settings.groq_api_key is not None and settings.groq_model is not None
    try:
        return ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=LLM_TEMPERATURE,
            timeout=LLM_TIMEOUT_SECONDS,
            max_retries=LLM_MAX_RETRIES,
        )
    except Exception as exc:
        raise ModelError(_init_failure_message("groq", exc)) from exc


def _create_gemini(settings: Settings) -> BaseChatModel:
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as exc:
        raise ModelError(_missing_extra_message("gemini")) from exc

    assert settings.google_api_key is not None and settings.gemini_model is not None
    try:
        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            api_key=settings.google_api_key,
            temperature=LLM_TEMPERATURE,
            timeout=LLM_TIMEOUT_SECONDS,
            max_retries=LLM_MAX_RETRIES,
        )
    except Exception as exc:
        raise ModelError(_init_failure_message("gemini", exc)) from exc


def _missing_extra_message(extra: str) -> str:
    return (
        f"The '{extra}' provider integration is not installed. "
        f"Run: uv sync --group dev --extra workflow --extra {extra}"
    )


def _init_failure_message(provider: str, exc: Exception) -> str:
    # Only the exception type: provider messages could echo configuration values.
    return f"Failed to initialize the {provider} chat model ({type(exc).__name__})."
