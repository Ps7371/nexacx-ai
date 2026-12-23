"""Application configuration loaded from environment variables and ``.env``.

Loading settings never performs network calls and never instantiates models.
Relative paths are resolved against the project root, not the current working
directory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from customer_support.exceptions import ConfigurationError

# src/customer_support/config.py -> project root is three levels up.
DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = DEFAULT_PROJECT_ROOT / ".env"

AppEnv = Literal["development", "test", "production"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
LLMProvider = Literal["groq", "gemini"]
EmbeddingProvider = Literal["huggingface"]
EmbeddingDevice = Literal["cpu", "cuda", "mps"]

_PATH_FIELDS = (
    "knowledge_base_dir",
    "raw_data_dir",
    "processed_data_dir",
    "evaluation_dir",
    "vector_db_dir",
    "checkpoint_db_path",
    "model_cache_dir",
)


class Settings(BaseSettings):
    """Typed application settings."""

    model_config = SettingsConfigDict(
        env_file=DEFAULT_ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        # Keep input values (possibly secrets) out of validation error output.
        hide_input_in_errors=True,
    )

    # Application
    app_name: str = Field(default="Multi-Agent Customer Support System", min_length=1)
    app_env: AppEnv = "development"
    log_level: LogLevel = "INFO"
    project_root: Path = DEFAULT_PROJECT_ROOT

    # Storage paths (relative paths are resolved against project_root)
    knowledge_base_dir: Path = Path("data/knowledge_base")
    raw_data_dir: Path = Path("data/raw")
    processed_data_dir: Path = Path("data/processed")
    evaluation_dir: Path = Path("data/evaluation")
    vector_db_dir: Path = Path("data/vector_db")
    checkpoint_db_path: Path = Path("data/checkpoints/workflow.sqlite3")
    model_cache_dir: Path = Path("data/models")

    # LLM provider
    llm_provider: LLMProvider = "groq"
    groq_model: str | None = None
    gemini_model: str | None = None
    groq_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None

    # Embeddings (independent of the LLM provider)
    embedding_provider: EmbeddingProvider = "huggingface"
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5", min_length=1)
    embedding_device: EmbeddingDevice = "cpu"
    embedding_batch_size: int = Field(default=32, ge=1, le=512)

    # Knowledge base chunking and vector store (initial baseline, not tuned)
    chunk_size: int = Field(default=400, ge=32, le=4096)
    chunk_overlap: int = Field(default=50, ge=0)
    chroma_collection_name: str = Field(
        default="customer_support_kb", pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{1,61}[A-Za-z0-9]$"
    )

    @field_validator(
        "app_env", "llm_provider", "embedding_provider", "embedding_device", mode="before"
    )
    @classmethod
    def _normalize_lowercase(cls, value: Any) -> Any:
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_uppercase(cls, value: Any) -> Any:
        return value.strip().upper() if isinstance(value, str) else value

    @field_validator("groq_model", "gemini_model", mode="before")
    @classmethod
    def _blank_model_is_unset(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip()
            if not value or value.startswith("your_"):
                return None
        return value

    @field_validator("groq_api_key", "google_api_key", mode="before")
    @classmethod
    def _blank_or_placeholder_key_is_unset(cls, value: Any) -> Any:
        """Treat ``KEY=`` and the ``your_...`` placeholders from .env.example as unset."""
        if isinstance(value, SecretStr):
            value = value.get_secret_value()
        if isinstance(value, str):
            value = value.strip()
            if not value or value.startswith("your_"):
                return None
        return value

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self

    @model_validator(mode="after")
    def _resolve_paths(self) -> Settings:
        self.project_root = self.project_root.expanduser().resolve()
        for name in _PATH_FIELDS:
            path = getattr(self, name).expanduser()
            if not path.is_absolute():
                path = self.project_root / path
            setattr(self, name, path.resolve())
        return self

    @model_validator(mode="after")
    def _require_provider_key_in_production(self) -> Settings:
        if self.app_env == "production" and self.active_api_key is None:
            env_var = "GROQ_API_KEY" if self.llm_provider == "groq" else "GOOGLE_API_KEY"
            raise ValueError(
                f"{env_var} is required when APP_ENV=production "
                f"and LLM_PROVIDER={self.llm_provider}"
            )
        return self

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    @property
    def active_api_key(self) -> SecretStr | None:
        """Credential for the selected LLM provider (may be ``None`` in development)."""
        return self.groq_api_key if self.llm_provider == "groq" else self.google_api_key

    @property
    def active_model(self) -> str | None:
        """Model name for the selected LLM provider (may be ``None`` until configured)."""
        return self.groq_model if self.llm_provider == "groq" else self.gemini_model

    @property
    def data_directories(self) -> dict[str, Path]:
        """Directories that must exist for the application to run."""
        return {
            "knowledge_base": self.knowledge_base_dir,
            "raw": self.raw_data_dir,
            "processed": self.processed_data_dir,
            "evaluation": self.evaluation_dir,
            "vector_db": self.vector_db_dir,
            "checkpoints": self.checkpoint_db_path.parent,
            "models": self.model_cache_dir,
        }

    def redacted_summary(self) -> dict[str, str]:
        """Human-readable settings summary that never contains credential values."""
        return {
            "app_name": self.app_name,
            "app_env": self.app_env,
            "log_level": self.log_level,
            "project_root": str(self.project_root),
            "llm_provider": self.llm_provider,
            "llm_model": self.active_model or "(not set)",
            "llm_api_key": "set" if self.active_api_key else "not set",
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.embedding_model,
            "embedding_device": self.embedding_device,
            "embedding_batch_size": str(self.embedding_batch_size),
            "chunk_size": str(self.chunk_size),
            "chunk_overlap": str(self.chunk_overlap),
            "chroma_collection_name": self.chroma_collection_name,
        }


def load_settings(**overrides: Any) -> Settings:
    """Load settings, converting validation failures into a sanitized ``ConfigurationError``.

    The error message lists field names and reasons only - never input values.
    """
    try:
        return Settings(**overrides)
    except ValidationError as exc:
        problems = []
        for err in exc.errors(include_url=False, include_context=False, include_input=False):
            location = ".".join(str(part) for part in err["loc"]) or "settings"
            problems.append(f"{location}: {err['msg']}")
        raise ConfigurationError("Invalid configuration - " + "; ".join(problems)) from None
