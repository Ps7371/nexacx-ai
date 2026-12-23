from __future__ import annotations

from pathlib import Path

import pytest

from customer_support.config import DEFAULT_PROJECT_ROOT, Settings, load_settings
from customer_support.exceptions import ConfigurationError

DUMMY_GROQ = "gsk_dummy_groq_key_1234567890"
DUMMY_GOOGLE = "AIzaDummyGoogleKey_1234567890abcdef"


def test_default_development_configuration() -> None:
    settings = load_settings()

    assert settings.app_env == "development"
    assert settings.log_level == "INFO"
    assert settings.llm_provider == "groq"
    assert settings.embedding_provider == "huggingface"
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.embedding_device == "cpu"
    assert settings.groq_api_key is None
    assert settings.google_api_key is None
    assert settings.project_root == DEFAULT_PROJECT_ROOT
    assert settings.vector_db_dir == DEFAULT_PROJECT_ROOT / "data" / "vector_db"
    assert settings.checkpoint_db_path == DEFAULT_PROJECT_ROOT / "data/checkpoints/workflow.sqlite3"


def test_environment_variables_are_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_NAME", "Test App")
    monkeypatch.setenv("LOG_LEVEL", "debug")
    monkeypatch.setenv("EMBEDDING_MODEL", "some/other-model")
    monkeypatch.setenv("GROQ_MODEL", "my-groq-model")

    settings = load_settings()

    assert settings.app_name == "Test App"
    assert settings.log_level == "DEBUG"
    assert settings.embedding_model == "some/other-model"
    assert settings.groq_model == "my-groq-model"


def test_dotenv_file_is_loaded(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_PROVIDER=gemini\nGEMINI_MODEL=my-gemini-model\n", encoding="utf-8")

    settings = Settings(_env_file=env_file)

    assert settings.llm_provider == "gemini"
    assert settings.gemini_model == "my-gemini-model"


def test_groq_provider_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", DUMMY_GROQ)
    monkeypatch.setenv("GROQ_MODEL", "groq-model")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-model")

    settings = load_settings()

    assert settings.active_model == "groq-model"
    assert settings.active_api_key is not None
    assert settings.active_api_key.get_secret_value() == DUMMY_GROQ


def test_gemini_provider_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "Gemini")  # case-insensitive
    monkeypatch.setenv("GOOGLE_API_KEY", DUMMY_GOOGLE)
    monkeypatch.setenv("GROQ_API_KEY", DUMMY_GROQ)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-model")

    settings = load_settings()

    assert settings.llm_provider == "gemini"
    assert settings.active_model == "gemini-model"
    assert settings.active_api_key is not None
    assert settings.active_api_key.get_secret_value() == DUMMY_GOOGLE


@pytest.mark.parametrize(
    ("variable", "value", "field"),
    [
        ("LLM_PROVIDER", "openai", "llm_provider"),
        ("EMBEDDING_PROVIDER", "openai", "embedding_provider"),
        ("LOG_LEVEL", "LOUD", "log_level"),
        ("APP_ENV", "staging", "app_env"),
        ("EMBEDDING_DEVICE", "tpu", "embedding_device"),
    ],
)
def test_invalid_values_are_rejected(
    monkeypatch: pytest.MonkeyPatch, variable: str, value: str, field: str
) -> None:
    monkeypatch.setenv(variable, value)

    with pytest.raises(ConfigurationError) as excinfo:
        load_settings()

    assert field in str(excinfo.value)


def test_production_without_api_key_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GOOGLE_API_KEY", DUMMY_GOOGLE)  # the wrong provider's key does not count

    with pytest.raises(ConfigurationError, match="GROQ_API_KEY"):
        load_settings()


def test_production_with_placeholder_key_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GOOGLE_API_KEY", "your_gemini_api_key")

    with pytest.raises(ConfigurationError, match="GOOGLE_API_KEY"):
        load_settings()


@pytest.mark.parametrize(
    ("provider", "key_var", "key"),
    [("groq", "GROQ_API_KEY", DUMMY_GROQ), ("gemini", "GOOGLE_API_KEY", DUMMY_GOOGLE)],
)
def test_production_with_api_key_succeeds(
    monkeypatch: pytest.MonkeyPatch, provider: str, key_var: str, key: str
) -> None:
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv(key_var, key)

    settings = load_settings()

    assert settings.is_production
    assert settings.active_api_key is not None


def test_development_does_not_require_api_keys() -> None:
    settings = load_settings()

    assert settings.active_api_key is None
    assert settings.redacted_summary()["llm_api_key"] == "not set"


def test_paths_do_not_depend_on_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = load_settings()
    monkeypatch.chdir(tmp_path)
    after = load_settings()

    assert after.knowledge_base_dir == before.knowledge_base_dir
    assert after.checkpoint_db_path == before.checkpoint_db_path
    assert all(path.is_absolute() for path in after.data_directories.values())
    assert tmp_path not in after.knowledge_base_dir.parents


def test_relative_paths_resolve_against_project_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("VECTOR_DB_DIR", "custom/vectors")
    absolute = tmp_path / "elsewhere" / "models"
    monkeypatch.setenv("MODEL_CACHE_DIR", str(absolute))

    settings = load_settings()

    assert settings.project_root == tmp_path.resolve()
    assert settings.vector_db_dir == (tmp_path / "custom" / "vectors").resolve()
    assert settings.model_cache_dir == absolute.resolve()
    assert settings.knowledge_base_dir == (tmp_path / "data" / "knowledge_base").resolve()


def test_secrets_are_masked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", DUMMY_GROQ)
    monkeypatch.setenv("GOOGLE_API_KEY", DUMMY_GOOGLE)

    settings = load_settings()

    rendered = " ".join(
        [
            repr(settings),
            str(settings),
            str(settings.model_dump()),
            str(settings.redacted_summary()),
        ]
    )
    assert DUMMY_GROQ not in rendered
    assert DUMMY_GOOGLE not in rendered
    assert "**********" in repr(settings)


def test_secrets_not_leaked_in_validation_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", DUMMY_GROQ)
    monkeypatch.setenv("LLM_PROVIDER", "not-a-provider")

    with pytest.raises(ConfigurationError) as excinfo:
        load_settings()

    assert DUMMY_GROQ not in str(excinfo.value)
    assert "not-a-provider" not in str(excinfo.value)


def test_blank_api_key_is_treated_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "   ")

    assert load_settings().groq_api_key is None


def test_knowledge_base_defaults() -> None:
    settings = load_settings()

    assert settings.chunk_size == 400
    assert settings.chunk_overlap == 50
    assert settings.embedding_batch_size == 32
    assert settings.chroma_collection_name == "customer_support_kb"


def test_knowledge_base_settings_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHUNK_SIZE", "256")
    monkeypatch.setenv("CHUNK_OVERLAP", "20")
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "8")
    monkeypatch.setenv("CHROMA_COLLECTION_NAME", "my.collection-1")

    settings = load_settings()

    assert (settings.chunk_size, settings.chunk_overlap) == (256, 20)
    assert settings.embedding_batch_size == 8
    assert settings.chroma_collection_name == "my.collection-1"


@pytest.mark.parametrize(
    ("variable", "value", "field"),
    [
        ("CHUNK_SIZE", "10", "chunk_size"),
        ("CHUNK_OVERLAP", "-1", "chunk_overlap"),
        ("EMBEDDING_BATCH_SIZE", "0", "embedding_batch_size"),
        ("CHROMA_COLLECTION_NAME", "no spaces allowed", "chroma_collection_name"),
        ("CHROMA_COLLECTION_NAME", "ab", "chroma_collection_name"),
    ],
)
def test_invalid_knowledge_base_settings(
    monkeypatch: pytest.MonkeyPatch, variable: str, value: str, field: str
) -> None:
    monkeypatch.setenv(variable, value)

    with pytest.raises(ConfigurationError, match=field):
        load_settings()


def test_overlap_must_be_smaller_than_chunk_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHUNK_SIZE", "100")
    monkeypatch.setenv("CHUNK_OVERLAP", "100")

    with pytest.raises(ConfigurationError, match="chunk_overlap"):
        load_settings()
