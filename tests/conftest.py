"""Shared fixtures: isolate every test from the developer's real environment and .env file."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from customer_support.config import Settings

_MANAGED_VARS = {
    "APP_NAME",
    "APP_ENV",
    "LOG_LEVEL",
    "PROJECT_ROOT",
    "LLM_PROVIDER",
    "GROQ_API_KEY",
    "GROQ_MODEL",
    "GOOGLE_API_KEY",
    "GEMINI_MODEL",
    "EMBEDDING_PROVIDER",
    "EMBEDDING_MODEL",
    "EMBEDDING_DEVICE",
    "EMBEDDING_BATCH_SIZE",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "CHROMA_COLLECTION_NAME",
    "KNOWLEDGE_BASE_DIR",
    "RAW_DATA_DIR",
    "PROCESSED_DATA_DIR",
    "EVALUATION_DIR",
    "VECTOR_DB_DIR",
    "CHECKPOINT_DB_PATH",
    "MODEL_CACHE_DIR",
}


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove project env vars and disable .env loading for every test."""
    for name in list(os.environ):
        if name.upper() in _MANAGED_VARS:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(Settings.model_config, "env_file", None)


@pytest.fixture(scope="session", autouse=True)
def production_index_is_untouched() -> Iterator[None]:
    """Fail the run if any test modified the real project vector database."""
    database = Path(__file__).resolve().parents[1] / "data" / "vector_db" / "chroma.sqlite3"

    def fingerprint() -> tuple[int, int] | None:
        if not database.is_file():
            return None
        stat = database.stat()
        return stat.st_size, stat.st_mtime_ns

    before = fingerprint()
    yield
    assert fingerprint() == before, "a test modified the production ChromaDB index"


@pytest.fixture(scope="session", autouse=True)
def project_checkpoint_database_is_untouched() -> Iterator[None]:
    """Fail the run if any test created or modified the real project checkpoint database."""
    database = Path(__file__).resolve().parents[1] / "data" / "checkpoints" / "workflow.sqlite3"

    def fingerprint() -> tuple[int, int] | None:
        if not database.is_file():
            return None
        stat = database.stat()
        return stat.st_size, stat.st_mtime_ns

    before = fingerprint()
    yield
    assert fingerprint() == before, "a test touched the real project checkpoint database"


@pytest.fixture(autouse=True)
def reset_app_logger() -> Iterator[None]:
    """Drop the app's log handler so each test binds to its own captured stderr.

    ``setup_logging`` (called by the CLI and by ``create_app``) also turns propagation off.
    Restoring it matters: with propagation off pytest attaches its own capture handlers to this
    logger, and they would leak into the next test.
    """
    logger = logging.getLogger("customer_support")

    def _reset() -> None:
        logger.handlers.clear()
        logger.propagate = True
        logger.setLevel(logging.NOTSET)

    _reset()
    yield
    _reset()


@pytest.fixture
def project_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A temporary project root with all data directories present."""
    for name in (
        "knowledge_base",
        "raw",
        "processed",
        "evaluation",
        "vector_db",
        "checkpoints",
        "models",
    ):
        (tmp_path / "data" / name).mkdir(parents=True)
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    return tmp_path
