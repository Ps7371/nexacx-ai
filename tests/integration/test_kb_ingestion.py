"""Markdown files -> Documents -> chunks -> fake embeddings -> ChromaDB -> persisted index.

Fully offline: embeddings come from a deterministic hash-based fake, and the CLI's
model factory is replaced so the real Hugging Face model can never be loaded.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from chromadb.api.client import SharedSystemClient
from typer.testing import CliRunner

from customer_support.cli import app
from customer_support.config import DEFAULT_PROJECT_ROOT, Settings
from customer_support.knowledge.chunker import chunk_documents
from customer_support.knowledge.indexer import (
    build_knowledge_base,
    get_index_status,
    load_index,
)
from customer_support.knowledge.loader import load_documents
from fakes import HashEmbedding

REAL_KB = DEFAULT_PROJECT_ROOT / "data" / "knowledge_base"
runner = CliRunner(env={"COLUMNS": "200", "NO_COLOR": "1"})


@pytest.fixture(autouse=True)
def release_chroma_clients() -> Iterator[None]:
    yield
    SharedSystemClient.clear_system_cache()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        project_root=tmp_path,
        knowledge_base_dir=REAL_KB,
        vector_db_dir=tmp_path / "vector_db",
        model_cache_dir=tmp_path / "models",
    )


def test_full_pipeline_with_the_shipped_knowledge_base(settings: Settings) -> None:
    documents = load_documents(settings.knowledge_base_dir)
    chunks = chunk_documents(
        documents, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )

    result = build_knowledge_base(settings, embed_model=HashEmbedding(dim=384))

    assert len(documents) == 10
    assert result.status == "built"
    assert result.document_count == 10
    assert result.chunk_count == len(chunks) >= 10
    status = get_index_status(settings)
    assert (status.exists, status.chunk_count) == (True, len(chunks))
    assert (status.embedding_model, status.embedding_dimension) == ("BAAI/bge-small-en-v1.5", 384)
    assert not (settings.model_cache_dir).exists()  # no model files were created


def test_index_survives_reopening_the_local_chroma_client(settings: Settings) -> None:
    built = build_knowledge_base(settings, embed_model=HashEmbedding(dim=384))
    SharedSystemClient.clear_system_cache()  # drop every open client, as a new process would

    status = get_index_status(settings)
    index = load_index(settings, HashEmbedding(dim=384))
    hits = index.as_retriever(similarity_top_k=5).retrieve("I was charged twice")

    assert status.chunk_count == built.chunk_count
    assert len(hits) == 5
    for hit in hits:
        assert hit.node.metadata["source_file"].endswith(".md")
        assert hit.node.metadata["policy_id"]
        assert hit.node.get_content().strip()


def test_every_policy_is_represented_in_the_index(settings: Settings) -> None:
    build_knowledge_base(settings, embed_model=HashEmbedding(dim=384))
    SharedSystemClient.clear_system_cache()

    index = load_index(settings, HashEmbedding(dim=384))
    stored = index.vector_store._collection.get(include=["metadatas"])  # type: ignore[attr-defined]

    assert {m["policy_id"] for m in stored["metadatas"]} == {
        "ACC-001", "PAY-001", "PAY-002", "REF-001", "DEL-001",
        "SHP-001", "CNL-001", "INV-001", "NWS-001", "FDB-001",
    }  # fmt: skip


# --- CLI ---------------------------------------------------------------------------------------


@pytest.fixture
def cli_env(project_root: Path, monkeypatch: pytest.MonkeyPatch) -> list[HashEmbedding]:
    """CLI environment: real KB documents, temp vector DB, fake embedding factory."""
    monkeypatch.setenv("KNOWLEDGE_BASE_DIR", str(REAL_KB))
    created: list[HashEmbedding] = []

    def fake_factory(settings: Settings, **kwargs: object) -> HashEmbedding:
        model = HashEmbedding(dim=384)
        created.append(model)
        return model

    monkeypatch.setattr("customer_support.knowledge.indexer.create_embedding_model", fake_factory)
    return created


def test_kb_help_lists_commands() -> None:
    result = runner.invoke(app, ["kb", "--help"])

    assert result.exit_code == 0
    assert "build" in result.output and "status" in result.output


def test_kb_build_help_documents_rebuild() -> None:
    result = runner.invoke(app, ["kb", "build", "--help"])

    assert "--rebuild" in result.output


def test_kb_status_before_and_after_build_never_loads_the_model(
    cli_env: list[HashEmbedding],
) -> None:
    before = runner.invoke(app, ["kb", "status"])
    assert before.exit_code == 0, before.output
    assert "customer_support_kb" in before.output
    assert "no (run 'kb build')" in before.output
    assert "10" in before.output  # document files
    assert cli_env == []

    built = runner.invoke(app, ["kb", "build"])
    assert built.exit_code == 0, built.output
    assert "Indexed 10 documents" in built.output
    assert len(cli_env) == 1

    after = runner.invoke(app, ["kb", "status"])
    assert after.exit_code == 0, after.output
    assert "yes" in after.output
    assert "BAAI/bge-small-en-v1.5" in after.output
    assert len(cli_env) == 1  # status did not create a model


def test_kb_build_is_idempotent_and_rebuild_is_explicit(cli_env: list[HashEmbedding]) -> None:
    runner.invoke(app, ["kb", "build"])
    chunks_after_first = get_index_status(Settings(_env_file=None)).chunk_count

    second = runner.invoke(app, ["kb", "build"])
    assert second.exit_code == 0
    assert "already holds" in second.output and "--rebuild" in second.output
    assert len(cli_env) == 1  # no second model load, no re-embedding
    assert get_index_status(Settings(_env_file=None)).chunk_count == chunks_after_first

    rebuilt = runner.invoke(app, ["kb", "build", "--rebuild"])
    assert rebuilt.exit_code == 0, rebuilt.output
    assert "Indexed 10 documents" in rebuilt.output
    assert get_index_status(Settings(_env_file=None)).chunk_count == chunks_after_first


def test_kb_build_reports_invalid_documents(
    cli_env: list[HashEmbedding], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bad_kb = tmp_path / "bad_kb"
    bad_kb.mkdir()
    (bad_kb / "oops.md").write_text("no front matter", encoding="utf-8")
    monkeypatch.setenv("KNOWLEDGE_BASE_DIR", str(bad_kb))

    result = runner.invoke(app, ["kb", "build"])

    assert result.exit_code == 1
    assert "oops.md" in result.output
    assert cli_env == []


def test_kb_build_reports_embedding_failure(
    cli_env: list[HashEmbedding], monkeypatch: pytest.MonkeyPatch
) -> None:
    from customer_support.exceptions import ModelError

    def failing_factory(settings: Settings, **kwargs: object) -> None:
        raise ModelError("Could not load embedding model 'x' (OSError).")

    monkeypatch.setattr(
        "customer_support.knowledge.indexer.create_embedding_model", failing_factory
    )

    result = runner.invoke(app, ["kb", "build"])

    assert result.exit_code == 1
    assert "Could not load embedding model" in result.output
    assert get_index_status(Settings(_env_file=None)).exists is False


def test_phase_1_and_2_commands_are_still_registered() -> None:
    result = runner.invoke(app, ["--help"])

    for command in ("doctor", "triage", "kb"):
        assert command in result.output
