from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from chromadb.api.client import SharedSystemClient

from customer_support.config import Settings
from customer_support.exceptions import KnowledgeBaseError, PersistenceError
from customer_support.knowledge import indexer
from customer_support.knowledge.chunker import chunk_documents
from customer_support.knowledge.indexer import (
    build_knowledge_base,
    get_index_status,
    load_index,
    open_chroma_client,
)
from customer_support.knowledge.loader import load_documents
from fakes import HashEmbedding, write_policy

LONG_BODY = " ".join(f"Rule {i} says something specific about case {i}." for i in range(80))


@pytest.fixture(autouse=True)
def release_chroma_clients() -> Iterator[None]:
    yield
    SharedSystemClient.clear_system_cache()


@pytest.fixture
def kb_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "kb"
    directory.mkdir()
    write_policy(directory, "pay.md", "PAY-1", category="PAYMENT", body=LONG_BODY)
    write_policy(directory, "ref.md", "REF-1", category="REFUND", body="# Refunds\n\nRefund rules.")
    write_policy(directory, "del.md", "DEL-1", category="DELIVERY", body=LONG_BODY)
    return directory


@pytest.fixture
def settings(tmp_path: Path, kb_dir: Path) -> Settings:
    return Settings(
        _env_file=None,
        project_root=tmp_path,
        knowledge_base_dir=kb_dir,
        vector_db_dir=tmp_path / "vectors",
        embedding_model="test/fake-embedding",
        chunk_size=64,
        chunk_overlap=8,
    )


def expected_chunks(settings: Settings) -> int:
    docs = load_documents(settings.knowledge_base_dir)
    return len(
        chunk_documents(docs, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
    )


def collection_of(settings: Settings):
    return open_chroma_client(settings.vector_db_dir).get_collection(
        settings.chroma_collection_name
    )


def test_build_creates_collection_with_all_chunks(settings: Settings) -> None:
    result = build_knowledge_base(settings, embed_model=HashEmbedding())

    assert result.status == "built"
    assert result.document_count == 3
    assert result.chunk_count == expected_chunks(settings) > 3
    collection = collection_of(settings)
    assert collection.name == "customer_support_kb"
    assert collection.count() == result.chunk_count
    meta = collection.metadata
    assert meta["embedding_model"] == "test/fake-embedding"
    assert meta["embedding_dimension"] == 16
    assert meta["hnsw:space"] == "cosine"
    assert meta["chunk_size"] == 64


def test_stored_chunks_keep_source_metadata(settings: Settings) -> None:
    build_knowledge_base(settings, embed_model=HashEmbedding())

    stored = collection_of(settings).get(include=["metadatas", "documents"])

    assert set(stored["ids"]) >= {"REF-1::chunk-000", "PAY-1::chunk-000"}
    by_id = dict(zip(stored["ids"], stored["metadatas"], strict=True))
    ref = by_id["REF-1::chunk-000"]
    assert (ref["policy_id"], ref["category"], ref["source_file"]) == ("REF-1", "REFUND", "ref.md")
    assert all(doc.strip() for doc in stored["documents"])


def test_status_before_build_reports_missing_and_creates_nothing(settings: Settings) -> None:
    status = get_index_status(settings)

    assert status.exists is False and status.chunk_count == 0
    assert not (settings.vector_db_dir / "chroma.sqlite3").exists()


def test_status_of_empty_collection(settings: Settings) -> None:
    client = open_chroma_client(settings.vector_db_dir)
    client.create_collection(settings.chroma_collection_name)

    status = get_index_status(settings)

    assert status.exists is True
    assert status.chunk_count == 0
    assert status.embedding_model is None


def test_status_after_build_and_after_reopening_the_database(settings: Settings) -> None:
    result = build_knowledge_base(settings, embed_model=HashEmbedding())

    SharedSystemClient.clear_system_cache()  # simulate a fresh process
    status = get_index_status(settings)

    assert status.exists is True
    assert status.chunk_count == result.chunk_count
    assert status.embedding_model == "test/fake-embedding"
    assert status.embedding_dimension == 16


def test_populated_collection_is_not_duplicated_and_model_is_not_loaded(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = build_knowledge_base(settings, embed_model=HashEmbedding())

    def no_model(*args: object, **kwargs: object) -> None:
        raise AssertionError("the embedding model must not be loaded for a skipped build")

    monkeypatch.setattr(indexer, "create_embedding_model", no_model)
    second = build_knowledge_base(settings)

    assert second.status == "skipped"
    assert second.chunk_count == first.chunk_count
    assert second.warnings == ()
    assert collection_of(settings).count() == first.chunk_count


def test_rebuild_replaces_the_collection_with_current_documents(
    settings: Settings, kb_dir: Path
) -> None:
    build_knowledge_base(settings, embed_model=HashEmbedding())
    (kb_dir / "ref.md").unlink()
    write_policy(
        kb_dir, "ref.md", "REF-1", category="REFUND", body="# Refunds\n\nBrand new refund text."
    )

    result = build_knowledge_base(settings, embed_model=HashEmbedding(), rebuild=True)

    assert result.status == "built"
    collection = collection_of(settings)
    assert collection.count() == result.chunk_count == expected_chunks(settings)
    texts = collection.get(ids=["REF-1::chunk-000"])["documents"]
    assert "Brand new refund text." in texts[0]


def test_changed_documents_without_rebuild_only_warn(settings: Settings, kb_dir: Path) -> None:
    first = build_knowledge_base(settings, embed_model=HashEmbedding())
    write_policy(kb_dir, "ref.md", "REF-1", category="REFUND", body="# Refunds\n\nChanged.")

    result = build_knowledge_base(settings, embed_model=HashEmbedding())

    assert result.status == "skipped" and result.chunk_count == first.chunk_count
    assert any("--rebuild" in w for w in result.warnings)


def test_rebuild_touches_only_the_designated_collection(settings: Settings) -> None:
    build_knowledge_base(settings, embed_model=HashEmbedding())
    client = open_chroma_client(settings.vector_db_dir)
    other = client.create_collection("someone_elses_data")
    other.add(ids=["x1", "x2"], embeddings=[[1.0, 0.0], [0.0, 1.0]], documents=["a", "b"])
    unrelated_file = settings.vector_db_dir / "keep_me.txt"
    unrelated_file.write_text("precious", encoding="utf-8")

    build_knowledge_base(settings, embed_model=HashEmbedding(), rebuild=True)

    client = open_chroma_client(settings.vector_db_dir)
    assert client.get_collection("someone_elses_data").count() == 2
    assert unrelated_file.read_text(encoding="utf-8") == "precious"
    assert (settings.vector_db_dir / "chroma.sqlite3").is_file()


def test_failed_rebuild_keeps_the_existing_index(settings: Settings) -> None:
    built = build_knowledge_base(settings, embed_model=HashEmbedding())

    with pytest.raises(KnowledgeBaseError, match="not changed"):
        build_knowledge_base(settings, embed_model=HashEmbedding(fail=True), rebuild=True)

    assert collection_of(settings).count() == built.chunk_count


def test_failed_first_build_leaves_no_collection(settings: Settings) -> None:
    with pytest.raises(KnowledgeBaseError, match="Embedding the knowledge base failed"):
        build_knowledge_base(settings, embed_model=HashEmbedding(fail=True))

    assert get_index_status(settings).exists is False


def test_write_failure_removes_the_incomplete_collection(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def exploding_index(*args: object, **kwargs: object) -> None:
        raise RuntimeError("disk full")

    monkeypatch.setattr(indexer, "VectorStoreIndex", exploding_index)

    with pytest.raises(PersistenceError, match="incomplete collection was removed"):
        build_knowledge_base(settings, embed_model=HashEmbedding())

    assert get_index_status(settings).exists is False


def test_incomplete_write_is_detected(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    class DropsNodes:
        def __init__(self, nodes: list, **kwargs: object) -> None:
            kwargs["storage_context"].vector_store.add(nodes[:1])

    monkeypatch.setattr(indexer, "VectorStoreIndex", DropsNodes)

    with pytest.raises(KnowledgeBaseError, match="incomplete: 1 of"):
        build_knowledge_base(settings, embed_model=HashEmbedding())

    assert get_index_status(settings).exists is False


def test_invalid_documents_stop_the_build_before_anything_is_written(
    settings: Settings, kb_dir: Path
) -> None:
    (kb_dir / "broken.md").write_text("no front matter", encoding="utf-8")

    with pytest.raises(KnowledgeBaseError, match=r"broken\.md"):
        build_knowledge_base(settings, embed_model=HashEmbedding())

    assert get_index_status(settings).exists is False


def test_changed_embedding_model_requires_explicit_rebuild(settings: Settings) -> None:
    build_knowledge_base(settings, embed_model=HashEmbedding())
    other = settings.model_copy(update={"embedding_model": "test/different-model"})

    with pytest.raises(KnowledgeBaseError, match="--rebuild"):
        build_knowledge_base(other, embed_model=HashEmbedding())
    with pytest.raises(KnowledgeBaseError, match="--rebuild"):
        load_index(other, HashEmbedding())


def test_load_index_reads_persisted_vectors(settings: Settings) -> None:
    embed = HashEmbedding()
    build_knowledge_base(settings, embed_model=embed)
    SharedSystemClient.clear_system_cache()

    index = load_index(settings, HashEmbedding())
    hits = index.as_retriever(similarity_top_k=2).retrieve("refund rules")

    assert len(hits) == 2
    assert all(hit.node.metadata["policy_id"] in {"PAY-1", "REF-1", "DEL-1"} for hit in hits)


def test_load_index_without_collection_fails_clearly(settings: Settings) -> None:
    with pytest.raises(KnowledgeBaseError, match="kb build"):
        load_index(settings, HashEmbedding())


def test_unusable_vector_database_path_is_a_persistence_error(tmp_path: Path) -> None:
    blocker = tmp_path / "a_file"
    blocker.write_text("x", encoding="utf-8")

    with pytest.raises(PersistenceError, match="Could not open the vector database"):
        open_chroma_client(blocker / "vectors")


def test_telemetry_is_disabled(settings: Settings) -> None:
    client = open_chroma_client(settings.vector_db_dir)

    assert client.get_settings().anonymized_telemetry is False
