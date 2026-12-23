from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path

import pytest
from chromadb.api.client import SharedSystemClient
from llama_index.core.schema import NodeWithScore, TextNode

from customer_support.config import Settings
from customer_support.exceptions import KnowledgeBaseError, ModelError, RetrievalError
from customer_support.knowledge import retriever as retriever_module
from customer_support.knowledge.indexer import (
    build_knowledge_base,
    get_index_status,
    open_chroma_client,
)
from customer_support.knowledge.retriever import (
    MAX_TOP_K,
    SCORE_TYPE,
    KnowledgeRetriever,
    _to_chunk,
    normalize_category,
)
from customer_support.schemas import RetrievedChunk, TriageCategory
from fakes import HashEmbedding, TopicEmbedding, write_policy

DOCS = {
    "pay.md": (
        "PAY-1",
        "PAYMENT",
        "Payment rules: a payment is a charge on your card. Payment charge.",
    ),
    "dup.md": (
        "DUP-1",
        "PAYMENT",
        "Duplicate charge: a double charge on one payment. Charge refund payment.",
    ),
    "ref.md": ("REF-1", "REFUND", "Refund rules: a refund returns money. Refund refund refund."),
    "del.md": (
        "DEL-1",
        "DELIVERY",
        "Delivery rules: the parcel delivery is late. Delivery parcel.",
    ),
    "acc.md": (
        "ACC-1",
        "ACCOUNT",
        "Account rules: reset the password of your account. Password account.",
    ),
}


@pytest.fixture(autouse=True)
def release_chroma_clients() -> Iterator[None]:
    yield
    SharedSystemClient.clear_system_cache()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    kb = tmp_path / "kb"
    kb.mkdir()
    for filename, (policy_id, category, body) in DOCS.items():
        write_policy(kb, filename, policy_id, category=category, body=f"# {policy_id}\n\n{body}\n")
    return Settings(
        _env_file=None,
        project_root=tmp_path,
        knowledge_base_dir=kb,
        vector_db_dir=tmp_path / "vectors",
        embedding_model="test/topic-embedding",
    )


@pytest.fixture
def embed() -> TopicEmbedding:
    return TopicEmbedding()


@pytest.fixture
def built(settings: Settings, embed: TopicEmbedding) -> KnowledgeRetriever:
    build_knowledge_base(settings, embed_model=embed)
    return KnowledgeRetriever(settings, embed_model=embed)


def policy_ids(chunks: list[RetrievedChunk]) -> list[str]:
    return [c.metadata["policy_id"] for c in chunks]


# --- results ---------------------------------------------------------------------------------


def test_valid_query_returns_ranked_retrieved_chunks(built: KnowledgeRetriever) -> None:
    chunks = built.retrieve("I want a refund, please return my money", top_k=3)

    assert len(chunks) == 3
    assert all(isinstance(c, RetrievedChunk) for c in chunks)
    assert chunks[0].metadata["policy_id"] == "REF-1"
    assert [c.metadata["rank"] for c in chunks] == [1, 2, 3]
    scores = [c.relevance_score for c in chunks]
    assert scores == sorted(scores, reverse=True)


def test_chunks_preserve_source_policy_and_stable_ids(
    built: KnowledgeRetriever, settings: Settings
) -> None:
    chunk = built.retrieve("refund", top_k=1)[0]

    assert chunk.chunk_id == "REF-1::chunk-000"
    assert chunk.source == "ref.md"
    assert chunk.metadata["policy_id"] == "REF-1"
    assert chunk.metadata["category"] == "REFUND"
    assert chunk.metadata["title"] == "Title of REF-1"
    assert chunk.metadata["version"] == "1.0"
    assert chunk.metadata["chunk_index"] == 0
    stored = (
        open_chroma_client(settings.vector_db_dir)
        .get_collection("customer_support_kb")
        .get(ids=[chunk.chunk_id])["documents"][0]
    )
    assert chunk.text == stored  # the real indexed text, without metadata header
    assert "Refund rules" in chunk.text


def test_top_k_limits_results_and_may_exceed_available_chunks(built: KnowledgeRetriever) -> None:
    assert len(built.retrieve("payment", top_k=2)) == 2
    assert len(built.retrieve("payment", top_k=MAX_TOP_K)) == len(DOCS)


def test_query_is_embedded_raw_without_a_manual_instruction(
    built: KnowledgeRetriever, embed: TopicEmbedding
) -> None:
    built.retrieve("  where is my parcel  ")

    assert embed.queries_seen == ["where is my parcel"]  # stripped, nothing prepended


def test_retrieval_does_not_modify_the_index(built: KnowledgeRetriever, settings: Settings) -> None:
    before = get_index_status(settings)

    built.retrieve("payment")
    built.retrieve("refund", category="REFUND")

    assert get_index_status(settings) == before


# --- validation ------------------------------------------------------------------------------


@pytest.mark.parametrize("query", ["", "   ", "\n\t "])
def test_empty_or_blank_query_is_rejected(built: KnowledgeRetriever, query: str) -> None:
    with pytest.raises(RetrievalError, match="non-empty"):
        built.retrieve(query)


def test_overlong_query_is_rejected(built: KnowledgeRetriever) -> None:
    with pytest.raises(RetrievalError, match="too long"):
        built.retrieve("x" * 5000)


@pytest.mark.parametrize("top_k", [0, -3, 2.5, True, "5", None])
def test_invalid_top_k_is_rejected(built: KnowledgeRetriever, top_k: object) -> None:
    with pytest.raises(RetrievalError, match="positive integer"):
        built.retrieve("payment", top_k=top_k)  # type: ignore[arg-type]


def test_top_k_above_the_maximum_is_rejected(built: KnowledgeRetriever) -> None:
    with pytest.raises(RetrievalError, match=f"at most {MAX_TOP_K}"):
        built.retrieve("payment", top_k=MAX_TOP_K + 1)


def test_invalid_category_is_rejected(built: KnowledgeRetriever) -> None:
    with pytest.raises(RetrievalError, match="Invalid category 'WEATHER'"):
        built.retrieve("payment", category="WEATHER")


def test_invalid_arguments_fail_before_the_model_or_index_is_touched(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("model/index must not be loaded for invalid input")

    monkeypatch.setattr(retriever_module, "create_embedding_model", must_not_load)
    monkeypatch.setattr(retriever_module, "open_index", must_not_load)

    with pytest.raises(RetrievalError):
        KnowledgeRetriever(settings).retrieve("   ")
    with pytest.raises(RetrievalError):
        KnowledgeRetriever(settings).retrieve("ok", top_k=0)


# --- category filtering ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("category", "expected"),
    [
        ("PAYMENT", {"PAY-1", "DUP-1"}),
        ("REFUND", {"REF-1"}),
        ("DELIVERY", {"DEL-1"}),
        ("ACCOUNT", {"ACC-1"}),
    ],
)
def test_category_filter_returns_only_that_category(
    built: KnowledgeRetriever, category: str, expected: set[str]
) -> None:
    chunks = built.retrieve("refund payment delivery account password", category=category, top_k=10)

    assert {c.metadata["category"] for c in chunks} == {category}
    assert set(policy_ids(chunks)) == expected


def test_category_filter_overrides_a_better_match_in_another_category(
    built: KnowledgeRetriever,
) -> None:
    unfiltered = built.retrieve("refund refund refund", top_k=1)
    filtered = built.retrieve("refund refund refund", category="DELIVERY", top_k=1)

    assert policy_ids(unfiltered) == ["REF-1"]
    assert policy_ids(filtered) == ["DEL-1"]


def test_unfiltered_search_spans_categories(built: KnowledgeRetriever) -> None:
    chunks = built.retrieve("refund payment delivery account", top_k=10)

    assert {c.metadata["category"] for c in chunks} == {"PAYMENT", "REFUND", "DELIVERY", "ACCOUNT"}


def test_category_accepts_enum_and_any_case(built: KnowledgeRetriever) -> None:
    by_enum = built.retrieve("refund", category=TriageCategory.REFUND, top_k=5)
    by_text = built.retrieve("refund", category=" refund ", top_k=5)

    assert policy_ids(by_enum) == policy_ids(by_text) == ["REF-1"]


def test_unknown_category_does_not_filter(built: KnowledgeRetriever) -> None:
    plain = built.retrieve("refund payment", top_k=5)
    unknown = built.retrieve("refund payment", category="UNKNOWN", top_k=5)

    assert [c.chunk_id for c in unknown] == [c.chunk_id for c in plain]
    assert normalize_category("UNKNOWN") is None
    assert normalize_category(None) is None


def test_category_without_matches_returns_empty_without_fallback(built: KnowledgeRetriever) -> None:
    assert built.retrieve("refund payment", category="NEWSLETTER", top_k=5) == []
    # ORDER is a valid triage category, but no policy has it as its primary category.
    assert built.retrieve("refund", category="ORDER", top_k=5) == []


# --- score semantics -------------------------------------------------------------------------


def test_score_is_exp_of_negative_cosine_distance_and_ranking_follows_distance(
    built: KnowledgeRetriever, settings: Settings, embed: TopicEmbedding
) -> None:
    query = "payment charge refund"
    chunks = built.retrieve(query, top_k=5)
    raw = (
        open_chroma_client(settings.vector_db_dir)
        .get_collection("customer_support_kb")
        .query(query_embeddings=[embed.get_query_embedding(query)], n_results=5)
    )

    assert [c.chunk_id for c in chunks] == raw["ids"][0]  # same order as Chroma's nearest-first
    distances = raw["distances"][0]
    assert distances == sorted(distances)
    for chunk, distance in zip(chunks, distances, strict=True):
        assert chunk.relevance_score == pytest.approx(math.exp(-distance), abs=1e-6)
        assert chunk.metadata["cosine_distance"] == pytest.approx(distance, abs=1e-5)
        assert chunk.metadata["cosine_similarity"] == pytest.approx(1 - distance, abs=1e-5)
        assert chunk.metadata["score_type"] == SCORE_TYPE
        assert chunk.metadata["backend_score"] == pytest.approx(chunk.relevance_score, abs=1e-6)
        assert 0 < chunk.relevance_score <= 1


def test_an_exact_match_scores_at_most_one(built: KnowledgeRetriever) -> None:
    chunk = built.retrieve("refund", top_k=1)[0]
    exact = built.retrieve(chunk.text, top_k=1)[0]

    assert exact.chunk_id == chunk.chunk_id
    assert exact.relevance_score == pytest.approx(1.0, abs=1e-4)
    assert exact.relevance_score <= 1.0


def _node(score: float | None, **metadata: str) -> NodeWithScore:
    base = {"policy_id": "P-1", "category": "PAYMENT", "source_file": "p.md"}
    node = TextNode(id_="P-1::chunk-000", text="text", metadata={**base, **metadata})
    return NodeWithScore(node=node, score=score)


def test_float_noise_above_one_is_clamped_but_preserved() -> None:
    chunk = _to_chunk(_node(1.0000001), rank=1)

    assert chunk.relevance_score == 1.0
    assert chunk.metadata["backend_score"] == 1.0000001
    assert chunk.metadata["cosine_distance"] == 0.0


@pytest.mark.parametrize("score", [None, 0.0, -0.5, float("nan"), 1.2])
def test_unusable_backend_scores_are_errors_not_fabricated(score: float | None) -> None:
    with pytest.raises(RetrievalError, match="score"):
        _to_chunk(_node(score), rank=1)


def test_score_conversion_of_a_known_distance() -> None:
    chunk = _to_chunk(_node(math.exp(-0.4)), rank=3)

    assert chunk.relevance_score == pytest.approx(math.exp(-0.4))
    assert chunk.metadata["cosine_distance"] == pytest.approx(0.4)
    assert chunk.metadata["cosine_similarity"] == pytest.approx(0.6)
    assert chunk.metadata["rank"] == 3


# --- index state and failures ----------------------------------------------------------------


def test_missing_collection_is_reported_with_the_build_command_and_not_created(
    settings: Settings, embed: TopicEmbedding
) -> None:
    with pytest.raises(KnowledgeBaseError, match=r"uv run customer-support kb build"):
        KnowledgeRetriever(settings, embed_model=embed).retrieve("payment")

    assert get_index_status(settings).exists is False


def test_empty_collection_is_an_error(settings: Settings, embed: TopicEmbedding) -> None:
    open_chroma_client(settings.vector_db_dir).create_collection("customer_support_kb")

    with pytest.raises(KnowledgeBaseError, match="missing or empty"):
        KnowledgeRetriever(settings, embed_model=embed).retrieve("payment")

    assert get_index_status(settings).chunk_count == 0  # not rebuilt


def test_changed_embedding_model_is_refused_not_switched(
    built: KnowledgeRetriever, settings: Settings, embed: TopicEmbedding
) -> None:
    other = settings.model_copy(update={"embedding_model": "test/another-model"})

    with pytest.raises(KnowledgeBaseError, match=r"test/topic-embedding.*test/another-model"):
        KnowledgeRetriever(other, embed_model=embed).retrieve("payment")


def test_vector_dimension_mismatch_is_refused(settings: Settings) -> None:
    build_knowledge_base(settings, embed_model=HashEmbedding(dim=16))

    with pytest.raises(KnowledgeBaseError, match=r"16-dimensional.*8-dimensional"):
        KnowledgeRetriever(settings, embed_model=HashEmbedding(dim=8)).retrieve("payment")


def test_embedding_model_failure_is_reported(
    settings: Settings, built: KnowledgeRetriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(*args: object, **kwargs: object) -> None:
        raise ModelError("Could not load embedding model 'x' (OSError).")

    monkeypatch.setattr(retriever_module, "create_embedding_model", failing)

    with pytest.raises(ModelError, match="Could not load embedding model"):
        KnowledgeRetriever(settings).retrieve("payment")


def test_changed_documents_warn_but_retrieval_still_works(
    built: KnowledgeRetriever, settings: Settings
) -> None:
    write_policy(
        settings.knowledge_base_dir, "ref.md", "REF-1", category="REFUND", body="# Changed"
    )

    chunks = built.retrieve("refund", top_k=2)

    assert chunks
    assert any("changed since the index was built" in w for w in built.index_info.warnings)


def test_chunk_with_missing_metadata_is_an_error(
    built: KnowledgeRetriever, settings: Settings, embed: TopicEmbedding
) -> None:
    collection = open_chroma_client(settings.vector_db_dir).get_collection("customer_support_kb")
    collection.add(
        ids=["orphan::1"],
        embeddings=[embed.get_text_embedding("refund")],
        documents=["refund orphan"],
        metadatas=[{"category": "REFUND"}],
    )

    with pytest.raises(RetrievalError, match="missing metadata: policy_id, source_file"):
        built.retrieve("refund", top_k=3)


def test_backend_failure_after_loading_is_a_retrieval_error(
    built: KnowledgeRetriever, settings: Settings
) -> None:
    built.retrieve("payment")  # loads the index
    open_chroma_client(settings.vector_db_dir).delete_collection("customer_support_kb")

    with pytest.raises(RetrievalError, match=r"vector search failed.*kb status"):
        built.retrieve("payment")


def test_unexpected_backend_exception_is_wrapped_without_its_message(
    built: KnowledgeRetriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("secret internal detail")

    built.retrieve("payment")
    monkeypatch.setattr("llama_index.core.VectorStoreIndex.as_retriever", boom)

    with pytest.raises(RetrievalError) as excinfo:
        built.retrieve("payment")

    assert "RuntimeError" in str(excinfo.value)
    assert "secret internal detail" not in str(excinfo.value)
