"""Temporary index -> new Chroma client -> LlamaIndex retriever -> RetrievedChunk, plus the
sanity benchmark and CLI. Offline: fake embeddings and a temporary vector database only."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import chromadb
import pytest
from chromadb.api.client import SharedSystemClient
from chromadb.config import Settings as ChromaSettings
from typer.testing import CliRunner

from customer_support.cli import app
from customer_support.config import DEFAULT_PROJECT_ROOT, Settings
from customer_support.evaluation.sanity import (
    load_sanity_dataset,
    run_sanity_evaluation,
    save_report,
)
from customer_support.exceptions import KnowledgeBaseError, PersistenceError
from customer_support.knowledge.indexer import build_knowledge_base
from customer_support.knowledge.loader import load_documents
from customer_support.knowledge.retriever import KnowledgeRetriever
from customer_support.schemas import RetrievedChunk
from fakes import TopicEmbedding

REAL_KB = DEFAULT_PROJECT_ROOT / "data" / "knowledge_base"
REAL_DATASET = DEFAULT_PROJECT_ROOT / "data" / "evaluation" / "retrieval_sanity.jsonl"
runner = CliRunner(env={"COLUMNS": "220", "NO_COLOR": "1"})


@pytest.fixture(autouse=True)
def release_chroma_clients() -> Iterator[None]:
    yield
    SharedSystemClient.clear_system_cache()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Real policy documents, but a temporary vector DB and evaluation directory."""
    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    shutil.copy(REAL_DATASET, evaluation / REAL_DATASET.name)
    return Settings(
        _env_file=None,
        project_root=tmp_path,
        knowledge_base_dir=REAL_KB,
        vector_db_dir=tmp_path / "vector_db",
        evaluation_dir=evaluation,
        embedding_model="test/topic-embedding",
    )


# --- persistence and retrieval through a brand-new Chroma client ------------------------------


def test_index_is_retrievable_after_the_original_client_is_closed(settings: Settings) -> None:
    built = build_knowledge_base(settings, embed_model=TopicEmbedding())
    SharedSystemClient.clear_system_cache()  # nothing from the build survives in this process

    fresh = chromadb.PersistentClient(
        path=str(settings.vector_db_dir), settings=ChromaSettings(anonymized_telemetry=False)
    )
    assert fresh.get_collection("customer_support_kb").count() == built.chunk_count

    chunks = KnowledgeRetriever(settings, embed_model=TopicEmbedding()).retrieve(
        "I was charged twice, please refund the duplicate payment charge", top_k=5
    )

    assert chunks and all(isinstance(c, RetrievedChunk) for c in chunks)
    assert {c.source for c in chunks} <= {p.name for p in REAL_KB.glob("*.md")}
    assert all(c.metadata["policy_id"] and c.text.strip() for c in chunks)
    assert chunks[0].metadata["policy_id"] in {"PAY-002", "PAY-001", "REF-001"}


def test_category_filter_end_to_end_with_real_policy_documents(settings: Settings) -> None:
    build_knowledge_base(settings, embed_model=TopicEmbedding())
    SharedSystemClient.clear_system_cache()
    retriever = KnowledgeRetriever(settings, embed_model=TopicEmbedding())

    payment = retriever.retrieve("charge payment refund delivery", category="PAYMENT", top_k=10)
    delivery = retriever.retrieve("charge payment refund delivery", category="DELIVERY", top_k=10)
    unfiltered = retriever.retrieve("charge payment refund delivery", top_k=10)

    assert {c.metadata["category"] for c in payment} == {"PAYMENT"}
    assert {c.metadata["policy_id"] for c in payment} <= {"PAY-001", "PAY-002"}
    assert {c.metadata["category"] for c in delivery} == {"DELIVERY"}
    assert len({c.metadata["category"] for c in unfiltered}) > 1
    assert retriever.retrieve("anything", category="NEWSLETTER", top_k=3)  # has a newsletter policy
    assert (
        retriever.retrieve("anything", category="ORDER", top_k=3) == []
    )  # no primary ORDER policy


# --- sanity dataset ---------------------------------------------------------------------------


def test_shipped_sanity_dataset_is_valid_and_diverse() -> None:
    documents = load_documents(REAL_KB)
    records = load_sanity_dataset(REAL_DATASET, {d.doc_id for d in documents})

    assert len(records) >= 20
    assert {r.query_type for r in records} >= {
        "direct",
        "paraphrase",
        "short_complaint",
        "multi_policy",
        "ambiguous",
        "similar_categories",
        "policy_specific",
    }
    covered = {pid for r in records for pid in r.expected_relevant_policy_ids}
    assert covered == {d.doc_id for d in documents}  # every policy is a target of some query
    assert len({r.query_id for r in records}) == len(records)
    texts = [d.text.lower() for d in documents]
    for record in records:  # sentence-length queries are paraphrases, not copied wording
        if len(record.query.split()) >= 5:
            phrase = record.query.lower().rstrip("?.!")
            assert not any(phrase in text for text in texts), record.query_id


def write_dataset(path: Path, *lines: object) -> Path:
    path.write_text(
        "\n".join(json.dumps(line) if not isinstance(line, str) else line for line in lines)
    )
    return path


GOOD = {"query_id": "Q1", "query": "refund?", "expected_relevant_policy_ids": ["REF-001"]}


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        ([{**GOOD, "expected_relevant_policy_ids": ["NOPE-9"]}], r"unknown policy id.*NOPE-9"),
        ([{**GOOD, "expected_relevant_policy_ids": []}], "invalid record"),
        ([GOOD, GOOD], "duplicate query_id Q1"),
        (["{not json"], "not valid JSON"),
        ([{**GOOD, "category": "WEATHER"}], "invalid record"),
        ([{**GOOD, "query": " "}], "invalid record"),
        ([{**GOOD, "expected_relevant_policy_ids": ["REF-001", "REF-001"]}], "invalid record"),
        ([{**GOOD, "surprise": 1}], "invalid record"),
        ([], "no records"),
    ],
)
def test_invalid_sanity_datasets_are_rejected(tmp_path: Path, lines: list, message: str) -> None:
    path = write_dataset(tmp_path / "d.jsonl", *lines)

    with pytest.raises(KnowledgeBaseError, match=message):
        load_sanity_dataset(path, {"REF-001"})


def test_missing_dataset_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(KnowledgeBaseError, match="Cannot read the sanity dataset"):
        load_sanity_dataset(tmp_path / "absent.jsonl", {"REF-001"})


def test_sanity_run_produces_metrics_and_never_overwrites_results(
    settings: Settings, tmp_path: Path
) -> None:
    build_knowledge_base(settings, embed_model=TopicEmbedding())
    records = load_sanity_dataset(REAL_DATASET, {d.doc_id for d in load_documents(REAL_KB)})
    retriever = KnowledgeRetriever(settings, embed_model=TopicEmbedding())

    report = run_sanity_evaluation(retriever, records, REAL_DATASET, top_k=5)
    again = run_sanity_evaluation(retriever, records, REAL_DATASET, top_k=5, use_category=True)

    assert report.aggregate.query_count == len(records) and report.aggregate.k == 5
    for value in (
        report.aggregate.mrr,
        report.aggregate.mean_ndcg_at_k,
        report.aggregate.hit_rate_at_k,
    ):
        assert 0.0 <= value <= 1.0
    assert all(len(r.retrieved_chunk_ids) <= 5 for r in report.results)
    assert all(
        r.category_filter == r.record.category
        for r in again.results
        if r.record.category != "ORDER"
    )
    assert {r.category_filter for r in report.results} == {None}

    first = save_report(report, settings.evaluation_dir)
    second = save_report(again, settings.evaluation_dir)
    assert first != second and first.parent.name == "results"
    saved = json.loads(first.read_text(encoding="utf-8"))
    assert saved["run_id"] == report.run_id
    assert saved["aggregate"]["query_count"] == len(records)
    assert saved["index"]["embedding_model"] == "test/topic-embedding"
    assert len(saved["queries"]) == len(records)
    assert "text" not in saved["queries"][0]  # no retrieved passages in the result file
    with pytest.raises(PersistenceError):
        save_report(report, settings.evaluation_dir)  # same run id: refuses to overwrite


# --- CLI --------------------------------------------------------------------------------------


@pytest.fixture
def cli_index(
    settings: Settings, project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> TopicEmbedding:
    """CLI environment pointing at the temporary index, with the model factory replaced."""
    for key, value in {
        "KNOWLEDGE_BASE_DIR": settings.knowledge_base_dir,
        "VECTOR_DB_DIR": settings.vector_db_dir,
        "EVALUATION_DIR": settings.evaluation_dir,
        "EMBEDDING_MODEL": "test/topic-embedding",
    }.items():
        monkeypatch.setenv(key, str(value))
    model = TopicEmbedding()
    build_knowledge_base(settings, embed_model=model)
    SharedSystemClient.clear_system_cache()

    def factory(settings: Settings, **kwargs: object) -> TopicEmbedding:
        return model

    monkeypatch.setattr("customer_support.knowledge.retriever.create_embedding_model", factory)
    return model


def test_query_and_sanity_help() -> None:
    query_help = runner.invoke(app, ["kb", "query", "--help"])
    sanity_help = runner.invoke(app, ["kb", "sanity", "--help"])

    assert query_help.exit_code == 0 and "--category" in query_help.output
    assert "--top-k" in query_help.output
    assert sanity_help.exit_code == 0 and "--use-category" in sanity_help.output
    assert "--details" in sanity_help.output


def test_cli_query_shows_ranked_chunks_with_traceability(cli_index: TopicEmbedding) -> None:
    result = runner.invoke(
        app,
        ["kb", "query", "--query", "refund my payment charge", "--category", "PAYMENT", "-k", "3"],
    )

    assert result.exit_code == 0, result.output
    out = result.output
    assert "Query: refund my payment charge" in out
    assert "Category filter: PAYMENT" in out and "Top-K: 3" in out
    assert "#1" in out and "#2" in out
    assert ("PAY-00" in out and "payment_policy.md" in out) or "duplicate_charges.md" in out
    assert "::chunk-" in out
    assert "exp(-cosine distance)" in out and "not a probability" in out
    assert "(PAYMENT)" in out
    assert "(REFUND)" not in out and "(DELIVERY)" not in out  # no other category's results


def test_cli_query_handles_empty_results_and_unknown_category(cli_index: TopicEmbedding) -> None:
    empty = runner.invoke(app, ["kb", "query", "-q", "anything", "-c", "ORDER"])
    unknown = runner.invoke(app, ["kb", "query", "-q", "refund", "-c", "UNKNOWN", "-k", "2"])

    assert empty.exit_code == 0 and "No matching chunks" in empty.output
    assert unknown.exit_code == 0 and "UNKNOWN does not filter" in unknown.output


@pytest.mark.parametrize(
    "args",
    [["-q", "  "], ["-q", "x", "-k", "0"], ["-q", "x", "-k", "999"], ["-q", "x", "-c", "WEATHER"]],
)
def test_cli_query_rejects_invalid_arguments(cli_index: TopicEmbedding, args: list[str]) -> None:
    result = runner.invoke(app, ["kb", "query", *args])

    assert result.exit_code == 1
    assert "Query failed" in result.output


def test_cli_query_without_an_index_points_at_kb_build(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KNOWLEDGE_BASE_DIR", str(REAL_KB))
    monkeypatch.setattr(
        "customer_support.knowledge.retriever.create_embedding_model",
        lambda settings, **kw: TopicEmbedding(),
    )

    result = runner.invoke(app, ["kb", "query", "-q", "refund"])

    assert result.exit_code == 1
    assert "kb build" in result.output
    assert not (project_root / "data" / "vector_db" / "chroma.sqlite3").exists()


def test_cli_sanity_prints_metrics_and_saves_a_new_file_per_run(
    cli_index: TopicEmbedding, settings: Settings
) -> None:
    first = runner.invoke(app, ["kb", "sanity", "--top-k", "5", "--details"])
    second = runner.invoke(app, ["kb", "sanity", "-k", "3", "--use-category"])

    assert first.exit_code == 0, first.output
    for label in ("Precision@5", "Recall@5", "MRR", "Hit Rate@5", "NDCG@5", "S01", "S31"):
        assert label in first.output
    assert "unfiltered" in first.output and "category-filtered" in second.output
    saved = sorted((settings.evaluation_dir / "results").glob("sanity_*.json"))
    assert len(saved) == 2


def test_cli_sanity_no_save_writes_nothing(cli_index: TopicEmbedding, settings: Settings) -> None:
    result = runner.invoke(app, ["kb", "sanity", "--no-save"])

    assert result.exit_code == 0, result.output
    assert not (settings.evaluation_dir / "results").exists()


def test_cli_sanity_reports_an_invalid_dataset(cli_index: TopicEmbedding, tmp_path: Path) -> None:
    bad = write_dataset(tmp_path / "bad.jsonl", {**GOOD, "expected_relevant_policy_ids": ["ZZZ-1"]})

    result = runner.invoke(app, ["kb", "sanity", "--dataset", str(bad)])

    assert result.exit_code == 1
    assert "ZZZ-1" in result.output
