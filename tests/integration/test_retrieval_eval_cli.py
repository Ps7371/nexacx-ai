"""``eval retrieval`` end to end: real policy documents, a temporary index, fake local embeddings.

No network, no LLM and no real evaluation results are touched: the vector database and the
evaluation directory are temporary copies.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from chromadb.api.client import SharedSystemClient
from typer.testing import CliRunner

from customer_support.cli import app
from customer_support.config import DEFAULT_PROJECT_ROOT, Settings
from customer_support.evaluation import retrieval_eval as rev
from customer_support.evaluation.triage_dataset import policy_ids_from_knowledge_base
from customer_support.knowledge.indexer import build_knowledge_base
from fakes import TopicEmbedding

REAL_EVALUATION = DEFAULT_PROJECT_ROOT / "data" / "evaluation"
REAL_KB = DEFAULT_PROJECT_ROOT / "data" / "knowledge_base"
runner = CliRunner(env={"COLUMNS": "220", "NO_COLOR": "1"})


@pytest.fixture(autouse=True)
def release_chroma_clients() -> Iterator[None]:
    yield
    SharedSystemClient.clear_system_cache()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Real policy documents and datasets copied to a temporary evaluation directory."""
    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    for name in (rev.SANITY_FILENAME, *rev.TRIAGE_FILENAMES.values(), rev.TRIAGE_MANIFEST_FILENAME):
        shutil.copy(REAL_EVALUATION / name, evaluation / name)
    return Settings(
        _env_file=None,
        project_root=tmp_path,
        knowledge_base_dir=REAL_KB,
        vector_db_dir=tmp_path / "vector_db",
        evaluation_dir=evaluation,
        embedding_model="test/topic-embedding",
    )


@pytest.fixture
def cli_index(
    settings: Settings, project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> TopicEmbedding:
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
    monkeypatch.setattr(
        "customer_support.knowledge.retriever.create_embedding_model",
        lambda settings, **kwargs: model,
    )
    return model


def run_dirs(settings: Settings) -> list[Path]:
    results = settings.evaluation_dir / "results"
    return sorted(results.glob("retrieval_eval_*")) if results.exists() else []


def strip_timing(metrics: dict[str, Any]) -> dict[str, Any]:
    metrics = json.loads(json.dumps(metrics))
    metrics.pop("latency_ms", None)
    metrics.pop("run_id", None)
    for group in metrics["by_group"].values():
        group.pop("latency_ms_mean", None)
    return metrics


# --- shipped datasets -------------------------------------------------------------------------


def test_shipped_datasets_load_as_retrieval_queries() -> None:
    valid = policy_ids_from_knowledge_base(REAL_KB)
    sanity = rev.load_queries("sanity", REAL_EVALUATION / rev.SANITY_FILENAME, valid)
    dev = rev.load_queries(
        "triage-dev", REAL_EVALUATION / rev.TRIAGE_FILENAMES["triage-dev"], valid
    )
    test = rev.load_queries(
        "triage-test", REAL_EVALUATION / rev.TRIAGE_FILENAMES["triage-test"], valid
    )

    assert len(sanity) == 31 and all(q.scorable for q in sanity)
    assert (len(dev), len(test)) == (40, 200)
    for queries in (dev, test):
        assert 0 < sum(q.scorable for q in queries) < len(queries)
        # unscorable tickets are exactly those without expected policies
        assert all(q.scorable == bool(q.expected_policy_ids) for q in queries)
        assert {q.annotation_status for q in queries} <= {"drafted", "ai_reviewed"}


# --- CLI --------------------------------------------------------------------------------------


def test_help_documents_the_options_and_that_no_api_is_called() -> None:
    result = runner.invoke(app, ["eval", "retrieval", "--help"])

    assert result.exit_code == 0
    for option in ("--source", "--top-k", "--dry-run", "--oracle-category-filter", "--no-save"):
        assert option in result.output
    assert "no API calls" in " ".join(result.output.split())
    assert "retrieval" in runner.invoke(app, ["eval", "--help"]).output


def test_dry_run_validates_loads_no_model_and_writes_nothing(
    settings: Settings, cli_index: TopicEmbedding, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("a dry run must not load the embedding model")

    monkeypatch.setattr("customer_support.knowledge.retriever.create_embedding_model", forbidden)
    monkeypatch.setattr("customer_support.knowledge.indexer.open_index", forbidden)
    monkeypatch.setattr("customer_support.knowledge.indexer.open_chroma_client", forbidden)

    def fingerprint() -> dict[str, tuple[int, int]]:
        return {
            str(p): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in settings.vector_db_dir.rglob("*")
            if p.is_file()
        }

    before = fingerprint()
    result = runner.invoke(app, ["eval", "retrieval", "--source", "triage-test", "--dry-run"])
    assert fingerprint() == before and before  # the index is not even opened

    assert result.exit_code == 0, result.output
    assert "Dry run" in result.output and "API calls" in result.output
    assert "200" in result.output and "scorable" in result.output
    assert "not human-validated" in result.output.lower()
    assert "do not tune" in result.output
    assert cli_index.queries_seen == []
    assert not (settings.evaluation_dir / "results").exists()


def test_run_prints_metrics_and_saves_a_new_directory_each_time(
    settings: Settings, cli_index: TopicEmbedding
) -> None:
    first = runner.invoke(app, ["eval", "retrieval", "--source", "sanity", "--details"])
    second = runner.invoke(app, ["eval", "retrieval", "-s", "sanity", "-k", "3"])

    assert first.exit_code == 0, first.output
    assert second.exit_code == 0, second.output
    for label in ("Precision@K", "Recall@K", "MRR", "Hit Rate@K", "NDCG@K", "S01", "S31"):
        assert label in first.output
    assert "Empty-result rate" in first.output and "By category" in first.output
    assert "Results saved to" in first.output
    dirs = run_dirs(settings)
    assert len(dirs) == 2 and dirs[0] != dirs[1]

    for run_dir in dirs:
        metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
        assert "NOT HUMAN-VALIDATED" in metadata["label"]
        assert metadata["dataset"]["sha256"] and metadata["corpus"]["corpus_sha256"]
        assert metadata["corpus"]["documents"] == 10
        assert metadata["index"]["chunk_count"] > 0
        assert metadata["retrieval_config"]["top_k"] in (3, 5)
        assert metadata["dataset"]["human_validated"] is False
    cutoffs = {
        tuple(json.loads((d / "metrics.json").read_text(encoding="utf-8"))["cutoffs"]) for d in dirs
    }
    assert cutoffs == {(1, 3, 5), (1, 3)}


def test_runs_are_deterministic_and_do_not_store_query_text(
    settings: Settings, cli_index: TopicEmbedding
) -> None:
    for _ in range(2):
        result = runner.invoke(app, ["eval", "retrieval", "--source", "triage-dev"])
        assert result.exit_code == 0, result.output

    first, second = run_dirs(settings)

    def load(run_dir: Path) -> dict[str, Any]:
        return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))

    assert strip_timing(load(first)) == strip_timing(load(second))

    def ranking(run_dir: Path) -> list[Any]:
        rows = (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        return [
            (r["query_id"], r["retrieved_chunk_ids"], r["scores"], r["metrics_by_k"])
            for r in map(json.loads, rows)
        ]

    assert ranking(first) == ranking(second)
    dataset = (settings.evaluation_dir / rev.TRIAGE_FILENAMES["triage-dev"]).read_text("utf-8")
    messages = [json.loads(line)["message"] for line in dataset.splitlines() if line.strip()]
    saved = "".join(p.read_text(encoding="utf-8") for p in first.iterdir())
    assert not any(message in saved for message in messages)


def test_oracle_category_filter_is_recorded(settings: Settings, cli_index: TopicEmbedding) -> None:
    result = runner.invoke(app, ["eval", "retrieval", "--oracle-category-filter"])

    assert result.exit_code == 0, result.output
    (run_dir,) = run_dirs(settings)
    metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert "oracle" in metadata["retrieval_config"]["category_filter_mode"]
    rows = (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    assert any(json.loads(r)["category_filter"] for r in rows)


def test_no_save_writes_nothing(settings: Settings, cli_index: TopicEmbedding) -> None:
    result = runner.invoke(app, ["eval", "retrieval", "--no-save"])

    assert result.exit_code == 0, result.output
    assert "Results saved" not in result.output
    assert not (settings.evaluation_dir / "results").exists()


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--source", "made-up"], "Unknown --source"),
        (["--top-k", "0"], "top_k"),
        (["--top-k", "99"], "top_k"),
        (["--dataset", "does-not-exist.jsonl"], "Cannot read"),
    ],
)
def test_invalid_arguments_fail_cleanly(
    settings: Settings, cli_index: TopicEmbedding, args: list[str], message: str
) -> None:
    result = runner.invoke(app, ["eval", "retrieval", *args])

    assert result.exit_code == 1
    assert message in " ".join(result.output.split())
    assert not (settings.evaluation_dir / "results").exists()


def test_invalid_dataset_is_reported_with_the_policy_id(
    settings: Settings, cli_index: TopicEmbedding, tmp_path: Path
) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        json.dumps({"query_id": "S1", "query": "x", "expected_relevant_policy_ids": ["ZZZ-1"]})
        + "\n",
        encoding="utf-8",
    )

    result = runner.invoke(app, ["eval", "retrieval", "--dataset", str(bad)])

    assert result.exit_code == 1 and "ZZZ-1" in result.output


def test_missing_index_points_at_kb_build(
    settings: Settings, project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key, value in {
        "KNOWLEDGE_BASE_DIR": settings.knowledge_base_dir,
        "VECTOR_DB_DIR": settings.vector_db_dir,
        "EVALUATION_DIR": settings.evaluation_dir,
    }.items():
        monkeypatch.setenv(key, str(value))

    dry = runner.invoke(app, ["eval", "retrieval", "--dry-run"])
    real = runner.invoke(app, ["eval", "retrieval"])

    assert dry.exit_code == 0 and "MISSING" in dry.output
    assert real.exit_code == 1 and "kb build" in real.output
    assert not (settings.evaluation_dir / "results").exists()
