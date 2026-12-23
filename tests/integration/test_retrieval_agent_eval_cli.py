"""``eval retrieval-agent`` end to end with a fake chat model: no LLM, no network, no real results.

The evaluation directory is a temporary copy of the real datasets plus a synthetic completed triage
run and a genuine Phase 5B.2 retriever baseline produced by the real code on a temporary index.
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
from customer_support.evaluation import retrieval_agent_eval as rae
from customer_support.evaluation import retrieval_eval as rev
from customer_support.evaluation.triage_dataset import policy_ids_from_knowledge_base
from customer_support.evaluation.triage_eval import (
    COMPLETED,
    Prediction,
    prediction_line,
    prepare_run,
)
from customer_support.exceptions import EvaluationError
from customer_support.knowledge.indexer import build_knowledge_base
from customer_support.knowledge.retriever import KnowledgeRetriever
from fakes import FakeToolCallingModel, TopicEmbedding, make_tool_call

REAL_EVALUATION = DEFAULT_PROJECT_ROOT / "data" / "evaluation"
REAL_KB = DEFAULT_PROJECT_ROOT / "data" / "knowledge_base"
FILES = ("triage_test_v1.jsonl", "triage_dev_v1.jsonl", "triage_manifest_v1.json")
PROVIDER, MODEL = "groq", "openai/gpt-oss-20b"
runner = CliRunner(env={"COLUMNS": "220", "NO_COLOR": "1"})


@pytest.fixture(autouse=True)
def release_chroma_clients() -> Iterator[None]:
    yield
    SharedSystemClient.clear_system_cache()


def make_triage_run(
    evaluation_dir: Path, run_id: str, *, status: str = "complete", wrong: int = 5
) -> Path:
    """A synthetic triage run: every ticket completed, the first ``wrong`` ones mis-triaged."""
    prepared = prepare_run(evaluation_dir, REAL_KB)
    run_dir = evaluation_dir / "results" / f"triage_baseline_{run_id}"
    run_dir.mkdir(parents=True)
    lines = []
    for index, record in enumerate(prepared.records):
        category = "UNKNOWN" if index < wrong else record.expected_category.value
        lines.append(
            prediction_line(
                Prediction(
                    ticket_id=record.ticket_id,
                    status=COMPLETED,
                    provider=PROVIDER,
                    model=MODEL,
                    predicted_category=category,
                    predicted_requires_human_review=False,
                    predicted_intent="some_intent",
                    predicted_confidence=0.9,
                    latency_seconds=1.0,
                )
            )
        )
    (run_dir / "predictions.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    total = len(prepared.records)
    metadata = {
        "run_id": run_id,
        "evaluation_status": status,
        "baseline_complete": status == "complete",
        "dataset": {"test_sha256": prepared.test_sha256},
        "model": {"provider": PROVIDER, "model": MODEL},
        "tickets": {
            "total": total,
            "attempted": total,
            "completed": total,
            "failed": 0,
            "not_attempted": 0,
        },
    }
    (run_dir / "run_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return run_dir


@pytest.fixture
def env(tmp_path: Path) -> dict[str, Path]:
    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    for name in FILES:
        shutil.copy(REAL_EVALUATION / name, evaluation / name)
    return {"evaluation": evaluation, "vector_db": tmp_path / "vector_db"}


@pytest.fixture
def settings(env: dict[str, Path], tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        project_root=tmp_path,
        knowledge_base_dir=REAL_KB,
        vector_db_dir=env["vector_db"],
        evaluation_dir=env["evaluation"],
        embedding_model="test/topic-embedding",
    )


@pytest.fixture
def built(settings: Settings) -> Settings:
    """Settings with a temporary index, a complete triage run and a real retriever baseline."""
    embed = TopicEmbedding()
    build_knowledge_base(settings, embed_model=embed)
    make_triage_run(settings.evaluation_dir, "20260101T000000Z-aaaaaaaa")
    path = settings.evaluation_dir / "triage_test_v1.jsonl"
    queries = rev.load_queries("triage-test", path, policy_ids_from_knowledge_base(REAL_KB))
    retriever = KnowledgeRetriever(settings, embed_model=embed)
    outcomes = rev.run_queries(retriever, queries, top_k=5)
    metadata = rev.build_run_metadata(
        run_id="20260101T000100Z-bbbbbbbb",
        created_at="2026-01-01T00:01:00+00:00",
        source="triage-test",
        dataset_path=path,
        description=rev.describe_queries(queries),
        human_validated=False,
        corpus=rev.corpus_fingerprint(REAL_KB),
        index={"collection": "kb", "chunk_count": 22},
        retrieval_config={"top_k": 5, "category_filter_mode": "unfiltered (as in production)"},
    )
    rev.save_run(settings.evaluation_dir, metadata, rev.summarize(outcomes, top_k=5), outcomes)
    SharedSystemClient.clear_system_cache()
    return settings


# --- planning ---------------------------------------------------------------------------------


def test_plan_selects_scorable_tickets_in_a_fixed_order_with_triage_input(built: Settings) -> None:
    plan = rae.plan_agent_evaluation(built)
    records = prepare_run(built.evaluation_dir, REAL_KB).records
    scorable = [r for r in records if r.expected_policy_ids]

    assert plan.scorable_total == len(scorable) == len(plan.tickets) and not plan.limited
    assert plan.triage_source.run_id == "20260101T000000Z-aaaaaaaa"
    assert plan.baseline.run_id == "20260101T000100Z-bbbbbbbb"
    ids = [t.record.ticket_id for t in plan.tickets]
    assert ids == sorted(ids, key=rae.selection_key) and ids != sorted(ids)
    assert all(t.query.scorable for t in plan.tickets)
    # the first five tickets of the file were mis-triaged to UNKNOWN in the synthetic run
    wrong = {r.ticket_id for r in records[:5]}
    assert {t.record.ticket_id for t in plan.tickets if not t.triage_correct} <= wrong
    assert all(t.triage.intent == "some_intent" for t in plan.tickets)

    limited = rae.plan_agent_evaluation(built, limit=5)
    assert [t.record.ticket_id for t in limited.tickets] == ids[:5] and limited.limited
    assert rae.plan_agent_evaluation(built, limit=5).tickets == limited.tickets  # deterministic


@pytest.mark.parametrize("limit", [0, -1, 10_000])
def test_plan_rejects_an_invalid_limit(built: Settings, limit: int) -> None:
    with pytest.raises(EvaluationError, match="--limit must be between"):
        rae.plan_agent_evaluation(built, limit=limit)


def test_plan_refuses_an_incomplete_triage_run(built: Settings) -> None:
    make_triage_run(built.evaluation_dir, "20260102T000000Z-cccccccc", status="rate_limited")

    with pytest.raises(EvaluationError, match="not complete"):
        rae.plan_agent_evaluation(built, triage_run="20260102T000000Z-cccccccc")
    # by default the newest *complete* run is used, not merely the newest
    assert rae.plan_agent_evaluation(built).triage_source.run_id == "20260101T000000Z-aaaaaaaa"


def test_plan_refuses_a_triage_run_on_a_different_dataset(built: Settings) -> None:
    run_dir = built.evaluation_dir / "results" / "triage_baseline_20260101T000000Z-aaaaaaaa"
    meta = json.loads((run_dir / "run_metadata.json").read_text("utf-8"))
    meta["dataset"]["test_sha256"] = "0" * 64
    (run_dir / "run_metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(EvaluationError, match="different test dataset"):
        rae.plan_agent_evaluation(built)


def test_plan_refuses_a_baseline_on_a_different_dataset_or_with_a_filter(built: Settings) -> None:
    run_dir = built.evaluation_dir / "results" / "retrieval_eval_20260101T000100Z-bbbbbbbb"
    meta_path = run_dir / "run_metadata.json"
    meta = json.loads(meta_path.read_text("utf-8"))

    meta["retrieval_config"]["category_filter_mode"] = "oracle category filter (upper bound)"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(EvaluationError, match="No unfiltered top-5"):
        rae.plan_agent_evaluation(built)
    with pytest.raises(EvaluationError, match="must be an unfiltered top-5"):
        rae.plan_agent_evaluation(built, baseline_run="20260101T000100Z-bbbbbbbb")

    meta["retrieval_config"]["category_filter_mode"] = "unfiltered (as in production)"
    meta["dataset"]["sha256"] = "0" * 64
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(EvaluationError, match="different dataset"):
        rae.plan_agent_evaluation(built, baseline_run="20260101T000100Z-bbbbbbbb")


def test_plan_needs_both_runs(settings: Settings) -> None:
    with pytest.raises(EvaluationError, match="No complete triage baseline"):
        rae.plan_agent_evaluation(settings)
    make_triage_run(settings.evaluation_dir, "20260101T000000Z-aaaaaaaa")
    with pytest.raises(EvaluationError, match="No unfiltered top-5 retrieval baseline"):
        rae.plan_agent_evaluation(settings)


# --- CLI --------------------------------------------------------------------------------------


@pytest.fixture
def cli(
    built: Settings, project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> FakeToolCallingModel:
    for key, value in {
        "KNOWLEDGE_BASE_DIR": built.knowledge_base_dir,
        "VECTOR_DB_DIR": built.vector_db_dir,
        "EVALUATION_DIR": built.evaluation_dir,
        "EMBEDDING_MODEL": "test/topic-embedding",
        "GROQ_API_KEY": "fake-key-for-tests-only",
    }.items():
        monkeypatch.setenv(key, str(value))
    model = FakeToolCallingModel(
        tool_calls=[make_tool_call("refund eligibility and processing time", top_k=5)]
    )
    monkeypatch.setattr(
        "customer_support.agents.retrieval.create_chat_model", lambda settings=None: model
    )
    monkeypatch.setattr(
        "customer_support.knowledge.retriever.create_embedding_model",
        lambda settings, **kwargs: TopicEmbedding(),
    )
    return model


def agent_runs(settings: Settings) -> list[Path]:
    return sorted((settings.evaluation_dir / "results").glob("retrieval_agent_eval_*"))


def test_help_lists_the_options_and_the_command_is_registered() -> None:
    result = runner.invoke(app, ["eval", "retrieval-agent", "--help"])
    text = " ".join(result.output.split())

    assert result.exit_code == 0
    for option in ("--confirm-api-call", "--dry-run", "--triage-run", "--baseline-run", "--limit"):
        assert option in text
    assert "retrieval-agent" in runner.invoke(app, ["eval", "--help"]).output


def test_dry_run_sends_nothing_and_writes_nothing(
    built: Settings, cli: FakeToolCallingModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("a dry run must not build a model, open the index or call anything")

    monkeypatch.setattr("customer_support.agents.retrieval.create_chat_model", forbidden)
    monkeypatch.setattr("customer_support.knowledge.indexer.open_index", forbidden)
    before = {p.name for p in (built.evaluation_dir / "results").iterdir()}

    result = runner.invoke(app, ["eval", "retrieval-agent", "--dry-run", "--limit", "3"])

    assert result.exit_code == 0, result.output
    assert "No request was sent" in result.output and "NOT HUMAN-VALIDATED" in result.output
    assert "3 of" in result.output and "20260101T000000Z-aaaaaaaa" in result.output
    assert {p.name for p in (built.evaluation_dir / "results").iterdir()} == before
    assert cli.requests == []


def test_without_confirmation_no_request_is_sent(
    built: Settings, cli: FakeToolCallingModel
) -> None:
    result = runner.invoke(app, ["eval", "retrieval-agent", "--limit", "2"])

    assert result.exit_code == 1
    assert "--confirm-api-call" in result.output and "No request was sent" in result.output
    assert cli.requests == [] and agent_runs(built) == []


def test_a_confirmed_run_sends_one_request_per_ticket_and_saves_a_new_run(
    built: Settings, cli: FakeToolCallingModel
) -> None:
    result = runner.invoke(
        app,
        ["eval", "retrieval-agent", "--confirm-api-call", "--limit", "4", "--delay-seconds", "0"],
    )

    assert result.exit_code == 0, result.output
    assert len(cli.requests) == 4  # exactly one request per selected ticket
    assert all("<triage>" in str(req[-1].content) for req in cli.requests)
    assert (
        "Agent versus retriever baseline" in result.output and "Results saved to" in result.output
    )
    (run_dir,) = agent_runs(built)
    metadata = json.loads((run_dir / "run_metadata.json").read_text("utf-8"))
    assert metadata["evaluation_status"] == "partial_limit" and metadata["selection"]["limit_used"]
    assert metadata["model"] == {
        "provider": PROVIDER,
        "model": MODEL,
        "origin": "manifest baseline",
        "api_key": "set",
    }
    assert metadata["triage_run"]["run_id"] == "20260101T000000Z-aaaaaaaa"
    assert metadata["retriever_baseline_run"]["run_id"] == "20260101T000100Z-bbbbbbbb"
    rows = [json.loads(x) for x in (run_dir / "predictions.jsonl").read_text("utf-8").splitlines()]
    assert len(rows) == 4 and all(r["status"] == "completed" for r in rows)
    assert {r["agent_query"] for r in rows} == {"refund eligibility and processing time"}
    metrics = json.loads((run_dir / "metrics.json").read_text("utf-8"))
    assert metrics["comparison_with_retriever_baseline"]["paired_tickets"] == 4
    # no secret and no ticket text anywhere in the saved files
    saved = "".join(p.read_text("utf-8") for p in run_dir.iterdir()) + result.output
    assert "fake-key-for-tests-only" not in saved
    messages = [
        json.loads(x)["message"]
        for x in (built.evaluation_dir / "triage_test_v1.jsonl").read_text("utf-8").splitlines()
    ]
    assert not any(m in saved for m in messages)


def test_a_second_run_never_overwrites_the_first(
    built: Settings, cli: FakeToolCallingModel
) -> None:
    args = ["eval", "retrieval-agent", "--confirm-api-call", "--limit", "2", "--delay-seconds", "0"]
    assert runner.invoke(app, args).exit_code == 0
    (first_dir,) = agent_runs(built)
    first = {p.name: p.read_bytes() for p in first_dir.iterdir()}
    assert runner.invoke(app, args).exit_code == 0

    assert len(agent_runs(built)) == 2
    assert {p.name: p.read_bytes() for p in first_dir.iterdir()} == first  # not rewritten


def test_a_rate_limit_stops_the_run_and_saves_a_partial_result(
    built: Settings, cli: FakeToolCallingModel
) -> None:
    class RateLimitError(Exception):
        status_code = 429

    cli.failure = RateLimitError("rate limited")

    result = runner.invoke(
        app,
        ["eval", "retrieval-agent", "--confirm-api-call", "--limit", "5", "--delay-seconds", "0"],
    )

    assert result.exit_code == 1
    assert len(cli.requests) == 1  # no request after the 429
    assert "rate limit" in result.output.lower() and "partial" in result.output.lower()


def test_a_missing_index_fails_before_any_request(
    built: Settings, cli: FakeToolCallingModel, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    empty = tmp_path / "no_index"
    empty.mkdir()
    monkeypatch.setenv("VECTOR_DB_DIR", str(empty))

    result = runner.invoke(app, ["eval", "retrieval-agent", "--confirm-api-call", "--limit", "2"])

    assert result.exit_code == 1 and "kb build" in result.output
    assert cli.requests == [] and agent_runs(built) == []


def test_missing_api_key_is_reported_before_any_request(
    built: Settings, cli: FakeToolCallingModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GROQ_API_KEY")

    result = runner.invoke(app, ["eval", "retrieval-agent", "--confirm-api-call", "--limit", "2"])

    assert result.exit_code == 1 and "GROQ_API_KEY" in result.output
    assert cli.requests == [] and agent_runs(built) == []


def test_invalid_inputs_fail_cleanly(built: Settings, cli: FakeToolCallingModel) -> None:
    bad_limit = runner.invoke(app, ["eval", "retrieval-agent", "--dry-run", "--limit", "0"])
    bad_triage = runner.invoke(
        app, ["eval", "retrieval-agent", "--dry-run", "--triage-run", "nope"]
    )

    assert bad_limit.exit_code == 1 and "--limit must be between" in bad_limit.output
    assert bad_triage.exit_code == 1 and "No evaluation run was found" in " ".join(
        bad_triage.output.split()
    )
    assert cli.requests == []


def test_summary_types_are_json_serializable(built: Settings, cli: FakeToolCallingModel) -> None:
    runner.invoke(
        app,
        ["eval", "retrieval-agent", "--confirm-api-call", "--limit", "3", "--delay-seconds", "0"],
    )
    (run_dir,) = agent_runs(built)
    for name in ("metrics.json", "run_metadata.json"):
        data: Any = json.loads((run_dir / name).read_text("utf-8"))
        assert isinstance(data, dict)
