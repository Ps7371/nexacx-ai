"""CLI/graph -> fake LLM tool call -> real ToolNode -> real tool -> real KnowledgeRetriever ->
temporary ChromaDB index. Only the chat model and the embedding model are faked (fully offline)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from chromadb.api.client import SharedSystemClient
from langchain_core.messages import ToolMessage
from typer.testing import CliRunner

from customer_support import cli
from customer_support.agents.retrieval import RetrievalAgent
from customer_support.agents.triage import TriageAgent
from customer_support.cli import app
from customer_support.config import DEFAULT_PROJECT_ROOT, Settings
from customer_support.exceptions import WorkflowError
from customer_support.graph.builder import build_support_graph, run_support_workflow
from customer_support.knowledge.indexer import build_knowledge_base
from customer_support.knowledge.retriever import KnowledgeRetriever
from customer_support.schemas import RetrievalStatus, TicketInput
from customer_support.tools.knowledge_base import create_knowledge_base_tool
from fakes import FakeToolCallingModel, TopicEmbedding, make_tool_call, triage_payload

REAL_KB = DEFAULT_PROJECT_ROOT / "data" / "knowledge_base"
runner = CliRunner(env={"COLUMNS": "200", "NO_COLOR": "1"})
ARGS = [
    "retrieve",
    "--ticket-id",
    "T-200",
    "--thread-id",
    "th-200",
    "--message",
    "I was charged twice for my order and want one charge refunded.",
]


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
        embedding_model="test/topic-embedding",
    )


@pytest.fixture
def index(settings: Settings, monkeypatch: pytest.MonkeyPatch, project_root: Path) -> Settings:
    """A temporary index built from the real policy documents (never the production index)."""
    for key, value in {
        "KNOWLEDGE_BASE_DIR": settings.knowledge_base_dir,
        "VECTOR_DB_DIR": settings.vector_db_dir,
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
    return settings


def ticket(message: str = "I was charged twice, please refund the duplicate payment charge."):
    return TicketInput(ticket_id="T-1", thread_id="th-1", message=message)


def workflow(settings: Settings, model: FakeToolCallingModel):
    tool = create_knowledge_base_tool(KnowledgeRetriever(settings, embed_model=TopicEmbedding()))
    return build_support_graph(TriageAgent(model), RetrievalAgent(tool, model=model), tool)


# --- graph with the real tool and a real temporary index -------------------------------------


def test_llm_tool_call_runs_through_toolnode_into_the_real_retriever(index: Settings) -> None:
    model = FakeToolCallingModel(
        payload=triage_payload("PAYMENT"),
        tool_calls=[make_tool_call("duplicate payment charge refund", top_k=5, call_id="call-1")],
    )

    state = run_support_workflow(ticket(), workflow(index, model))

    assert state["retrieval_status"] is RetrievalStatus.SUCCESS
    assert state["tool_call_count"] == 1
    chunks = state["retrieved_context"]
    assert 1 <= len(chunks) <= 5
    assert {c.source for c in chunks} <= {p.name for p in REAL_KB.glob("*.md")}
    assert any(c.metadata["policy_id"] in {"PAY-002", "PAY-001", "REF-001"} for c in chunks)
    assert all(0 <= c.relevance_score <= 1 and c.text.strip() for c in chunks)
    tool_message = state["retrieval_messages"][1]
    assert isinstance(tool_message, ToolMessage)
    assert tool_message.tool_call_id == "call-1"
    assert tool_message.status == "success"


def test_search_is_unfiltered_so_other_categories_can_surface(index: Settings) -> None:
    model = FakeToolCallingModel(
        payload=triage_payload("PAYMENT"),
        tool_calls=[make_tool_call("charge payment refund delivery shipping", top_k=10)],
    )

    state = run_support_workflow(ticket(), workflow(index, model))

    categories = {c.metadata["category"] for c in state["retrieved_context"]}
    assert len(categories) > 1  # a PAYMENT-only filter would have returned a single category


def test_unrelated_query_still_succeeds_with_whatever_ranks_highest(index: Settings) -> None:
    model = FakeToolCallingModel(
        payload=triage_payload("UNKNOWN"), tool_calls=[make_tool_call("zzzz qqqq", top_k=3)]
    )

    state = run_support_workflow(ticket("zzzz"), workflow(index, model))

    assert state["retrieval_status"] in {RetrievalStatus.SUCCESS, RetrievalStatus.NO_RESULTS}
    assert state["tool_call_count"] == 1


def test_missing_index_is_failed_and_does_not_create_one(
    settings: Settings, project_root: Path
) -> None:
    model = FakeToolCallingModel(payload=triage_payload("PAYMENT"))

    graph = workflow(settings, model)  # no index was built
    state = graph.invoke({"ticket": ticket()})

    assert state["retrieval_status"] is RetrievalStatus.FAILED
    assert state["tool_call_count"] == 1
    assert state["retrieval_messages"][1].status == "error"
    assert "workflow_error" in state
    assert not (settings.vector_db_dir / "chroma.sqlite3").exists()
    with pytest.raises(WorkflowError):
        run_support_workflow(ticket(), graph)


# --- CLI -------------------------------------------------------------------------------------


@pytest.fixture
def cli_models(index: Settings, monkeypatch: pytest.MonkeyPatch) -> FakeToolCallingModel:
    model = FakeToolCallingModel(
        payload=triage_payload("PAYMENT", intent="report_duplicate_charge"),
        tool_calls=[make_tool_call("duplicate payment charge refund policy", top_k=4)],
    )

    def fail_if_real_provider(*args: object, **kwargs: object) -> None:
        raise AssertionError("the real provider factory must not be used in tests")

    for module in ("triage", "retrieval"):
        monkeypatch.setattr(
            f"customer_support.agents.{module}.create_chat_model", lambda settings=None: model
        )
    monkeypatch.setattr("customer_support.llm.factory._create_groq", fail_if_real_provider)
    monkeypatch.setattr("customer_support.llm.factory._create_gemini", fail_if_real_provider)
    return model


def test_retrieve_requires_explicit_confirmation(cli_models: FakeToolCallingModel) -> None:
    result = runner.invoke(app, ARGS)

    assert result.exit_code == 1
    assert "No request was sent" in result.output
    assert "--confirm-api-call" in result.output
    assert cli_models.calls == [] and cli_models.requests == [] and cli_models.bind_records == []


def test_unconfirmed_retrieve_does_not_build_the_graph(
    monkeypatch: pytest.MonkeyPatch, project_root: Path
) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("graph/model must not be initialized without confirmation")

    monkeypatch.setattr(cli, "_execute_support_workflow", boom)
    monkeypatch.setattr("customer_support.llm.factory.create_chat_model", boom)

    result = runner.invoke(app, ARGS)

    assert result.exit_code == 1


def test_invalid_ticket_exits_2_before_anything_else(project_root: Path) -> None:
    result = runner.invoke(
        app, ["retrieve", "--ticket-id", "T", "--thread-id", "t", "--message", "  "]
    )

    assert result.exit_code == 2


def test_confirmed_retrieve_prints_the_evidence(cli_models: FakeToolCallingModel) -> None:
    result = runner.invoke(app, [*ARGS, "--confirm-api-call"])

    assert result.exit_code == 0, result.output
    out = result.output
    assert "T-200" in out
    assert "PAYMENT / report_duplicate_charge" in out
    assert "duplicate payment charge refund policy" in out  # retrieval query
    assert "search_knowledge_base" in out
    assert "Tool invocations" in out and "SUCCESS" in out
    assert "score=" in out
    assert "PAY-002" in out or "PAY-001" in out or "REF-001" in out
    assert ".md" in out
    assert len(cli_models.requests) == 1  # exactly one tool-selection LLM request


def test_confirmed_retrieve_reports_failure_without_traceback(
    cli_models: FakeToolCallingModel,
) -> None:
    cli_models.tool_calls = []

    result = runner.invoke(app, [*ARGS, "--confirm-api-call"])

    assert result.exit_code == 1
    assert "Retrieval failed" in result.output
    assert "did not request" in result.output
    assert "Traceback" not in result.output


def test_retrieve_help_lists_the_confirmation_flag() -> None:
    result = runner.invoke(app, ["retrieve", "--help"])

    assert result.exit_code == 0
    assert "--confirm-api-call" in result.output
    assert "--ticket-id" in result.output


def test_real_policy_documents_are_untouched_by_the_workflow(index: Settings) -> None:
    before = {p.name: p.read_bytes() for p in REAL_KB.glob("*.md")}
    model = FakeToolCallingModel(payload=triage_payload("PAYMENT"))

    run_support_workflow(ticket(), workflow(index, model))

    assert {p.name: p.read_bytes() for p in REAL_KB.glob("*.md")} == before
