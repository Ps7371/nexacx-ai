"""CLI/graph -> triage -> retrieval tool call -> ToolNode -> real retriever (temporary Chroma
index) -> capture -> drafting. Only the chat models and the embedding model are faked."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from chromadb.api.client import SharedSystemClient
from typer.testing import CliRunner

from customer_support import cli
from customer_support.agents.drafting import DraftingAgent
from customer_support.agents.retrieval import RetrievalAgent
from customer_support.agents.triage import TriageAgent
from customer_support.cli import app
from customer_support.config import DEFAULT_PROJECT_ROOT, Settings
from customer_support.exceptions import WorkflowError
from customer_support.graph.builder import build_drafting_graph, run_drafting_workflow
from customer_support.knowledge.indexer import build_knowledge_base
from customer_support.knowledge.retriever import KnowledgeRetriever
from customer_support.schemas import DraftStatus, RetrievalStatus, TicketInput
from customer_support.tools.knowledge_base import create_knowledge_base_tool
from fakes import FakeToolCallingModel, TopicEmbedding, make_tool_call, triage_payload

REAL_KB = DEFAULT_PROJECT_ROOT / "data" / "knowledge_base"
runner = CliRunner(env={"COLUMNS": "200", "NO_COLOR": "1"})
MESSAGE = "My payment was deducted twice, but my order is still pending."
ARGS = [
    "support",
    "--ticket-id",
    "T-3001",
    "--thread-id",
    "th-3001",
    "--message",
    MESSAGE,
]
REPLY = "Hello, thank you for your message. Please share your order number so we can review it."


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
        llm_provider="groq",
        groq_model="groq-test-model",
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


def ticket() -> TicketInput:
    return TicketInput(ticket_id="T-1", thread_id="th-1", message=MESSAGE)


def make_model(source_ids: list[str] | None = None, **fields) -> FakeToolCallingModel:
    fields.setdefault("verify_payload", {"verdict": "SUPPORTED"})  # used by the `support` CLI
    return FakeToolCallingModel(
        payload=triage_payload("PAYMENT", intent="report_duplicate_charge"),
        tool_calls=[make_tool_call("duplicate payment charge refund", top_k=5, call_id="c-1")],
        draft_payload=fields.pop("draft_payload", None)
        or {"response": REPLY, "source_ids": source_ids or []},
        **fields,
    )


def workflow(settings: Settings, model: FakeToolCallingModel):
    tool = create_knowledge_base_tool(KnowledgeRetriever(settings, embed_model=TopicEmbedding()))
    return build_drafting_graph(
        TriageAgent(model),
        RetrievalAgent(tool, model=model),
        tool,
        DraftingAgent(model, settings),
    )


def first_retrieved_id(settings: Settings, model: FakeToolCallingModel) -> list[str]:
    """What the retriever returns for the fake model's query (a deterministic temporary index)."""
    retriever = KnowledgeRetriever(settings, embed_model=TopicEmbedding())
    return [c.chunk_id for c in retriever.retrieve("duplicate payment charge refund", top_k=5)]


# --- graph -----------------------------------------------------------------------------------


def test_full_workflow_drafts_from_real_retrieved_chunks(index: Settings) -> None:
    retrieved = first_retrieved_id(index, make_model())
    model = make_model(source_ids=retrieved[:2])

    state = run_drafting_workflow(ticket(), workflow(index, model))

    assert state["retrieval_status"] is RetrievalStatus.SUCCESS
    assert state["draft_status"] is DraftStatus.GENERATED
    assert state["tool_call_count"] == 1
    chunk_ids = {c.chunk_id for c in state["retrieved_context"]}
    assert chunk_ids == set(retrieved)
    draft = state["draft_response"]
    assert draft.response == REPLY
    assert draft.source_ids == retrieved[:2]
    assert set(draft.source_ids) <= chunk_ids  # only real retrieved chunk ids
    assert draft.generation_metadata["provider"] == "groq"
    # the model saw the real policy text from the temporary index
    prompt = model.draft_calls[0][1].content
    assert all(f'id="{cid}"' in prompt for cid in chunk_ids)
    assert (len(model.calls), len(model.requests), len(model.draft_calls)) == (1, 1, 1)


def test_fabricated_source_id_is_rejected_end_to_end(index: Settings) -> None:
    model = make_model(source_ids=["PAY-999::chunk-000"])

    graph = workflow(index, model)
    state = graph.invoke({"ticket": ticket()})

    assert state["draft_status"] is DraftStatus.FAILED
    assert "draft_response" not in state
    assert state["retrieval_status"] is RetrievalStatus.SUCCESS  # evidence preserved
    with pytest.raises(WorkflowError, match="not in the retrieved evidence"):
        run_drafting_workflow(ticket(), graph)


def test_no_results_skips_drafting_with_the_real_tool(
    index: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(KnowledgeRetriever, "retrieve", lambda self, *a, **k: [])
    model = make_model(source_ids=["irrelevant"])

    state = run_drafting_workflow(ticket(), workflow(index, model))

    assert state["retrieval_status"] is RetrievalStatus.NO_RESULTS
    assert state["draft_status"] is DraftStatus.NO_EVIDENCE
    assert "draft_response" not in state
    assert model.draft_calls == []


def test_missing_index_fails_without_drafting(settings: Settings, project_root: Path) -> None:
    model = make_model(source_ids=["irrelevant"])

    graph = workflow(settings, model)  # no index was built
    state = graph.invoke({"ticket": ticket()})

    assert state["retrieval_status"] is RetrievalStatus.FAILED
    assert state["draft_status"] is DraftStatus.FAILED
    assert model.draft_calls == []
    assert not (settings.vector_db_dir / "chroma.sqlite3").exists()


# --- CLI -------------------------------------------------------------------------------------


@pytest.fixture
def cli_model(index: Settings, monkeypatch: pytest.MonkeyPatch) -> FakeToolCallingModel:
    model = make_model(source_ids=first_retrieved_id(index, make_model())[:1])

    def fail_if_real_provider(*args: object, **kwargs: object) -> None:
        raise AssertionError("the real provider factory must not be used in tests")

    # `support` now also builds the Phase 4B verification agent, so patch its model factory too.
    for module in ("triage", "retrieval", "drafting", "verification"):
        monkeypatch.setattr(
            f"customer_support.agents.{module}.create_chat_model", lambda settings=None: model
        )
    monkeypatch.setattr("customer_support.llm.factory._create_groq", fail_if_real_provider)
    monkeypatch.setattr("customer_support.llm.factory._create_gemini", fail_if_real_provider)
    return model


def test_support_requires_explicit_confirmation(cli_model: FakeToolCallingModel) -> None:
    result = runner.invoke(app, ARGS)

    assert result.exit_code == 1
    assert "No request was sent" in result.output and "--confirm-api-call" in result.output
    assert (cli_model.calls, cli_model.requests, cli_model.draft_calls) == ([], [], [])
    assert cli_model.bind_records == []


def test_unconfirmed_support_builds_no_models_or_graph(
    monkeypatch: pytest.MonkeyPatch, project_root: Path
) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("nothing may be constructed without confirmation")

    monkeypatch.setattr(cli, "_execute_drafting_workflow", boom)
    monkeypatch.setattr("customer_support.llm.factory.create_chat_model", boom)
    monkeypatch.setattr("customer_support.graph.builder.build_drafting_graph", boom)

    assert runner.invoke(app, ARGS).exit_code == 1


def test_invalid_ticket_exits_2(project_root: Path) -> None:
    result = runner.invoke(
        app, ["support", "--ticket-id", "T", "--thread-id", "t", "--message", " "]
    )

    assert result.exit_code == 2


def test_confirmed_support_prints_evidence_and_the_draft(
    cli_model: FakeToolCallingModel,
) -> None:
    result = runner.invoke(app, [*ARGS, "--confirm-api-call"])

    assert result.exit_code == 0, result.output
    out = result.output
    assert "T-3001" in out
    assert "PAYMENT / report_duplicate_charge" in out
    assert "duplicate payment charge refund" in out  # retrieval query
    assert "Tool invocations" in out and "SUCCESS" in out
    assert "GENERATED" in out
    assert "groq" in out  # provider
    assert "Drafted response" in out
    assert "Please share your order number" in out
    assert "::chunk-" in out  # retrieved chunk ids and draft sources
    assert len(cli_model.draft_calls) == 1 and len(cli_model.requests) == 1


def test_confirmed_support_reports_no_evidence_without_a_reply(
    cli_model: FakeToolCallingModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(KnowledgeRetriever, "retrieve", lambda self, *a, **k: [])

    result = runner.invoke(app, [*ARGS, "--confirm-api-call"])

    assert result.exit_code == 0, result.output
    assert "NO_RESULTS" in result.output and "NO_EVIDENCE" in result.output
    assert "Drafting was skipped" in result.output
    assert "Drafted response" not in result.output
    assert cli_model.draft_calls == []


def test_confirmed_support_reports_retrieval_failure(
    cli_model: FakeToolCallingModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli_model.tool_calls = []

    result = runner.invoke(app, [*ARGS, "--confirm-api-call"])

    assert result.exit_code == 1
    assert "Support workflow failed" in result.output
    assert "did not request" in result.output
    assert "Drafted response" not in result.output and "Traceback" not in result.output
    assert cli_model.draft_calls == []


def test_confirmed_support_reports_a_drafting_failure(cli_model: FakeToolCallingModel) -> None:
    cli_model.draft_payload = {"response": REPLY, "source_ids": ["MADE-UP::chunk-000"]}

    result = runner.invoke(app, [*ARGS, "--confirm-api-call"])

    assert result.exit_code == 1
    assert "not in the retrieved evidence" in result.output
    assert "Drafted response" not in result.output


def test_support_help_and_existing_commands_remain() -> None:
    support_help = runner.invoke(app, ["support", "--help"])
    top = runner.invoke(app, ["--help"])

    assert support_help.exit_code == 0 and "--confirm-api-call" in support_help.output
    for command in ("doctor", "triage", "retrieve", "support", "kb"):
        assert command in top.output
