"""API -> real reviewed LangGraph graph -> real tool -> real ``KnowledgeRetriever`` -> temporary
ChromaDB index -> real SQLite checkpoints. Only the chat model and the embedding model are faked,
so the test is fully offline and never touches the project's own index or checkpoint database."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from chromadb.api.client import SharedSystemClient
from fastapi.testclient import TestClient

from api_support import REPLY, api_harness, submit
from customer_support.api.app import create_app
from customer_support.api.service import SupportService
from customer_support.api.settings import ApiSettings
from customer_support.config import DEFAULT_PROJECT_ROOT, Settings
from customer_support.graph.checkpointing import open_sqlite_checkpointer
from customer_support.knowledge.indexer import build_knowledge_base
from customer_support.knowledge.retriever import KnowledgeRetriever
from fakes import FakeToolCallingModel, TopicEmbedding, make_tool_call, triage_payload

REAL_KB = DEFAULT_PROJECT_ROOT / "data" / "knowledge_base"
QUERY = "duplicate payment charge refund"
MESSAGE = "I was charged twice for my order and want one charge refunded."


@pytest.fixture(autouse=True)
def release_chroma_clients() -> Iterator[None]:
    yield
    SharedSystemClient.clear_system_cache()


@pytest.fixture
def kb_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, project_root: Path) -> Settings:
    """A temporary index built from the real policy documents (never the production index)."""
    settings = Settings(
        _env_file=None,
        llm_provider="groq",
        groq_model="groq-test-model",
        project_root=tmp_path,
        knowledge_base_dir=REAL_KB,
        vector_db_dir=tmp_path / "vector_db",
        checkpoint_db_path=tmp_path / "checkpoints" / "workflow.sqlite3",
        embedding_model="test/topic-embedding",
    )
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


def model_for(settings: Settings, verify: dict) -> tuple[FakeToolCallingModel, list[str]]:
    """A fake model that searches the real index and cites what the real retriever returns."""
    found = KnowledgeRetriever(settings, embed_model=TopicEmbedding()).retrieve(QUERY, top_k=5)
    ids = [chunk.chunk_id for chunk in found]
    model = FakeToolCallingModel(
        payload=triage_payload("PAYMENT"),
        tool_calls=[make_tool_call(QUERY, top_k=5)],
        draft_payload={"response": REPLY, "source_ids": ids[:1]},
        verify_payload=verify,
    )
    return model, ids


def test_a_ticket_runs_through_the_real_retriever_and_the_index_is_reused(
    kb_settings: Settings,
) -> None:
    model, ids = model_for(kb_settings, {"verdict": "SUPPORTED"})
    retriever = KnowledgeRetriever(kb_settings, embed_model=TopicEmbedding())
    with api_harness(
        kb_settings.checkpoint_db_path, model=model, retriever=retriever, settings=kb_settings
    ) as h:
        body = submit(h.client, MESSAGE, thread_id="th-kb").json()

    assert body["workflow_status"] == "completed"
    assert body["retrieval"]["status"] == "SUCCESS" and body["retrieval"]["query"] == QUERY
    chunks = body["retrieval"]["chunks"]
    assert [c["chunk_id"] for c in chunks] == ids  # exactly what KnowledgeRetriever returned
    assert {c["source"] for c in chunks} <= {p.name for p in REAL_KB.glob("*.md")}
    assert all(0.0 <= c["relevance_score"] <= 1.0 and c["metadata"]["policy_id"] for c in chunks)
    assert body["draft"]["source_ids"] == ids[:1]
    assert body["verification"]["status"] == "VERIFIED"


def test_a_review_survives_a_restart_against_the_real_index(kb_settings: Settings) -> None:
    db = kb_settings.checkpoint_db_path
    needs_review = {"verdict": "NEEDS_REVIEW"}  # no accepted finding -> the fail-safe issue
    model, ids = model_for(kb_settings, needs_review)
    retriever = KnowledgeRetriever(kb_settings, embed_model=TopicEmbedding())
    with api_harness(db, model=model, retriever=retriever, settings=kb_settings) as first:
        pending = submit(first.client, MESSAGE, thread_id="th-r", ticket_id="T-R").json()

    assert pending["workflow_status"] == "pending_review"
    assert pending["verification"]["issues"] == [
        "The verifier could not confirm that every statement is supported."
    ]

    with api_harness(
        db, model=model_for(kb_settings, needs_review)[0], settings=kb_settings
    ) as nxt:
        item = nxt.client.get("/reviews/pending").json()["items"][0]
        approved = nxt.client.post("/reviews/th-r/approve", json={"reviewer_note": "ok"}).json()

    assert item["ticket_id"] == "T-R" and item["draft_response"] == REPLY
    assert {e["chunk_id"] for e in item["evidence"]} == set(ids[:1])  # the cited evidence
    assert approved["workflow_status"] == "approved"
    assert approved["review"]["status"] == "APPROVED"


def test_the_default_wiring_builds_the_real_agents_without_a_network_request(
    kb_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default factory builds the existing reviewed graph; no request is sent."""
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key_not_real")
    monkeypatch.setenv("GROQ_MODEL", "test-model")
    with open_sqlite_checkpointer(kb_settings.checkpoint_db_path) as saver:
        service = SupportService(saver)
        graph = service._graph()

    nodes = set(graph.get_graph().nodes)
    assert {"triage", "retrieval_agent", "tools", "drafting_agent", "verification_agent"} <= nodes
    assert "human_review" in nodes


def test_the_real_lifespan_opens_the_checkpoint_database_and_reports_a_missing_key(
    kb_settings: Settings,
) -> None:
    app = create_app(settings=kb_settings, api_settings=ApiSettings(_env_file=None))
    with TestClient(app, raise_server_exceptions=False) as client:
        health = client.get("/health").json()
        listed = client.get("/tickets").json()
        refused = submit(client, MESSAGE)

    assert kb_settings.checkpoint_db_path.is_file()
    assert health["checks"] == {
        "checkpoint_database": True,
        "vector_index_present": True,
        "llm_api_key_configured": False,
    }
    assert listed == {"total": 0, "counts": {}, "items": []}
    assert refused.status_code == 503
    assert refused.json() == {"detail": "GROQ_API_KEY is required when LLM_PROVIDER=groq."}
