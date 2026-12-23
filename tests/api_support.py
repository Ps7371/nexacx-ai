"""Offline helpers shared by the API and dashboard tests.

The real reviewed graph runs with scripted fake chat models and a stub retriever (or a real
``KnowledgeRetriever`` over a temporary index), a real SQLite checkpointer in a temporary file and
the real FastAPI app. Nothing here can reach an LLM provider or the project's own databases.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from customer_support.agents.drafting import DraftingAgent
from customer_support.agents.retrieval import RetrievalAgent
from customer_support.agents.triage import TriageAgent
from customer_support.agents.verification import VerificationAgent
from customer_support.api.app import create_app
from customer_support.api.service import SupportService
from customer_support.api.settings import ApiSettings
from customer_support.config import Settings
from customer_support.graph.builder import build_reviewed_graph
from customer_support.graph.checkpointing import open_sqlite_checkpointer
from customer_support.schemas import RetrievedChunk
from customer_support.tools.knowledge_base import create_knowledge_base_tool
from fakes import FakeToolCallingModel, finding, triage_payload

CHUNK_ID = "REF-001::chunk-000"
QUOTE = "Policy text for REF-001."  # the whole text of the stub evidence chunk
REPLY = "Hello, we will review your refund request and come back to you."
MESSAGE = "I received my order but the product is damaged. How do I get a refund?"

SUPPORTED = {"verdict": "SUPPORTED"}
FLAGGED = {
    "verdict": "NEEDS_REVIEW",
    "findings": [finding("unsupported_claim", "Refund guaranteed.", CHUNK_ID, QUOTE)],
}


class StubRetriever:
    """Stands in for ``KnowledgeRetriever``: returns fixed chunks, or raises, and counts calls."""

    def __init__(self, result: list[RetrievedChunk] | Exception | None = None) -> None:
        self.result = [stub_chunk()] if result is None else result
        self.calls = 0

    def retrieve(self, query: str, category: Any = None, top_k: int = 5):
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def stub_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=CHUNK_ID,
        text=QUOTE,
        source="refund_policy.md",
        relevance_score=0.8,
        metadata={"policy_id": "REF-001", "category": "REFUND", "rank": 1},
    )


def fake_model(
    verify: Any = None, triage: Any = None, reply: str = REPLY, source_ids: list[str] | None = None
) -> FakeToolCallingModel:
    return FakeToolCallingModel(
        payload=triage_payload("REFUND") if triage is None else triage,
        draft_payload={"response": reply, "source_ids": source_ids or [CHUNK_ID]},
        verify_payload=SUPPORTED if verify is None else verify,
    )


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "llm_provider": "groq",
        "groq_model": "groq-test-model",
        "project_root": tmp_path,
        "vector_db_dir": tmp_path / "vector_db",
        "checkpoint_db_path": tmp_path / "checkpoints" / "workflow.sqlite3",
    }
    values.update(overrides)
    return Settings(**values)


def build_service(
    saver: Any,
    model: FakeToolCallingModel | None = None,
    retriever: Any = None,
) -> tuple[SupportService, FakeToolCallingModel, Any]:
    """The real reviewed graph with fake agents, wrapped in the real ``SupportService``."""
    model = model if model is not None else fake_model()
    retriever = retriever if retriever is not None else StubRetriever()
    tool = create_knowledge_base_tool(retriever)
    settings = Settings(_env_file=None, llm_provider="groq", groq_model="groq-test-model")
    graph = build_reviewed_graph(
        TriageAgent(model),
        RetrievalAgent(tool, model=model),
        tool,
        DraftingAgent(model, settings),
        VerificationAgent(model, settings),
        checkpointer=saver,
    )
    return SupportService(saver, support_graph=graph), model, retriever


@dataclass
class Harness:
    client: TestClient
    service: SupportService
    model: FakeToolCallingModel
    retriever: Any


@contextmanager
def api_harness(
    db: Path,
    *,
    model: FakeToolCallingModel | None = None,
    retriever: Any = None,
    settings: Settings | None = None,
    service_factory: Any = None,
    cors: str = "",
) -> Iterator[Harness]:
    """Open ``db``, build the service and app, and yield a client (the lifespan runs).

    Leaving the block closes the database, so entering it again on the same file behaves like a
    server restart.
    """
    with open_sqlite_checkpointer(db) as saver:
        service, model, retriever = build_service(saver, model, retriever)
        if service_factory is not None:
            service = service_factory(saver)
        settings = settings if settings is not None else make_settings(db.parent)
        app = create_app(
            service=service,
            settings=settings,
            api_settings=ApiSettings(_env_file=None, api_cors_origins=cors),
        )
        with TestClient(app, raise_server_exceptions=False) as client:
            yield Harness(client, service, model, retriever)


def submit(client: TestClient, message: str = MESSAGE, **extra: Any):
    """POST a ticket the way a caller would (``confirm_api_call`` set)."""
    return client.post("/tickets", json={"message": message, "confirm_api_call": True, **extra})
