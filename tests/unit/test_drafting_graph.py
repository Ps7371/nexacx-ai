"""Phase 4A graph: ... -> retrieval_capture -> (conditional) -> drafting_agent -> END."""

from __future__ import annotations

from typing import Any

import pytest
from langgraph.graph import END

from customer_support.agents.drafting import DraftingAgent
from customer_support.agents.retrieval import RetrievalAgent
from customer_support.agents.triage import TriageAgent
from customer_support.config import Settings
from customer_support.exceptions import RetrievalError, WorkflowError
from customer_support.graph.builder import (
    CAPTURE_NODE,
    DRAFTING_AGENT_NODE,
    RETRIEVAL_AGENT_NODE,
    TOOLS_NODE,
    TRIAGE_NODE,
    _route_after_capture,
    build_drafting_graph,
    build_support_graph,
    make_drafting_agent_node,
    run_drafting_workflow,
    run_support_workflow,
)
from customer_support.schemas import (
    DraftResponse,
    DraftStatus,
    RetrievalStatus,
    RetrievedChunk,
    TicketInput,
)
from customer_support.tools.knowledge_base import create_knowledge_base_tool
from fakes import FakeToolCallingModel, triage_payload

REFUND_ID = "REF-001::chunk-000"
PAY_ID = "PAY-002::chunk-000"


def chunk(policy_id: str = "REF-001", category: str = "REFUND") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{policy_id}::chunk-000",
        text=f"Policy text for {policy_id}.",
        source="refund_policy.md",
        relevance_score=0.8,
        metadata={"policy_id": policy_id, "category": category, "rank": 1},
    )


class StubRetriever:
    def __init__(self, result: list[RetrievedChunk] | Exception) -> None:
        self.result = result
        self.calls = 0

    def retrieve(self, query: str, category: Any = None, top_k: int = 5):
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def ticket(ticket_id: str = "T-1", message: str = "I was charged twice.") -> TicketInput:
    return TicketInput(ticket_id=ticket_id, thread_id=f"th-{ticket_id}", message=message)


def make_graph(
    result: list[RetrievedChunk] | Exception | None = None,
    *,
    draft: Any = None,
    tool_calls: list[dict[str, Any]] | None = None,
    triage: Any = None,
):
    retriever = StubRetriever([chunk()] if result is None else result)
    tool = create_knowledge_base_tool(retriever)  # type: ignore[arg-type]
    model = FakeToolCallingModel(
        payload=triage if triage is not None else triage_payload("PAYMENT"),
        tool_calls=tool_calls,
        draft_payload=draft
        if draft is not None
        else {"response": "Hello, we will review it.", "source_ids": [REFUND_ID]},
    )
    settings = Settings(_env_file=None, llm_provider="groq", groq_model="groq-test-model")
    graph = build_drafting_graph(
        TriageAgent(model),
        RetrievalAgent(tool, model=model),
        tool,
        DraftingAgent(model, settings),
    )
    return graph, model, retriever


# --- structure -------------------------------------------------------------------------------


def test_drafting_graph_has_the_new_node_and_a_real_tool_node() -> None:
    graph, _, _ = make_graph()

    nodes = set(graph.get_graph().nodes)
    assert {TRIAGE_NODE, RETRIEVAL_AGENT_NODE, TOOLS_NODE, CAPTURE_NODE} <= nodes
    assert DRAFTING_AGENT_NODE in nodes


def test_phase_3c_graph_without_a_drafting_agent_is_unchanged() -> None:
    model = FakeToolCallingModel(payload=triage_payload("PAYMENT"))
    tool = create_knowledge_base_tool(StubRetriever([chunk()]))  # type: ignore[arg-type]

    graph = build_support_graph(TriageAgent(model), RetrievalAgent(tool, model=model), tool)
    state = run_support_workflow(ticket(), graph)

    assert DRAFTING_AGENT_NODE not in set(graph.get_graph().nodes)
    assert "draft_status" not in state and "draft_response" not in state
    assert model.draft_calls == []


# --- success ---------------------------------------------------------------------------------


def test_successful_retrieval_leads_to_drafting_and_the_draft_is_saved() -> None:
    graph, model, _ = make_graph()

    state = run_drafting_workflow(ticket(), graph)

    assert state["retrieval_status"] is RetrievalStatus.SUCCESS
    assert state["draft_status"] is DraftStatus.GENERATED
    draft = state["draft_response"]
    assert isinstance(draft, DraftResponse)
    assert draft.response == "Hello, we will review it."
    assert draft.source_ids == [REFUND_ID]
    assert draft.generation_metadata["provider"] == "groq"
    assert draft.generation_metadata["model"] == "groq-test-model"
    assert "workflow_error" not in state
    # the evidence and earlier results are preserved next to the draft
    assert [c.chunk_id for c in state["retrieved_context"]] == [REFUND_ID]
    assert state["triage_result"].category.value == "PAYMENT"
    assert state["tool_call_count"] == 1
    # exactly three LLM requests: triage, tool selection, drafting
    assert (len(model.calls), len(model.requests), len(model.draft_calls)) == (1, 1, 1)


def test_retrieved_context_from_state_reaches_the_drafting_prompt() -> None:
    graph, model, _ = make_graph([chunk("REF-001", "REFUND"), chunk("PAY-002", "PAYMENT")])

    run_drafting_workflow(ticket(), graph)

    prompt = model.draft_calls[0][1].content
    assert f'id="{REFUND_ID}"' in prompt and f'id="{PAY_ID}"' in prompt
    assert "Policy text for PAY-002." in prompt
    assert "I was charged twice." in prompt
    assert "category: PAYMENT" in prompt


# --- NO_RESULTS ------------------------------------------------------------------------------


def test_no_results_skips_drafting_without_calling_the_llm() -> None:
    graph, model, _ = make_graph([])

    state = run_drafting_workflow(ticket(), graph)  # not an error

    assert model.draft_calls == []
    assert state["retrieval_status"] is RetrievalStatus.NO_RESULTS
    assert state["draft_status"] is DraftStatus.NO_EVIDENCE
    assert "draft_response" not in state
    assert "workflow_error" not in state
    assert state["retrieved_context"] == []
    assert state["ticket"].ticket_id == "T-1"
    assert state["triage_result"].category.value == "PAYMENT"


# --- FAILED ----------------------------------------------------------------------------------


def test_failed_tool_skips_drafting_and_preserves_the_error() -> None:
    graph, model, _ = make_graph(RetrievalError("The knowledge base has not been built."))

    state = graph.invoke({"ticket": ticket()})

    assert model.draft_calls == []
    assert state["retrieval_status"] is RetrievalStatus.FAILED
    assert state["draft_status"] is DraftStatus.FAILED
    assert "draft_response" not in state
    assert "has not been built" in state["workflow_error"]
    with pytest.raises(WorkflowError, match="has not been built"):
        run_drafting_workflow(ticket(), graph)


def test_missing_tool_call_skips_drafting() -> None:
    graph, model, retriever = make_graph(tool_calls=[])

    state = graph.invoke({"ticket": ticket()})

    assert retriever.calls == 0 and model.draft_calls == []
    assert state["draft_status"] is DraftStatus.FAILED
    assert "draft_response" not in state


def test_triage_failure_skips_everything_after_it() -> None:
    graph, model, retriever = make_graph(triage=RuntimeError("provider down"))

    state = graph.invoke({"ticket": ticket()})

    assert state["draft_status"] is DraftStatus.FAILED
    assert "workflow_error" in state
    assert model.requests == [] and model.draft_calls == [] and retriever.calls == 0


# --- drafting failures -----------------------------------------------------------------------


def test_drafting_model_error_is_failed_and_creates_no_draft() -> None:
    class Boom(Exception):
        status_code = 500

    graph, model, _ = make_graph(draft=Boom("secret-key-123 and the ticket text"))

    state = graph.invoke({"ticket": ticket()})

    assert len(model.draft_calls) == 1  # one attempt, no automatic retry by the graph
    assert state["draft_status"] is DraftStatus.FAILED
    assert "draft_response" not in state
    assert "ModelError" in state["workflow_error"] and "500" in state["workflow_error"]
    assert "secret-key-123" not in state["workflow_error"]
    # the evidence survives the failure
    assert state["retrieval_status"] is RetrievalStatus.SUCCESS
    assert len(state["retrieved_context"]) == 1
    with pytest.raises(WorkflowError):
        run_drafting_workflow(ticket(), graph)


def test_fabricated_source_id_fails_the_workflow_without_a_draft() -> None:
    graph, _, _ = make_graph(draft={"response": "Hello", "source_ids": ["NOPE::chunk-001"]})

    state = graph.invoke({"ticket": ticket()})

    assert state["draft_status"] is DraftStatus.FAILED
    assert "draft_response" not in state
    assert "not in the retrieved evidence" in state["workflow_error"]


def test_malformed_draft_output_fails_the_workflow() -> None:
    graph, _, _ = make_graph(draft={"response": "Hello"})

    state = graph.invoke({"ticket": ticket()})

    assert state["draft_status"] is DraftStatus.FAILED
    assert "draft_response" not in state


# --- routing and the node itself -------------------------------------------------------------


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ({"retrieval_status": RetrievalStatus.SUCCESS, "retrieved_context": [chunk()]}, "draft"),
        ({"retrieval_status": RetrievalStatus.SUCCESS, "retrieved_context": []}, "end"),
        ({"retrieval_status": RetrievalStatus.NO_RESULTS, "retrieved_context": []}, "end"),
        ({"retrieval_status": RetrievalStatus.FAILED}, "end"),
        (
            {
                "retrieval_status": RetrievalStatus.SUCCESS,
                "retrieved_context": [chunk()],
                "workflow_error": "x",
            },
            "end",
        ),
        ({}, "end"),
    ],
)
def test_route_after_capture(state: dict[str, Any], expected: str) -> None:
    assert _route_after_capture(state) == (DRAFTING_AGENT_NODE if expected == "draft" else END)


def test_drafting_node_refuses_to_run_without_evidence() -> None:
    class ExplodingAgent:
        def draft(self, *args: object) -> None:
            raise AssertionError("the LLM must not be asked to draft without evidence")

    node = make_drafting_agent_node(ExplodingAgent())  # type: ignore[arg-type]
    base = {"ticket": ticket(), "triage_result": _triage()}

    for extra in (
        {"retrieval_status": RetrievalStatus.NO_RESULTS, "retrieved_context": []},
        {"retrieval_status": RetrievalStatus.FAILED},
        {"retrieval_status": RetrievalStatus.SUCCESS, "retrieved_context": []},
        {},
    ):
        update = node({**base, **extra})
        assert update["draft_status"] is DraftStatus.FAILED
        assert "draft_response" not in update


def _triage():
    from customer_support.schemas import TriageCategory, TriageResult

    return TriageResult(
        category=TriageCategory.PAYMENT,
        intent="x",
        confidence=0.5,
        reasoning="r",
        requires_human_review=False,
    )


# --- isolation -------------------------------------------------------------------------------


def test_consecutive_tickets_do_not_share_draft_state() -> None:
    graph, model, retriever = make_graph()
    first = run_drafting_workflow(ticket("T-1", "first"), graph)
    retriever.result = []
    second = run_drafting_workflow(ticket("T-2", "second"), graph)
    retriever.result = [chunk()]
    third = run_drafting_workflow(ticket("T-3", "third"), graph)

    assert first["draft_status"] is DraftStatus.GENERATED
    assert second["draft_status"] is DraftStatus.NO_EVIDENCE
    assert "draft_response" not in second and second["retrieved_context"] == []
    assert third["draft_status"] is DraftStatus.GENERATED
    assert third["draft_response"] is not first["draft_response"]
    assert [s["ticket"].ticket_id for s in (first, second, third)] == ["T-1", "T-2", "T-3"]
    assert len(model.draft_calls) == 2  # none for the NO_RESULTS ticket


def test_retrieval_loop_is_not_introduced() -> None:
    graph, _, retriever = make_graph()

    run_drafting_workflow(ticket(), graph)

    assert retriever.calls == 1
