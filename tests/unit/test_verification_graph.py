"""Phase 4B graph: drafting_agent -> (conditional) -> verification_agent -> END."""

from __future__ import annotations

from typing import Any

import pytest
from langgraph.graph import END

from customer_support.agents.drafting import DraftingAgent
from customer_support.agents.retrieval import RetrievalAgent
from customer_support.agents.triage import TriageAgent
from customer_support.agents.verification import VerificationAgent
from customer_support.config import Settings
from customer_support.exceptions import RetrievalError, WorkflowError
from customer_support.graph.builder import (
    DRAFTING_AGENT_NODE,
    VERIFICATION_AGENT_NODE,
    _route_after_drafting,
    build_drafting_graph,
    build_support_graph,
    build_verified_graph,
    make_verification_agent_node,
    run_drafting_workflow,
    run_verified_workflow,
)
from customer_support.schemas import (
    DraftResponse,
    DraftStatus,
    RetrievalStatus,
    RetrievedChunk,
    TicketInput,
    VerificationResult,
    VerificationStatus,
)
from customer_support.tools.knowledge_base import create_knowledge_base_tool
from fakes import FakeToolCallingModel, finding, triage_payload

REFUND_ID = "REF-001::chunk-000"
REPLY = "Hello, we will review it and come back to you."
QUOTE = "Policy text for REF-001."  # the whole text of the stub evidence chunk


def review_payload(*findings: dict[str, Any]) -> dict[str, Any]:
    return {"verdict": "NEEDS_REVIEW", "findings": list(findings)}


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

    def retrieve(self, query: str, category: Any = None, top_k: int = 5):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def ticket(ticket_id: str = "T-1", message: str = "I was charged twice.") -> TicketInput:
    return TicketInput(ticket_id=ticket_id, thread_id=f"th-{ticket_id}", message=message)


def make_model(**fields: Any) -> FakeToolCallingModel:
    fields.setdefault("payload", triage_payload("PAYMENT"))
    fields.setdefault("draft_payload", {"response": REPLY, "source_ids": [REFUND_ID]})
    fields.setdefault("verify_payload", {"verdict": "SUPPORTED"})
    return FakeToolCallingModel(**fields)


def make_graph(
    result: list[RetrievedChunk] | Exception | None = None,
    model: FakeToolCallingModel | None = None,
):
    retriever = StubRetriever([chunk()] if result is None else result)
    tool = create_knowledge_base_tool(retriever)  # type: ignore[arg-type]
    model = model if model is not None else make_model()
    settings = Settings(_env_file=None, llm_provider="groq", groq_model="groq-test-model")
    graph = build_verified_graph(
        TriageAgent(model),
        RetrievalAgent(tool, model=model),
        tool,
        DraftingAgent(model, settings),
        VerificationAgent(model, settings),
    )
    return graph, model, retriever


# --- structure -------------------------------------------------------------------------------


def test_verified_graph_has_the_verification_node_after_drafting() -> None:
    graph, _, _ = make_graph()

    nodes = set(graph.get_graph().nodes)
    assert {DRAFTING_AGENT_NODE, VERIFICATION_AGENT_NODE} <= nodes


def test_phase_4a_graph_without_a_verification_agent_is_unchanged() -> None:
    model = make_model()
    tool = create_knowledge_base_tool(StubRetriever([chunk()]))  # type: ignore[arg-type]
    settings = Settings(_env_file=None, llm_provider="groq", groq_model="m")
    graph = build_drafting_graph(
        TriageAgent(model),
        RetrievalAgent(tool, model=model),
        tool,
        DraftingAgent(model, settings),
    )

    state = run_drafting_workflow(ticket(), graph)

    assert VERIFICATION_AGENT_NODE not in set(graph.get_graph().nodes)
    assert state["draft_status"] is DraftStatus.GENERATED
    assert "verification_status" not in state and "verification_result" not in state
    assert model.verify_calls == []


def test_a_verification_agent_requires_a_drafting_agent() -> None:
    model = make_model()

    with pytest.raises(WorkflowError, match="requires a drafting agent"):
        build_support_graph(verification_agent=VerificationAgent(model, Settings(_env_file=None)))


# --- verification outcomes -------------------------------------------------------------------


def test_successful_drafting_is_followed_by_verification() -> None:
    graph, model, _ = make_graph()

    state = run_verified_workflow(ticket(), graph)

    assert state["draft_status"] is DraftStatus.GENERATED
    assert isinstance(state["verification_result"], VerificationResult)
    # four LLM requests in order: triage, tool selection, drafting, verification
    assert (len(model.calls), len(model.requests), len(model.draft_calls)) == (1, 1, 1)
    assert len(model.verify_calls) == 1
    # the verifier was given the draft and the retrieved evidence from state
    prompt = model.verify_calls[0][1].content
    assert REPLY in prompt and f'id="{REFUND_ID}"' in prompt


def test_verified_draft_is_marked_verified_without_review() -> None:
    graph, _, _ = make_graph()

    state = run_verified_workflow(ticket(), graph)

    assert state["verification_status"] is VerificationStatus.VERIFIED
    result = state["verification_result"]
    assert result.passed is True and result.review_required is False
    assert "workflow_error" not in state
    assert result.verification_metadata["provider"] == "groq"


def test_unsupported_claim_requires_review_and_is_not_an_error() -> None:
    model = make_model(
        verify_payload=review_payload(
            finding("unsupported_claim", "Refund guaranteed.", REFUND_ID, QUOTE)
        )
    )
    graph, _, _ = make_graph(model=model)

    state = run_verified_workflow(ticket(), graph)  # does not raise

    assert state["verification_status"] is VerificationStatus.REVIEW_REQUIRED
    result = state["verification_result"]
    assert result.passed is False and result.review_required is True
    assert result.unsupported_claims == ["Refund guaranteed."]
    assert "workflow_error" not in state


def test_missing_qualification_requires_review_and_keeps_the_original_draft() -> None:
    model = make_model(
        verify_payload=review_payload(
            finding(
                "missing_qualification",
                "Only after the duplicate is confirmed.",
                REFUND_ID,
                QUOTE,
            )
        )
    )
    graph, _, _ = make_graph(model=model)

    state = run_verified_workflow(ticket(), graph)

    assert state["verification_status"] is VerificationStatus.REVIEW_REQUIRED
    assert state["verification_result"].issues == [
        "Missing qualification: Only after the duplicate is confirmed."
    ]
    assert state["draft_response"].response == REPLY  # not rewritten


def test_invented_figure_forces_review_even_when_the_model_approves() -> None:
    model = make_model(
        draft_payload={
            "response": "Your refund arrives within 24 hours.",
            "source_ids": [REFUND_ID],
        }
    )
    graph, _, _ = make_graph(model=model)

    state = run_verified_workflow(ticket(), graph)

    assert state["verification_status"] is VerificationStatus.REVIEW_REQUIRED
    assert "'24'" in state["verification_result"].unsupported_claims[0]


# --- verification failure --------------------------------------------------------------------


def test_verification_failure_is_failed_never_verified_and_keeps_draft_and_evidence() -> None:
    class Boom(Exception):
        status_code = 500

    model = make_model(verify_payload=Boom("secret-key-123 and the reply text"))
    graph, _, _ = make_graph(model=model)

    state = graph.invoke({"ticket": ticket()})

    assert state["verification_status"] is VerificationStatus.FAILED
    assert "verification_result" not in state
    assert "ModelError" in state["workflow_error"] and "500" in state["workflow_error"]
    assert "secret-key-123" not in state["workflow_error"]
    assert state["draft_status"] is DraftStatus.GENERATED
    assert state["draft_response"].response == REPLY
    assert [c.chunk_id for c in state["retrieved_context"]] == [REFUND_ID]
    assert len(model.verify_calls) == 1  # no automatic retry by the graph
    with pytest.raises(WorkflowError, match="ModelError"):
        run_verified_workflow(ticket(), graph)


@pytest.mark.parametrize("payload", [None, {"verdict": "MAYBE"}, {}])
def test_malformed_verifier_output_is_failed(payload: Any) -> None:
    graph, _, _ = make_graph(model=make_model(verify_payload=payload))

    state = graph.invoke({"ticket": ticket()})

    assert state["verification_status"] is VerificationStatus.FAILED
    assert "verification_result" not in state


# --- verification never runs without a draft -------------------------------------------------


def test_no_results_bypasses_verification() -> None:
    graph, model, _ = make_graph([])

    state = run_verified_workflow(ticket(), graph)  # not an error

    assert model.verify_calls == [] and model.draft_calls == []
    assert state["draft_status"] is DraftStatus.NO_EVIDENCE
    assert state["retrieval_status"] is RetrievalStatus.NO_RESULTS
    assert "verification_status" not in state and "verification_result" not in state


def test_retrieval_failure_bypasses_verification() -> None:
    graph, model, _ = make_graph(RetrievalError("The knowledge base has not been built."))

    state = graph.invoke({"ticket": ticket()})

    assert model.verify_calls == [] and model.draft_calls == []
    assert state["draft_status"] is DraftStatus.FAILED
    assert "has not been built" in state["workflow_error"]
    assert "verification_status" not in state


def test_drafting_failure_bypasses_verification() -> None:
    model = make_model(draft_payload={"response": "Hi", "source_ids": ["NOPE::chunk-001"]})
    graph, _, _ = make_graph(model=model)

    state = graph.invoke({"ticket": ticket()})

    assert len(model.draft_calls) == 1 and model.verify_calls == []
    assert state["draft_status"] is DraftStatus.FAILED
    assert "draft_response" not in state
    assert "verification_status" not in state and "verification_result" not in state


def test_triage_failure_bypasses_verification() -> None:
    model = make_model(payload=RuntimeError("provider down"))
    graph, _, _ = make_graph(model=model)

    state = graph.invoke({"ticket": ticket()})

    assert model.verify_calls == [] and "verification_status" not in state
    assert state["draft_status"] is DraftStatus.FAILED


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        (
            {"draft_status": DraftStatus.GENERATED, "draft_response": DraftResponse(response="x")},
            VERIFICATION_AGENT_NODE,
        ),
        ({"draft_status": DraftStatus.GENERATED}, END),
        ({"draft_status": DraftStatus.NO_EVIDENCE}, END),
        ({"draft_status": DraftStatus.FAILED}, END),
        (
            {
                "draft_status": DraftStatus.GENERATED,
                "draft_response": DraftResponse(response="x"),
                "workflow_error": "boom",
            },
            END,
        ),
        ({}, END),
    ],
)
def test_route_after_drafting(state: dict[str, Any], expected: str) -> None:
    assert _route_after_drafting(state) == expected


def test_verification_node_refuses_to_run_without_a_draft_or_evidence() -> None:
    class ExplodingAgent:
        def verify(self, *args: object) -> None:
            raise AssertionError("the LLM must not be asked to verify without a draft")

    node = make_verification_agent_node(ExplodingAgent())  # type: ignore[arg-type]
    base = {"ticket": ticket()}

    for extra in (
        {},
        {"draft_response": DraftResponse(response="x")},
        {"retrieved_context": [chunk()]},
    ):
        update = node({**base, **extra})
        assert update["verification_status"] is VerificationStatus.FAILED
        assert "verification_result" not in update


# --- the draft and the evidence are untouched ------------------------------------------------


def test_verification_does_not_change_the_draft_or_the_evidence() -> None:
    with_verifier, _, retriever = make_graph(
        model=make_model(
            verify_payload=review_payload(finding("unsupported_claim", "x", REFUND_ID, QUOTE))
        )
    )
    drafting_only = build_drafting_graph(
        TriageAgent(make_model()),
        RetrievalAgent(create_knowledge_base_tool(retriever), model=make_model()),  # type: ignore[arg-type]
        create_knowledge_base_tool(retriever),  # type: ignore[arg-type]
        DraftingAgent(make_model(), Settings(_env_file=None, llm_provider="groq", groq_model="m")),
    )

    verified = run_verified_workflow(ticket(), with_verifier)
    baseline = run_drafting_workflow(ticket(), drafting_only)

    for field in ("response", "source_ids"):
        assert getattr(verified["draft_response"], field) == getattr(
            baseline["draft_response"], field
        )
    assert verified["retrieved_context"] == baseline["retrieved_context"]
    assert verified["retrieval_query"] == baseline["retrieval_query"]
    assert verified["triage_result"] == baseline["triage_result"]


# --- isolation -------------------------------------------------------------------------------


def test_consecutive_tickets_do_not_share_verification_state() -> None:
    model = make_model()
    graph, _, retriever = make_graph(model=model)

    first = run_verified_workflow(ticket("T-1", "first"), graph)
    model.verify_payload = review_payload(finding("unsupported_claim", "x", REFUND_ID, QUOTE))
    second = run_verified_workflow(ticket("T-2", "second"), graph)
    retriever.result = []
    third = run_verified_workflow(ticket("T-3", "third"), graph)

    assert first["verification_status"] is VerificationStatus.VERIFIED
    assert second["verification_status"] is VerificationStatus.REVIEW_REQUIRED
    assert third["draft_status"] is DraftStatus.NO_EVIDENCE
    assert "verification_result" not in third and "verification_status" not in third
    assert first["verification_result"] is not second["verification_result"]
    assert len(model.verify_calls) == 2  # none for the NO_RESULTS ticket
