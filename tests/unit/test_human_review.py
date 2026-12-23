"""Phase 4C: human review with LangGraph ``interrupt`` / ``Command(resume=...)``.

Everything is offline: scripted fake chat models, a stub retriever and an in-memory checkpointer.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from customer_support.agents.drafting import DraftingAgent
from customer_support.agents.retrieval import RetrievalAgent
from customer_support.agents.triage import TriageAgent
from customer_support.agents.verification import VerificationAgent
from customer_support.config import Settings
from customer_support.exceptions import RetrievalError, ReviewDecisionError, WorkflowError
from customer_support.graph.builder import (
    build_reviewed_graph,
    build_support_graph,
    build_verified_graph,
    pending_review,
    resume_reviewed_workflow,
    run_reviewed_workflow,
)
from customer_support.graph.review import REVIEW_NODE, parse_review_decision
from customer_support.schemas import (
    ApprovalDecision,
    ApprovalStatus,
    DecisionType,
    DraftStatus,
    RetrievalStatus,
    RetrievedChunk,
    TicketInput,
    VerificationStatus,
)
from customer_support.tools.knowledge_base import create_knowledge_base_tool
from fakes import FakeToolCallingModel, finding, triage_payload

CHUNK_ID = "REF-001::chunk-000"
QUOTE = "Policy text for REF-001."  # the whole text of the stub evidence chunk
REPLY = "Hello, we will review it and come back to you."


def chunk(policy_id: str = "REF-001") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{policy_id}::chunk-000",
        text=f"Policy text for {policy_id}.",
        source="refund_policy.md",
        relevance_score=0.8,
        metadata={"policy_id": policy_id, "category": "REFUND", "rank": 1},
    )


class CountingRetriever:
    def __init__(self, result: list[RetrievedChunk] | Exception) -> None:
        self.result = result
        self.calls = 0

    def retrieve(self, query: str, category: Any = None, top_k: int = 5):
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def ticket(thread: str = "th-1", ticket_id: str = "T-1", message: str = "I was charged twice."):
    return TicketInput(ticket_id=ticket_id, thread_id=thread, message=message)


FLAGGED = {
    "verdict": "NEEDS_REVIEW",
    "findings": [finding("unsupported_claim", "Refund guaranteed.", CHUNK_ID, QUOTE)],
}


def make_model(verify: Any = None, reply: str = REPLY, **fields: Any) -> FakeToolCallingModel:
    return FakeToolCallingModel(
        payload=triage_payload("PAYMENT"),
        draft_payload={"response": reply, "source_ids": [CHUNK_ID]},
        verify_payload=FLAGGED if verify is None else verify,
        **fields,
    )


def make_graph(
    model: FakeToolCallingModel | None = None,
    result: list[RetrievedChunk] | Exception | None = None,
    checkpointer: Any = None,
):
    retriever = CountingRetriever([chunk()] if result is None else result)
    tool = create_knowledge_base_tool(retriever)  # type: ignore[arg-type]
    model = model if model is not None else make_model()
    settings = Settings(_env_file=None, llm_provider="groq", groq_model="groq-test-model")
    graph = build_reviewed_graph(
        TriageAgent(model),
        RetrievalAgent(tool, model=model),
        tool,
        DraftingAgent(model, settings),
        VerificationAgent(model, settings),
        checkpointer=checkpointer,
    )
    return graph, model, retriever


APPROVE = {"decision": "approve", "reviewer_note": "Checked against policy."}
REJECT = {"decision": "reject", "reviewer_note": "Promises too much."}


def snapshot_next(graph: Any, thread: str) -> tuple[str, ...]:
    return tuple(graph.get_state({"configurable": {"thread_id": thread}}).next)


# --- bypass and pause ------------------------------------------------------------------------


def test_verified_response_bypasses_human_review() -> None:
    graph, _, _ = make_graph(make_model(verify={"verdict": "SUPPORTED"}))

    state = run_reviewed_workflow(ticket(), graph)

    assert state["verification_status"] is VerificationStatus.VERIFIED
    assert "__interrupt__" not in state
    assert "approval_status" not in state and "approval_decision" not in state
    assert pending_review(graph, "th-1") is None
    assert snapshot_next(graph, "th-1") == ()


def test_review_required_response_pauses_at_the_review_node() -> None:
    graph, _, _ = make_graph()

    state = run_reviewed_workflow(ticket(), graph)

    assert state["verification_status"] is VerificationStatus.REVIEW_REQUIRED
    assert state.get("__interrupt__")  # LangGraph reports the pending interrupt
    assert snapshot_next(graph, "th-1") == (REVIEW_NODE,)
    assert "approval_status" not in state  # nothing is approved while paused
    assert pending_review(graph, "th-1") is not None


def test_paused_state_preserves_draft_findings_and_evidence() -> None:
    graph, _, _ = make_graph()
    run_reviewed_workflow(ticket(), graph)

    request = pending_review(graph, "th-1")
    saved = graph.get_state({"configurable": {"thread_id": "th-1"}}).values

    assert request is not None
    assert request.draft_response == REPLY and request.draft_source_ids == [CHUNK_ID]
    assert request.unsupported_claims == ["Refund guaranteed."]
    [item] = request.findings
    assert item.evidence[0].chunk_id == CHUNK_ID and item.evidence[0].quote == QUOTE
    assert [e.chunk_id for e in request.evidence] == [CHUNK_ID]
    assert request.evidence[0].text == QUOTE and request.evidence[0].source == "refund_policy.md"
    assert request.allowed_decisions == ["approve", "reject"] and request.error is None
    # the saved state still holds the original objects
    assert saved["draft_response"].response == REPLY
    assert saved["verification_result"].review_required is True
    assert saved["retrieved_context"][0].chunk_id == CHUNK_ID
    json.dumps(request.model_dump(mode="json"))  # the interrupt value is plain JSON data


def test_a_review_request_is_never_logged(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("DEBUG")
    graph, _, _ = make_graph()
    run_reviewed_workflow(ticket(), graph)

    resume_reviewed_workflow(graph, "th-1", {**APPROVE, "reviewer_note": "private note"})

    assert REPLY not in caplog.text and "private note" not in caplog.text
    assert "I was charged twice." not in caplog.text


# --- approve / reject ------------------------------------------------------------------------


def test_explicit_approval_resumes_and_is_recorded() -> None:
    graph, _, _ = make_graph()
    run_reviewed_workflow(ticket(), graph)

    state = resume_reviewed_workflow(graph, "th-1", APPROVE)

    assert state["approval_status"] is ApprovalStatus.APPROVED
    assert state["approval_decision"] == ApprovalDecision(
        decision=DecisionType.APPROVE, reviewer_note="Checked against policy."
    )
    # the review never rewrites what verification said or what was drafted
    assert state["verification_status"] is VerificationStatus.REVIEW_REQUIRED
    assert state["draft_response"].response == REPLY
    assert state["verification_result"].unsupported_claims == ["Refund guaranteed."]
    assert "workflow_error" not in state and "__interrupt__" not in state
    assert pending_review(graph, "th-1") is None


def test_explicit_rejection_resumes_with_a_rejected_outcome() -> None:
    graph, _, _ = make_graph()
    run_reviewed_workflow(ticket(), graph)

    state = resume_reviewed_workflow(graph, "th-1", REJECT)

    assert state["approval_status"] is ApprovalStatus.REJECTED
    assert state["approval_status"] is not ApprovalStatus.APPROVED
    assert state["approval_decision"].decision is DecisionType.REJECT
    assert state["approval_decision"].reviewer_note == "Promises too much."
    assert state["draft_response"].response == REPLY  # kept for the record, never sent
    assert state["verification_status"] is VerificationStatus.REVIEW_REQUIRED


def test_an_approval_decision_object_is_accepted() -> None:
    graph, _, _ = make_graph()
    run_reviewed_workflow(ticket(), graph)

    state = resume_reviewed_workflow(graph, "th-1", ApprovalDecision(decision=DecisionType.APPROVE))

    assert state["approval_status"] is ApprovalStatus.APPROVED


def test_a_finished_review_cannot_be_decided_again() -> None:
    graph, _, _ = make_graph()
    run_reviewed_workflow(ticket(), graph)
    resume_reviewed_workflow(graph, "th-1", REJECT)

    with pytest.raises(WorkflowError, match="No review is waiting"):
        resume_reviewed_workflow(graph, "th-1", APPROVE)

    saved = graph.get_state({"configurable": {"thread_id": "th-1"}}).values
    assert saved["approval_status"] is ApprovalStatus.REJECTED  # not flipped


# --- invalid decisions -----------------------------------------------------------------------

INVALID = [
    None,
    "approve",
    "yes",
    5,
    True,
    [],
    {},
    {"reviewer_note": "no decision field"},
    {"decision": None},
    {"decision": ""},
    {"decision": "maybe"},
    {"decision": "APPROVE"},
    {"decision": "approved"},
    {"decision": True},
    {"decision": ["approve"]},
    {"decision": "approve", "edited_response": "text"},
    {"decision": "approve", "unexpected": 1},
    {"decision": "edit", "edited_response": "A different reply."},
    {"decision": "approve", "reviewer_note": "x" * 1001},
]


@pytest.mark.parametrize("bad", INVALID)
def test_an_invalid_decision_is_refused_and_the_review_stays_pending(bad: Any) -> None:
    graph, _, _ = make_graph()
    run_reviewed_workflow(ticket(), graph)

    with pytest.raises(ReviewDecisionError):
        resume_reviewed_workflow(graph, "th-1", bad)

    assert snapshot_next(graph, "th-1") == (REVIEW_NODE,)
    saved = graph.get_state({"configurable": {"thread_id": "th-1"}}).values
    assert "approval_status" not in saved and "approval_decision" not in saved
    # a valid decision still works afterwards
    assert resume_reviewed_workflow(graph, "th-1", APPROVE)["approval_status"] is (
        ApprovalStatus.APPROVED
    )


@pytest.mark.parametrize("bad", [{}, {"decision": "maybe"}, "approve", {"decision": "edit"}, 5])
def test_the_graph_itself_never_reads_a_bad_resume_value_as_approval(bad: Any) -> None:
    """Even if a caller bypasses the helper and resumes the graph directly."""
    graph, _, _ = make_graph()
    run_reviewed_workflow(ticket(), graph)
    config = {"configurable": {"thread_id": "th-1"}}

    state = graph.invoke(Command(resume=bad), config)

    assert "approval_status" not in state  # not approved, not rejected
    assert snapshot_next(graph, "th-1") == (REVIEW_NODE,)  # still waiting
    request = pending_review(graph, "th-1")
    assert request is not None
    if bad != {}:  # LangGraph treats an empty dict as "no resume map" and does not re-run the node
        assert request.error  # the reviewer is told why it was refused

    # several bad answers in a row, then a good one
    graph.invoke(Command(resume={"decision": "nope"}), config)
    final = graph.invoke(Command(resume=REJECT), config)
    assert final["approval_status"] is ApprovalStatus.REJECTED


def test_resuming_the_graph_with_none_fails_loudly_and_approves_nothing() -> None:
    """LangGraph itself rejects ``Command(resume=None)``; it must never end as an approval."""
    graph, _, _ = make_graph()
    run_reviewed_workflow(ticket(), graph)
    config = {"configurable": {"thread_id": "th-1"}}

    with pytest.raises(Exception):  # noqa: B017 - the library error type is not ours
        graph.invoke(Command(resume=None), config)

    assert snapshot_next(graph, "th-1") == (REVIEW_NODE,)
    assert "approval_status" not in graph.get_state(config).values


def test_error_messages_do_not_echo_the_submitted_value() -> None:
    with pytest.raises(ReviewDecisionError) as info:
        parse_review_decision({"decision": "SECRET-VALUE-123"})

    assert "SECRET-VALUE-123" not in str(info.value)


def test_parse_review_decision_accepts_only_approve_or_reject() -> None:
    assert parse_review_decision({"decision": "approve"}).decision is DecisionType.APPROVE
    assert parse_review_decision({"decision": "reject"}).decision is DecisionType.REJECT
    with pytest.raises(ReviewDecisionError, match="editing is not available"):
        parse_review_decision(ApprovalDecision(decision=DecisionType.EDIT, edited_response="x"))


# --- thread ids ------------------------------------------------------------------------------


@pytest.mark.parametrize("thread", ["", "   ", None])
def test_a_missing_thread_id_is_refused_before_anything_runs(thread: Any) -> None:
    graph, model, retriever = make_graph()
    no_thread = TicketInput.model_construct(
        ticket_id="T-1", thread_id=thread, message="I was charged twice."
    )

    with pytest.raises(WorkflowError, match="thread id is required"):
        run_reviewed_workflow(no_thread, graph)
    with pytest.raises(WorkflowError, match="thread id is required"):
        resume_reviewed_workflow(graph, thread, APPROVE)
    with pytest.raises(WorkflowError, match="thread id is required"):
        pending_review(graph, thread)

    assert model.calls == [] and retriever.calls == 0


def test_resuming_an_unknown_thread_is_refused_and_changes_nothing() -> None:
    graph, model, _ = make_graph()
    run_reviewed_workflow(ticket("th-1"), graph)
    calls = len(model.verify_calls)

    with pytest.raises(WorkflowError, match="No review is waiting"):
        resume_reviewed_workflow(graph, "th-unknown", APPROVE)

    assert snapshot_next(graph, "th-1") == (REVIEW_NODE,)  # th-1 untouched
    assert len(model.verify_calls) == calls


def test_resume_uses_the_thread_it_names() -> None:
    graph, _, _ = make_graph()
    run_reviewed_workflow(ticket("th-A", "T-A", "Message A."), graph)
    run_reviewed_workflow(ticket("th-B", "T-B", "Message B."), graph)

    state_b = resume_reviewed_workflow(graph, "th-B", REJECT)

    assert state_b["ticket"].ticket_id == "T-B"
    assert state_b["approval_status"] is ApprovalStatus.REJECTED
    assert snapshot_next(graph, "th-A") == (REVIEW_NODE,)  # A is still waiting
    assert snapshot_next(graph, "th-B") == ()
    request_a = pending_review(graph, "th-A")
    assert request_a is not None and request_a.ticket_id == "T-A"


def test_separate_threads_do_not_mix_state() -> None:
    graph, _, _ = make_graph()
    run_reviewed_workflow(ticket("th-A", "T-A", "Message A."), graph)
    run_reviewed_workflow(ticket("th-B", "T-B", "Message B."), graph)

    state_a = resume_reviewed_workflow(graph, "th-A", APPROVE)
    state_b = resume_reviewed_workflow(graph, "th-B", REJECT)

    assert state_a["ticket"].message == "Message A." and state_b["ticket"].message == "Message B."
    assert state_a["approval_status"] is ApprovalStatus.APPROVED
    assert state_b["approval_status"] is ApprovalStatus.REJECTED
    assert state_a["approval_decision"].reviewer_note == "Checked against policy."
    assert state_b["approval_decision"].reviewer_note == "Promises too much."


def test_a_thread_waiting_for_review_cannot_be_started_again() -> None:
    graph, model, _ = make_graph()
    run_reviewed_workflow(ticket(), graph)
    calls = len(model.calls)

    with pytest.raises(WorkflowError, match="already has a review waiting"):
        run_reviewed_workflow(ticket(message="A different message."), graph)

    assert len(model.calls) == calls


def test_a_graph_without_a_checkpointer_cannot_be_used_for_review() -> None:
    model = make_model()
    tool = create_knowledge_base_tool(CountingRetriever([chunk()]))  # type: ignore[arg-type]
    settings = Settings(_env_file=None, llm_provider="groq", groq_model="m")
    plain = build_verified_graph(
        TriageAgent(model),
        RetrievalAgent(tool, model=model),
        tool,
        DraftingAgent(model, settings),
        VerificationAgent(model, settings),
    )

    with pytest.raises(WorkflowError, match="checkpointer"):
        run_reviewed_workflow(ticket(), plain)


def test_a_checkpointer_can_be_injected() -> None:
    saver = InMemorySaver()
    graph, _, _ = make_graph(checkpointer=saver)

    run_reviewed_workflow(ticket("th-9"), graph)

    assert saver.get_tuple({"configurable": {"thread_id": "th-9"}}) is not None
    assert saver.get_tuple({"configurable": {"thread_id": "th-other"}}) is None


# --- no re-execution on resume ---------------------------------------------------------------


def test_resuming_does_not_rerun_earlier_agents_or_the_search() -> None:
    graph, model, retriever = make_graph()
    run_reviewed_workflow(ticket(), graph)
    before = (
        len(model.calls),
        len(model.requests),
        len(model.draft_calls),
        len(model.verify_calls),
        retriever.calls,
    )

    resume_reviewed_workflow(graph, "th-1", APPROVE)

    after = (
        len(model.calls),
        len(model.requests),
        len(model.draft_calls),
        len(model.verify_calls),
        retriever.calls,
    )
    assert before == (1, 1, 1, 1, 1)
    assert after == before  # triage, tool selection, search, drafting, verification: once each


def test_retries_after_invalid_decisions_do_not_rerun_agents_either() -> None:
    graph, model, retriever = make_graph()
    run_reviewed_workflow(ticket(), graph)
    config = {"configurable": {"thread_id": "th-1"}}

    graph.invoke(Command(resume={"decision": "maybe"}), config)
    graph.invoke(Command(resume={}), config)
    graph.invoke(Command(resume=APPROVE), config)

    assert (len(model.calls), len(model.draft_calls), len(model.verify_calls), retriever.calls) == (
        1,
        1,
        1,
        1,
    )


# --- existing paths remain unchanged ---------------------------------------------------------


def test_no_results_still_ends_without_drafting_verification_or_review() -> None:
    graph, model, _ = make_graph(result=[])

    state = run_reviewed_workflow(ticket(), graph)

    assert state["draft_status"] is DraftStatus.NO_EVIDENCE
    assert state["retrieval_status"] is RetrievalStatus.NO_RESULTS
    assert model.draft_calls == [] and model.verify_calls == []
    assert "verification_status" not in state and "approval_status" not in state
    assert pending_review(graph, "th-1") is None


def test_retrieval_failure_still_raises_and_never_reaches_review() -> None:
    graph, model, _ = make_graph(result=RetrievalError("index missing"))

    with pytest.raises(WorkflowError, match=r"RetrievalError|Knowledge-base search failed"):
        run_reviewed_workflow(ticket(), graph)

    assert model.draft_calls == [] and model.verify_calls == []
    assert pending_review(graph, "th-1") is None


def test_drafting_failure_still_raises_and_never_reaches_review() -> None:
    class Boom(Exception):
        status_code = 500

    model = make_model()
    model.draft_payload = Boom("provider down")
    graph, _, _ = make_graph(model)

    with pytest.raises(WorkflowError, match="ModelError"):
        run_reviewed_workflow(ticket(), graph)

    assert model.verify_calls == []
    assert pending_review(graph, "th-1") is None


def test_verification_failure_still_raises_and_is_not_sent_to_review() -> None:
    graph, _, _ = make_graph(make_model(verify=RuntimeError("verifier down")))

    with pytest.raises(WorkflowError, match="ModelError"):
        run_reviewed_workflow(ticket(), graph)

    assert snapshot_next(graph, "th-1") == ()  # FAILED is a failure, not a review
    saved = graph.get_state({"configurable": {"thread_id": "th-1"}}).values
    assert saved["verification_status"] is VerificationStatus.FAILED
    assert "approval_status" not in saved


def test_evidence_validation_failure_cannot_bypass_human_review() -> None:
    # the model says SUPPORTED but its only finding cites evidence that does not exist
    verify = {
        "verdict": "SUPPORTED",
        "findings": [finding("contradiction", "Wrong timing.", "MADE-UP::chunk-9", QUOTE)],
    }
    graph, _, _ = make_graph(make_model(verify=verify))

    state = run_reviewed_workflow(ticket(), graph)

    assert state["verification_status"] is VerificationStatus.REVIEW_REQUIRED
    assert snapshot_next(graph, "th-1") == (REVIEW_NODE,)
    request = pending_review(graph, "th-1")
    assert request is not None
    assert request.issues[0].startswith("Evidence validation failed")
    assert request.findings == []  # the unusable finding is not presented as established


def test_an_invented_figure_cannot_bypass_human_review() -> None:
    graph, _, _ = make_graph(
        make_model(verify={"verdict": "SUPPORTED"}, reply="Your refund arrives in 24 hours.")
    )

    run_reviewed_workflow(ticket(), graph)

    assert snapshot_next(graph, "th-1") == (REVIEW_NODE,)


# --- graph structure and compatibility -------------------------------------------------------


def test_the_plain_verified_graph_has_no_review_node() -> None:
    graph, model, _ = make_graph()
    plain = build_support_graph(
        TriageAgent(model),
        RetrievalAgent(create_knowledge_base_tool(CountingRetriever([chunk()])), model=model),  # type: ignore[arg-type]
        create_knowledge_base_tool(CountingRetriever([chunk()])),  # type: ignore[arg-type]
        DraftingAgent(model, Settings(_env_file=None, llm_provider="groq", groq_model="m")),
        VerificationAgent(model, Settings(_env_file=None, llm_provider="groq", groq_model="m")),
    )

    assert REVIEW_NODE in set(graph.get_graph().nodes)
    assert REVIEW_NODE not in set(plain.get_graph().nodes)
    state = plain.invoke({"ticket": ticket()})  # no checkpointer, no pause (Phase 4B behaviour)
    assert state["verification_status"] is VerificationStatus.REVIEW_REQUIRED
    assert "approval_status" not in state


def test_human_review_needs_a_verification_agent() -> None:
    with pytest.raises(WorkflowError, match="requires a verification agent"):
        build_support_graph(human_review=True)
