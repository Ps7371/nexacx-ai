"""The service behind the API: a thin adapter over the existing workflow functions.

Every operation is one existing function:

=====================  =============================================================
submit a ticket        ``run_reviewed_workflow`` (reviewed graph + SQLite checkpointer)
read a ticket          ``graph.get_state`` and ``inspect_thread``
pending reviews        ``list_thread_ids`` and ``pending_review``
approve / reject       ``resume_reviewed_workflow`` on ``build_resume_graph``
=====================  =============================================================

Reading and deciding use the *resume graph*, whose agents refuse to run: those paths can never
create a chat model, need no API key and send nothing to an LLM. Only ``submit`` runs the agents,
and it builds the real graph lazily so the service starts (and ``/health`` answers) without a key.

The service holds no state of its own. Everything shown comes from the checkpoint database.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable
from typing import Any

from customer_support.api.models import (
    DraftView,
    FailedStage,
    RetrievalView,
    ReviewOutcome,
    ReviewView,
    TicketList,
    TicketSummary,
    TicketView,
    VerificationView,
    WorkflowStatus,
)
from customer_support.exceptions import CustomerSupportError, WorkflowError
from customer_support.graph.builder import (
    build_resume_graph,
    build_reviewed_graph,
    inspect_thread,
    pending_review,
    resume_reviewed_workflow,
    run_reviewed_workflow,
)
from customer_support.graph.checkpointing import ThreadState, list_thread_ids
from customer_support.knowledge.retriever import KnowledgeRetriever
from customer_support.logging_config import get_logger
from customer_support.schemas import (
    ApprovalDecision,
    DraftStatus,
    RetrievalStatus,
    TicketInput,
    TriageResult,
)
from customer_support.tools.knowledge_base import create_knowledge_base_tool

logger = get_logger(__name__)

PREVIEW_CHARS = 140
MAX_ERROR_CHARS = 500


class ThreadNotFoundError(CustomerSupportError):
    default_message = "No workflow with this thread id exists."


class ThreadConflictError(CustomerSupportError):
    """The request does not fit the thread's current state (reused id, nothing pending, ...)."""

    default_message = "The request conflicts with the current state of this thread."


_NOT_PENDING_TEXT = {
    "approved": "This review was already decided (APPROVED); it cannot be decided again.",
    "rejected": "This review was already decided (REJECTED); it cannot be decided again.",
    "completed_without_review": "This workflow finished without needing a human review.",
    "failed": "This workflow failed before reaching a review, so there is nothing to decide.",
}


def default_graph_factory(retriever: KnowledgeRetriever | None = None) -> Callable[[Any], Any]:
    """Return a function that builds the real reviewed graph for a checkpointer.

    One ``KnowledgeRetriever`` (and so one embedding model and one open index) is shared by every
    ticket in the process. The agents are the existing ones, created with the configured provider.
    """

    def factory(saver: Any) -> Any:
        tool = create_knowledge_base_tool(retriever)
        return build_reviewed_graph(tool=tool, checkpointer=saver)

    return factory


class SupportService:
    """Submit tickets, read their state and decide pending reviews."""

    def __init__(
        self,
        saver: Any,
        *,
        graph_factory: Callable[[Any], Any] | None = None,
        support_graph: Any | None = None,
    ) -> None:
        self._saver = saver
        self._read_graph = build_resume_graph(saver)
        self._graph_factory = (
            graph_factory if graph_factory is not None else default_graph_factory()
        )
        self._support_graph = support_graph
        self._build_lock = threading.Lock()

    # --- running agents (the only path that can reach an LLM) --------------------------------

    def _graph(self) -> Any:
        with self._build_lock:
            if self._support_graph is None:
                self._support_graph = self._graph_factory(self._saver)
            return self._support_graph

    def submit(self, ticket: TicketInput) -> TicketView:
        """Run ``ticket`` through the four agents; it may pause for human review.

        Raises:
            ThreadConflictError: the thread id was used before.
            ConfigurationError / ModelError: the agents cannot be created (no key); nothing ran.
            WorkflowError: the workflow failed before anything could be saved.
        """
        if inspect_thread(self._read_graph, ticket.thread_id).state is not ThreadState.NOT_FOUND:
            raise ThreadConflictError("This thread id has already been used. Use a new thread id.")
        graph = self._graph()
        failure: WorkflowError | None = None
        try:
            run_reviewed_workflow(ticket, graph)
        except WorkflowError as exc:
            # The failing node's state was checkpointed with its error: report it as a result.
            failure = exc
            logger.warning(
                "Workflow failed for ticket %s: %s", ticket.ticket_id, type(exc).__name__
            )
        view = self.get_ticket(ticket.thread_id)
        if view is None:
            raise failure if failure is not None else WorkflowError("The workflow saved no state.")
        return view

    # --- reading ------------------------------------------------------------------------------

    def get_ticket(self, thread_id: str) -> TicketView | None:
        values = self._values(thread_id)
        if not values:
            return None
        return build_ticket_view(values, inspect_thread(self._read_graph, thread_id).state)

    def list_tickets(self) -> TicketList:
        views = [
            v for tid in list_thread_ids(self._saver) if (v := self.get_ticket(tid)) is not None
        ]
        views.sort(key=lambda v: v.created_at, reverse=True)
        counts = Counter(v.workflow_status for v in views)
        return TicketList(
            total=len(views),
            counts=dict(counts),
            items=[summarize(v) for v in views],
        )

    def pending_reviews(self) -> list[ReviewView]:
        """Reviews waiting for a decision, oldest first."""
        found: list[tuple[Any, ReviewView]] = []
        for thread_id in list_thread_ids(self._saver):
            request = pending_review(self._read_graph, thread_id)
            if request is None:
                continue
            values = self._values(thread_id)
            ticket = _ticket(values)
            triage = values.get("triage_result")
            found.append(
                (
                    ticket.created_at,
                    ReviewView(
                        **request.model_dump(),
                        triage=_as_triage(triage),
                    ),
                )
            )
        found.sort(key=lambda pair: pair[0])
        return [review for _, review in found]

    # --- deciding (never runs an agent) ---------------------------------------------------------

    def decide(self, thread_id: str, decision: ApprovalDecision) -> TicketView:
        """Record an approve or reject on the pending review of ``thread_id`` and resume it."""
        status = inspect_thread(self._read_graph, thread_id)
        if status.state is ThreadState.NOT_FOUND:
            raise ThreadNotFoundError()
        if status.state is not ThreadState.PENDING:
            raise ThreadConflictError(_NOT_PENDING_TEXT[status.state.value])
        resume_reviewed_workflow(self._read_graph, thread_id, decision)
        view = self.get_ticket(thread_id)
        if view is None:  # pragma: no cover - the thread existed a moment ago
            raise ThreadNotFoundError()
        return view

    # --- helpers ------------------------------------------------------------------------------

    def _values(self, thread_id: str) -> dict[str, Any]:
        snapshot = self._read_graph.get_state({"configurable": {"thread_id": thread_id}})
        return dict(snapshot.values or {})


def _ticket(values: dict[str, Any]) -> TicketInput:
    raw = values["ticket"]
    return raw if isinstance(raw, TicketInput) else TicketInput.model_validate(raw)


def _as_triage(raw: Any) -> TriageResult | None:
    if raw is None:
        return None
    return raw if isinstance(raw, TriageResult) else TriageResult.model_validate(raw)


def workflow_status(state: ThreadState, values: dict[str, Any]) -> WorkflowStatus:
    """Map the persisted thread state to the API's workflow status."""
    if state is ThreadState.PENDING:
        return "pending_review"
    if state is ThreadState.APPROVED:
        return "approved"
    if state is ThreadState.REJECTED:
        return "rejected"
    if state is ThreadState.FAILED:
        return "failed"
    if values.get("draft_status") is DraftStatus.NO_EVIDENCE:
        return "no_evidence"
    return "completed"


def failed_stage(values: dict[str, Any], status: WorkflowStatus) -> FailedStage | None:
    """The first agent whose step failed, judged by what each agent actually produced.

    Agents run in order and each one needs the previous one's output, so the first missing output
    is the failure: no triage result means triage failed; triage but no successful search means
    retrieval failed; evidence but no draft means drafting failed; a draft but no completed
    verification means verification failed. ``None`` unless the workflow ``failed`` (or when the
    state shows nothing missing, rather than guessing).
    """
    if status != "failed":
        return None
    if values.get("triage_result") is None:
        return "triage"
    if values.get("retrieval_status") is not RetrievalStatus.SUCCESS:
        return "retrieval"
    if values.get("draft_response") is None:
        return "drafting"
    if values.get("verification_result") is None:
        return "verification"
    return None


def build_ticket_view(values: dict[str, Any], state: ThreadState) -> TicketView:
    """Reshape saved graph state for the wire. Only fields the state actually holds are set."""
    ticket = _ticket(values)

    retrieval = None
    if values.get("retrieval_status") is not None:
        retrieval = RetrievalView(
            status=values["retrieval_status"],
            query=values.get("retrieval_query"),
            chunks=list(values.get("retrieved_context") or []),
        )

    stage = failed_stage(values, workflow_status(state, values))

    # The graph sets draft_status=FAILED for any early error, so a FAILED draft only means
    # "drafting failed" when drafting was the stage that failed. Otherwise drafting never ran.
    draft = None
    if values.get("draft_status") is not None and not (
        values["draft_status"] is DraftStatus.FAILED and stage != "drafting"
    ):
        response = values.get("draft_response")
        draft = DraftView(
            status=values["draft_status"],
            response=response.response if response is not None else None,
            source_ids=list(response.source_ids) if response is not None else [],
        )

    verification = None
    result = values.get("verification_result")
    if result is not None and values.get("verification_status") is not None:
        verification = VerificationView(
            status=values["verification_status"],
            passed=result.passed,
            review_required=result.review_required,
            unsupported_claims=list(result.unsupported_claims),
            issues=list(result.issues),
            missing_information=list(result.missing_information),
            findings=list(result.findings),
        )

    review = None
    decision = values.get("approval_decision")
    if values.get("approval_status") is not None and decision is not None:
        review = ReviewOutcome(
            status=values["approval_status"],
            decision=decision.decision,
            reviewer_note=decision.reviewer_note,
        )

    error = values.get("workflow_error")
    return TicketView(
        ticket_id=ticket.ticket_id,
        thread_id=ticket.thread_id,
        created_at=ticket.created_at,
        customer_message=ticket.message,
        workflow_status=workflow_status(state, values),
        triage=_as_triage(values.get("triage_result")),
        retrieval=retrieval,
        draft=draft,
        verification=verification,
        review=review,
        error=str(error)[:MAX_ERROR_CHARS] if error else None,
        failed_stage=stage,
    )


def summarize(view: TicketView) -> TicketSummary:
    message = " ".join(view.customer_message.split())
    preview = message if len(message) <= PREVIEW_CHARS else message[: PREVIEW_CHARS - 1] + "…"
    return TicketSummary(
        ticket_id=view.ticket_id,
        thread_id=view.thread_id,
        created_at=view.created_at,
        workflow_status=view.workflow_status,
        category=view.triage.category.value if view.triage else None,
        verification_status=view.verification.status if view.verification else None,
        message_preview=preview,
    )
