"""LangGraph construction for the support workflow.

Two graphs live here:

* ``build_graph`` / ``build_triage_graph`` - the Phase 2 graph ``START -> triage -> END``.
* ``build_support_graph`` - Phase 3C: triage, then Agent 2 requests ``search_knowledge_base``,
  LangGraph's ``ToolNode`` runs it, and a capture node validates the ``ToolMessage``.
  Given a ``drafting_agent`` (``build_drafting_graph``, Phase 4A) a conditional edge then runs
  Agent 3 only when evidence exists.

Later phases add nodes and edges here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command
from pydantic import ValidationError

from customer_support.agents.drafting import DraftingAgent
from customer_support.agents.retrieval import RetrievalAgent
from customer_support.agents.triage import TriageAgent
from customer_support.agents.verification import VerificationAgent
from customer_support.exceptions import (
    CustomerSupportError,
    InvalidTicketError,
    WorkflowError,
)
from customer_support.graph.checkpointing import (
    ThreadState,
    ThreadStatus,
    create_checkpoint_serde,
)
from customer_support.graph.review import (
    REVIEW_NODE,
    make_human_review_node,
    parse_review_decision,
    route_after_verification,
)
from customer_support.graph.state import SupportState
from customer_support.logging_config import get_logger
from customer_support.schemas import (
    ApprovalDecision,
    DraftStatus,
    HumanReviewRequest,
    RetrievalStatus,
    TicketInput,
    TriageResult,
    VerificationStatus,
)
from customer_support.tools.knowledge_base import (
    TOOL_NAME,
    create_knowledge_base_tool,
    handle_tool_error,
    parse_search_result,
)

if TYPE_CHECKING:
    from langchain_core.tools import BaseTool

logger = get_logger(__name__)

TRIAGE_NODE = "triage"


def make_triage_node(agent: TriageAgent):
    """Create the ``triage`` node bound to ``agent``."""

    def triage_node(state: SupportState) -> dict[str, Any]:
        try:
            ticket = _require_ticket(state)
            return {"triage_result": agent.triage(ticket)}
        except CustomerSupportError as exc:
            # Expected failure: record it; no triage_result is fabricated.
            logger.warning("Triage node failed: %s", type(exc).__name__)
            return {"workflow_error": f"{type(exc).__name__}: {exc}"}

    return triage_node


def _require_ticket(state: SupportState) -> TicketInput:
    raw = state.get("ticket")
    if raw is None:
        raise WorkflowError("The workflow state has no 'ticket'.")
    if isinstance(raw, TicketInput):
        return raw
    try:
        return TicketInput.model_validate(raw)
    except ValidationError as exc:
        fields = ", ".join(sorted({".".join(map(str, e["loc"])) for e in exc.errors()}))
        raise InvalidTicketError(
            f"The ticket in the workflow state is invalid ({fields})."
        ) from exc


def build_graph(agent: TriageAgent | None = None):
    """Build and compile the support graph.

    Args:
        agent: Triage agent to use. Defaults to ``TriageAgent()``, which creates the
            configured provider's chat model (no network request is made).
    """
    agent = agent if agent is not None else TriageAgent()

    graph = StateGraph(SupportState)
    graph.add_node(TRIAGE_NODE, make_triage_node(agent))
    graph.add_edge(START, TRIAGE_NODE)
    graph.add_edge(TRIAGE_NODE, END)
    return graph.compile()


build_triage_graph = build_graph  # explicit name for the triage-only graph


def run_triage(ticket: TicketInput, graph: Any | None = None) -> TriageResult:
    """Run ``ticket`` through the graph and return its triage result.

    Raises:
        WorkflowError: the workflow recorded a failure or produced no result.
    """
    graph = graph if graph is not None else build_graph()
    state: SupportState = graph.invoke({"ticket": ticket})
    if error := state.get("workflow_error"):
        raise WorkflowError(error)
    result = state.get("triage_result")
    if result is None:
        raise WorkflowError("The workflow finished without a triage result.")
    return result


# --------------------------------------------------------------------------------------------
# Phase 3C: triage -> retrieval agent -> ToolNode -> capture
# --------------------------------------------------------------------------------------------

RETRIEVAL_AGENT_NODE = "retrieval_agent"
TOOLS_NODE = "tools"
CAPTURE_NODE = "retrieval_capture"
RETRIEVAL_MESSAGES_KEY = "retrieval_messages"


def make_retrieval_agent_node(agent: RetrievalAgent):
    """Create the node in which Agent 2 requests the search (the tool is not run here)."""

    def retrieval_agent_node(state: SupportState) -> dict[str, Any]:
        try:
            ticket = _require_ticket(state)
            triage = state.get("triage_result")
            if triage is None:
                raise WorkflowError("The workflow state has no 'triage_result'.")
            message = agent.request_search(ticket, triage)
            query = message.tool_calls[0]["args"]["query"].strip()
            return {"retrieval_messages": [message], "retrieval_query": query}
        except CustomerSupportError as exc:
            logger.warning("Retrieval agent failed: %s", type(exc).__name__)
            return {
                "workflow_error": f"{type(exc).__name__}: {exc}",
                "retrieval_status": RetrievalStatus.FAILED,
                "tool_call_count": 0,
            }

    return retrieval_agent_node


def _last_tool_request(state: SupportState) -> AIMessage | None:
    for message in reversed(state.get(RETRIEVAL_MESSAGES_KEY) or []):
        if isinstance(message, AIMessage):
            return message
    return None


def make_capture_node():
    """Create the node that validates the ToolMessage and stores the retrieved evidence."""

    def capture_node(state: SupportState) -> dict[str, Any]:
        failed: dict[str, Any] = {"retrieval_status": RetrievalStatus.FAILED}
        request = _last_tool_request(state)
        if request is None or not request.tool_calls:
            return {
                **failed,
                "tool_call_count": 0,
                "workflow_error": "WorkflowError: The model made no knowledge-base tool call.",
            }
        call = request.tool_calls[0]
        results = [
            m
            for m in state.get(RETRIEVAL_MESSAGES_KEY) or []
            if isinstance(m, ToolMessage) and m.tool_call_id == call["id"]
        ]
        count = len(results)
        if count == 0:
            return {
                **failed,
                "tool_call_count": 0,
                "workflow_error": "WorkflowError: The search tool produced no result message.",
            }
        if count > 1:
            return {
                **failed,
                "tool_call_count": count,
                "workflow_error": "WorkflowError: The search tool ran more than once.",
            }
        result = results[0]
        if result.name not in (None, TOOL_NAME):
            return {
                **failed,
                "tool_call_count": count,
                "workflow_error": "WorkflowError: The tool result came from an unexpected tool.",
            }
        if result.status == "error":
            text = result.content if isinstance(result.content, str) else "unknown error"
            return {
                **failed,
                "tool_call_count": count,
                "workflow_error": f"RetrievalError: Knowledge-base search failed. {text}",
            }
        try:
            query, chunks = parse_search_result(result.content)
        except WorkflowError as exc:
            return {
                **failed,
                "tool_call_count": count,
                "workflow_error": f"WorkflowError: {exc}",
            }
        status = RetrievalStatus.SUCCESS if chunks else RetrievalStatus.NO_RESULTS
        logger.info("Retrieval captured: status=%s chunks=%d", status.value, len(chunks))
        return {
            "retrieval_query": query,
            "retrieved_context": chunks,
            "retrieval_status": status,
            "tool_call_count": count,
        }

    return capture_node


def _route_after_triage(state: SupportState) -> str:
    return END if state.get("workflow_error") else RETRIEVAL_AGENT_NODE


def _route_after_retrieval_agent(state: SupportState) -> str:
    if state.get("workflow_error"):
        return END
    request = _last_tool_request(state)
    # No tool call: go to the capture node, which records an explicit failure.
    return TOOLS_NODE if request is not None and request.tool_calls else CAPTURE_NODE


def _route_after_tools(state: SupportState) -> str:
    return CAPTURE_NODE


DRAFTING_AGENT_NODE = "drafting_agent"


def make_drafting_agent_node(agent: DraftingAgent):
    """Create the node in which Agent 3 drafts a reply from the retrieved evidence in state."""

    def drafting_agent_node(state: SupportState) -> dict[str, Any]:
        try:
            ticket = _require_ticket(state)
            triage = state.get("triage_result")
            if triage is None:
                raise WorkflowError("The workflow state has no 'triage_result'.")
            chunks = state.get("retrieved_context") or []
            if state.get("retrieval_status") is not RetrievalStatus.SUCCESS or not chunks:
                raise WorkflowError("Drafting requires successfully retrieved evidence.")
            draft = agent.draft(ticket, triage, chunks)
            return {"draft_response": draft, "draft_status": DraftStatus.GENERATED}
        except CustomerSupportError as exc:
            # No draft_response is created after a failure.
            logger.warning("Drafting agent failed: %s", type(exc).__name__)
            return {
                "workflow_error": f"{type(exc).__name__}: {exc}",
                "draft_status": DraftStatus.FAILED,
            }

    return drafting_agent_node


def _with_draft_status(node):
    """Wrap an upstream node so the final state also says why no draft exists.

    A recorded ``workflow_error`` becomes ``draft_status=FAILED``; a successful search without
    results becomes ``NO_EVIDENCE``. The wrapped node itself is unchanged.
    """

    def wrapped(state: SupportState) -> dict[str, Any]:
        update = node(state)
        if update.get("workflow_error"):
            return {**update, "draft_status": DraftStatus.FAILED}
        if update.get("retrieval_status") is RetrievalStatus.NO_RESULTS:
            return {**update, "draft_status": DraftStatus.NO_EVIDENCE}
        return update

    return wrapped


def _route_after_capture(state: SupportState) -> str:
    """Draft only when retrieval succeeded with evidence; never for NO_RESULTS or FAILED."""
    if state.get("workflow_error"):
        return END
    if state.get("retrieval_status") is RetrievalStatus.SUCCESS and state.get("retrieved_context"):
        return DRAFTING_AGENT_NODE
    return END


VERIFICATION_AGENT_NODE = "verification_agent"


def make_verification_agent_node(agent: VerificationAgent):
    """Create the node in which Agent 4 checks the draft against the retrieved evidence."""

    def verification_agent_node(state: SupportState) -> dict[str, Any]:
        try:
            ticket = _require_ticket(state)
            triage = state.get("triage_result")
            draft = state.get("draft_response")
            chunks = state.get("retrieved_context") or []
            if triage is None or draft is None or not chunks:
                raise WorkflowError("Verification requires a triage result, a draft and evidence.")
            result = agent.verify(ticket, triage, chunks, draft)
            status = (
                VerificationStatus.REVIEW_REQUIRED
                if result.review_required
                else VerificationStatus.VERIFIED
            )
            # The draft and the evidence are left exactly as they were.
            return {"verification_result": result, "verification_status": status}
        except CustomerSupportError as exc:
            # Never report a draft as verified when verification itself failed.
            logger.warning("Verification agent failed: %s", type(exc).__name__)
            return {
                "workflow_error": f"{type(exc).__name__}: {exc}",
                "verification_status": VerificationStatus.FAILED,
            }

    return verification_agent_node


def _route_after_drafting(state: SupportState) -> str:
    """Verify only when a draft exists; failed drafting never reaches the verifier."""
    if state.get("workflow_error"):
        return END
    if state.get("draft_status") is DraftStatus.GENERATED and state.get("draft_response"):
        return VERIFICATION_AGENT_NODE
    return END


def build_support_graph(
    triage_agent: TriageAgent | None = None,
    retrieval_agent: RetrievalAgent | None = None,
    tool: BaseTool | None = None,
    drafting_agent: DraftingAgent | None = None,
    verification_agent: VerificationAgent | None = None,
    *,
    human_review: bool = False,
    checkpointer: Any | None = None,
):
    """Build the support graph.

    Without ``drafting_agent`` (the Phase 3C graph): ``START -> triage -> retrieval_agent ->
    (tool_calls) -> tools (ToolNode) -> retrieval_capture -> END``.

    With ``drafting_agent`` (Phase 4A): after ``retrieval_capture`` a conditional edge runs
    ``drafting_agent`` only for ``SUCCESS`` with evidence; ``NO_RESULTS`` and failures go to
    ``END`` with ``draft_status`` ``NO_EVIDENCE`` / ``FAILED`` and no ``draft_response``.

    With ``verification_agent`` as well (Phase 4B): a conditional edge after ``drafting_agent``
    runs ``verification_agent`` only when a draft exists, then ``END`` with
    ``verification_status`` ``VERIFIED`` or ``REVIEW_REQUIRED`` (``FAILED`` if the verifier
    failed). Nothing is rewritten or approved.

    With ``human_review=True`` (Phase 4C, needs a verification agent) a conditional edge after
    ``verification_agent`` sends ``REVIEW_REQUIRED`` results to ``human_review``, which pauses with
    ``interrupt()`` until the thread is resumed with an explicit approve/reject. ``VERIFIED``
    results and failures go straight to ``END``. Pausing needs a checkpointer: ``checkpointer`` is
    injectable (``open_sqlite_checkpointer`` gives a durable one) and defaults to an in-memory
    ``InMemorySaver``. Both use the explicit checkpoint allowlist (``graph.checkpointing``).
    Without ``human_review`` the graph is exactly the Phase 4B graph.

    Building the graph creates chat models but sends no request; the embedding model and index
    are loaded only when the tool first runs.
    """
    if verification_agent is not None and drafting_agent is None:
        raise WorkflowError("A verification agent requires a drafting agent.")
    if human_review and verification_agent is None:
        raise WorkflowError("Human review requires a verification agent.")
    tool = tool if tool is not None else create_knowledge_base_tool()
    triage_agent = triage_agent if triage_agent is not None else TriageAgent()
    retrieval_agent = retrieval_agent if retrieval_agent is not None else RetrievalAgent(tool)

    triage_node = make_triage_node(triage_agent)
    retrieval_node = make_retrieval_agent_node(retrieval_agent)
    capture_node = make_capture_node()
    if drafting_agent is not None:
        triage_node = _with_draft_status(triage_node)
        retrieval_node = _with_draft_status(retrieval_node)
        capture_node = _with_draft_status(capture_node)

    graph = StateGraph(SupportState)
    graph.add_node(TRIAGE_NODE, triage_node)
    graph.add_node(RETRIEVAL_AGENT_NODE, retrieval_node)
    graph.add_node(
        TOOLS_NODE,
        ToolNode(
            [tool],
            name=TOOLS_NODE,
            messages_key=RETRIEVAL_MESSAGES_KEY,
            handle_tool_errors=handle_tool_error,
        ),
    )
    graph.add_node(CAPTURE_NODE, capture_node)

    graph.add_edge(START, TRIAGE_NODE)
    graph.add_conditional_edges(TRIAGE_NODE, _route_after_triage, [RETRIEVAL_AGENT_NODE, END])
    graph.add_conditional_edges(
        RETRIEVAL_AGENT_NODE, _route_after_retrieval_agent, [TOOLS_NODE, CAPTURE_NODE, END]
    )
    graph.add_conditional_edges(TOOLS_NODE, _route_after_tools, [CAPTURE_NODE])
    if drafting_agent is None:
        graph.add_edge(CAPTURE_NODE, END)
    else:
        graph.add_node(DRAFTING_AGENT_NODE, make_drafting_agent_node(drafting_agent))
        graph.add_conditional_edges(CAPTURE_NODE, _route_after_capture, [DRAFTING_AGENT_NODE, END])
        if verification_agent is None:
            graph.add_edge(DRAFTING_AGENT_NODE, END)
        else:
            graph.add_node(
                VERIFICATION_AGENT_NODE, make_verification_agent_node(verification_agent)
            )
            graph.add_conditional_edges(
                DRAFTING_AGENT_NODE, _route_after_drafting, [VERIFICATION_AGENT_NODE, END]
            )
            if human_review:
                graph.add_node(REVIEW_NODE, make_human_review_node())
                graph.add_conditional_edges(
                    VERIFICATION_AGENT_NODE, route_after_verification, [REVIEW_NODE, END]
                )
                graph.add_edge(REVIEW_NODE, END)
            else:
                graph.add_edge(VERIFICATION_AGENT_NODE, END)
    if human_review and checkpointer is None:
        checkpointer = InMemorySaver(serde=create_checkpoint_serde())
    return graph.compile(checkpointer=checkpointer)


def build_drafting_graph(
    triage_agent: TriageAgent | None = None,
    retrieval_agent: RetrievalAgent | None = None,
    tool: BaseTool | None = None,
    drafting_agent: DraftingAgent | None = None,
):
    """Build the Phase 4A graph (a ``DraftingAgent`` is created if none is given)."""
    drafting_agent = drafting_agent if drafting_agent is not None else DraftingAgent()
    return build_support_graph(triage_agent, retrieval_agent, tool, drafting_agent)


def run_drafting_workflow(
    ticket: TicketInput, graph: Any | None = None, config: dict[str, Any] | None = None
) -> SupportState:
    """Run ``ticket`` through triage, retrieval and drafting; return the final state.

    ``NO_RESULTS`` is not an error: the state has ``draft_status == NO_EVIDENCE`` and no
    ``draft_response``. A genuine failure raises.

    Raises:
        WorkflowError: a node recorded a failure, or the run ended without a valid outcome.
    """
    graph = graph if graph is not None else build_drafting_graph()
    state: SupportState = graph.invoke({"ticket": ticket}, config)
    if error := state.get("workflow_error"):
        raise WorkflowError(error)
    if state.get("triage_result") is None:
        raise WorkflowError("The workflow finished without a triage result.")
    status = state.get("draft_status")
    if status is DraftStatus.NO_EVIDENCE:
        if state.get("retrieval_status") is not RetrievalStatus.NO_RESULTS:
            raise WorkflowError("The workflow ended without evidence for an unexpected reason.")
        return state
    if status is not DraftStatus.GENERATED or state.get("draft_response") is None:
        raise WorkflowError("The workflow finished without a draft response.")
    return state


def build_verified_graph(
    triage_agent: TriageAgent | None = None,
    retrieval_agent: RetrievalAgent | None = None,
    tool: BaseTool | None = None,
    drafting_agent: DraftingAgent | None = None,
    verification_agent: VerificationAgent | None = None,
):
    """Build the Phase 4B graph (drafting and verification agents are created if not given)."""
    drafting_agent = drafting_agent if drafting_agent is not None else DraftingAgent()
    verification_agent = (
        verification_agent if verification_agent is not None else VerificationAgent()
    )
    return build_support_graph(
        triage_agent, retrieval_agent, tool, drafting_agent, verification_agent
    )


def run_verified_workflow(
    ticket: TicketInput, graph: Any | None = None, config: dict[str, Any] | None = None
) -> SupportState:
    """Run ``ticket`` through triage, retrieval, drafting and verification.

    Returns the final state when either no evidence was found (``NO_EVIDENCE``, nothing drafted
    or verified) or the draft was assessed (``verification_status`` ``VERIFIED`` or
    ``REVIEW_REQUIRED``; both are normal outcomes). A genuine failure, including a failed
    verification, raises.

    Raises:
        WorkflowError: a node recorded a failure, or the run ended without a valid outcome.
    """
    graph = graph if graph is not None else build_verified_graph()
    state = run_drafting_workflow(ticket, graph, config)  # raises on any recorded failure
    if state.get("draft_status") is DraftStatus.NO_EVIDENCE:
        return state
    status = state.get("verification_status")
    if (
        status not in (VerificationStatus.VERIFIED, VerificationStatus.REVIEW_REQUIRED)
        or state.get("verification_result") is None
    ):
        raise WorkflowError("The workflow finished without a verification result.")
    return state


def run_support_workflow(ticket: TicketInput, graph: Any | None = None) -> SupportState:
    """Run ``ticket`` through triage and retrieval; return the final state.

    A search with no results is *not* an error (``retrieval_status == NO_RESULTS``).

    Raises:
        WorkflowError: the workflow recorded a failure or finished without the expected output.
    """
    graph = graph if graph is not None else build_support_graph()
    state: SupportState = graph.invoke({"ticket": ticket})
    if error := state.get("workflow_error"):
        raise WorkflowError(error)
    if state.get("triage_result") is None:
        raise WorkflowError("The workflow finished without a triage result.")
    if state.get("retrieval_status") not in (RetrievalStatus.SUCCESS, RetrievalStatus.NO_RESULTS):
        raise WorkflowError("The workflow finished without a retrieval result.")
    return state


# --------------------------------------------------------------------------------------------
# Phase 4C: human review (interrupt / resume)
# --------------------------------------------------------------------------------------------


def build_reviewed_graph(
    triage_agent: TriageAgent | None = None,
    retrieval_agent: RetrievalAgent | None = None,
    tool: BaseTool | None = None,
    drafting_agent: DraftingAgent | None = None,
    verification_agent: VerificationAgent | None = None,
    checkpointer: Any | None = None,
):
    """Build the Phase 4C graph: the verified graph plus a ``human_review`` pause.

    ``checkpointer`` may be injected. The default is an in-memory ``InMemorySaver`` (a paused
    workflow then lives only in this process); pass a ``SqliteSaver`` from
    ``graph.checkpointing.open_sqlite_checkpointer`` for durable, restart-safe reviews.
    """
    drafting_agent = drafting_agent if drafting_agent is not None else DraftingAgent()
    verification_agent = (
        verification_agent if verification_agent is not None else VerificationAgent()
    )
    return build_support_graph(
        triage_agent,
        retrieval_agent,
        tool,
        drafting_agent,
        verification_agent,
        human_review=True,
        checkpointer=checkpointer,
    )


def _thread_config(thread_id: str | None) -> dict[str, Any]:
    """The LangGraph config that scopes checkpoints to one thread. A thread id is mandatory."""
    if not isinstance(thread_id, str) or not thread_id.strip():
        raise WorkflowError("A thread id is required to start or resume a review workflow.")
    return {"configurable": {"thread_id": thread_id.strip()}}


def _pending_review(graph: Any, config: dict[str, Any]) -> HumanReviewRequest | None:
    """The review request this thread is paused on, or ``None`` if nothing is pending."""
    try:
        snapshot = graph.get_state(config)
    except ValueError as exc:  # a graph compiled without a checkpointer
        raise WorkflowError("Human review requires a graph built with a checkpointer.") from exc
    if REVIEW_NODE not in tuple(snapshot.next or ()):
        return None
    for task in snapshot.tasks:
        for pending in task.interrupts:
            return HumanReviewRequest.model_validate(pending.value)
    return None


def pending_review(graph: Any, thread_id: str) -> HumanReviewRequest | None:
    """Return the review request ``thread_id`` is waiting on, or ``None``."""
    return _pending_review(graph, _thread_config(thread_id))


def run_reviewed_workflow(ticket: TicketInput, graph: Any) -> SupportState:
    """Run ``ticket`` until it finishes or pauses for human review.

    The ticket's ``thread_id`` scopes the checkpoint. If the draft needs review the returned
    state has the draft and verification result and no ``approval_status``; call
    ``pending_review`` to see the request and ``resume_reviewed_workflow`` to continue. Starting
    a ticket on a thread that is already waiting for a decision is refused.

    Raises:
        WorkflowError: no thread id, a review is already pending, or the workflow failed.
    """
    config = _thread_config(ticket.thread_id)
    if _pending_review(graph, config) is not None:
        raise WorkflowError("This thread already has a review waiting for a decision.")
    snapshot = graph.get_state(config)
    if snapshot.values or snapshot.created_at is not None:
        # A finished thread keeps its state (and, with SQLite, across restarts). Re-running on it
        # would mix old messages and an old approval into the new run.
        raise WorkflowError(
            "This thread id has already been used by a workflow. Use a new thread id."
        )
    return run_verified_workflow(ticket, graph, config)


def resume_reviewed_workflow(graph: Any, thread_id: str, decision: Any) -> SupportState:
    """Resume the review paused on ``thread_id`` with an explicit decision.

    The decision is validated first: an invalid one raises ``ReviewDecisionError`` and the review
    stays pending (nothing is resumed and nothing is approved). Only the human-review node runs
    again; triage, retrieval, drafting and verification are not re-executed.

    Raises:
        ReviewDecisionError: the decision is not an explicit approve or reject.
        WorkflowError: no thread id, no review is pending on this thread, or the run failed.
    """
    config = _thread_config(thread_id)
    parsed: ApprovalDecision = parse_review_decision(decision)
    if _pending_review(graph, config) is None:
        raise WorkflowError("No review is waiting for a decision on this thread.")
    state: SupportState = graph.invoke(Command(resume=parsed.model_dump(mode="json")), config)
    if error := state.get("workflow_error"):
        raise WorkflowError(error)
    if state.get("approval_status") is None or state.get("approval_decision") is None:
        raise WorkflowError("The review finished without a recorded decision.")
    return state


class _DisabledAgent:
    """Stands in for an agent when resuming or inspecting: any use is an error.

    Resuming a review only runs ``human_review``. Giving the other nodes agents that refuse to
    work means a resume can never construct a chat model, need an API key or reach a provider.
    """

    def __getattr__(self, name: str) -> Any:
        raise WorkflowError("This graph only resumes or inspects reviews; it cannot run agents.")


def build_resume_graph(checkpointer: Any):
    """The reviewed graph with the same nodes and edges but no working agents or model.

    Use it with the checkpointer that holds the paused thread: ``pending_review``,
    ``resume_reviewed_workflow`` and ``inspect_thread`` work on it exactly as on the full graph, and
    no LLM client is created. The search tool is built lazily and never runs here.
    """
    disabled = _DisabledAgent()
    return build_support_graph(
        disabled,  # type: ignore[arg-type]
        disabled,  # type: ignore[arg-type]
        None,
        disabled,  # type: ignore[arg-type]
        disabled,  # type: ignore[arg-type]
        human_review=True,
        checkpointer=checkpointer,
    )


def inspect_thread(graph: Any, thread_id: str) -> ThreadStatus:
    """Report whether ``thread_id`` is waiting for a review, was decided, or never existed."""
    config = _thread_config(thread_id)
    request = _pending_review(graph, config)
    snapshot = graph.get_state(config)
    values = snapshot.values or {}
    ticket = values.get("ticket")
    verification = values.get("verification_status")
    common: dict[str, Any] = {
        "thread_id": config["configurable"]["thread_id"],
        "ticket_id": getattr(ticket, "ticket_id", None),
        "verification_status": getattr(verification, "value", None),
    }
    if request is not None:
        return ThreadStatus(state=ThreadState.PENDING, **common)
    if not values:
        return ThreadStatus(thread_id=common["thread_id"], state=ThreadState.NOT_FOUND)
    approval = values.get("approval_status")
    if approval is not None:
        return ThreadStatus(state=ThreadState(approval.value.lower()), **common)
    if values.get("workflow_error"):
        return ThreadStatus(state=ThreadState.FAILED, **common)
    return ThreadStatus(state=ThreadState.NO_REVIEW_NEEDED, **common)
