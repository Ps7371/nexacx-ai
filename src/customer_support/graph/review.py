"""Human review (Phase 4C): the node that pauses the workflow for an explicit decision.

This is workflow control, not an agent: no model is called. When verification requires review,
``human_review`` calls LangGraph's ``interrupt()`` with a ``HumanReviewRequest`` and stops. The
run continues only when it is resumed with ``Command(resume=<decision>)`` on the same thread.

The decision is validated before it touches the state. Only an explicit ``approve`` or ``reject``
is accepted. Anything else (missing, malformed, unknown, ``edit``, wrong type) is *never* read as
approval: the node asks again by interrupting once more, and the state is not updated.

Approval records that a reviewer accepted the draft. It does not send anything to a customer and
does not change ``verification_status``.

Interrupt/resume needs a checkpointer. Phase 4C uses an in-memory one, so a paused workflow lives
only as long as the process; durable (SQLite) checkpoints are Phase 4D.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END
from langgraph.types import interrupt
from pydantic import ValidationError

from customer_support.exceptions import CustomerSupportError, ReviewDecisionError, WorkflowError
from customer_support.graph.state import SupportState
from customer_support.logging_config import get_logger
from customer_support.schemas import (
    ApprovalDecision,
    ApprovalStatus,
    DecisionType,
    HumanReviewRequest,
    ReviewEvidence,
    VerificationStatus,
)

logger = get_logger(__name__)

REVIEW_NODE = "human_review"
MAX_NOTE_CHARS = 1000
_ALLOWED = (DecisionType.APPROVE, DecisionType.REJECT)


def parse_review_decision(raw: Any) -> ApprovalDecision:
    """Validate a human decision. Raises ``ReviewDecisionError``; never defaults to approval.

    Accepts an ``ApprovalDecision`` or a mapping with the same fields. Error messages name the
    problem only; they do not echo the submitted value.
    """
    if isinstance(raw, ApprovalDecision):
        raw = raw.model_dump()
    if not isinstance(raw, dict):
        raise ReviewDecisionError("A review decision is required: approve or reject.")
    try:
        decision = ApprovalDecision.model_validate(raw)
    except ValidationError as exc:
        fields = ", ".join(
            sorted({".".join(map(str, e["loc"])) or "decision" for e in exc.errors()})
        )
        raise ReviewDecisionError(
            f"The review decision is invalid (check: {fields}). Use approve or reject."
        ) from exc
    if decision.decision not in _ALLOWED:
        raise ReviewDecisionError(
            "Only 'approve' or 'reject' is supported in this phase; editing is not available."
        )
    if len(decision.reviewer_note) > MAX_NOTE_CHARS:
        raise ReviewDecisionError(f"The reviewer note is longer than {MAX_NOTE_CHARS} characters.")
    return decision


def build_review_request(state: SupportState) -> HumanReviewRequest:
    """Collect what the reviewer needs: the draft, the findings and the evidence they cite."""
    ticket = state.get("ticket")
    draft = state.get("draft_response")
    result = state.get("verification_result")
    status = state.get("verification_status")
    if ticket is None or draft is None or result is None or status is None:
        raise WorkflowError("Human review requires a ticket, a draft and a verification result.")

    wanted: list[str] = list(draft.source_ids)
    for finding in result.findings:
        wanted.extend(ref.chunk_id for ref in finding.evidence)
    by_id = {c.chunk_id: c for c in state.get("retrieved_context") or []}
    evidence = [
        ReviewEvidence(chunk_id=cid, source=by_id[cid].source, text=by_id[cid].text)
        for cid in dict.fromkeys(wanted)
        if cid in by_id
    ]
    return HumanReviewRequest(
        ticket_id=ticket.ticket_id,
        thread_id=ticket.thread_id,
        customer_message=ticket.message,
        verification_status=status.value,
        reason=(
            "Verification could not confirm the draft: "
            f"{len(result.unsupported_claims)} unsupported claim(s), {len(result.issues)} issue(s)."
        ),
        draft_response=draft.response,
        draft_source_ids=list(draft.source_ids),
        unsupported_claims=list(result.unsupported_claims),
        issues=list(result.issues),
        missing_information=list(result.missing_information),
        findings=list(result.findings),
        evidence=evidence,
    )


def make_human_review_node():
    """Create the ``human_review`` node (pauses via ``interrupt``; calls no model)."""

    def human_review_node(state: SupportState) -> dict[str, Any]:
        try:
            result = state.get("verification_result")
            if result is None or not result.review_required:
                raise WorkflowError("Human review was reached without a review-required result.")
            request = build_review_request(state)
        except CustomerSupportError as exc:
            logger.warning("Human review could not start: %s", type(exc).__name__)
            return {"workflow_error": f"{type(exc).__name__}: {exc}"}

        payload = request.model_dump(mode="json")
        while True:
            # Execution stops here until the thread is resumed. On resume the node re-runs from
            # the top and ``interrupt`` returns the resume value (earlier values replay in order).
            raw = interrupt(payload)
            try:
                decision = parse_review_decision(raw)
                break
            except ReviewDecisionError as exc:
                logger.warning("Invalid review decision for ticket %s", request.ticket_id)
                payload = {**payload, "error": str(exc)}

        status = (
            ApprovalStatus.APPROVED
            if decision.decision is DecisionType.APPROVE
            else ApprovalStatus.REJECTED
        )
        logger.info(
            "Human review for ticket %s: %s", request.ticket_id, status.value
        )  # the note and the draft are never logged
        return {"approval_decision": decision, "approval_status": status}

    return human_review_node


def route_after_verification(state: SupportState) -> str:
    """Pause for a human only when verification completed and requires review."""
    if state.get("workflow_error"):
        return END
    result = state.get("verification_result")
    if (
        state.get("verification_status") is VerificationStatus.REVIEW_REQUIRED
        and result is not None
        and result.review_required
    ):
        return REVIEW_NODE
    return END
