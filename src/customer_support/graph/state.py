"""Shared LangGraph state.

Every key is optional so nodes return only what they change.
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from customer_support.schemas import (
    ApprovalDecision,
    ApprovalStatus,
    DraftResponse,
    DraftStatus,
    RetrievalStatus,
    RetrievedChunk,
    TicketInput,
    TriageResult,
    VerificationResult,
    VerificationStatus,
)


class SupportState(TypedDict, total=False):
    ticket: TicketInput
    triage_result: TriageResult

    # --- Agent 2 (retrieval) ---
    # The AIMessage tool call and its ToolMessage result. ``ToolNode`` is configured with
    # ``messages_key="retrieval_messages"`` and ``add_messages`` appends to this list.
    retrieval_messages: Annotated[list[AnyMessage], add_messages]
    # The query the LLM chose for ``search_knowledge_base``.
    retrieval_query: str
    # Validated evidence taken from the ToolMessage (empty for NO_RESULTS and FAILED).
    retrieved_context: list[RetrievedChunk]
    retrieval_status: RetrievalStatus
    # How many tool executions actually happened (counted from ToolMessages, not assumed).
    tool_call_count: int

    # --- Agent 3 (drafting) ---
    # Absent unless a draft was generated (never a placeholder for NO_EVIDENCE / FAILED).
    draft_response: DraftResponse
    draft_status: DraftStatus

    # --- Agent 4 (verification) ---
    # Present only when the verifier produced an assessment; never a placeholder.
    verification_result: VerificationResult
    verification_status: VerificationStatus

    # --- Human review (Phase 4C) ---
    # Present only after a reviewer explicitly approved or rejected a draft that verification
    # flagged. Absent when no review was required (a verified draft is NOT "human approved") and
    # while a review is still pending. ``verification_status`` is never rewritten by a review.
    approval_decision: ApprovalDecision
    approval_status: ApprovalStatus

    # Set by a node when an expected failure stops the workflow (no fake results are produced).
    workflow_error: str
