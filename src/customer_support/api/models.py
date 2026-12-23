"""Request and response models of the HTTP API.

Existing schemas are reused wherever they fit (``TriageResult``, ``RetrievedChunk``,
``VerificationFinding``, ``HumanReviewRequest``, ``ApprovalStatus``, ``DraftStatus``, ...). The
models below only reshape *what the graph state already holds* for the wire; no field is invented.
Internal state (the retrieval tool messages, token usage, model metadata) is deliberately left out.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from customer_support.schemas import (
    ApprovalStatus,
    DecisionType,
    DraftStatus,
    HumanReviewRequest,
    RetrievalStatus,
    RetrievedChunk,
    TriageResult,
    VerificationFinding,
    VerificationStatus,
)

# Ids end up in URLs and SQLite keys: a conservative, readable alphabet.
ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$"
MAX_MESSAGE_CHARS = 4000
MAX_NOTE_CHARS = 1000  # same limit as graph.review.MAX_NOTE_CHARS

WorkflowStatus = Literal[
    "pending_review", "approved", "rejected", "completed", "no_evidence", "failed"
]
"""Where a ticket stands. Derived from the persisted state (see ``service.workflow_status``):

* ``pending_review``: verification required review and the workflow is paused, waiting for a person;
* ``approved`` / ``rejected``: a person decided (recorded only; nothing is sent to a customer);
* ``completed``: a draft was verified (``VERIFIED``) and no review was needed;
* ``no_evidence``: the search found nothing, so nothing was drafted or verified;
* ``failed``: a node recorded an error; no result after the failure exists.
"""

FailedStage = Literal["triage", "retrieval", "drafting", "verification"]
"""The first agent whose step actually failed (only set when the workflow ``failed``).

The graph also records ``draft_status=FAILED`` when triage or retrieval fail, so that field alone
cannot say which agent failed. ``service.failed_stage`` works it out from what each agent produced.
"""


class TicketSubmission(BaseModel):
    """A new customer ticket."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        json_schema_extra={
            "example": {
                "message": "I was charged twice for order 1042. Please refund the duplicate.",
                "confirm_api_call": True,
            }
        },
    )

    ticket_id: str | None = Field(
        default=None,
        pattern=ID_PATTERN,
        description="Your ticket identifier. Generated (T-XXXXXXXX) when omitted.",
    )
    thread_id: str | None = Field(
        default=None,
        pattern=ID_PATTERN,
        description=(
            "Workflow thread identifier. Generated (th-...) when omitted. A thread id can be used "
            "for one workflow only; reusing one returns 409."
        ),
    )
    message: str = Field(
        min_length=1,
        max_length=MAX_MESSAGE_CHARS,
        description="The customer's message.",
    )
    confirm_api_call: bool = Field(
        default=False,
        description=(
            "Must be true. Running a ticket sends up to four requests (triage, retrieval tool-call "
            "selection, drafting, verification) to the configured LLM provider and uses its quota."
        ),
    )


class ReviewDecisionBody(BaseModel):
    """An optional note recorded with an approve or reject decision."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    reviewer_note: str = Field(default="", max_length=MAX_NOTE_CHARS)


class RetrievalView(BaseModel):
    status: RetrievalStatus
    query: str | None = Field(
        default=None, description="The search query the retrieval agent chose."
    )
    chunks: list[RetrievedChunk] = Field(default_factory=list)


class DraftView(BaseModel):
    status: DraftStatus
    response: str | None = Field(default=None, description="Absent unless a draft was generated.")
    source_ids: list[str] = Field(default_factory=list)


class VerificationView(BaseModel):
    status: VerificationStatus
    passed: bool
    review_required: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    findings: list[VerificationFinding] = Field(default_factory=list)


class ReviewOutcome(BaseModel):
    """A recorded human decision. Present only after someone approved or rejected."""

    status: ApprovalStatus
    decision: DecisionType
    reviewer_note: str = ""


class TicketView(BaseModel):
    """Everything the workflow has produced so far for one thread."""

    ticket_id: str
    thread_id: str
    created_at: datetime
    customer_message: str
    workflow_status: WorkflowStatus
    triage: TriageResult | None = Field(
        default=None,
        description=(
            "Includes the triage agent's own requires_human_review flag. It is shown for "
            "information; it does not change routing."
        ),
    )
    retrieval: RetrievalView | None = None
    draft: DraftView | None = Field(
        default=None,
        description=(
            "Present only when drafting ran: a generated draft, or a drafting failure, or "
            "``NO_EVIDENCE``. It is absent when triage or retrieval failed before drafting."
        ),
    )
    verification: VerificationView | None = Field(
        default=None,
        description="Present only when verification finished. A draft without it is NOT verified.",
    )
    review: ReviewOutcome | None = None
    error: str | None = Field(default=None, description="Why the workflow failed, when it did.")
    failed_stage: FailedStage | None = Field(
        default=None,
        description="Which agent failed first. Set only when workflow_status is 'failed'.",
    )


class TicketSummary(BaseModel):
    ticket_id: str
    thread_id: str
    created_at: datetime
    workflow_status: WorkflowStatus
    category: str | None = None
    verification_status: VerificationStatus | None = None
    message_preview: str = ""


class TicketList(BaseModel):
    total: int
    counts: dict[str, int] = Field(
        description="Persisted tickets per workflow_status, counted from the checkpoint database."
    )
    items: list[TicketSummary]


class ReviewView(HumanReviewRequest):
    """A pending review: the existing review request plus the ticket's triage result."""

    triage: TriageResult | None = None


class ReviewList(BaseModel):
    total: int
    items: list[ReviewView]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    app_name: str
    version: str
    checks: dict[str, bool] = Field(
        description=(
            "checkpoint_database: opened; vector_index_present: the Chroma file exists (not "
            "opened); llm_api_key_configured: a key is set for the selected provider (never shown)."
        )
    )
    llm_provider: str


class ErrorResponse(BaseModel):
    detail: str
