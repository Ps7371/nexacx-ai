"""Core Pydantic schemas shared across agents and (later) the LangGraph state.

Free-text customer content (ticket messages, customer metadata) is excluded
from ``repr`` so it does not end up in logs by accident.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _utc_now() -> datetime:
    return datetime.now(UTC)


class _Schema(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")


class TicketInput(_Schema):
    """An incoming customer support ticket."""

    ticket_id: str = Field(min_length=1)
    thread_id: str = Field(min_length=1)
    message: str = Field(min_length=1, repr=False)
    customer_metadata: dict[str, Any] | None = Field(default=None, repr=False)
    created_at: datetime = Field(default_factory=_utc_now)

    @field_validator("created_at")
    @classmethod
    def _ensure_timezone(cls, value: datetime) -> datetime:
        # Naive timestamps are assumed to be UTC so all tickets are comparable.
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value


class TriageCategory(StrEnum):
    ACCOUNT = "ACCOUNT"
    CANCELLATION_FEE = "CANCELLATION_FEE"
    DELIVERY = "DELIVERY"
    FEEDBACK = "FEEDBACK"
    INVOICE = "INVOICE"
    NEWSLETTER = "NEWSLETTER"
    ORDER = "ORDER"
    PAYMENT = "PAYMENT"
    REFUND = "REFUND"
    SHIPPING_ADDRESS = "SHIPPING_ADDRESS"
    UNKNOWN = "UNKNOWN"


class TriageResult(_Schema):
    """Output of the triage agent."""

    category: TriageCategory
    intent: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = Field(min_length=1)
    requires_human_review: bool = False


class RetrievedChunk(_Schema):
    """A knowledge-base passage returned by retrieval."""

    chunk_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    source: str = Field(min_length=1)
    relevance_score: float = Field(ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalStatus(StrEnum):
    """Outcome of Agent 2 (retrieval). ``NO_RESULTS`` is a successful search that found nothing."""

    SUCCESS = "SUCCESS"
    NO_RESULTS = "NO_RESULTS"
    FAILED = "FAILED"


class DraftStatus(StrEnum):
    """Outcome of Agent 3 (drafting)."""

    GENERATED = "GENERATED"
    # Retrieval succeeded but found nothing: drafting was skipped, no response exists.
    NO_EVIDENCE = "NO_EVIDENCE"
    FAILED = "FAILED"


class DraftResponse(_Schema):
    """A drafted customer reply and the knowledge-base chunks it relied on."""

    response: str = Field(min_length=1, repr=False)
    source_ids: list[str] = Field(default_factory=list)
    generation_metadata: dict[str, Any] = Field(default_factory=dict)


class VerificationStatus(StrEnum):
    """Outcome of Agent 4 (verification). Absent from state when no draft existed to verify."""

    VERIFIED = "VERIFIED"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    # The verifier itself failed: the draft is NOT verified.
    FAILED = "FAILED"


class FindingCategory(StrEnum):
    UNSUPPORTED_CLAIM = "unsupported_claim"
    CONTRADICTION = "contradiction"
    MISSING_QUALIFICATION = "missing_qualification"


class EvidenceReference(_Schema):
    """A retrieved chunk and a quotation from it that backs a verification finding."""

    chunk_id: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class VerificationFinding(_Schema):
    """One verification finding with traceable evidence.

    ``origin="model"`` findings must cite evidence, and the application has checked that every
    reference points to a supplied chunk that really contains the quotation. That establishes
    traceability, not that the finding is semantically correct. ``origin="application"``
    findings come from deterministic checks and cite no chunk.
    """

    category: FindingCategory
    description: str = Field(min_length=1)
    evidence: list[EvidenceReference] = Field(default_factory=list)
    explanation: str = ""
    origin: Literal["model", "application"] = "model"
    # "conditional": applies only if a fact the ticket does not give turns out to be true.
    applicability: Literal["established", "conditional"] = "established"
    customer_facing_material: bool = True
    # Blocking findings force review; non-blocking ones are kept as visible notes.
    blocking: bool = True

    @model_validator(mode="after")
    def _model_findings_need_evidence(self) -> Self:
        if self.origin == "model" and not self.evidence:
            raise ValueError("a model finding must cite at least one evidence reference")
        return self


class VerificationResult(_Schema):
    """Outcome of checking a draft against its retrieved sources."""

    passed: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    review_required: bool = False
    # Validated findings with evidence (the string lists above are derived from them).
    findings: list[VerificationFinding] = Field(default_factory=list)
    # Built by the application (provider, model, timestamp, token usage), never by the model.
    verification_metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _passed_is_consistent(self) -> Self:
        if self.passed and self.unsupported_claims:
            raise ValueError("a draft with unsupported claims cannot be marked as passed")
        return self


class DecisionType(StrEnum):
    APPROVE = "approve"
    REJECT = "reject"
    EDIT = "edit"


class ApprovalDecision(_Schema):
    """A human reviewer's decision on a drafted response."""

    decision: DecisionType
    edited_response: str | None = Field(default=None, repr=False)
    reviewer_note: str = ""

    @model_validator(mode="after")
    def _check_edited_response(self) -> Self:
        if self.decision is DecisionType.EDIT:
            if not self.edited_response:
                raise ValueError("an 'edit' decision requires a non-empty edited_response")
        elif self.edited_response is not None:
            raise ValueError("edited_response is only allowed for an 'edit' decision")
        return self


class ApprovalStatus(StrEnum):
    """Result of a human review (Phase 4C). Absent from state when no review was required.

    ``APPROVED`` records only that a reviewer accepted the draft; nothing is sent to a customer.
    """

    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class ReviewEvidence(_Schema):
    """A retrieved chunk shown to the reviewer (cited by the draft or by a finding)."""

    chunk_id: str = Field(min_length=1)
    source: str = ""
    text: str = Field(default="", repr=False)


class HumanReviewRequest(_Schema):
    """What a reviewer is shown when the workflow pauses (the value passed to ``interrupt``)."""

    ticket_id: str = Field(min_length=1)
    thread_id: str = Field(min_length=1)
    # The customer's message, so a reviewer who resumes later can see what was asked.
    customer_message: str = Field(default="", repr=False)
    verification_status: str
    reason: str
    draft_response: str = Field(min_length=1, repr=False)
    draft_source_ids: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    findings: list[VerificationFinding] = Field(default_factory=list)
    evidence: list[ReviewEvidence] = Field(default_factory=list)
    allowed_decisions: list[str] = Field(default_factory=lambda: ["approve", "reject"])
    # Set when a previous resume value was invalid and the workflow is asking again.
    error: str | None = None
