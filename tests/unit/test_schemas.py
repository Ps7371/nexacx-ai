from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from customer_support.schemas import (
    ApprovalDecision,
    DecisionType,
    DraftResponse,
    RetrievedChunk,
    TicketInput,
    TriageCategory,
    TriageResult,
    VerificationResult,
)


def make_ticket(**overrides: object) -> TicketInput:
    data: dict[str, object] = {
        "ticket_id": "T-1",
        "thread_id": "th-1",
        "message": "Where is my order?",
    }
    data.update(overrides)
    return TicketInput(**data)  # type: ignore[arg-type]


# --- TicketInput -----------------------------------------------------------------------------


def test_valid_ticket_input_gets_default_timestamp() -> None:
    ticket = make_ticket(customer_metadata={"tier": "gold"})

    assert ticket.ticket_id == "T-1"
    assert ticket.customer_metadata == {"tier": "gold"}
    assert ticket.created_at.tzinfo is not None
    assert abs((datetime.now(UTC) - ticket.created_at).total_seconds()) < 60


def test_ticket_metadata_is_optional() -> None:
    assert make_ticket().customer_metadata is None


def test_naive_timestamp_is_assumed_utc() -> None:
    ticket = make_ticket(created_at=datetime(2026, 1, 2, 3, 4, 5))

    assert ticket.created_at == datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


@pytest.mark.parametrize("field", ["ticket_id", "thread_id"])
@pytest.mark.parametrize("value", ["", "   "])
def test_empty_ticket_identifiers_are_rejected(field: str, value: str) -> None:
    with pytest.raises(ValidationError):
        make_ticket(**{field: value})


@pytest.mark.parametrize("value", ["", "  \n\t "])
def test_empty_ticket_message_is_rejected(value: str) -> None:
    with pytest.raises(ValidationError):
        make_ticket(message=value)


def test_ticket_repr_does_not_expose_message() -> None:
    ticket = make_ticket(message="my card number is 4111", customer_metadata={"email": "a@b.c"})

    assert "4111" not in repr(ticket)
    assert "a@b.c" not in repr(ticket)


def test_ticket_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        make_ticket(unexpected="x")


# --- TriageResult ----------------------------------------------------------------------------


def make_triage(**overrides: object) -> TriageResult:
    data: dict[str, object] = {
        "category": "REFUND",
        "intent": "request_refund",
        "confidence": 0.9,
        "reasoning": "Customer asks for money back.",
    }
    data.update(overrides)
    return TriageResult(**data)  # type: ignore[arg-type]


def test_valid_triage_result() -> None:
    result = make_triage()

    assert result.category is TriageCategory.REFUND
    assert result.requires_human_review is False


def test_all_required_categories_exist() -> None:
    assert {c.value for c in TriageCategory} == {
        "ACCOUNT",
        "CANCELLATION_FEE",
        "DELIVERY",
        "FEEDBACK",
        "INVOICE",
        "NEWSLETTER",
        "ORDER",
        "PAYMENT",
        "REFUND",
        "SHIPPING_ADDRESS",
        "UNKNOWN",
    }


def test_unknown_category_is_accepted() -> None:
    assert make_triage(category="UNKNOWN", confidence=0.1).category is TriageCategory.UNKNOWN


def test_invalid_category_is_rejected() -> None:
    with pytest.raises(ValidationError):
        make_triage(category="WEATHER")


@pytest.mark.parametrize("confidence", [-0.01, 1.01, 5])
def test_confidence_out_of_range_is_rejected(confidence: float) -> None:
    with pytest.raises(ValidationError):
        make_triage(confidence=confidence)


@pytest.mark.parametrize("confidence", [0, 1, 0.5])
def test_confidence_bounds_are_inclusive(confidence: float) -> None:
    assert make_triage(confidence=confidence).confidence == confidence


# --- RetrievedChunk --------------------------------------------------------------------------


def test_valid_retrieved_chunk() -> None:
    chunk = RetrievedChunk(
        chunk_id="c1", text="Refunds take 5 days.", source="refunds.md", relevance_score=0.82
    )

    assert chunk.metadata == {}


def test_retrieved_chunk_with_metadata() -> None:
    chunk = RetrievedChunk(
        chunk_id="c1", text="t", source="s", relevance_score=0.0, metadata={"page": 2}
    )

    assert chunk.metadata == {"page": 2}


@pytest.mark.parametrize(
    "overrides",
    [
        {"chunk_id": ""},
        {"text": "  "},
        {"source": ""},
        {"relevance_score": 1.5},
        {"relevance_score": -0.1},
    ],
)
def test_invalid_retrieved_chunk_is_rejected(overrides: dict[str, object]) -> None:
    data: dict[str, object] = {"chunk_id": "c1", "text": "t", "source": "s", "relevance_score": 0.5}
    data.update(overrides)

    with pytest.raises(ValidationError):
        RetrievedChunk(**data)  # type: ignore[arg-type]


# --- DraftResponse ---------------------------------------------------------------------------


def test_valid_draft_response() -> None:
    draft = DraftResponse(
        response="Your refund is on its way.",
        source_ids=["c1", "c2"],
        generation_metadata={"provider": "groq"},
    )

    assert draft.source_ids == ["c1", "c2"]
    assert draft.generation_metadata == {"provider": "groq"}


def test_empty_draft_response_is_rejected() -> None:
    with pytest.raises(ValidationError):
        DraftResponse(response="")


# --- VerificationResult ----------------------------------------------------------------------


def test_valid_verification_result() -> None:
    result = VerificationResult(
        passed=False,
        unsupported_claims=["Refund within 1 day"],
        missing_information=["order number"],
        issues=["tone"],
        review_required=True,
    )

    assert result.review_required is True


def test_verification_defaults() -> None:
    result = VerificationResult(passed=True)

    assert result.unsupported_claims == []
    assert result.review_required is False


def test_passed_verification_cannot_have_unsupported_claims() -> None:
    with pytest.raises(ValidationError):
        VerificationResult(passed=True, unsupported_claims=["made up"])


# --- ApprovalDecision ------------------------------------------------------------------------


def test_valid_approve_and_reject() -> None:
    assert ApprovalDecision(decision="approve").decision is DecisionType.APPROVE
    rejected = ApprovalDecision(decision="reject", reviewer_note="Wrong policy cited")
    assert rejected.reviewer_note == "Wrong policy cited"


def test_valid_edit_decision() -> None:
    decision = ApprovalDecision(decision="edit", edited_response="Better reply.")

    assert decision.edited_response == "Better reply."


@pytest.mark.parametrize("value", ["maybe", "APPROVED", "", None])
def test_invalid_decision_value_is_rejected(value: object) -> None:
    with pytest.raises(ValidationError):
        ApprovalDecision(decision=value)  # type: ignore[arg-type]


@pytest.mark.parametrize("edited", [None, "", "   "])
def test_edit_decision_requires_edited_response(edited: str | None) -> None:
    with pytest.raises(ValidationError, match="edited_response"):
        ApprovalDecision(decision="edit", edited_response=edited)


@pytest.mark.parametrize("decision", ["approve", "reject"])
def test_edited_response_only_allowed_for_edit(decision: str) -> None:
    with pytest.raises(ValidationError, match="only allowed"):
        ApprovalDecision(decision=decision, edited_response="sneaky change")
