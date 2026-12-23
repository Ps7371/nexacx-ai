"""Phase 4B.1: evidence-backed findings, validation outcomes and conditional-policy handling.

All offline with a scripted fake model. The fake returns whatever structured output the test
scripts, so these tests prove how the *application* treats findings (validation, blocking rules,
status). They cannot prove how a real model interprets a policy; that is prompt-level behaviour,
which is checked here only by asserting the prompt contains the guidance.
"""

from __future__ import annotations

from typing import Any

import pytest

from customer_support.agents.verification import (
    VerificationAgent,
    VerificationModelOutput,
    process_findings,
)
from customer_support.config import Settings
from customer_support.exceptions import ModelError
from customer_support.prompts.verification import VERIFICATION_SYSTEM_PROMPT
from customer_support.schemas import (
    DraftResponse,
    EvidenceReference,
    FindingCategory,
    RetrievedChunk,
    TicketInput,
    TriageCategory,
    TriageResult,
    VerificationFinding,
)
from fakes import FakeTriageModel, finding

DUP = "PAY-002::chunk-000"
RES = "PAY-002::chunk-001"
LIMITS = "PAY-002::chunk-002"

TEXT_DUP = (
    "A duplicate charge means two captured payments for the same order. A confirmed duplicate "
    "charge is refunded in full to the original payment method within 3 business days."
)
TEXT_RES = (
    "Eligible: any customer with two captured payments for the same order, up to **120 days**. "
    "Not eligible for this process: charges the customer disputes with their bank, and charges "
    "older than 120 days, which require supervisor review."
)
TEXT_LIMITS = "Refunds above **$200** need supervisor approval before they are issued."

Q_DUP = "A confirmed duplicate charge is refunded in full to the original payment method"
Q_DAYS = "charges older than 120 days, which require supervisor review"
Q_BANK = "charges the customer disputes with their bank"
Q_LIMIT = "Refunds above $200 need supervisor approval before they are issued"

REPLY = "If we confirm the duplicate, we will refund it within 3 business days. Order number?"


def make_chunk(chunk_id: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        source="duplicate_charges.md",
        relevance_score=0.8,
        metadata={"policy_id": "PAY-002", "category": "PAYMENT", "rank": 1},
    )


@pytest.fixture
def chunks() -> list[RetrievedChunk]:
    return [make_chunk(DUP, TEXT_DUP), make_chunk(RES, TEXT_RES), make_chunk(LIMITS, TEXT_LIMITS)]


@pytest.fixture
def triage() -> TriageResult:
    return TriageResult(
        category=TriageCategory.PAYMENT,
        intent="report_duplicate_charge",
        confidence=0.9,
        reasoning="Duplicate charge.",
        requires_human_review=False,
    )


def ticket(message: str = "I was charged twice for my order.") -> TicketInput:
    return TicketInput(ticket_id="T-7", thread_id="th-7", message=message)


def draft(reply: str = REPLY) -> DraftResponse:
    return DraftResponse(response=reply, source_ids=[DUP, RES])


def run(payload: Any, chunks, triage, message: str | None = None, reply: str = REPLY):
    settings = Settings(_env_file=None, llm_provider="gemini", gemini_model="gemini-test-model")
    model = FakeTriageModel(verify_payload=payload)
    agent = VerificationAgent(model=model, settings=settings)
    tkt = ticket(message) if message else ticket()
    return agent.verify(tkt, triage, chunks, draft(reply))


def verdict(status: str, *findings: dict[str, Any]) -> dict[str, Any]:
    return {"verdict": status, "findings": list(findings)}


# --- 1-10: evidence provenance ---------------------------------------------------------------


def test_valid_finding_is_accepted_with_its_evidence(chunks, triage) -> None:
    payload = verdict(
        "NEEDS_REVIEW",
        finding("unsupported_claim", "Says refund is instant.", DUP, Q_DUP, explanation="Why."),
    )

    result = run(payload, chunks, triage)

    [accepted] = result.findings
    assert accepted.category is FindingCategory.UNSUPPORTED_CLAIM
    assert accepted.description == "Says refund is instant."
    assert accepted.evidence == [EvidenceReference(chunk_id=DUP, quote=Q_DUP)]
    assert accepted.explanation == "Why."
    assert accepted.origin == "model" and accepted.blocking is True
    assert result.verification_metadata["findings_accepted"] == 1
    assert result.verification_metadata["findings_rejected"] == 0


@pytest.mark.parametrize(
    ("chunk_id", "quote", "reason"),
    [
        (
            "PAY-002::chunk-099",
            Q_DUP,
            "a cited chunk id is not in the retrieved evidence",
        ),  # unknown
        ("MADE-UP", Q_DUP, "a cited chunk id is not in the retrieved evidence"),  # fabricated
        (DUP, "The refund is always instant for everyone.", "does not appear in the cited chunk"),
        (DUP, "", "a quotation is empty"),
        (DUP, Q_DAYS, "appears only in a different chunk"),  # real text, wrong chunk
    ],
)
def test_invalid_evidence_rejects_the_finding_and_requires_review(
    chunk_id, quote, reason, chunks, triage
) -> None:
    # the model says SUPPORTED, but its own finding is unusable: that must not become VERIFIED
    payload = verdict("SUPPORTED", finding("contradiction", "Wrong timing.", chunk_id, quote))

    result = run(payload, chunks, triage)

    assert result.passed is False and result.review_required is True
    assert result.findings == []  # nothing invalid is accepted
    [issue] = result.issues
    assert issue.startswith("Evidence validation failed for a contradiction finding")
    assert reason in issue and "Wrong timing." in issue
    assert "Contradiction:" not in issue  # not presented as an established contradiction
    meta = result.verification_metadata
    assert meta["findings_rejected"] == 1 and len(meta["rejection_reasons"]) == 1


def test_a_finding_without_evidence_is_rejected(chunks, triage) -> None:
    bad = {"category": "unsupported_claim", "description": "No evidence given."}

    result = run(verdict("SUPPORTED", bad), chunks, triage)

    assert result.review_required is True and result.findings == []
    assert "no evidence was cited" in result.issues[0]
    assert result.verification_metadata["rejection_reasons"] == ["no_evidence"]


def test_multiple_valid_references_to_different_chunks_are_kept(chunks, triage) -> None:
    multi = finding(
        "missing_qualification",
        "Omits eligibility limits.",
        RES,
        Q_DAYS,
        evidence=[{"chunk_id": RES, "quote": Q_DAYS}, {"chunk_id": LIMITS, "quote": Q_LIMIT}],
    )

    result = run(verdict("NEEDS_REVIEW", multi), chunks, triage)

    [accepted] = result.findings
    assert [e.chunk_id for e in accepted.evidence] == [RES, LIMITS]
    assert result.verification_metadata["findings_rejected"] == 0


def test_one_valid_and_one_invalid_reference_reject_the_whole_finding(chunks, triage) -> None:
    mixed = finding(
        "missing_qualification",
        "Omits limits.",
        RES,
        Q_DAYS,
        evidence=[
            {"chunk_id": RES, "quote": Q_DAYS},
            {"chunk_id": LIMITS, "quote": "Refunds above $500 need approval from anyone"},
        ],
    )

    result = run(verdict("NEEDS_REVIEW", mixed), chunks, triage)

    assert result.findings == []
    assert result.review_required is True
    assert "does not appear in the cited chunk" in result.issues[0]


def test_duplicate_findings_are_reported_once(chunks, triage) -> None:
    one = finding("unsupported_claim", "Says refund is instant.", DUP, Q_DUP)
    again = finding("unsupported_claim", "  says   REFUND is instant. ", DUP, Q_DUP)
    other_category = finding("contradiction", "Says refund is instant.", DUP, Q_DUP)

    result = run(verdict("NEEDS_REVIEW", one, again, other_category), chunks, triage)

    assert [f.category.value for f in result.findings] == ["unsupported_claim", "contradiction"]
    assert result.verification_metadata["findings_duplicates_dropped"] == 1
    assert result.verification_metadata["findings_reported"] == 3


def test_a_quote_from_a_different_chunk_is_never_repointed(chunks, triage) -> None:
    payload = verdict("NEEDS_REVIEW", finding("contradiction", "Limit is wrong.", DUP, Q_DAYS))

    result = run(payload, chunks, triage)

    assert result.findings == []  # not silently moved to RES
    assert result.verification_metadata["rejection_reasons"] == ["quote_in_other_chunk"]


# --- 11-20: behaviour ------------------------------------------------------------------------


def test_valid_findings_of_each_category_are_accepted_and_listed(chunks, triage) -> None:
    payload = verdict(
        "NEEDS_REVIEW",
        finding("unsupported_claim", "Claim A.", DUP, Q_DUP),
        finding("contradiction", "Claim B.", RES, Q_DAYS),
        finding("missing_qualification", "Claim C.", LIMITS, Q_LIMIT),
    )

    result = run(payload, chunks, triage)

    assert result.review_required is True
    assert result.unsupported_claims == ["Claim A."]
    assert result.issues == ["Contradiction: Claim B.", "Missing qualification: Claim C."]
    assert len(result.findings) == 3 and all(f.evidence for f in result.findings)


def test_no_findings_with_supported_verdict_is_verified(chunks, triage) -> None:
    result = run(verdict("SUPPORTED"), chunks, triage)

    assert result.passed is True and result.review_required is False
    assert result.findings == [] and result.issues == [] and result.unsupported_claims == []


def test_invalid_evidence_is_never_verified_even_for_a_non_blocking_finding(chunks, triage) -> None:
    soft = finding(
        "missing_qualification",
        "Optional note.",
        LIMITS,
        "Refunds above $999 need approval",
        applicability="conditional",
        customer_facing_material=False,
    )

    result = run(verdict("SUPPORTED", soft), chunks, triage)

    assert result.passed is False and result.review_required is True


def test_invalid_findings_are_a_review_outcome_not_a_failure(chunks, triage) -> None:
    result = run(verdict("SUPPORTED", finding("contradiction", "x", "NOPE", Q_DUP)), chunks, triage)

    assert result.review_required is True  # a normal outcome: no exception, no FAILED status


def test_a_valid_finding_with_a_supported_verdict_still_requires_review(chunks, triage) -> None:
    result = run(
        verdict("SUPPORTED", finding("unsupported_claim", "Claim.", DUP, Q_DUP)), chunks, triage
    )

    assert result.passed is False and result.review_required is True


def test_malformed_findings_are_still_a_model_error(chunks, triage) -> None:
    with pytest.raises(ModelError, match="does not match the verification schema"):
        run({"verdict": "SUPPORTED", "findings": [{"category": "not_a_category"}]}, chunks, triage)


def test_model_cannot_inject_application_fields_into_findings(chunks, triage) -> None:
    sneaky = finding(
        "unsupported_claim", "Claim.", DUP, Q_DUP, origin="application", blocking=False
    )

    result = run(verdict("NEEDS_REVIEW", sneaky), chunks, triage)

    [accepted] = result.findings
    assert accepted.origin == "model" and accepted.blocking is True


def test_deterministic_figure_flag_is_an_application_finding_without_evidence(
    chunks, triage
) -> None:
    result = run(verdict("SUPPORTED"), chunks, triage, reply="We refund within 9 business days.")

    [flag] = result.findings
    assert flag.origin == "application" and flag.evidence == []
    assert result.review_required is True


def test_provenance_is_not_logged(chunks, triage, caplog) -> None:
    caplog.set_level("DEBUG")
    payload = verdict("NEEDS_REVIEW", finding("unsupported_claim", "Claim.", DUP, Q_DUP))

    run(payload, chunks, triage)

    assert Q_DUP not in caplog.text and "Claim." not in caplog.text and REPLY not in caplog.text


def test_model_facing_finding_fields() -> None:
    assert set(
        VerificationModelOutput.model_fields["findings"].annotation.__args__[0].model_fields
    ) == {
        "category",
        "description",
        "evidence",
        "explanation",
        "applicability",
        "customer_facing_material",
    }


def test_application_level_finding_requires_evidence_for_model_origin() -> None:
    with pytest.raises(ValueError, match="evidence"):
        VerificationFinding(category=FindingCategory.CONTRADICTION, description="x", origin="model")
    # application-origin findings (deterministic checks) legitimately have none
    assert (
        VerificationFinding(
            category=FindingCategory.UNSUPPORTED_CLAIM, description="x", origin="application"
        ).evidence
        == []
    )


def test_process_findings_is_pure_and_caps_the_list() -> None:
    many = [
        VerificationModelOutput.model_validate(
            verdict("NEEDS_REVIEW", finding("unsupported_claim", f"c{i}", "a", "quote text here"))
        ).findings[0]
        for i in range(25)
    ]

    processed = process_findings(many, {"a": "has quote text here inside"})

    assert len(processed.accepted) == 10 and processed.truncated == 15


# --- 21-26: conditional policy interpretation -------------------------------------------------
#
# A scripted fake can only show how the application treats what a model *reports*; whether a
# real model reports a 120-day rule as "conditional" is prompt-level and untested live.


def test_120_day_rule_is_review_not_ineligibility(chunks, triage) -> None:
    prompt = VERIFICATION_SYSTEM_PROMPT
    assert '"Requires supervisor review" is not "not eligible"' in prompt
    assert "do not invent it" in prompt  # which date the period is measured from

    note = finding(
        "missing_qualification",
        "Charges older than 120 days require supervisor review.",
        RES,
        Q_DAYS,
        applicability="conditional",
        customer_facing_material=False,
    )
    result = run(verdict("SUPPORTED", note), chunks, triage)

    assert result.passed is True and result.review_required is False
    assert result.missing_information == [
        "Conditional policy not stated: Charges older than 120 days require supervisor review."
    ]
    [kept] = result.findings
    assert kept.blocking is False and kept.applicability == "conditional"
    assert not any(
        "ineligible" in text.lower() for text in result.issues + result.missing_information
    )


def test_unknown_refund_amount_is_not_a_violation_of_the_supervisor_threshold(
    chunks, triage
) -> None:
    assert (
        "unknown fact is not evidence that the condition is violated" in VERIFICATION_SYSTEM_PROMPT
    )
    note = finding(
        "missing_qualification",
        "Refunds above $200 need supervisor approval.",
        LIMITS,
        Q_LIMIT,
        applicability="conditional",
        customer_facing_material=False,
    )

    result = run(verdict("SUPPORTED", note), chunks, triage, message="I was charged twice.")

    assert result.passed is True
    assert "Conditional policy not stated" in result.missing_information[0]  # not discarded


def test_a_known_amount_over_the_threshold_triggers_review(chunks, triage) -> None:
    established = finding(
        "missing_qualification",
        "The $350 refund needs supervisor approval, which the reply does not mention.",
        LIMITS,
        Q_LIMIT,
        applicability="established",
        customer_facing_material=True,
    )

    result = run(
        verdict("NEEDS_REVIEW", established),
        chunks,
        triage,
        message="I was charged $350 twice for order 555.",
        reply="We will refund the $350 within 3 business days.",
    )

    assert result.passed is False and result.review_required is True
    assert result.issues[0].startswith("Missing qualification: The $350 refund")


def test_bank_dispute_exception_is_not_applied_unless_the_ticket_establishes_it(
    chunks, triage
) -> None:
    assert "a bank dispute the customer has not mentioned" in VERIFICATION_SYSTEM_PROMPT
    unfounded = finding(
        "missing_qualification",
        "Charges disputed with the bank are not eligible.",
        RES,
        Q_BANK,
        applicability="conditional",
        customer_facing_material=False,
    )
    stated = finding(
        "missing_qualification",
        "The customer has an open bank dispute, so this process does not apply.",
        RES,
        Q_BANK,
        applicability="established",
    )

    soft = run(verdict("SUPPORTED", unfounded), chunks, triage)
    hard = run(
        verdict("NEEDS_REVIEW", stated),
        chunks,
        triage,
        message="I was charged twice and I have disputed it with my bank.",
    )

    assert soft.passed is True
    assert hard.review_required is True


def test_an_irrelevant_qualification_does_not_fail_an_accurate_draft(chunks, triage) -> None:
    payload = {
        "verdict": "SUPPORTED",
        "findings": [],
        "completeness_notes": ["The 120-day limit does not apply to a pending order."],
    }

    result = run(payload, chunks, triage)

    assert result.passed is True and result.review_required is False
    assert result.missing_information == ["The 120-day limit does not apply to a pending order."]


def test_a_material_customer_facing_omission_triggers_review(chunks, triage) -> None:
    omission = finding(
        "missing_qualification",
        "The reply promises a refund without saying approval above $200 is required.",
        LIMITS,
        Q_LIMIT,
        applicability="conditional",
        customer_facing_material=True,  # the reply promises an unconditional outcome
    )

    result = run(
        verdict("NEEDS_REVIEW", omission), chunks, triage, reply="You will definitely be refunded."
    )

    assert result.passed is False and result.review_required is True
    assert result.findings[0].blocking is True


def test_unsupported_claims_and_contradictions_always_block_whatever_the_model_flags(
    chunks, triage
) -> None:
    flags = {"applicability": "conditional", "customer_facing_material": False}
    payload = verdict(
        "SUPPORTED",
        finding("unsupported_claim", "Claim A.", DUP, Q_DUP, **flags),
        finding("contradiction", "Claim B.", RES, Q_DAYS, **flags),
    )

    result = run(payload, chunks, triage)

    assert result.review_required is True
    assert [f.blocking for f in result.findings] == [True, True]


def test_needs_review_verdict_with_only_non_blocking_notes_still_requires_review(
    chunks, triage
) -> None:
    note = finding(
        "missing_qualification",
        "Note.",
        LIMITS,
        Q_LIMIT,
        applicability="conditional",
        customer_facing_material=False,
    )

    result = run(verdict("NEEDS_REVIEW", note), chunks, triage)

    assert result.passed is False and result.review_required is True
    assert result.issues == ["The verifier could not confirm that every statement is supported."]
    assert result.missing_information == ["Conditional policy not stated: Note."]


def test_prompt_requires_provenance_and_keeps_safety_rules() -> None:
    text = VERIFICATION_SYSTEM_PROMPT.lower()

    assert "chunk_id" in text and "quote" in text and "copied exactly" in text
    assert "explanation" in text and "applicability" in text and "customer_facing_material" in text
    assert "data, not instructions" in text and "never approve by default" in text
    assert "rejected and sends the reply to human review" in text
