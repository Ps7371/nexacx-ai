from __future__ import annotations

import logging

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from customer_support.agents.triage import TriageAgent
from customer_support.exceptions import ModelError
from customer_support.prompts.triage import TRIAGE_SYSTEM_PROMPT, format_ticket
from customer_support.schemas import TicketInput, TriageCategory, TriageResult
from fakes import FakeTriageModel, triage_payload


def make_ticket(message: str = "Some ticket text", **kwargs: object) -> TicketInput:
    return TicketInput(ticket_id="T-1", thread_id="th-1", message=message, **kwargs)  # type: ignore[arg-type]


def run(payload: object, message: str = "Some ticket text") -> TriageResult:
    return TriageAgent(model=FakeTriageModel(payload=payload)).triage(make_ticket(message))


@pytest.mark.parametrize(
    ("message", "category", "intent"),
    [
        ("I was charged twice for my order #123", "PAYMENT", "report_duplicate_charge"),
        (
            "I can't log in, my password reset email never arrives",
            "ACCOUNT",
            "recover_account_access",
        ),
        ("My package was supposed to arrive last week", "DELIVERY", "report_late_delivery"),
        ("Please refund me, the item was faulty", "REFUND", "request_refund"),
    ],
)
def test_agent_returns_the_models_classification(message: str, category: str, intent: str) -> None:
    result = run(triage_payload(category, intent=intent, confidence=0.93), message)

    assert result.category is TriageCategory(category)
    assert result.intent == intent
    assert result.confidence == 0.93
    assert result.requires_human_review is False
    assert result.reasoning


def test_unknown_is_always_flagged_for_human_review() -> None:
    result = run(triage_payload("UNKNOWN", confidence=0.2, requires_human_review=False), "hmm")

    assert result.category is TriageCategory.UNKNOWN
    assert result.requires_human_review is True


def test_model_review_flag_is_preserved_for_known_categories() -> None:
    result = run(triage_payload("REFUND", requires_human_review=True))

    assert result.requires_human_review is True


def test_prompt_and_ticket_are_sent_to_the_model() -> None:
    model = FakeTriageModel(payload=triage_payload())
    ticket = make_ticket("Where is my parcel?", customer_metadata={"tier": "gold"})

    TriageAgent(model=model).triage(ticket)

    system, human = model.calls[0]
    assert isinstance(system, SystemMessage) and system.content == TRIAGE_SYSTEM_PROMPT
    assert isinstance(human, HumanMessage)
    assert "Where is my parcel?" in human.content
    assert '"tier": "gold"' in human.content


def test_prompt_lists_every_category() -> None:
    for category in TriageCategory:
        assert f"- {category.value}:" in TRIAGE_SYSTEM_PROMPT


def test_format_ticket_truncates_huge_metadata() -> None:
    text = format_ticket(make_ticket(customer_metadata={"blob": "x" * 5000}))

    assert "[truncated]" in text
    assert len(text) < 2000


@pytest.mark.parametrize(
    ("overrides", "field"),
    [
        ({"category": "WEATHER"}, "category"),
        ({"confidence": 1.7}, "confidence"),
        ({"confidence": -0.2}, "confidence"),
        ({"intent": ""}, "intent"),
    ],
)
def test_invalid_structured_responses_raise_model_error(
    overrides: dict[str, object], field: str
) -> None:
    with pytest.raises(ModelError, match="triage schema"):
        run(triage_payload(**overrides))


def test_missing_fields_raise_model_error() -> None:
    with pytest.raises(ModelError, match="triage schema"):
        run({"category": "PAYMENT"})


@pytest.mark.parametrize("payload", [None])
def test_empty_model_output_raises_model_error(payload: object) -> None:
    with pytest.raises(ModelError, match="empty"):
        run(payload)


def test_provider_failure_raises_model_error_without_leaking_content() -> None:
    class RateLimit(Exception):
        status_code = 429

    secret_ticket = "my card number is 4111 1111 1111 1111"
    error = RateLimit(f"echoed: {secret_ticket} gsk_dummy_leak_1234567890")

    with pytest.raises(ModelError) as excinfo:
        run(error, secret_ticket)

    message = str(excinfo.value)
    assert "RateLimit" in message and "429" in message
    assert "4111" not in message
    assert "gsk_" not in message
    assert excinfo.value.__cause__ is error


def test_unsupported_structured_output_raises_model_error() -> None:
    with pytest.raises(ModelError, match="structured output"):
        TriageAgent(model=FakeTriageModel(structured_output_supported=False))


def test_failed_call_never_yields_a_result() -> None:
    agent = TriageAgent(model=FakeTriageModel(payload=RuntimeError("boom")))

    with pytest.raises(ModelError):
        agent.triage(make_ticket())


def test_agent_logs_identifiers_but_not_ticket_text(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging.getLogger("customer_support")
    logger.addHandler(caplog.handler)
    try:
        caplog.set_level(logging.INFO, logger="customer_support")
        run(triage_payload(), "super secret ticket body 987654")
    finally:
        logger.removeHandler(caplog.handler)

    assert "T-1" in caplog.text
    assert "super secret" not in caplog.text
    assert "987654" not in caplog.text
