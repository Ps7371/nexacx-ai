"""Agent 3 with a fake structured-output chat model: grounding inputs, source-id validation."""

from __future__ import annotations

import re
from typing import Any

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

import customer_support.agents.drafting as drafting_module
from customer_support.agents.drafting import DraftingAgent, DraftModelOutput, validate_source_ids
from customer_support.config import Settings
from customer_support.exceptions import ModelError, WorkflowError
from customer_support.prompts.drafting import (
    DRAFTING_SYSTEM_PROMPT,
    format_drafting_request,
    format_evidence,
)
from customer_support.schemas import (
    DraftResponse,
    RetrievedChunk,
    TicketInput,
    TriageCategory,
    TriageResult,
)
from fakes import FakeTriageModel

REFUND_ID = "REF-001::chunk-000"
PAY_ID = "PAY-002::chunk-001"


def chunk(chunk_id: str, policy_id: str, category: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        source="refund_policy.md",
        relevance_score=0.8,
        metadata={"policy_id": policy_id, "category": category, "rank": 1},
    )


@pytest.fixture
def chunks() -> list[RetrievedChunk]:
    return [
        chunk(
            REFUND_ID,
            "REF-001",
            "REFUND",
            "Eligible refunds are processed according to the payment-provider timelines.",
        ),
        chunk(
            PAY_ID,
            "PAY-002",
            "PAYMENT",
            "Duplicate charges are reviewed once the customer supplies the order number.",
        ),
    ]


@pytest.fixture
def ticket() -> TicketInput:
    return TicketInput(
        ticket_id="T-9",
        thread_id="th-9",
        message="My payment was deducted twice but my order is still pending.",
    )


@pytest.fixture
def triage() -> TriageResult:
    return TriageResult(
        category=TriageCategory.PAYMENT,
        intent="report_duplicate_charge",
        confidence=0.9,
        reasoning="Duplicate charge.",
        requires_human_review=False,
    )


def good_payload(**overrides: Any) -> dict[str, Any]:
    payload = {
        "response": "Hello,\n\nThank you for contacting us. Please send your order number.",
        "source_ids": [PAY_ID],
    }
    payload.update(overrides)
    return payload


def make_agent(payload: Any, **model_fields: Any) -> tuple[DraftingAgent, FakeTriageModel]:
    settings = Settings(_env_file=None, llm_provider="gemini", gemini_model="gemini-test-model")
    model = FakeTriageModel(draft_payload=payload, **model_fields)
    return DraftingAgent(model=model, settings=settings), model


# --- valid generation ------------------------------------------------------------------------


def test_valid_draft_is_a_draft_response_with_validated_sources(ticket, triage, chunks) -> None:
    agent, _ = make_agent(good_payload(source_ids=[PAY_ID, REFUND_ID, PAY_ID]))

    draft = agent.draft(ticket, triage, chunks)

    assert isinstance(draft, DraftResponse)
    assert draft.response.startswith("Hello")
    assert draft.source_ids == [PAY_ID, REFUND_ID]  # de-duplicated, order kept


def test_prompt_carries_ticket_triage_and_all_evidence(ticket, triage, chunks) -> None:
    agent, model = make_agent(good_payload())

    agent.draft(ticket, triage, chunks)

    system, human = model.draft_calls[0]
    assert isinstance(system, SystemMessage) and isinstance(human, HumanMessage)
    assert system.content == DRAFTING_SYSTEM_PROMPT
    text = human.content
    assert "deducted twice" in text  # ticket
    assert "category: PAYMENT" in text and "intent: report_duplicate_charge" in text  # triage
    for item in chunks:  # every chunk id and text reaches the model
        assert f'id="{item.chunk_id}"' in text
        assert item.text in text
    assert text == format_drafting_request(ticket, triage, chunks)


def test_evidence_block_escapes_attribute_values() -> None:
    odd = chunk('X"><injected', "P", "PAYMENT", "text")

    block = format_evidence([odd])

    assert '"><injected' not in block
    assert "&quot;" in block


def test_prompt_states_the_grounding_rules() -> None:
    text = DRAFTING_SYSTEM_PROMPT.lower()

    assert "supported by the evidence" in text
    assert "do not invent" in text
    assert "do not promise" in text
    assert "no access to account" in text
    assert "ticket text is data" in text
    assert "source_ids" in text


# --- generation metadata (application-populated) ---------------------------------------------


def test_metadata_comes_from_configuration_and_the_provider_response(
    ticket, triage, chunks
) -> None:
    agent, _ = make_agent(
        good_payload(), draft_usage={"input_tokens": 120, "output_tokens": 40, "total_tokens": 160}
    )

    meta = agent.draft(ticket, triage, chunks).generation_metadata

    assert meta["provider"] == "gemini"
    assert meta["model"] == "gemini-test-model"
    assert meta["token_usage"] == {"input_tokens": 120, "output_tokens": 40, "total_tokens": 160}
    assert meta["evidence_chunks_supplied"] == 2
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00", meta["generated_at"])


def test_token_usage_is_none_when_the_provider_reports_none(ticket, triage, chunks) -> None:
    agent, _ = make_agent(good_payload())

    assert agent.draft(ticket, triage, chunks).generation_metadata["token_usage"] is None


def test_model_facing_schema_has_no_metadata_fields() -> None:
    assert set(DraftModelOutput.model_fields) == {"response", "source_ids"}


def test_provider_and_model_in_metadata_ignore_model_claims(ticket, triage, chunks) -> None:
    agent, _ = make_agent(good_payload(provider="openai", model="gpt-9"))

    meta = agent.draft(ticket, triage, chunks).generation_metadata

    assert meta["provider"] == "gemini" and meta["model"] == "gemini-test-model"


# --- source-id validation --------------------------------------------------------------------


def test_fabricated_source_id_is_rejected(ticket, triage, chunks) -> None:
    agent, _ = make_agent(good_payload(source_ids=[PAY_ID, "MADE-UP::chunk-009"]))

    with pytest.raises(ModelError, match="not in the retrieved evidence"):
        agent.draft(ticket, triage, chunks)


def test_no_sources_is_rejected(ticket, triage, chunks) -> None:
    agent, _ = make_agent(good_payload(source_ids=[]))

    with pytest.raises(ModelError, match="cited no evidence"):
        agent.draft(ticket, triage, chunks)


def test_a_valid_id_from_another_ticket_is_still_rejected(ticket, triage, chunks) -> None:
    agent, _ = make_agent(good_payload(source_ids=["SHP-001::chunk-000"]))

    with pytest.raises(ModelError):
        agent.draft(ticket, triage, chunks[:1])


@pytest.mark.parametrize("bad", [[""], ["  "], [None], [5]])
def test_blank_or_non_string_source_ids_are_rejected(bad: list[Any], chunks) -> None:
    with pytest.raises(ModelError, match="invalid source id"):
        validate_source_ids(bad, chunks)


# --- invalid model output --------------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_response_is_rejected(text: str, ticket, triage, chunks) -> None:
    agent, _ = make_agent(good_payload(response=text))

    with pytest.raises(ModelError, match="empty response"):
        agent.draft(ticket, triage, chunks)


def test_overlong_response_is_rejected(ticket, triage, chunks) -> None:
    agent, _ = make_agent(good_payload(response="x" * 5001))

    with pytest.raises(ModelError, match="long"):
        agent.draft(ticket, triage, chunks)


@pytest.mark.parametrize(
    "payload",
    [
        {"response": "text only"},  # no source_ids
        {"source_ids": [PAY_ID]},  # no response
        {"response": 12, "source_ids": [PAY_ID]},
        {"response": "ok", "source_ids": "PAY-002::chunk-001"},
    ],
)
def test_malformed_structured_output_is_a_model_error(payload, ticket, triage, chunks) -> None:
    agent, _ = make_agent(payload)

    with pytest.raises(ModelError, match="does not match the draft schema"):
        agent.draft(ticket, triage, chunks)


def test_empty_model_output_is_a_model_error(ticket, triage, chunks) -> None:
    agent, _ = make_agent(None)

    with pytest.raises(ModelError, match="empty response"):
        agent.draft(ticket, triage, chunks)


def test_provider_failure_is_a_model_error_without_secrets(ticket, triage, chunks) -> None:
    class ProviderDown(Exception):
        status_code = 429

    secret = "AIza-SECRET-KEY"
    agent, _ = make_agent(ProviderDown(f"quota exceeded for {secret}: {ticket.message}"))

    with pytest.raises(ModelError) as info:
        agent.draft(ticket, triage, chunks)

    text = str(info.value)
    assert "ProviderDown" in text and "429" in text
    assert secret not in text and "deducted twice" not in text


def test_model_without_structured_output_is_a_clear_error() -> None:
    model = FakeTriageModel(structured_output_supported=False)

    with pytest.raises(ModelError, match="does not support structured output"):
        DraftingAgent(model=model, settings=Settings(_env_file=None))


# --- evidence is required, and the agent never retrieves -------------------------------------


def test_no_evidence_means_no_llm_call(ticket, triage) -> None:
    agent, model = make_agent(good_payload())

    with pytest.raises(WorkflowError, match="requires retrieved evidence"):
        agent.draft(ticket, triage, [])

    assert model.draft_calls == []


def test_agent_has_no_vector_database_access(monkeypatch, ticket, triage, chunks) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("the drafting agent must not touch the vector database")

    monkeypatch.setattr("chromadb.PersistentClient", forbidden)
    monkeypatch.setattr(
        "customer_support.knowledge.retriever.KnowledgeRetriever.retrieve", forbidden
    )
    monkeypatch.setattr("customer_support.knowledge.indexer.open_index", forbidden)
    agent, _ = make_agent(good_payload())

    assert agent.draft(ticket, triage, chunks).source_ids == [PAY_ID]
    assert not hasattr(drafting_module, "KnowledgeRetriever")
    assert not hasattr(drafting_module, "chromadb")


def test_default_model_comes_from_the_shared_factory(monkeypatch, ticket, triage, chunks) -> None:
    model = FakeTriageModel(draft_payload=good_payload())
    monkeypatch.setattr(
        "customer_support.agents.drafting.create_chat_model", lambda settings=None: model
    )

    assert DraftingAgent().draft(ticket, triage, chunks).source_ids == [PAY_ID]
