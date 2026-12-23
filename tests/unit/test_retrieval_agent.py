"""Agent 2 with a fake tool-calling chat model: forced tool choice and tool-call validation."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from customer_support.agents.retrieval import RetrievalAgent, validate_tool_call_message
from customer_support.exceptions import ModelError
from customer_support.prompts.retrieval import RETRIEVAL_SYSTEM_PROMPT, format_retrieval_request
from customer_support.schemas import TicketInput, TriageCategory, TriageResult
from customer_support.tools.knowledge_base import TOOL_NAME, create_knowledge_base_tool
from fakes import FakeToolCallingModel, make_tool_call


class NeverCalledRetriever:
    def retrieve(self, *args: Any, **kwargs: Any) -> list:
        raise AssertionError("the agent must not execute the tool")


@pytest.fixture
def tool():
    return create_knowledge_base_tool(NeverCalledRetriever())  # type: ignore[arg-type]


@pytest.fixture
def ticket() -> TicketInput:
    return TicketInput(
        ticket_id="T-1",
        thread_id="th-1",
        message="I was charged twice for order 555 and want one charge refunded.",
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


# --- binding ---------------------------------------------------------------------------------


def test_tool_is_bound_with_forced_named_tool_choice(tool) -> None:
    model = FakeToolCallingModel()

    RetrievalAgent(tool, model=model)

    assert model.bind_records == [{"tools": [TOOL_NAME], "tool_choice": TOOL_NAME}]


def test_model_without_tool_calling_is_a_clear_error(tool) -> None:
    model = FakeToolCallingModel(tool_calling_supported=False)

    with pytest.raises(ModelError, match="does not support tool calling"):
        RetrievalAgent(tool, model=model)


def test_wrong_tool_is_rejected(tool) -> None:
    class Other:
        name = "something_else"

    with pytest.raises(ModelError, match=TOOL_NAME):
        RetrievalAgent(Other(), model=FakeToolCallingModel())  # type: ignore[arg-type]


def test_default_model_comes_from_the_shared_factory(monkeypatch, tool) -> None:
    model = FakeToolCallingModel()
    monkeypatch.setattr(
        "customer_support.agents.retrieval.create_chat_model", lambda settings=None: model
    )

    RetrievalAgent(tool)

    assert model.bind_records


# --- successful request ----------------------------------------------------------------------


def test_returns_the_models_real_ai_message_with_one_tool_call(tool, ticket, triage) -> None:
    model = FakeToolCallingModel(
        tool_calls=[
            make_tool_call("duplicate card charge refund eligibility", top_k=6, call_id="abc")
        ]
    )

    message = RetrievalAgent(tool, model=model).request_search(ticket, triage)

    assert isinstance(message, AIMessage)
    assert message.tool_calls[0]["name"] == "search_knowledge_base"
    assert message.tool_calls[0]["id"] == "abc"
    assert message.tool_calls[0]["args"] == {
        "query": "duplicate card charge refund eligibility",
        "top_k": 6,
    }


def test_prompt_contains_ticket_and_triage_hints_but_no_answer_instructions(
    tool, ticket, triage
) -> None:
    model = FakeToolCallingModel()

    RetrievalAgent(tool, model=model).request_search(ticket, triage)

    system, human = model.requests[0]
    assert isinstance(system, SystemMessage) and isinstance(human, HumanMessage)
    assert system.content == RETRIEVAL_SYSTEM_PROMPT
    assert "charged twice" in human.content
    assert "category: PAYMENT" in human.content
    assert "intent: report_duplicate_charge" in human.content
    assert human.content == format_retrieval_request(ticket, triage)


def test_prompt_states_the_retrieval_only_rules() -> None:
    text = RETRIEVAL_SYSTEM_PROMPT

    assert "search_knowledge_base" in text
    assert "exactly once" in text
    assert "not filters" in text
    assert "do not draft a reply" in text
    assert "do not include personal data".lower() in text.lower()


def test_the_agent_never_executes_the_tool(tool, ticket, triage) -> None:
    # NeverCalledRetriever raises if the agent ran the tool.
    RetrievalAgent(tool, model=FakeToolCallingModel()).request_search(ticket, triage)


# --- invalid model output --------------------------------------------------------------------


def test_no_tool_call_is_an_error_and_is_not_fabricated(tool, ticket, triage) -> None:
    model = FakeToolCallingModel(tool_calls=[], ai_content="Refunds take 5 days.")

    with pytest.raises(ModelError, match="did not request"):
        RetrievalAgent(tool, model=model).request_search(ticket, triage)


def test_multiple_tool_calls_are_rejected(tool, ticket, triage) -> None:
    model = FakeToolCallingModel(
        tool_calls=[make_tool_call("a", call_id="1"), make_tool_call("b", call_id="2")]
    )

    with pytest.raises(ModelError, match="exactly one"):
        RetrievalAgent(tool, model=model).request_search(ticket, triage)


def test_wrong_tool_name_is_rejected(tool, ticket, triage) -> None:
    model = FakeToolCallingModel(tool_calls=[make_tool_call(name="delete_everything")])

    with pytest.raises(ModelError, match="unexpected tool"):
        RetrievalAgent(tool, model=model).request_search(ticket, triage)


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"top_k": 5},
        {"query": "x", "top_k": 0},
        {"query": "x", "top_k": 99},
        {"query": "x", "top_k": "many"},
        {"query": 123},
        {"query": "   "},
    ],
)
def test_invalid_arguments_are_rejected(tool, ticket, triage, args) -> None:
    model = FakeToolCallingModel(tool_calls=[make_tool_call(args=args)])

    with pytest.raises(ModelError, match=r"invalid arguments|empty search query"):
        RetrievalAgent(tool, model=model).request_search(ticket, triage)


def test_missing_tool_call_id_is_rejected() -> None:
    message = AIMessage.model_construct(
        content="", tool_calls=[{"name": TOOL_NAME, "args": {"query": "x"}, "id": ""}]
    )

    with pytest.raises(ModelError, match="no id"):
        validate_tool_call_message(message)


def test_non_message_response_is_rejected() -> None:
    with pytest.raises(ModelError, match="did not return a chat message"):
        validate_tool_call_message({"tool_calls": []})


def test_provider_failure_is_a_model_error_without_secrets(tool, ticket, triage) -> None:
    class ProviderDown(Exception):
        status_code = 503

    secret = "gsk_SECRET_KEY_VALUE"
    model = FakeToolCallingModel(failure=ProviderDown(f"upstream said {secret} {ticket.message}"))

    with pytest.raises(ModelError) as info:
        RetrievalAgent(tool, model=model).request_search(ticket, triage)

    text = str(info.value)
    assert "ProviderDown" in text and "503" in text
    assert secret not in text
    assert "charged twice" not in text
