from __future__ import annotations

import pytest

from customer_support.agents.triage import TriageAgent
from customer_support.exceptions import WorkflowError
from customer_support.graph.builder import TRIAGE_NODE, build_graph, run_triage
from customer_support.schemas import TicketInput, TriageCategory
from fakes import FakeTriageModel, triage_payload


def make_ticket() -> TicketInput:
    return TicketInput(ticket_id="T-9", thread_id="th-9", message="I was double charged.")


def make_graph(payload: object) -> tuple[object, FakeTriageModel]:
    model = FakeTriageModel(payload=payload)
    return build_graph(TriageAgent(model=model)), model


def test_graph_compiles_with_start_triage_end() -> None:
    graph, _ = make_graph(triage_payload())

    drawn = graph.get_graph()
    assert set(drawn.nodes) == {"__start__", TRIAGE_NODE, "__end__"}
    assert {(e.source, e.target) for e in drawn.edges} == {
        ("__start__", TRIAGE_NODE),
        (TRIAGE_NODE, "__end__"),
    }


def test_valid_ticket_updates_state_with_triage_result() -> None:
    graph, model = make_graph(triage_payload("PAYMENT", confidence=0.88))
    ticket = make_ticket()

    state = graph.invoke({"ticket": ticket})

    assert len(model.calls) == 1  # triage node invoked the agent exactly once
    assert state["ticket"] == ticket
    assert state["triage_result"].category is TriageCategory.PAYMENT
    assert state["triage_result"].confidence == 0.88
    assert "workflow_error" not in state


def test_run_triage_returns_the_result() -> None:
    graph, _ = make_graph(triage_payload("REFUND"))

    assert run_triage(make_ticket(), graph).category is TriageCategory.REFUND


def test_model_failure_is_recorded_without_fake_result() -> None:
    graph, _ = make_graph(RuntimeError("provider down"))

    state = graph.invoke({"ticket": make_ticket()})

    assert "triage_result" not in state
    assert state["workflow_error"].startswith("ModelError")


def test_run_triage_raises_workflow_error_on_failure() -> None:
    graph, _ = make_graph(triage_payload(category="NOPE"))

    with pytest.raises(WorkflowError, match="ModelError"):
        run_triage(make_ticket(), graph)


def test_missing_ticket_in_state_is_a_workflow_error() -> None:
    graph, model = make_graph(triage_payload())

    state = graph.invoke({})

    assert "WorkflowError" in state["workflow_error"]
    assert "triage_result" not in state
    assert model.calls == []


def test_invalid_ticket_dict_in_state_is_reported_without_content() -> None:
    graph, model = make_graph(triage_payload())

    state = graph.invoke({"ticket": {"ticket_id": "", "thread_id": "t", "message": "secret body"}})

    assert "InvalidTicketError" in state["workflow_error"]
    assert "ticket_id" in state["workflow_error"]
    assert "secret body" not in state["workflow_error"]
    assert model.calls == []


def test_ticket_dict_in_state_is_accepted_when_valid() -> None:
    graph, _ = make_graph(triage_payload("DELIVERY"))

    state = graph.invoke({"ticket": {"ticket_id": "T", "thread_id": "t", "message": "late"}})

    assert state["triage_result"].category is TriageCategory.DELIVERY
