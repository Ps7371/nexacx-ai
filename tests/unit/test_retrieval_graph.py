"""Phase 3C graph: triage -> retrieval agent -> real ToolNode -> capture (all offline)."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool as lc_tool

from customer_support.agents.retrieval import RetrievalAgent
from customer_support.agents.triage import TriageAgent
from customer_support.exceptions import RetrievalError, WorkflowError
from customer_support.graph.builder import (
    CAPTURE_NODE,
    RETRIEVAL_AGENT_NODE,
    TOOLS_NODE,
    TRIAGE_NODE,
    build_graph,
    build_support_graph,
    build_triage_graph,
    make_capture_node,
    run_support_workflow,
)
from customer_support.schemas import (
    RetrievalStatus,
    RetrievedChunk,
    TicketInput,
    TriageCategory,
)
from customer_support.tools.knowledge_base import (
    TOOL_NAME,
    SearchKnowledgeBaseInput,
    create_knowledge_base_tool,
)
from fakes import FakeToolCallingModel, make_tool_call, triage_payload


def chunk(policy_id: str = "REF-001", category: str = "REFUND") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{policy_id}::chunk-000",
        text=f"Policy text for {policy_id}.",
        source="refund_policy.md",
        relevance_score=0.8,
        metadata={"policy_id": policy_id, "category": category, "rank": 1},
    )


class StubRetriever:
    def __init__(self, result: list[RetrievedChunk] | Exception) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []

    def retrieve(self, query: str, category: Any = "unset", top_k: int = 5):
        self.calls.append({"query": query, "category": category, "top_k": top_k})
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def make_ticket(ticket_id: str = "T-1", message: str = "I was charged twice.") -> TicketInput:
    return TicketInput(ticket_id=ticket_id, thread_id=f"th-{ticket_id}", message=message)


def make_graph(
    result: list[RetrievedChunk] | Exception | None = None,
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    triage: dict[str, Any] | Exception | None = None,
    tool: Any = None,
):
    retriever = StubRetriever([chunk()] if result is None else result)
    tool = tool if tool is not None else create_knowledge_base_tool(retriever)  # type: ignore[arg-type]
    model = FakeToolCallingModel(
        payload=triage if triage is not None else triage_payload("PAYMENT"),
        tool_calls=tool_calls,
    )
    graph = build_support_graph(TriageAgent(model), RetrievalAgent(tool, model=model), tool)
    return graph, model, retriever


# --- structure -------------------------------------------------------------------------------


def test_graph_has_the_expected_nodes_and_uses_a_real_tool_node() -> None:
    graph, _, _ = make_graph()

    nodes = set(graph.get_graph().nodes)
    assert {TRIAGE_NODE, RETRIEVAL_AGENT_NODE, TOOLS_NODE, CAPTURE_NODE} <= nodes
    from langgraph.prebuilt import ToolNode

    assert isinstance(graph.nodes[TOOLS_NODE].bound, ToolNode)


def test_triage_only_graph_is_preserved() -> None:
    model = FakeToolCallingModel(payload=triage_payload("PAYMENT"))

    graph = build_graph(TriageAgent(model))

    assert build_triage_graph is build_graph
    assert set(graph.get_graph().nodes) == {"__start__", TRIAGE_NODE, "__end__"}
    assert graph.invoke({"ticket": make_ticket()})["triage_result"].category is (
        TriageCategory.PAYMENT
    )


# --- success ---------------------------------------------------------------------------------


def test_success_runs_tool_node_and_captures_validated_evidence() -> None:
    graph, model, retriever = make_graph(
        [chunk("REF-001", "REFUND"), chunk("PAY-002", "PAYMENT")],
        tool_calls=[make_tool_call("duplicate charge refund", top_k=4, call_id="call-xyz")],
    )

    state = run_support_workflow(make_ticket(), graph)

    # the tool really ran, once, unfiltered, with the model's own arguments
    assert retriever.calls == [{"query": "duplicate charge refund", "category": None, "top_k": 4}]
    ai, tool_message = state["retrieval_messages"]
    assert isinstance(ai, AIMessage) and ai.tool_calls[0]["id"] == "call-xyz"
    assert isinstance(tool_message, ToolMessage)
    assert tool_message.tool_call_id == "call-xyz"
    assert tool_message.name == TOOL_NAME
    assert tool_message.status == "success"
    # state
    assert state["retrieval_status"] is RetrievalStatus.SUCCESS
    assert state["retrieval_query"] == "duplicate charge refund"
    assert state["tool_call_count"] == 1
    assert [c.metadata["policy_id"] for c in state["retrieved_context"]] == ["REF-001", "PAY-002"]
    assert all(isinstance(c, RetrievedChunk) for c in state["retrieved_context"])
    assert state["triage_result"].category is TriageCategory.PAYMENT
    assert "workflow_error" not in state
    # forced named tool choice reached the model; exactly one tool-calling LLM request
    assert model.bind_records == [{"tools": [TOOL_NAME], "tool_choice": TOOL_NAME}]
    assert len(model.requests) == 1


def test_no_extra_llm_call_after_the_tool_runs() -> None:
    graph, model, _ = make_graph()

    run_support_workflow(make_ticket(), graph)

    # one structured triage call + one tool-selection call, nothing after the ToolNode
    assert len(model.calls) == 1
    assert len(model.requests) == 1


def test_category_does_not_filter_the_search() -> None:
    graph, _, retriever = make_graph(triage=triage_payload("DELIVERY"))

    run_support_workflow(make_ticket(), graph)

    assert retriever.calls[0]["category"] is None


# --- no results is not a failure -------------------------------------------------------------


def test_empty_retrieval_is_no_results_not_failed() -> None:
    graph, _, _ = make_graph([])

    state = run_support_workflow(make_ticket(), graph)  # does not raise

    assert state["retrieval_status"] is RetrievalStatus.NO_RESULTS
    assert state["retrieved_context"] == []
    assert state["tool_call_count"] == 1
    assert "workflow_error" not in state
    assert state["retrieval_messages"][1].status == "success"


# --- failures --------------------------------------------------------------------------------


def test_tool_failure_is_failed_and_carries_no_evidence() -> None:
    graph, _, retriever = make_graph(RetrievalError("The knowledge base has not been built."))

    state = graph.invoke({"ticket": make_ticket()})

    assert len(retriever.calls) == 1
    tool_message = state["retrieval_messages"][1]
    assert tool_message.status == "error"
    assert tool_message.tool_call_id == state["retrieval_messages"][0].tool_calls[0]["id"]
    assert state["retrieval_status"] is RetrievalStatus.FAILED
    assert state["tool_call_count"] == 1
    assert "has not been built" in state["workflow_error"]
    assert state.get("retrieved_context") is None
    with pytest.raises(WorkflowError, match="has not been built"):
        run_support_workflow(make_ticket(), graph)


def test_unexpected_tool_exception_is_sanitized() -> None:
    graph, _, _ = make_graph(RuntimeError("password=hunter2 ticket: I was charged twice"))

    state = graph.invoke({"ticket": make_ticket()})

    assert state["retrieval_status"] is RetrievalStatus.FAILED
    assert "hunter2" not in state["workflow_error"]
    assert "charged twice" not in state["workflow_error"]
    assert "RuntimeError" in state["workflow_error"]


@pytest.mark.parametrize("bad_output", ["not json", '{"status": "ok"}', "[]"])
def test_invalid_tool_result_is_failed_not_success(bad_output: str) -> None:
    @lc_tool(TOOL_NAME, args_schema=SearchKnowledgeBaseInput)
    def broken(query: str, top_k: int = 5) -> str:
        """Returns garbage."""
        return bad_output

    graph, _, _ = make_graph(tool=broken)

    state = graph.invoke({"ticket": make_ticket()})

    assert state["retrieval_status"] is RetrievalStatus.FAILED
    assert state["tool_call_count"] == 1
    assert "workflow_error" in state
    assert state.get("retrieved_context") is None


def test_malformed_chunk_in_tool_result_fails_instead_of_being_dropped() -> None:
    @lc_tool(TOOL_NAME, args_schema=SearchKnowledgeBaseInput)
    def partial(query: str, top_k: int = 5) -> str:
        """One valid and one malformed result."""
        import json

        good = {
            "rank": 1,
            "chunk_id": "A::chunk-000",
            "text": "t",
            "source": "a.md",
            "relevance_score": 0.5,
            "policy_id": "A",
            "category": "REFUND",
            "metadata": {"policy_id": "A", "category": "REFUND"},
        }
        bad = {**good, "chunk_id": "B::chunk-000", "relevance_score": 7}
        return json.dumps({"status": "ok", "query": query, "count": 2, "results": [good, bad]})

    graph, _, _ = make_graph(tool=partial)

    state = graph.invoke({"ticket": make_ticket()})

    assert state["retrieval_status"] is RetrievalStatus.FAILED
    assert "#2 is malformed" in state["workflow_error"]
    assert state.get("retrieved_context") is None


def test_missing_tool_call_fails_before_the_tool_node_runs() -> None:
    graph, _, retriever = make_graph(tool_calls=[])

    state = graph.invoke({"ticket": make_ticket()})

    assert retriever.calls == []
    assert state["retrieval_status"] is RetrievalStatus.FAILED
    assert state["tool_call_count"] == 0
    assert "did not request" in state["workflow_error"]
    assert "retrieval_messages" not in state or state["retrieval_messages"] == []


def test_multiple_tool_calls_are_rejected_and_nothing_runs() -> None:
    graph, _, retriever = make_graph(
        tool_calls=[make_tool_call("a", call_id="1"), make_tool_call("b", call_id="2")]
    )

    state = graph.invoke({"ticket": make_ticket()})

    assert retriever.calls == []
    assert state["retrieval_status"] is RetrievalStatus.FAILED
    assert state["tool_call_count"] == 0


def test_triage_failure_stops_the_workflow_before_retrieval() -> None:
    graph, model, retriever = make_graph(triage=RuntimeError("provider down"))

    state = graph.invoke({"ticket": make_ticket()})

    assert "workflow_error" in state
    assert "triage_result" not in state
    assert model.requests == []  # the retrieval model was never asked
    assert retriever.calls == []
    assert "retrieval_status" not in state


def test_run_support_workflow_raises_on_failure() -> None:
    graph, _, _ = make_graph(tool_calls=[])

    with pytest.raises(WorkflowError, match="did not request"):
        run_support_workflow(make_ticket(), graph)


# --- capture node (direct) -------------------------------------------------------------------


def _ai(call_id: str = "c1") -> AIMessage:
    return AIMessage(content="", tool_calls=[make_tool_call("q", call_id=call_id)])


def test_capture_rejects_a_tool_message_with_another_call_id() -> None:
    state = {
        "retrieval_messages": [
            _ai("c1"),
            ToolMessage(content="{}", tool_call_id="other", name=TOOL_NAME),
        ]
    }

    update = make_capture_node()(state)

    assert update["retrieval_status"] is RetrievalStatus.FAILED
    assert update["tool_call_count"] == 0
    assert "no result message" in update["workflow_error"]


def test_capture_without_any_messages_fails() -> None:
    update = make_capture_node()({})

    assert update["retrieval_status"] is RetrievalStatus.FAILED
    assert update["tool_call_count"] == 0


def test_capture_rejects_a_result_from_an_unexpected_tool() -> None:
    state = {
        "retrieval_messages": [
            _ai("c1"),
            ToolMessage(content="{}", tool_call_id="c1", name="another_tool"),
        ]
    }

    update = make_capture_node()(state)

    assert update["retrieval_status"] is RetrievalStatus.FAILED
    assert "unexpected tool" in update["workflow_error"]


def test_capture_rejects_a_duplicated_tool_execution() -> None:
    tool_message = ToolMessage(content="{}", tool_call_id="c1", name=TOOL_NAME)
    state = {
        "retrieval_messages": [_ai("c1"), tool_message, tool_message.model_copy(update={"id": "x"})]
    }

    update = make_capture_node()(state)

    assert update["retrieval_status"] is RetrievalStatus.FAILED
    assert update["tool_call_count"] == 2


# --- isolation -------------------------------------------------------------------------------


def test_consecutive_tickets_do_not_share_retrieval_state() -> None:
    graph, _, retriever = make_graph()
    retriever.result = [chunk("REF-001", "REFUND")]
    first = run_support_workflow(make_ticket("T-1", "first"), graph)
    retriever.result = []
    second = run_support_workflow(make_ticket("T-2", "second"), graph)

    assert first["retrieval_status"] is RetrievalStatus.SUCCESS
    assert second["retrieval_status"] is RetrievalStatus.NO_RESULTS
    assert second["retrieved_context"] == []
    assert first["ticket"].ticket_id == "T-1" and second["ticket"].ticket_id == "T-2"
    assert len(first["retrieval_messages"]) == len(second["retrieval_messages"]) == 2
    assert first["tool_call_count"] == second["tool_call_count"] == 1
