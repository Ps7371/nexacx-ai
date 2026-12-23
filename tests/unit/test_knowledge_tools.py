"""The ``search_knowledge_base`` tool, with a stub retriever (no index, no embeddings)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.tools import BaseTool, ToolException

from customer_support.exceptions import RetrievalError, WorkflowError
from customer_support.schemas import RetrievedChunk
from customer_support.tools.knowledge_base import (
    TOOL_NAME,
    SearchKnowledgeBaseInput,
    create_knowledge_base_tool,
    handle_tool_error,
    parse_search_result,
)


def chunk(
    chunk_id: str = "REF-001::chunk-000",
    policy_id: str = "REF-001",
    category: str = "REFUND",
    score: float = 0.8,
    **metadata: Any,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text="Refunds are issued to the original payment method within 5-7 days.",
        source="refund_policy.md",
        relevance_score=score,
        metadata={"policy_id": policy_id, "category": category, "rank": 1, **metadata},
    )


class StubRetriever:
    def __init__(self, chunks: list[RetrievedChunk] | Exception) -> None:
        self.chunks = chunks
        self.calls: list[dict[str, Any]] = []

    def retrieve(self, query: str, category: Any = "unset", top_k: int = 5):
        self.calls.append({"query": query, "category": category, "top_k": top_k})
        if isinstance(self.chunks, Exception):
            raise self.chunks
        return self.chunks


def make_tool(chunks: list[RetrievedChunk] | Exception) -> tuple[BaseTool, StubRetriever]:
    retriever = StubRetriever(chunks)
    return create_knowledge_base_tool(retriever), retriever  # type: ignore[arg-type]


# --- definition ------------------------------------------------------------------------------


def test_tool_name_and_model_visible_schema() -> None:
    tool, _ = make_tool([])

    assert tool.name == TOOL_NAME == "search_knowledge_base"
    schema = tool.args_schema.model_json_schema()  # type: ignore[union-attr]
    assert set(schema["properties"]) == {"query", "top_k"}
    assert schema["required"] == ["query"]
    assert schema["properties"]["top_k"]["default"] == 5
    assert tool.description


def test_no_category_or_state_argument_is_exposed_to_the_model() -> None:
    tool, _ = make_tool([])

    assert "category" not in tool.args
    assert set(tool.args) == {"query", "top_k"}


# --- successful calls ------------------------------------------------------------------------


def test_search_is_unfiltered_and_returns_structured_json() -> None:
    tool, retriever = make_tool([chunk(), chunk("PAY-002::chunk-001", "PAY-002", "PAYMENT", 0.6)])

    output = tool.invoke({"query": "  duplicate charge refund  ", "top_k": 3})

    assert retriever.calls == [
        {"query": "  duplicate charge refund  ", "category": None, "top_k": 3}
    ]
    payload = json.loads(output)
    assert payload["status"] == "ok"
    assert payload["category_filter"] is None
    assert payload["query"] == "duplicate charge refund"
    assert payload["count"] == 2
    first = payload["results"][0]
    assert set(first) == {
        "rank",
        "chunk_id",
        "text",
        "source",
        "relevance_score",
        "policy_id",
        "category",
        "metadata",
    }
    assert first["policy_id"] == "REF-001"
    assert first["category"] == "REFUND"
    assert first["source"] == "refund_policy.md"
    assert first["relevance_score"] == 0.8


def test_default_top_k_is_five() -> None:
    tool, retriever = make_tool([chunk()])

    tool.invoke({"query": "refund"})

    assert retriever.calls[0]["top_k"] == 5


def test_empty_retrieval_is_a_successful_empty_result() -> None:
    tool, _ = make_tool([])

    payload = json.loads(tool.invoke({"query": "something unrelated"}))

    assert payload["status"] == "ok"
    assert payload["count"] == 0
    assert payload["results"] == []


# --- argument validation ---------------------------------------------------------------------


@pytest.mark.parametrize("top_k", [0, -1, 21, 1000])
def test_invalid_top_k_is_rejected_before_retrieval(top_k: int) -> None:
    tool, retriever = make_tool([chunk()])

    with pytest.raises(Exception, match=r"top_k|validation"):
        tool.invoke({"query": "refund", "top_k": top_k})

    assert retriever.calls == []


def test_missing_query_is_rejected() -> None:
    tool, retriever = make_tool([chunk()])

    with pytest.raises(Exception):  # noqa: B017 - pydantic ValidationError
        tool.invoke({"top_k": 3})

    assert retriever.calls == []


def test_empty_query_becomes_a_tool_error_from_the_retriever() -> None:
    tool, _ = make_tool(RetrievalError("The search query must not be empty."))

    with pytest.raises(ToolException, match="RetrievalError: The search query must not be empty"):
        tool.invoke({"query": "   "})


# --- failures --------------------------------------------------------------------------------


def test_missing_index_is_a_tool_failure_not_an_empty_result() -> None:
    tool, _ = make_tool(RetrievalError("The knowledge base has not been built. Run kb build."))

    with pytest.raises(
        ToolException, match="RetrievalError: The knowledge base has not been built"
    ):
        tool.invoke({"query": "refund"})


def test_unexpected_exception_message_is_not_leaked() -> None:
    secret = "sk-SECRET-should-never-appear"
    tool, _ = make_tool(RuntimeError(f"backend exploded with {secret}"))

    with pytest.raises(ToolException) as info:
        tool.invoke({"query": "refund"})

    assert "RuntimeError" in str(info.value)
    assert secret not in str(info.value)


def test_malformed_chunk_metadata_is_a_tool_failure() -> None:
    bad = RetrievedChunk(chunk_id="X::chunk-000", text="t", source="s.md", relevance_score=0.5)
    tool, _ = make_tool([bad])  # metadata has no policy_id/category

    with pytest.raises(ToolException):
        tool.invoke({"query": "refund"})


def test_handle_tool_error_is_sanitized() -> None:
    assert handle_tool_error(ToolException("RetrievalError: nope")) == "RetrievalError: nope"
    message = handle_tool_error(ValueError("card 4111 1111 1111 1111"))
    assert message == "Tool call failed (ValueError)."
    assert "4111" not in message


# --- parse_search_result ---------------------------------------------------------------------


def good_payload(**overrides: Any) -> dict[str, Any]:
    tool, _ = make_tool([chunk()])
    payload = json.loads(tool.invoke({"query": "refund"}))
    payload.update(overrides)
    return payload


def test_parse_round_trips_into_retrieved_chunks() -> None:
    query, chunks = parse_search_result(json.dumps(good_payload()))

    assert query == "refund"
    assert len(chunks) == 1
    assert isinstance(chunks[0], RetrievedChunk)
    assert chunks[0].chunk_id == "REF-001::chunk-000"
    assert chunks[0].metadata["policy_id"] == "REF-001"


def test_parse_accepts_an_empty_result() -> None:
    query, chunks = parse_search_result(json.dumps(good_payload(count=0, results=[])))

    assert query == "refund"
    assert chunks == []


@pytest.mark.parametrize(
    "content",
    [
        None,
        ["not", "text"],
        "not json at all",
        "[]",
        json.dumps({"status": "error"}),
        json.dumps({"status": "ok", "query": "q"}),
        json.dumps({"status": "ok", "query": "q", "count": 2, "results": []}),
    ],
)
def test_parse_rejects_invalid_content(content: Any) -> None:
    with pytest.raises(WorkflowError):
        parse_search_result(content)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.pop("chunk_id"),
        lambda r: r.update(relevance_score=1.5),
        lambda r: r.update(text=""),
        lambda r: r.update(policy_id="PAY-001"),  # disagrees with metadata
        lambda r: r.update(category="PAYMENT"),  # disagrees with metadata
        lambda r: r.update(metadata="nope"),
    ],
)
def test_parse_rejects_a_malformed_chunk_and_never_drops_it(mutate: Any) -> None:
    payload = good_payload()
    mutate(payload["results"][0])

    with pytest.raises(WorkflowError, match=r"#1 is malformed"):
        parse_search_result(json.dumps(payload))


def test_search_input_schema_validates_directly() -> None:
    assert SearchKnowledgeBaseInput(query="x").top_k == 5
    with pytest.raises(ValueError):
        SearchKnowledgeBaseInput(query="x", top_k=0)
