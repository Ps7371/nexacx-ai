"""The ``search_knowledge_base`` LangChain tool.

A thin wrapper over the existing ``KnowledgeRetriever`` (LlamaIndex + ChromaDB + local BGE
embeddings). It adds no retrieval logic of its own and always searches the **whole** knowledge
base (``category=None``); category filtering stays available through ``KnowledgeRetriever`` and
``kb query`` for manual experiments.

Only ``query`` and ``top_k`` are visible to the model. Results are returned as a JSON string:

    {"status": "ok", "query": ..., "top_k": ..., "category_filter": null, "count": N,
     "score_type": "exp(-cosine_distance)",
     "results": [{"rank", "chunk_id", "text", "source", "relevance_score",
                  "policy_id", "category", "metadata"}, ...]}

``count == 0`` is a normal, successful "nothing found" answer. A *failure* is reported by raising
``ToolException`` so that LangGraph's ``ToolNode`` produces a ``ToolMessage`` with
``status="error"``; the two cases cannot be confused. ``relevance_score`` keeps the semantics
documented in ``knowledge/retriever.py`` (higher is better; not a probability).
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import BaseTool, ToolException, tool
from pydantic import BaseModel, Field, ValidationError

from customer_support.exceptions import CustomerSupportError, WorkflowError
from customer_support.knowledge.retriever import (
    DEFAULT_TOP_K,
    MAX_TOP_K,
    SCORE_TYPE,
    KnowledgeRetriever,
)
from customer_support.logging_config import get_logger
from customer_support.schemas import RetrievedChunk

logger = get_logger(__name__)

TOOL_NAME = "search_knowledge_base"


class SearchKnowledgeBaseInput(BaseModel):
    """Arguments the model may set. Nothing else (no graph state, no category) is exposed."""

    query: str = Field(
        description=(
            "A specific search query describing the policy topics needed to resolve the "
            "customer's issue (several related topics may be combined). Do not include personal "
            "data such as names, emails or card numbers."
        )
    )
    top_k: int = Field(
        default=DEFAULT_TOP_K,
        ge=1,
        le=MAX_TOP_K,
        description=(
            f"Number of policy passages to return (1-{MAX_TOP_K}). Default {DEFAULT_TOP_K}."
        ),
    )


def create_knowledge_base_tool(retriever: KnowledgeRetriever | None = None) -> BaseTool:
    """Build the tool around ``retriever`` (a new ``KnowledgeRetriever`` if omitted).

    The embedding model and index load lazily on the first call, not at construction.
    """
    service = retriever if retriever is not None else KnowledgeRetriever()

    @tool(TOOL_NAME, args_schema=SearchKnowledgeBaseInput)
    def search_knowledge_base(query: str, top_k: int = DEFAULT_TOP_K) -> str:
        """Search the Lumora customer-support policy knowledge base.

        Returns the most relevant policy passages with their source file, policy id, category
        and relevance score. Searches all policies; use the query wording to focus the search.
        """
        try:
            chunks = service.retrieve(query, category=None, top_k=top_k)
            payload = {
                "status": "ok",
                "query": query.strip(),
                "top_k": top_k,
                "category_filter": None,
                "count": len(chunks),
                "score_type": SCORE_TYPE,
                "results": [_chunk_to_result(chunk) for chunk in chunks],
            }
            return json.dumps(payload, ensure_ascii=False)
        except CustomerSupportError as exc:
            # Application errors are written to be safe to show (no credentials or ticket text).
            logger.warning("search_knowledge_base failed: %s", type(exc).__name__)
            raise ToolException(f"{type(exc).__name__}: {exc}") from exc
        except Exception as exc:
            logger.warning("search_knowledge_base failed: %s", type(exc).__name__)
            raise ToolException(f"Knowledge-base search failed ({type(exc).__name__}).") from exc

    return search_knowledge_base


def _chunk_to_result(chunk: RetrievedChunk) -> dict[str, Any]:
    return {
        "rank": chunk.metadata.get("rank"),
        "chunk_id": chunk.chunk_id,
        "text": chunk.text,
        "source": chunk.source,
        "relevance_score": chunk.relevance_score,
        "policy_id": chunk.metadata["policy_id"],
        "category": chunk.metadata["category"],
        "metadata": chunk.metadata,
    }


def handle_tool_error(exc: Exception) -> str:
    """``ToolNode`` error handler: a sanitized message, never the raw exception text.

    ``ToolException`` messages come from this module and are safe. Anything else (for example
    argument-validation errors, whose text can echo the model's arguments) is reduced to its type.
    """
    if isinstance(exc, ToolException):
        return str(exc)
    return f"Tool call failed ({type(exc).__name__})."


def parse_search_result(content: Any) -> tuple[str, list[RetrievedChunk]]:
    """Validate a successful tool output and rebuild its ``RetrievedChunk`` objects.

    Returns ``(query, chunks)``; ``chunks`` is empty for a legitimate no-results answer.

    Raises:
        WorkflowError: the content is not valid tool output (never silently discarded).
    """
    if not isinstance(content, str):
        raise WorkflowError("The knowledge-base tool returned non-text content.")
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        raise WorkflowError("The knowledge-base tool returned invalid JSON.") from None
    if not isinstance(payload, dict) or payload.get("status") != "ok":
        raise WorkflowError("The knowledge-base tool returned an unexpected result format.")
    results = payload.get("results")
    query = payload.get("query")
    if not isinstance(results, list) or not isinstance(query, str):
        raise WorkflowError("The knowledge-base tool result is missing 'query' or 'results'.")
    if payload.get("count") != len(results):
        raise WorkflowError("The knowledge-base tool result count does not match its results.")

    chunks: list[RetrievedChunk] = []
    for position, item in enumerate(results, start=1):
        try:
            if item["policy_id"] != item["metadata"]["policy_id"]:
                raise ValueError("policy_id mismatch")
            if item["category"] != item["metadata"]["category"]:
                raise ValueError("category mismatch")
            chunks.append(
                RetrievedChunk(
                    chunk_id=item["chunk_id"],
                    text=item["text"],
                    source=item["source"],
                    relevance_score=item["relevance_score"],
                    metadata=item["metadata"],
                )
            )
        except (KeyError, TypeError, ValueError, ValidationError):
            raise WorkflowError(f"Retrieved result #{position} is malformed.") from None
    return query, chunks
