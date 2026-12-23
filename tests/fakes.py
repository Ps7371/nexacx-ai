"""Deterministic, offline stand-ins for LangChain chat models."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from llama_index.core.base.embeddings.base import BaseEmbedding
from pydantic import Field, ValidationError

from customer_support.agents.drafting import DraftModelOutput
from customer_support.agents.verification import VerificationModelOutput
from customer_support.schemas import TriageResult


class FakeTriageModel(BaseChatModel):
    """Fake chat model whose structured output mimics LangChain's ``include_raw=True`` shape.

    ``payload`` is what the "model" produced: a dict (validated against the real
    ``TriageResult`` schema exactly like a LangChain parser would), ``None`` (empty output)
    or an exception instance (raised on invoke).
    """

    payload: Any = None
    structured_output_supported: bool = True
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    # Drafting agent (Phase 4A): what the "model" produced, the requests it saw, reported usage.
    draft_payload: Any = None
    draft_calls: list[list[BaseMessage]] = Field(default_factory=list)
    draft_usage: dict[str, int] | None = None
    # Verification agent (Phase 4B), same conventions as the draft fields.
    verify_payload: Any = None
    verify_calls: list[list[BaseMessage]] = Field(default_factory=list)
    verify_usage: dict[str, int] | None = None

    @property
    def _llm_type(self) -> str:
        return "fake-triage"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any):
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=""))])

    def with_structured_output(self, schema: Any, *, include_raw: bool = False, **kwargs: Any):
        if not self.structured_output_supported:
            raise NotImplementedError
        if schema is DraftModelOutput:
            assert include_raw is True
            return RunnableLambda(self._run_draft)
        if schema is VerificationModelOutput:
            assert include_raw is True
            return RunnableLambda(self._run_verify)
        assert schema is TriageResult and include_raw is True

        def run(messages: list[BaseMessage]) -> dict[str, Any]:
            self.calls.append(list(messages))
            if isinstance(self.payload, Exception):
                raise self.payload
            raw = AIMessage(content="")
            if self.payload is None:
                return {"raw": raw, "parsed": None, "parsing_error": None}
            try:
                parsed = TriageResult.model_validate(self.payload)
            except ValidationError as exc:
                return {"raw": raw, "parsed": None, "parsing_error": exc}
            return {"raw": raw, "parsed": parsed, "parsing_error": None}

        return RunnableLambda(run)

    def _run_draft(self, messages: list[BaseMessage]) -> dict[str, Any]:
        """Drafting-agent structured output: ``draft_payload`` is a dict, None or an Exception."""
        self.draft_calls.append(list(messages))
        if isinstance(self.draft_payload, Exception):
            raise self.draft_payload
        raw = AIMessage(content="", usage_metadata=self.draft_usage)
        if self.draft_payload is None:
            return {"raw": raw, "parsed": None, "parsing_error": None}
        try:
            parsed = DraftModelOutput.model_validate(self.draft_payload)
        except ValidationError as exc:
            return {"raw": raw, "parsed": None, "parsing_error": exc}
        return {"raw": raw, "parsed": parsed, "parsing_error": None}

    def _run_verify(self, messages: list[BaseMessage]) -> dict[str, Any]:
        """Verification-agent structured output (``verify_payload``: dict, None or Exception)."""
        self.verify_calls.append(list(messages))
        if isinstance(self.verify_payload, Exception):
            raise self.verify_payload
        raw = AIMessage(content="", usage_metadata=self.verify_usage)
        if self.verify_payload is None:
            return {"raw": raw, "parsed": None, "parsing_error": None}
        try:
            parsed = VerificationModelOutput.model_validate(self.verify_payload)
        except ValidationError as exc:
            return {"raw": raw, "parsed": None, "parsing_error": exc}
        return {"raw": raw, "parsed": parsed, "parsing_error": None}


def make_tool_call(
    query: str = "refund eligibility for a duplicate charge",
    *,
    top_k: int | None = None,
    call_id: str = "call_1",
    name: str = "search_knowledge_base",
    args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A LangChain-format tool call (the shape a real provider adapter produces)."""
    if args is None:
        args = {"query": query}
        if top_k is not None:
            args["top_k"] = top_k
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


class FakeToolCallingModel(FakeTriageModel):
    """Chat model that also supports ``bind_tools`` and answers with a genuine ``AIMessage``.

    ``tool_calls`` is the list of tool calls the "model" emits (default: one valid call).
    ``failure`` is raised on a tool-calling invoke. ``bind_records`` captures what the agent
    bound (tools and ``tool_choice``), and ``requests`` the messages it was sent.
    ``tool_calling_supported=False`` makes ``bind_tools`` raise ``NotImplementedError`` like a
    chat model without tool support.
    """

    tool_calls: list[dict[str, Any]] | None = None
    ai_content: str = ""
    failure: Exception | None = None
    tool_calling_supported: bool = True
    bind_records: list[dict[str, Any]] = Field(default_factory=list)
    requests: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake-tool-calling"

    def bind_tools(self, tools: Any, *, tool_choice: Any = None, **kwargs: Any):
        if not self.tool_calling_supported:
            raise NotImplementedError
        names = [getattr(tool, "name", None) for tool in tools]
        self.bind_records.append({"tools": names, "tool_choice": tool_choice})
        return self.bind(tools=names, tool_choice=tool_choice)

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any):
        if "tools" not in kwargs:  # structured-output / plain use
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=""))])
        self.requests.append(list(messages))
        if self.failure is not None:
            raise self.failure
        calls = self.tool_calls if self.tool_calls is not None else [make_tool_call()]
        message = AIMessage(content=self.ai_content, tool_calls=calls)
        return ChatResult(generations=[ChatGeneration(message=message)])


class HashEmbedding(BaseEmbedding):
    """Deterministic offline embedding: the same text always gives the same unit vector."""

    dim: int = 16
    fail: bool = False
    text_calls: int = 0

    def _vector(self, text: str) -> list[float]:
        if self.fail:
            raise RuntimeError("fake embedding failure")
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        raw = [digest[i % len(digest)] - 127.5 for i in range(self.dim)]
        norm = math.sqrt(sum(v * v for v in raw)) or 1.0
        return [v / norm for v in raw]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._vector(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._vector(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        self.text_calls += 1
        return self._vector(text)


TOPIC_WORDS = (
    "refund",
    "payment",
    "charge",
    "delivery",
    "parcel",
    "password",
    "account",
    "invoice",
    "cancel",
    "address",
    "newsletter",
    "feedback",
)


class TopicEmbedding(BaseEmbedding):
    """Offline embedding whose similarity reflects shared topic words (not hash noise).

    Records every query it embeds so tests can check the raw query text is passed through.
    """

    dim: int = len(TOPIC_WORDS)
    queries_seen: list[str] = Field(default_factory=list)

    def _vector(self, text: str) -> list[float]:
        lowered = text.lower()
        raw = [float(lowered.count(word)) + 0.01 for word in TOPIC_WORDS]
        norm = math.sqrt(sum(v * v for v in raw))
        return [v / norm for v in raw]

    def _get_query_embedding(self, query: str) -> list[float]:
        self.queries_seen.append(query)
        return self._vector(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._vector(text)


def write_policy(
    directory: Path,
    filename: str,
    policy_id: str,
    *,
    category: str = "PAYMENT",
    body: str | None = None,
    extra_front_matter: str = "",
) -> Path:
    """Write a small valid policy document and return its path."""
    body = (
        body
        if body is not None
        else f"# Policy {policy_id}\n\nRule one applies. Rule two applies.\n"
    )
    path = directory / filename
    path.write_text(
        f"---\npolicy_id: {policy_id}\ntitle: Title of {policy_id}\ncategory: {category}\n"
        f'version: "1.0"\nlast_updated: 2026-01-15\n{extra_front_matter}---\n\n{body}',
        encoding="utf-8",
    )
    return path


def triage_payload(category: str = "PAYMENT", **overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "category": category,
        "intent": "resolve_issue",
        "confidence": 0.9,
        "reasoning": "Clear statement of the issue.",
        "requires_human_review": False,
    }
    payload.update(overrides)
    return payload


def finding(
    category: str,
    description: str,
    chunk_id: str,
    quote: str,
    *,
    explanation: str = "The quoted passage shows this.",
    **overrides: Any,
) -> dict[str, Any]:
    """A verification finding as the model would emit it (one evidence citation)."""
    payload: dict[str, Any] = {
        "category": category,
        "description": description,
        "evidence": [{"chunk_id": chunk_id, "quote": quote}],
        "explanation": explanation,
    }
    payload.update(overrides)
    return payload
