"""Response drafting agent (Agent 3).

Writes a customer reply grounded only in the evidence it is given (``RetrievedChunk`` objects
from Agent 2). It never retrieves anything itself: no ChromaDB, no ``KnowledgeRetriever``.

The model fills ``DraftModelOutput`` (reply text and the chunk ids it used) through LangChain
structured output. The application, not the model, adds ``generation_metadata`` (provider,
configured model, timestamp, token usage when the provider reports it) and validates that every
source id is a chunk that was actually supplied. Any failure is a ``ModelError``; a draft is
never produced from a failed generation.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError

from customer_support.agents.triage import _provider_failure_message
from customer_support.config import Settings, load_settings
from customer_support.exceptions import ConfigurationError, ModelError, WorkflowError
from customer_support.llm.factory import create_chat_model
from customer_support.logging_config import get_logger
from customer_support.prompts.drafting import DRAFTING_SYSTEM_PROMPT, format_drafting_request
from customer_support.schemas import DraftResponse, RetrievedChunk, TicketInput, TriageResult

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel

logger = get_logger(__name__)

MAX_RESPONSE_CHARS = 5000


class DraftModelOutput(BaseModel):
    """What the model is asked to produce. Metadata is added by the application."""

    response: str = Field(description="The customer-facing reply.")
    source_ids: list[str] = Field(
        description="Exact chunk ids (from the evidence) used for company-specific statements."
    )


class DraftingAgent:
    """Drafts an evidence-grounded reply using a structured-output chat model."""

    def __init__(self, model: BaseChatModel | None = None, settings: Settings | None = None):
        chat_model = model if model is not None else create_chat_model(settings)
        self._provider, self._model_name = _configured_model(settings)
        try:
            self._chain = chat_model.with_structured_output(DraftModelOutput, include_raw=True)
        except NotImplementedError as exc:
            raise ModelError(
                "The selected model does not support structured output; "
                "choose a different model for this provider."
            ) from exc
        except Exception as exc:
            raise ModelError(f"Could not enable structured output ({type(exc).__name__}).") from exc

    def draft(
        self, ticket: TicketInput, triage: TriageResult, chunks: list[RetrievedChunk]
    ) -> DraftResponse:
        """Draft a reply from ``chunks`` only.

        Raises:
            WorkflowError: ``chunks`` is empty (drafting without evidence is not allowed).
            ModelError: the provider call failed or the output is unusable (including any
                source id that was not supplied).
        """
        if not chunks:
            raise WorkflowError("Drafting requires retrieved evidence; none was provided.")

        messages = [
            SystemMessage(DRAFTING_SYSTEM_PROMPT),
            HumanMessage(format_drafting_request(ticket, triage, chunks)),
        ]
        try:
            output = self._chain.invoke(messages)
        except Exception as exc:
            raise ModelError(_provider_failure_message(exc)) from exc

        parsed = _to_draft_output(output)
        source_ids = validate_source_ids(parsed.source_ids, chunks)
        text = parsed.response.strip()
        if not text:
            raise ModelError("The model returned an empty response.")
        if len(text) > MAX_RESPONSE_CHARS:
            raise ModelError("The model returned an unreasonably long response.")

        metadata = {
            "agent": "drafting",
            "provider": self._provider,
            "model": self._model_name,
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "evidence_chunks_supplied": len(chunks),
            "token_usage": _token_usage(output),
        }
        # Identifiers and sizes only - never the ticket text or the reply.
        logger.info(
            "Drafted reply for ticket %s: sources=%d reply_chars=%d",
            ticket.ticket_id,
            len(source_ids),
            len(text),
        )
        return DraftResponse(response=text, source_ids=source_ids, generation_metadata=metadata)


def validate_source_ids(source_ids: list[str], chunks: list[RetrievedChunk]) -> list[str]:
    """Return ``source_ids`` de-duplicated in order, or raise if any was not supplied.

    At least one source is required so the reply stays traceable for verification.
    """
    allowed = {chunk.chunk_id for chunk in chunks}
    cleaned = [s.strip() for s in source_ids if isinstance(s, str)]
    if len(cleaned) != len(source_ids) or any(not s for s in cleaned):
        raise ModelError("The model returned an invalid source id.")
    if not cleaned:
        raise ModelError("The model cited no evidence for its response.")
    unknown = [s for s in cleaned if s not in allowed]
    if unknown:
        raise ModelError(
            f"The model cited {len(unknown)} source id(s) that were not in the retrieved evidence."
        )
    return list(dict.fromkeys(cleaned))


def _configured_model(settings: Settings | None) -> tuple[str | None, str | None]:
    """Provider and model name from configuration (never from the model's own claims)."""
    try:
        resolved = settings or load_settings()
    except ConfigurationError:
        return None, None
    return str(resolved.llm_provider), resolved.active_model


def _to_draft_output(output: Any) -> DraftModelOutput:
    """Validate whatever the structured-output chain returned."""
    parsed: Any = output
    if isinstance(output, dict) and "parsed" in output:  # include_raw=True shape
        if output.get("parsing_error") is not None:
            raise ModelError(
                "The model returned a response that does not match the draft schema "
                f"({type(output['parsing_error']).__name__})."
            )
        parsed = output["parsed"]

    if parsed is None or parsed == {}:
        raise ModelError("The model returned an empty response.")
    if isinstance(parsed, DraftModelOutput):
        return parsed
    try:
        return DraftModelOutput.model_validate(parsed)
    except ValidationError as exc:
        fields = ", ".join(
            sorted({".".join(map(str, e["loc"])) or "response" for e in exc.errors()})
        )
        raise ModelError(f"The model returned an invalid draft (check: {fields}).") from exc


def _token_usage(output: Any) -> dict[str, int] | None:
    """Token counts reported by the provider, if any (never estimated)."""
    raw = output.get("raw") if isinstance(output, dict) else None
    usage = getattr(raw, "usage_metadata", None)
    if not isinstance(usage, dict):
        return None
    counts = {
        key: usage[key]
        for key in ("input_tokens", "output_tokens", "total_tokens")
        if isinstance(usage.get(key), int)
    }
    return counts or None
