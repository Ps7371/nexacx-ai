"""Ticket triage agent: classifies a ticket into a ``TriageResult``.

The agent only depends on LangChain's chat-model interface (``with_structured_output``),
so it behaves the same for Groq and Gemini. Provider selection lives in
``customer_support.llm.factory``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from customer_support.config import Settings
from customer_support.exceptions import ModelError
from customer_support.llm.factory import create_chat_model
from customer_support.logging_config import get_logger
from customer_support.prompts.triage import TRIAGE_SYSTEM_PROMPT, format_ticket
from customer_support.schemas import TicketInput, TriageCategory, TriageResult

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel

logger = get_logger(__name__)


class TriageAgent:
    """Classifies tickets using a structured-output chat model."""

    def __init__(self, model: BaseChatModel | None = None, settings: Settings | None = None):
        chat_model = model if model is not None else create_chat_model(settings)
        try:
            self._chain = chat_model.with_structured_output(TriageResult, include_raw=True)
        except NotImplementedError as exc:
            raise ModelError(
                "The selected model does not support structured output; "
                "choose a different model for this provider."
            ) from exc
        except Exception as exc:
            raise ModelError(f"Could not enable structured output ({type(exc).__name__}).") from exc

    def triage(self, ticket: TicketInput) -> TriageResult:
        """Classify ``ticket``.

        Raises:
            ModelError: the provider call failed or returned an unusable response.
        """
        messages = [SystemMessage(TRIAGE_SYSTEM_PROMPT), HumanMessage(format_ticket(ticket))]
        try:
            output = self._chain.invoke(messages)
        except Exception as exc:
            raise ModelError(_provider_failure_message(exc)) from exc

        result = _to_triage_result(output)
        if result.category is TriageCategory.UNKNOWN and not result.requires_human_review:
            # An unclassifiable ticket is never auto-handled.
            result = result.model_copy(update={"requires_human_review": True})

        # Identifiers and outcome only - never the ticket text.
        logger.info(
            "Triaged ticket %s: category=%s confidence=%.2f review=%s message_chars=%d",
            ticket.ticket_id,
            result.category.value,
            result.confidence,
            result.requires_human_review,
            len(ticket.message),
        )
        return result


def _to_triage_result(output: Any) -> TriageResult:
    """Validate whatever the structured-output chain returned."""
    parsed: Any = output
    if isinstance(output, dict) and "parsed" in output:  # include_raw=True shape
        if output.get("parsing_error") is not None:
            raise ModelError(
                "The model returned a response that does not match the triage schema "
                f"({type(output['parsing_error']).__name__})."
            )
        parsed = output["parsed"]

    if parsed is None or parsed == {}:
        raise ModelError("The model returned an empty response.")
    if isinstance(parsed, TriageResult):
        return parsed
    try:
        return TriageResult.model_validate(parsed)
    except ValidationError as exc:
        fields = ", ".join(
            sorted({".".join(map(str, e["loc"])) or "response" for e in exc.errors()})
        )
        raise ModelError(f"The model returned an invalid triage result (check: {fields}).") from exc


def _provider_failure_message(exc: Exception) -> str:
    # Type and HTTP status only: provider messages can echo request content.
    status = getattr(exc, "status_code", None)
    suffix = f", HTTP {status}" if isinstance(status, int) else ""
    return f"The LLM request failed ({type(exc).__name__}{suffix})."
