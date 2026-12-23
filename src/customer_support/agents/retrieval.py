"""Knowledge retrieval agent (Agent 2).

The agent asks the configured chat model to call ``search_knowledge_base`` and returns the
model's real ``AIMessage``. It does not execute the tool (the graph's ``ToolNode`` does), does
not retrieve anything itself, and never fabricates a tool call: if the model does not produce
exactly one valid call, a ``ModelError`` is raised.

Tool selection is forced with ``bind_tools(..., tool_choice="search_knowledge_base")``, which the
installed ``langchain-groq`` and ``langchain-google-genai`` both translate into their native
"must call this function" modes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import ValidationError

from customer_support.agents.triage import _provider_failure_message
from customer_support.config import Settings
from customer_support.exceptions import ModelError
from customer_support.llm.factory import create_chat_model
from customer_support.logging_config import get_logger
from customer_support.prompts.retrieval import RETRIEVAL_SYSTEM_PROMPT, format_retrieval_request
from customer_support.schemas import TicketInput, TriageResult
from customer_support.tools.knowledge_base import TOOL_NAME, SearchKnowledgeBaseInput

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.tools import BaseTool

logger = get_logger(__name__)


class RetrievalAgent:
    """Formulates a targeted knowledge-base query as a forced LLM tool call."""

    def __init__(
        self,
        tool: BaseTool,
        model: BaseChatModel | None = None,
        settings: Settings | None = None,
    ):
        if tool.name != TOOL_NAME:
            raise ModelError(f"The retrieval agent expects the '{TOOL_NAME}' tool.")
        chat_model = model if model is not None else create_chat_model(settings)
        try:
            self._chain = chat_model.bind_tools([tool], tool_choice=TOOL_NAME)
        except NotImplementedError as exc:
            raise ModelError(
                "The selected model does not support tool calling; "
                "choose a different model for this provider."
            ) from exc
        except Exception as exc:
            raise ModelError(f"Could not enable tool calling ({type(exc).__name__}).") from exc

    def request_search(self, ticket: TicketInput, triage: TriageResult) -> AIMessage:
        """Return the model's ``AIMessage`` containing exactly one valid search tool call.

        Raises:
            ModelError: the provider call failed or the response is not one valid tool call.
        """
        messages = [
            SystemMessage(RETRIEVAL_SYSTEM_PROMPT),
            HumanMessage(format_retrieval_request(ticket, triage)),
        ]
        try:
            response = self._chain.invoke(messages)
        except Exception as exc:
            raise ModelError(_provider_failure_message(exc)) from exc

        call = validate_tool_call_message(response)
        # Identifiers and sizes only - never the ticket text or the query itself.
        logger.info(
            "Retrieval agent requested %s for ticket %s: query_chars=%d top_k=%s",
            TOOL_NAME,
            ticket.ticket_id,
            len(call["args"]["query"]),
            call["args"].get("top_k"),
        )
        return response


def validate_tool_call_message(response: object) -> dict:
    """Check that ``response`` is an ``AIMessage`` with exactly one valid search call.

    Returns the tool call (a dict with ``name``, ``args`` and ``id``).
    """
    if not isinstance(response, AIMessage):
        raise ModelError("The model did not return a chat message.")
    calls = response.tool_calls
    if not calls:
        raise ModelError("The model did not request the knowledge-base search tool.")
    if len(calls) != 1:
        raise ModelError(
            f"The model requested {len(calls)} tool calls; exactly one search is allowed."
        )
    call = calls[0]
    if call.get("name") != TOOL_NAME:
        raise ModelError("The model requested an unexpected tool.")
    if not call.get("id"):
        raise ModelError("The model's tool call has no id.")
    args = call.get("args")
    if not isinstance(args, dict):
        raise ModelError("The model's tool call arguments are not an object.")
    try:
        parsed = SearchKnowledgeBaseInput.model_validate(args)
    except ValidationError as exc:
        fields = ", ".join(sorted({".".join(map(str, e["loc"])) or "args" for e in exc.errors()}))
        raise ModelError(f"The model's tool call has invalid arguments (check: {fields}).") from exc
    if not parsed.query.strip():
        raise ModelError("The model's tool call has an empty search query.")
    return dict(call)
