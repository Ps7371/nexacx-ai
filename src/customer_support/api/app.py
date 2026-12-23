"""The FastAPI application.

Start it with::

    uv run uvicorn customer_support.api.app:create_app --factory --port 8000

Interactive documentation is served at ``/docs`` (Swagger UI) and ``/redoc``.

Configuration is validated when the app is created, before the server accepts requests. The
checkpoint database is opened for the life of the process. No LLM client is created at startup;
the agents are built on the first ticket, so ``/health`` and the review endpoints work without an
API key.

There is no authentication: this is a local demonstration service. See the README for the limits
of exposing it publicly.
"""

from __future__ import annotations

import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Path, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from customer_support import __version__
from customer_support.api.models import (
    ID_PATTERN,
    ErrorResponse,
    HealthResponse,
    ReviewDecisionBody,
    ReviewList,
    TicketList,
    TicketSubmission,
    TicketView,
)
from customer_support.api.service import (
    SupportService,
    ThreadConflictError,
    ThreadNotFoundError,
    default_graph_factory,
)
from customer_support.api.settings import ApiSettings
from customer_support.config import Settings, load_settings
from customer_support.exceptions import (
    ConfigurationError,
    CustomerSupportError,
    InvalidTicketError,
    KnowledgeBaseError,
    ModelError,
    PersistenceError,
    RetrievalError,
    ReviewDecisionError,
    WorkflowError,
)
from customer_support.graph.checkpointing import open_sqlite_checkpointer
from customer_support.knowledge.retriever import KnowledgeRetriever
from customer_support.logging_config import get_logger, setup_logging
from customer_support.schemas import ApprovalDecision, DecisionType, TicketInput

logger = get_logger(__name__)

# More specific classes first: ReviewDecisionError is a WorkflowError.
_STATUS_BY_ERROR: tuple[tuple[type[CustomerSupportError], int], ...] = (
    (ThreadNotFoundError, 404),
    (ThreadConflictError, 409),
    (ReviewDecisionError, 422),
    (InvalidTicketError, 422),
    (ConfigurationError, 503),
    (ModelError, 503),
    (PersistenceError, 503),
    (KnowledgeBaseError, 503),
    (RetrievalError, 502),
    (WorkflowError, 502),
)

_TAGS = [
    {"name": "system", "description": "Service health."},
    {"name": "tickets", "description": "Submit tickets and read workflow results."},
    {"name": "reviews", "description": "Human review of drafts the verifier could not confirm."},
]

ThreadId = Annotated[str, Path(pattern=ID_PATTERN, description="Workflow thread identifier.")]


def get_service(request: Request) -> SupportService:
    return request.app.state.service


Service = Annotated[SupportService, Depends(get_service)]


def create_app(
    service: SupportService | None = None,
    settings: Settings | None = None,
    api_settings: ApiSettings | None = None,
) -> FastAPI:
    """Create the application.

    Args:
        service: a ready ``SupportService`` (tests inject one built with fake agents). When
            omitted, the app opens the configured SQLite checkpoint database for its lifetime and
            builds the real agents on the first ticket.
        settings: application settings (loaded from the environment and ``.env`` when omitted).
        api_settings: API-only settings (CORS).

    Raises:
        ConfigurationError: the settings are invalid (the server then does not start).
    """
    settings = settings if settings is not None else load_settings()
    api_settings = api_settings if api_settings is not None else ApiSettings()
    setup_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if service is not None:
            app.state.service = service
            yield
            return
        retriever = KnowledgeRetriever(settings)  # loads the index and embeddings on first search
        with open_sqlite_checkpointer(settings.checkpoint_db_path) as saver:
            app.state.service = SupportService(
                saver, graph_factory=default_graph_factory(retriever)
            )
            logger.info("API ready (checkpoint database opened)")
            yield

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        summary="HTTP API around the four-agent customer-support workflow.",
        description=(
            "Submit a customer ticket and the existing LangGraph workflow runs **Triage, "
            "Retrieval, Drafting and Verification**. A draft the verifier cannot confirm pauses "
            "for a human approve/reject; the pause is saved in SQLite and survives a restart.\n\n"
            "**Nothing is ever sent to a customer.** Approving only records the decision. "
            "Verification is model-assisted and is not a guarantee of factual correctness.\n\n"
            "`POST /tickets` calls the configured LLM provider (up to four requests) and needs "
            "`confirm_api_call: true`. All other endpoints make no LLM call. There is no "
            "authentication."
        ),
        openapi_tags=_TAGS,
        lifespan=lifespan,
    )
    app.state.settings = settings
    if service is not None:
        app.state.service = service  # also available to a client that skips the lifespan

    if api_settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=api_settings.cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )

    _register_error_handlers(app)
    _register_routes(app)
    return app


def _register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(CustomerSupportError)
    async def application_error(request: Request, exc: CustomerSupportError) -> JSONResponse:
        status_code = next(
            (code for error_type, code in _STATUS_BY_ERROR if isinstance(exc, error_type)), 500
        )
        # Application error messages are written to be safe to show: no keys, no ticket text.
        return JSONResponse({"detail": str(exc)}, status_code=status_code)

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled error in %s: %s", request.url.path, type(exc).__name__)
        return JSONResponse({"detail": "Internal server error."}, status_code=500)


def _register_routes(app: FastAPI) -> None:
    @app.get("/health", response_model=HealthResponse, tags=["system"], summary="Health check")
    def health(request: Request) -> HealthResponse:
        """Reports whether the service is up and what is configured. Makes no LLM call and does
        not open the vector index. ``degraded`` means a check below is false."""
        settings: Settings = request.app.state.settings
        checks = {
            "checkpoint_database": getattr(request.app.state, "service", None) is not None,
            "vector_index_present": (settings.vector_db_dir / "chroma.sqlite3").is_file(),
            "llm_api_key_configured": settings.active_api_key is not None,
        }
        return HealthResponse(
            status="ok" if all(checks.values()) else "degraded",
            app_name=settings.app_name,
            version=__version__,
            checks=checks,
            llm_provider=settings.llm_provider,
        )

    @app.post(
        "/tickets",
        response_model=TicketView,
        status_code=201,
        tags=["tickets"],
        summary="Submit a ticket and run the four agents",
        responses={
            409: {"model": ErrorResponse, "description": "The thread id was already used."},
            428: {"model": ErrorResponse, "description": "confirm_api_call was not true."},
            503: {
                "model": ErrorResponse,
                "description": "The agents cannot run (e.g. no API key).",
            },
        },
    )
    def submit_ticket(body: TicketSubmission, service: Service) -> TicketView:
        """Runs Triage, Retrieval, Drafting and Verification and returns the saved outcome.

        `workflow_status` tells the outcomes apart: `completed`, `pending_review` (a person must
        decide; see `/reviews/pending`), `no_evidence` or `failed`. This call can take several
        seconds because it waits for the LLM provider.
        """
        if not body.confirm_api_call:
            raise HTTPException(
                status_code=428,
                detail=(
                    "No request was sent. Running a ticket makes up to four calls to the "
                    "configured LLM provider and may use its quota. Resend with "
                    "confirm_api_call set to true."
                ),
            )
        try:
            ticket = TicketInput(
                ticket_id=body.ticket_id or f"T-{secrets.token_hex(4).upper()}",
                thread_id=body.thread_id or f"th-{secrets.token_hex(6)}",
                message=body.message,
            )
        except ValidationError:
            raise InvalidTicketError("The ticket is invalid.") from None
        return service.submit(ticket)

    @app.get(
        "/tickets",
        response_model=TicketList,
        tags=["tickets"],
        summary="List saved tickets",
    )
    def list_tickets(service: Service) -> TicketList:
        """Every ticket in the checkpoint database, newest first, with counts per status."""
        return service.list_tickets()

    @app.get(
        "/tickets/{thread_id}",
        response_model=TicketView,
        tags=["tickets"],
        summary="Get a ticket's workflow status and results",
        responses={404: {"model": ErrorResponse, "description": "No such thread."}},
    )
    def get_ticket(thread_id: ThreadId, service: Service) -> TicketView:
        """Everything the workflow has produced for the thread. Fields are absent for stages
        that did not run."""
        view = service.get_ticket(thread_id)
        if view is None:
            raise ThreadNotFoundError()
        return view

    @app.get(
        "/reviews/pending",
        response_model=ReviewList,
        tags=["reviews"],
        summary="Reviews waiting for a decision",
    )
    def pending_reviews(service: Service) -> ReviewList:
        """The human-review queue, oldest first. Only verification-triggered reviews appear here;
        the triage agent's own flag is shown but does not route a ticket to review."""
        items = service.pending_reviews()
        return ReviewList(total=len(items), items=items)

    review_responses = {
        404: {"model": ErrorResponse, "description": "No such thread."},
        409: {"model": ErrorResponse, "description": "No review is waiting on this thread."},
    }

    @app.post(
        "/reviews/{thread_id}/approve",
        response_model=TicketView,
        tags=["reviews"],
        summary="Approve a pending draft",
        responses=review_responses,
    )
    def approve(
        thread_id: ThreadId, service: Service, body: ReviewDecisionBody | None = None
    ) -> TicketView:
        """Records the approval and resumes the saved workflow. Makes no LLM call. Nothing is
        sent to the customer."""
        return _decide(service, thread_id, DecisionType.APPROVE, body)

    @app.post(
        "/reviews/{thread_id}/reject",
        response_model=TicketView,
        tags=["reviews"],
        summary="Reject a pending draft",
        responses=review_responses,
    )
    def reject(
        thread_id: ThreadId, service: Service, body: ReviewDecisionBody | None = None
    ) -> TicketView:
        """Records the rejection and resumes the saved workflow. Makes no LLM call."""
        return _decide(service, thread_id, DecisionType.REJECT, body)


def _decide(
    service: SupportService,
    thread_id: str,
    decision: DecisionType,
    body: ReviewDecisionBody | None,
) -> TicketView:
    note = body.reviewer_note if body is not None else ""
    return service.decide(thread_id, ApprovalDecision(decision=decision, reviewer_note=note))
