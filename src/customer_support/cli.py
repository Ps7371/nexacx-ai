"""Command-line interface (Typer + Rich).

``doctor`` performs local checks only: no network access, no model downloads,
no ChromaDB or LangGraph start-up.
"""

from __future__ import annotations

import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from customer_support import __version__
from customer_support.config import Settings, load_settings
from customer_support.exceptions import ConfigurationError, CustomerSupportError, EvaluationError
from customer_support.logging_config import get_logger, setup_logging
from customer_support.schemas import (
    ApprovalDecision,
    ApprovalStatus,
    DecisionType,
    HumanReviewRequest,
    TicketInput,
    TriageResult,
)

app = typer.Typer(
    name="customer-support",
    help="Multi-Agent Customer Support System.",
    no_args_is_help=True,
    add_completion=False,
)

MIN_PYTHON = (3, 11)
Status = Literal["ok", "warn", "fail"]
_STYLES: dict[Status, str] = {"ok": "green", "warn": "yellow", "fail": "bold red"}
_LABELS: dict[Status, str] = {"ok": "OK", "warn": "WARN", "fail": "FAIL"}


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: Status
    detail: str


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"customer-support {__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            help="Show the application version and exit.",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = False,
) -> None:
    """Multi-Agent Customer Support System."""


def _check_python() -> CheckResult:
    current = sys.version_info
    text = f"{current.major}.{current.minor}.{current.micro}"
    if (current.major, current.minor) >= MIN_PYTHON:
        return CheckResult("Python version", "ok", text)
    return CheckResult("Python version", "fail", f"{text} (requires >= 3.11)")


def _is_writable(directory: Path) -> bool:
    try:
        with tempfile.TemporaryFile(dir=directory):
            return True
    except OSError:
        return False


def _check_directories(settings: Settings) -> list[CheckResult]:
    results: list[CheckResult] = []
    for label, path in settings.data_directories.items():
        if not path.is_dir():
            results.append(
                CheckResult(f"Directory: {label}", "fail", f"missing: {path} (create it)")
            )
        elif not _is_writable(path):
            results.append(CheckResult(f"Directory: {label}", "fail", f"not writable: {path}"))
        else:
            results.append(CheckResult(f"Directory: {label}", "ok", f"exists and writable: {path}"))
    return results


def _check_llm(settings: Settings) -> CheckResult:
    key_state = "API key set" if settings.active_api_key else "no API key (not required in dev)"
    status: Status = "ok" if settings.active_api_key or not settings.is_production else "fail"
    return CheckResult("LLM provider", status, f"{settings.llm_provider}: {key_state}")


def _check_uv_project(settings: Settings) -> list[CheckResult]:
    root = settings.project_root
    results = []
    for filename in ("pyproject.toml", "uv.lock"):
        present = (root / filename).is_file()
        results.append(
            CheckResult(
                f"Project file: {filename}",
                "ok" if present else "warn",
                "found" if present else f"not found in {root}",
            )
        )
    venv = root / ".venv"
    if not venv.is_dir():
        results.append(CheckResult("uv environment", "warn", f".venv not found in {root}"))
    elif Path(sys.prefix).resolve() == venv.resolve():
        results.append(CheckResult("uv environment", "ok", f"running inside {venv}"))
    else:
        results.append(
            CheckResult(
                "uv environment",
                "warn",
                f"interpreter {sys.prefix} is not the project .venv (use 'uv run')",
            )
        )
    return results


def run_checks() -> list[CheckResult]:
    """Run all doctor checks. Never raises for an expected failure."""
    results = [_check_python()]
    try:
        settings = load_settings()
    except ConfigurationError as exc:
        results.append(CheckResult("Configuration", "fail", str(exc)))
        return results

    results.append(CheckResult("Configuration", "ok", f"loaded (APP_ENV={settings.app_env})"))
    results.append(_check_llm(settings))
    results.extend(_check_directories(settings))
    results.extend(_check_uv_project(settings))
    return results


@app.command()
def doctor() -> None:
    """Check the local environment, configuration and data directories."""
    console = Console()
    results = run_checks()

    table = Table(title="Environment check", show_lines=False)
    table.add_column("Check", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Details", overflow="fold")
    for result in results:
        style = _STYLES[result.status]
        table.add_row(result.name, f"[{style}]{_LABELS[result.status]}[/{style}]", result.detail)
    console.print(table)

    failures = [r for r in results if r.status == "fail"]
    warnings = [r for r in results if r.status == "warn"]
    if failures:
        console.print(f"[bold red]{len(failures)} required check(s) failed.[/bold red]")
        raise typer.Exit(code=1)
    if warnings:
        console.print(
            f"[yellow]All required checks passed with {len(warnings)} warning(s).[/yellow]"
        )
    else:
        console.print("[green]All checks passed.[/green]")


def _execute_triage(ticket: TicketInput) -> TriageResult:
    """Run the triage graph (imports are lazy so other commands need no extras)."""
    try:
        from customer_support.graph.builder import build_graph, run_triage
    except ImportError as exc:
        raise ConfigurationError(
            "Triage requires the workflow and provider extras. Run: "
            "uv sync --group dev --extra workflow --extra groq --extra gemini"
        ) from exc
    return run_triage(ticket, build_graph())


@app.command()
def triage(
    ticket_id: Annotated[str, typer.Option("--ticket-id", help="Ticket identifier.")],
    thread_id: Annotated[str, typer.Option("--thread-id", help="Conversation thread identifier.")],
    message: Annotated[str, typer.Option("--message", help="The customer's ticket text.")],
    confirm_api_call: Annotated[
        bool,
        typer.Option(
            "--confirm-api-call",
            help="Required. Confirms that one request may be sent to the configured LLM provider.",
        ),
    ] = False,
) -> None:
    """Classify one ticket with the configured LLM (makes one provider API call)."""
    console = Console()
    err_console = Console(stderr=True)

    try:
        ticket = TicketInput(ticket_id=ticket_id, thread_id=thread_id, message=message)
    except ValidationError as exc:
        fields = ", ".join(sorted({".".join(map(str, e["loc"])) for e in exc.errors()}))
        err_console.print(f"[bold red]Invalid ticket:[/bold red] check {escape(fields)}")
        raise typer.Exit(code=2) from None

    if not confirm_api_call:
        err_console.print(
            "[yellow]No request was sent.[/yellow] Triage calls the configured LLM provider and "
            "may use your API quota. Re-run with [bold]--confirm-api-call[/bold] to proceed."
        )
        raise typer.Exit(code=1)

    try:
        result = _execute_triage(ticket)
    except CustomerSupportError as exc:
        err_console.print(f"[bold red]Triage failed:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from None

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold")
    grid.add_column()
    grid.add_row("Category", Text(result.category.value))
    grid.add_row("Intent", Text(result.intent))
    grid.add_row("Confidence", Text(f"{result.confidence:.2f} (model-reported heuristic)"))
    grid.add_row(
        "Human review", Text("recommended" if result.requires_human_review else "not flagged")
    )
    grid.add_row("Rationale", Text(result.reasoning))
    console.print(Panel(grid, title=f"Triage result - ticket {escape(ticket.ticket_id)}"))


def _execute_support_workflow(ticket: TicketInput) -> dict:
    """Run triage + retrieval (imports are lazy so other commands need no extras)."""
    try:
        from customer_support.graph.builder import build_support_graph, run_support_workflow
    except ImportError as exc:
        raise ConfigurationError(
            "Retrieval requires the workflow, retrieval, embeddings and provider extras. Run: "
            "uv sync --group dev --extra workflow --extra retrieval --extra embeddings "
            "--extra groq --extra gemini"
        ) from exc
    return run_support_workflow(ticket, build_support_graph())


@app.command()
def retrieve(
    ticket_id: Annotated[str, typer.Option("--ticket-id", help="Ticket identifier.")],
    thread_id: Annotated[str, typer.Option("--thread-id", help="Conversation thread identifier.")],
    message: Annotated[str, typer.Option("--message", help="The customer's ticket text.")],
    confirm_api_call: Annotated[
        bool,
        typer.Option(
            "--confirm-api-call",
            help=(
                "Required. Confirms that two requests (triage, then retrieval tool-call "
                "selection) may be sent to the configured LLM provider."
            ),
        ),
    ] = False,
) -> None:
    """Triage one ticket, then retrieve policy evidence via an LLM tool call (2 provider calls)."""
    console = Console()
    err_console = Console(stderr=True)

    try:
        ticket = TicketInput(ticket_id=ticket_id, thread_id=thread_id, message=message)
    except ValidationError as exc:
        fields = ", ".join(sorted({".".join(map(str, e["loc"])) for e in exc.errors()}))
        err_console.print(f"[bold red]Invalid ticket:[/bold red] check {escape(fields)}")
        raise typer.Exit(code=2) from None

    if not confirm_api_call:
        err_console.print(
            "[yellow]No request was sent.[/yellow] Retrieval makes about two calls to the "
            "configured LLM provider (triage, then tool-call selection) and may use your API "
            "quota. Re-run with [bold]--confirm-api-call[/bold] to proceed."
        )
        raise typer.Exit(code=1)

    try:
        state = _execute_support_workflow(ticket)
        provider = load_settings().llm_provider
    except CustomerSupportError as exc:
        err_console.print(f"[bold red]Retrieval failed:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from None

    triage_result = state["triage_result"]
    chunks = state.get("retrieved_context", [])
    request = next(
        (
            m
            for m in reversed(state.get("retrieval_messages", []))
            if getattr(m, "tool_calls", None)
        ),
        None,
    )
    tool_name = request.tool_calls[0]["name"] if request is not None else "-"

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold")
    grid.add_column()
    grid.add_row("Ticket", Text(ticket.ticket_id))
    grid.add_row("Triage", Text(f"{triage_result.category.value} / {triage_result.intent}"))
    grid.add_row("Retrieval query", Text(state.get("retrieval_query", "")))
    grid.add_row("LLM provider", Text(str(provider)))
    grid.add_row("Tool", Text(tool_name))
    grid.add_row("Tool invocations", Text(str(state.get("tool_call_count", 0))))
    grid.add_row("Retrieval status", Text(str(state["retrieval_status"].value)))
    grid.add_row("Chunks", Text(str(len(chunks))))
    grid.add_row("Sources", Text(", ".join(sorted({c.source for c in chunks})) or "-"))
    grid.add_row(
        "Policy IDs",
        Text(", ".join(sorted({str(c.metadata.get("policy_id")) for c in chunks})) or "-"),
    )
    console.print(Panel(grid, title=f"Retrieval result - ticket {escape(ticket.ticket_id)}"))

    if not chunks:
        console.print(
            "[yellow]The search succeeded but found no matching policy passages.[/yellow]"
        )
    for rank, chunk in enumerate(chunks, start=1):
        header = (
            f"#{rank}  {chunk.metadata.get('policy_id')}  {chunk.source}  "
            f"score={chunk.relevance_score:.3f}"
        )
        console.print(Panel(Text(chunk.text), title=Text(header), title_align="left"))


def _execute_drafting_workflow(ticket: TicketInput) -> dict:
    """Run triage, retrieval, drafting and verification (imports are lazy).

    The name is kept from Phase 4A; the workflow now ends with the verification agent.
    """
    try:
        from customer_support.graph.builder import build_verified_graph, run_verified_workflow
    except ImportError as exc:
        raise ConfigurationError(
            "The support workflow requires the workflow, retrieval, embeddings and provider "
            "extras. Run: uv sync --group dev --extra workflow --extra retrieval "
            "--extra embeddings --extra groq --extra gemini"
        ) from exc
    return run_verified_workflow(ticket, build_verified_graph())


def _execute_reviewed_workflow(
    ticket: TicketInput, decide: Callable[[HumanReviewRequest], ApprovalDecision]
) -> dict:
    """Run the verified workflow with a durable human-review pause (Phases 4C and 4D).

    The workflow's checkpoints go to the SQLite database in ``Settings.checkpoint_db_path``. If the
    draft needs review, ``decide`` is asked for an explicit decision and the thread is resumed with
    it. If ``decide`` raises (the reviewer walks away), the review stays pending in the database and
    can be decided later with ``resume-review``.
    """
    try:
        from customer_support.graph.builder import (
            build_reviewed_graph,
            pending_review,
            resume_reviewed_workflow,
            run_reviewed_workflow,
        )
        from customer_support.graph.checkpointing import open_sqlite_checkpointer
    except ImportError as exc:
        raise ConfigurationError(
            "The support workflow requires the workflow, retrieval, embeddings and provider "
            "extras. Run: uv sync --group dev --extra workflow --extra retrieval "
            "--extra embeddings --extra groq --extra gemini --extra checkpointing"
        ) from exc
    with open_sqlite_checkpointer(load_settings().checkpoint_db_path) as saver:
        graph = build_reviewed_graph(checkpointer=saver)
        state = run_reviewed_workflow(ticket, graph)
        request = pending_review(graph, ticket.thread_id)
        if request is None:
            return state
        decision = decide(request)
        return resume_reviewed_workflow(graph, ticket.thread_id, decision)


def _render_review_request(console: Console, request: HumanReviewRequest) -> None:
    """Show the reviewer the draft, why it was flagged and the evidence behind each finding."""
    console.print(
        Panel(
            Text(request.reason),
            title=f"Human review required - ticket {escape(request.ticket_id)}",
            border_style="yellow",
        )
    )
    if request.customer_message:
        console.print(
            Panel(
                Text(request.customer_message),
                title=f"Customer message - thread {escape(request.thread_id)}",
                title_align="left",
            )
        )
    console.print(
        Panel(Text(request.draft_response), title="Draft under review", title_align="left")
    )
    if request.unsupported_claims or request.issues:
        console.print("[bold]Findings:[/bold]")
        for line in [*request.unsupported_claims, *request.issues]:
            console.print(Text(f"  - {line}"))
    for note in request.missing_information:
        console.print(Text(f"  (note) {note}"))
    for finding in request.findings:
        flag = "blocking" if finding.blocking else "note"
        console.print(Text(f"[{flag}] {finding.category.value}: {finding.description}"))
        if finding.explanation:
            console.print(Text(f"    why: {finding.explanation}"))
        for ref in finding.evidence:
            console.print(Text(f'    evidence {ref.chunk_id}: "{ref.quote}"'))
    if request.evidence:
        console.print("[bold]Evidence passages:[/bold]")
        for item in request.evidence:
            console.print(
                Panel(
                    Text(item.text),
                    title=Text(f"{item.chunk_id}  {item.source}"),
                    title_align="left",
                )
            )


_MAX_DECISION_ATTEMPTS = 5


def _ask_for_decision(console: Console, request: HumanReviewRequest) -> ApprovalDecision:
    """Display the review and require an explicit typed ``approve`` or ``reject``.

    Anything else is asked again; there is no default and an empty answer is not approval.
    """
    _render_review_request(console, request)
    for _ in range(_MAX_DECISION_ATTEMPTS):
        answer = typer.prompt("Decision (approve / reject)").strip().lower()
        if answer in ("approve", "reject"):
            note = typer.prompt("Reviewer note (optional)", default="", show_default=False)
            return ApprovalDecision(decision=DecisionType(answer), reviewer_note=note.strip())
        console.print("[yellow]Please type exactly 'approve' or 'reject'.[/yellow]")
    raise typer.Abort


@app.command()
def support(
    ticket_id: Annotated[str, typer.Option("--ticket-id", help="Ticket identifier.")],
    thread_id: Annotated[str, typer.Option("--thread-id", help="Conversation thread identifier.")],
    message: Annotated[str, typer.Option("--message", help="The customer's ticket text.")],
    confirm_api_call: Annotated[
        bool,
        typer.Option(
            "--confirm-api-call",
            help=(
                "Required. Confirms that four requests (triage, retrieval tool-call selection, "
                "drafting, verification) may be sent to the configured LLM provider."
            ),
        ),
    ] = False,
    review: Annotated[
        bool,
        typer.Option(
            "--review",
            help=(
                "If verification requires review, pause and ask for an explicit approve or reject "
                "in this terminal. Nothing is sent to a customer either way. Checkpoints are "
                "saved in SQLite, so if you close the terminal the review stays pending and can "
                "be finished with 'resume-review'. Use a new --thread-id for each run."
            ),
        ),
    ] = False,
) -> None:
    """Triage, retrieve, draft and verify a reply (4 provider calls; 2 if no evidence)."""
    console = Console()
    err_console = Console(stderr=True)

    try:
        ticket = TicketInput(ticket_id=ticket_id, thread_id=thread_id, message=message)
    except ValidationError as exc:
        fields = ", ".join(sorted({".".join(map(str, e["loc"])) for e in exc.errors()}))
        err_console.print(f"[bold red]Invalid ticket:[/bold red] check {escape(fields)}")
        raise typer.Exit(code=2) from None

    if not confirm_api_call:
        err_console.print(
            "[yellow]No request was sent.[/yellow] The support workflow makes up to four calls "
            "to the configured LLM provider (triage, tool-call selection, drafting, "
            "verification) and may use your API quota. Re-run with "
            "[bold]--confirm-api-call[/bold] to proceed."
        )
        raise typer.Exit(code=1)

    try:
        if review:
            state = _execute_reviewed_workflow(
                ticket, lambda request: _ask_for_decision(console, request)
            )
        else:
            state = _execute_drafting_workflow(ticket)
        provider = load_settings().llm_provider
    except typer.Abort:
        err_console.print(
            "[bold red]No review decision was recorded.[/bold red] The draft was NOT approved "
            "and nothing was sent. The review is still pending in the checkpoint database; "
            "finish it with:"
        )
        err_console.print(
            f"  customer-support resume-review --thread-id {escape(thread_id)}", soft_wrap=True
        )
        raise typer.Exit(code=1) from None
    except CustomerSupportError as exc:
        err_console.print(f"[bold red]Support workflow failed:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from None

    triage_result = state["triage_result"]
    chunks = state.get("retrieved_context", [])
    draft = state.get("draft_response")

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold")
    grid.add_column()
    grid.add_row("Ticket", Text(ticket.ticket_id))
    grid.add_row("Triage", Text(f"{triage_result.category.value} / {triage_result.intent}"))
    grid.add_row("Retrieval query", Text(state.get("retrieval_query", "")))
    grid.add_row("Tool invocations", Text(str(state.get("tool_call_count", 0))))
    grid.add_row("Retrieval status", Text(state["retrieval_status"].value))
    grid.add_row("Retrieved chunks", Text(", ".join(c.chunk_id for c in chunks) or "-"))
    grid.add_row("Draft status", Text(state["draft_status"].value))
    grid.add_row("Draft sources", Text(", ".join(draft.source_ids) if draft else "-"))
    verification = state.get("verification_result")
    if verification is not None:
        grid.add_row("Verification", Text(state["verification_status"].value))
        grid.add_row("Review required", Text("yes" if verification.review_required else "no"))
        grid.add_row(
            "Verifier findings",
            Text(
                f"{len(verification.unsupported_claims)} unsupported claim(s), "
                f"{len(verification.issues)} issue(s), "
                f"{len(verification.missing_information)} completeness note(s)"
            ),
        )
    approval = state.get("approval_status")
    if review and verification is not None:
        grid.add_row(
            "Human review",
            Text(approval.value if approval is not None else "not required"),
        )
    grid.add_row("LLM provider", Text(str(provider)))
    console.print(Panel(grid, title=f"Support result - ticket {escape(ticket.ticket_id)}"))

    if draft is None:
        console.print(
            "[yellow]Drafting was skipped: the search found no supporting policy evidence, so no "
            "reply was generated. Escalate this ticket to a human agent.[/yellow]"
        )
        return
    if approval is ApprovalStatus.APPROVED:
        console.print(
            "[bold green]APPROVED by the reviewer.[/bold green] This is recorded only; no message "
            "has been sent to the customer."
        )
    elif approval is ApprovalStatus.REJECTED:
        console.print("[bold red]REJECTED by the reviewer.[/bold red] This draft must not be sent.")
    elif verification is not None and verification.review_required:
        console.print(
            "[bold yellow]REVIEW REQUIRED:[/bold yellow] the verifier could not confirm that this "
            "draft is fully supported by the policy evidence. Do not send it without a human check."
        )
        for finding in [*verification.unsupported_claims, *verification.issues]:
            console.print(Text(f"  - {finding}"))
    title = (
        "Rejected draft (do not send)"
        if approval is ApprovalStatus.REJECTED
        else "Drafted response"
    )
    console.print(Panel(Text(draft.response), title=title, title_align="left"))
    console.print(
        "[dim]Verification is model-assisted and is not a guarantee of factual correctness.[/dim]"
    )


def _open_review_store(settings: Settings):
    """Open the existing checkpoint database for resuming or inspecting (never creates one)."""
    try:
        from customer_support.graph.checkpointing import open_sqlite_checkpointer
    except ImportError as exc:  # pragma: no cover - depends on the installed extras
        raise ConfigurationError(
            "Reviews need the workflow and checkpointing extras. Run: uv sync --group dev "
            "--extra workflow --extra retrieval --extra embeddings --extra groq --extra gemini "
            "--extra checkpointing"
        ) from exc
    return open_sqlite_checkpointer(settings.checkpoint_db_path, create=False)


_NOT_PENDING_TEXT = {
    "not_found": "No workflow with this thread id exists in the checkpoint database.",
    "approved": "This review was already decided (APPROVED); it cannot be decided again.",
    "rejected": "This review was already decided (REJECTED); it cannot be decided again.",
    "completed_without_review": "This workflow finished without needing a human review.",
    "failed": "This workflow failed before reaching a review, so there is nothing to decide.",
}


@app.command("resume-review")
def resume_review(
    thread_id: Annotated[
        str, typer.Option("--thread-id", help="Thread id of the review waiting for a decision.")
    ],
) -> None:
    """Decide a review that was left pending, even from a new terminal (no LLM calls).

    Loads the saved checkpoint for THREAD_ID, shows the customer message, the draft, the findings
    and their evidence, asks for an explicit approve or reject, and completes the workflow from the
    human-review step. Triage, retrieval, drafting and verification are not run again.
    """
    console = Console()
    err_console = Console(stderr=True)
    try:
        from customer_support.graph.builder import (
            build_resume_graph,
            inspect_thread,
            pending_review,
            resume_reviewed_workflow,
        )

        settings = load_settings()
        with _open_review_store(settings) as saver:
            graph = build_resume_graph(saver)
            request = pending_review(graph, thread_id)
            if request is None:
                status = inspect_thread(graph, thread_id)
                reason = _NOT_PENDING_TEXT[status.state.value]
                err_console.print(f"[bold red]Nothing to resume:[/bold red] {reason}")
                raise typer.Exit(code=1)
            decision = _ask_for_decision(console, request)
            state = resume_reviewed_workflow(graph, thread_id, decision)
    except typer.Abort:
        err_console.print(
            "[bold red]No review decision was recorded.[/bold red] The draft was NOT approved "
            "and nothing was sent. The review is still pending; run this command again to decide."
        )
        raise typer.Exit(code=1) from None
    except ImportError as exc:
        err_console.print(f"[bold red]Resume failed:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from None
    except CustomerSupportError as exc:
        err_console.print(f"[bold red]Resume failed:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from None

    approval = state["approval_status"]
    note = state["approval_decision"].reviewer_note
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold")
    grid.add_column()
    grid.add_row("Thread", Text(thread_id))
    grid.add_row("Ticket", Text(request.ticket_id))
    grid.add_row("Verification", Text(state["verification_status"].value))
    grid.add_row("Human review", Text(approval.value))
    if note:
        grid.add_row("Reviewer note", Text(note))
    console.print(Panel(grid, title="Review completed"))
    if approval is ApprovalStatus.APPROVED:
        console.print(
            "[bold green]APPROVED by the reviewer.[/bold green] This is recorded only; no message "
            "has been sent to the customer."
        )
    else:
        console.print("[bold red]REJECTED by the reviewer.[/bold red] This draft must not be sent.")


@app.command("review-status")
def review_status(
    thread_id: Annotated[
        str | None,
        typer.Option("--thread-id", help="Show one thread. Omit to list every saved thread."),
    ] = None,
) -> None:
    """Show which saved workflows are waiting for review and which were decided (no LLM calls)."""
    console = Console()
    err_console = Console(stderr=True)
    try:
        from customer_support.graph.builder import build_resume_graph, inspect_thread
        from customer_support.graph.checkpointing import list_thread_ids

        settings = load_settings()
        with _open_review_store(settings) as saver:
            graph = build_resume_graph(saver)
            ids = [thread_id] if thread_id is not None else list_thread_ids(saver)
            statuses = [inspect_thread(graph, tid) for tid in ids]
    except (CustomerSupportError, ImportError) as exc:
        err_console.print(f"[bold red]Could not read reviews:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from None

    if not statuses:
        console.print("No saved workflows in the checkpoint database.")
        return
    table = Table(title="Saved workflows")
    for column in ("Thread", "Ticket", "State", "Verification"):
        table.add_column(column)
    for item in statuses:
        table.add_row(
            Text(item.thread_id),
            Text(item.ticket_id or "-"),
            Text(item.state.value),
            Text(item.verification_status or "-"),
        )
    console.print(table)
    if thread_id is not None and statuses[0].state.value == "not_found":
        raise typer.Exit(code=1)


kb_app = typer.Typer(help="Build and inspect the local knowledge-base index.", no_args_is_help=True)
app.add_typer(kb_app, name="kb")

_RETRIEVAL_EXTRAS_HINT = (
    "The knowledge-base commands need the retrieval and embeddings extras. Run: "
    "uv sync --group dev --extra workflow --extra retrieval --extra embeddings "
    "--extra groq --extra gemini"
)


@kb_app.command("build")
def kb_build(
    rebuild: Annotated[
        bool,
        typer.Option(
            "--rebuild",
            help="Replace the existing customer_support_kb collection with a fresh index.",
        ),
    ] = False,
) -> None:
    """Index the knowledge-base documents into the local ChromaDB collection.

    The first run downloads the embedding model from Hugging Face if it is not cached.
    By default an already populated collection is left unchanged.
    """
    console = Console()
    err_console = Console(stderr=True)
    try:
        settings = load_settings()
        from customer_support.knowledge.indexer import build_knowledge_base

        console.print(
            f"Embedding model: [bold]{escape(settings.embedding_model)}[/bold] on "
            f"{settings.embedding_device}. If indexing is needed and the model is not cached in "
            f"{escape(str(settings.model_cache_dir))}, it is downloaded now "
            "(one time, needs internet)."
        )
        result = build_knowledge_base(settings, rebuild=rebuild)
    except ImportError:
        err_console.print(
            f"[bold red]Missing dependencies.[/bold red] {escape(_RETRIEVAL_EXTRAS_HINT)}"
        )
        raise typer.Exit(code=1) from None
    except CustomerSupportError as exc:
        err_console.print(f"[bold red]Knowledge-base build failed:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from None

    if result.status == "skipped":
        console.print(
            f"[yellow]Collection '{escape(result.collection_name)}' already holds "
            f"{result.chunk_count} chunks; nothing was changed.[/yellow] "
            "Use --rebuild to replace it."
        )
    else:
        console.print(
            f"[green]Indexed {result.document_count} documents as {result.chunk_count} chunks "
            f"into '{escape(result.collection_name)}'.[/green]"
        )
    for warning in result.warnings:
        console.print(f"[yellow]Warning:[/yellow] {escape(warning)}")


@kb_app.command("status")
def kb_status() -> None:
    """Show the knowledge-base index state (never loads or downloads the embedding model)."""
    console = Console()
    err_console = Console(stderr=True)
    try:
        settings = load_settings()
        from customer_support.knowledge.indexer import get_index_status
        from customer_support.knowledge.loader import list_knowledge_base_files

        try:
            documents = str(len(list_knowledge_base_files(settings.knowledge_base_dir)))
        except CustomerSupportError as exc:
            documents = f"unavailable ({exc})"
        status = get_index_status(settings)
    except ImportError:
        err_console.print(
            f"[bold red]Missing dependencies.[/bold red] {escape(_RETRIEVAL_EXTRAS_HINT)}"
        )
        raise typer.Exit(code=1) from None
    except CustomerSupportError as exc:
        err_console.print(f"[bold red]Status failed:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from None

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold")
    grid.add_column()
    grid.add_row("Collection", Text(status.collection_name))
    grid.add_row("Vector DB path", Text(str(status.vector_db_dir)))
    grid.add_row("Collection exists", Text("yes" if status.exists else "no (run 'kb build')"))
    grid.add_row("Indexed chunks", Text(str(status.chunk_count)))
    grid.add_row("KB documents (files)", Text(documents))
    grid.add_row(
        "Configured embeddings",
        Text(
            f"{settings.embedding_model} "
            f"({settings.embedding_provider}, {settings.embedding_device})"
        ),
    )
    if status.exists:
        built_with = status.embedding_model or "unknown"
        dimension = status.embedding_dimension or "unknown"
        grid.add_row("Index built with", Text(f"{built_with} (dimension {dimension})"))
    grid.add_row(
        "Chunking", Text(f"{settings.chunk_size} tokens, {settings.chunk_overlap} overlap")
    )
    console.print(Panel(grid, title="Knowledge-base index"))


@kb_app.command("query")
def kb_query(
    query: Annotated[str, typer.Option("--query", "-q", help="The question to search for.")],
    category: Annotated[
        str | None,
        typer.Option("--category", "-c", help="Only search policies of this triage category."),
    ] = None,
    top_k: Annotated[int, typer.Option("--top-k", "-k", help="Number of chunks to return.")] = 5,
) -> None:
    """Search the existing local index (read-only; loads the cached embedding model)."""
    console = Console()
    err_console = Console(stderr=True)
    try:
        from customer_support.knowledge.retriever import (
            KnowledgeRetriever,
            normalize_category,
            validate_query,
            validate_top_k,
        )

        settings = load_settings()
        query_text = validate_query(query)
        validate_top_k(top_k)
        category_filter = normalize_category(category)
        chunks = KnowledgeRetriever(settings).retrieve(query_text, category, top_k)
    except ImportError:
        err_console.print(
            f"[bold red]Missing dependencies.[/bold red] {escape(_RETRIEVAL_EXTRAS_HINT)}"
        )
        raise typer.Exit(code=1) from None
    except CustomerSupportError as exc:
        err_console.print(f"[bold red]Query failed:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from None

    shown_filter = category_filter or "none (unfiltered)"
    if category and category_filter is None:
        shown_filter = "none (UNKNOWN does not filter)"
    console.print(f"[bold]Query:[/bold] {escape(query_text)}")
    console.print(
        f"[bold]Category filter:[/bold] {escape(shown_filter)}   [bold]Top-K:[/bold] {top_k}"
    )
    console.print(
        "[dim]Score = exp(-cosine distance), higher is more similar. It is not a probability "
        "or a confidence.[/dim]"
    )
    if not chunks:
        console.print("[yellow]No matching chunks.[/yellow]")
        return
    for chunk in chunks:
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold")
        grid.add_column()
        grid.add_row("Chunk", Text(chunk.chunk_id))
        grid.add_row("Source", Text(chunk.source))
        grid.add_row(
            "Policy", Text(f"{chunk.metadata['policy_id']} ({chunk.metadata['category']})")
        )
        grid.add_row(
            "Score",
            Text(
                f"{chunk.relevance_score:.4f}  "
                f"(cosine similarity {chunk.metadata['cosine_similarity']:.4f})"
            ),
        )
        grid.add_row("Text", Text(chunk.text))
        console.print(Panel(grid, title=f"#{chunk.metadata['rank']}"))


@kb_app.command("sanity")
def kb_sanity(
    top_k: Annotated[int, typer.Option("--top-k", "-k", help="Chunks retrieved per query.")] = 5,
    use_category: Annotated[
        bool,
        typer.Option(
            "--use-category", help="Filter each query by the category given in the dataset."
        ),
    ] = False,
    details: Annotated[bool, typer.Option("--details", help="Show per-query results.")] = False,
    dataset: Annotated[
        Path | None,
        typer.Option(
            "--dataset", help="JSONL dataset (default: data/evaluation/retrieval_sanity.jsonl)."
        ),
    ] = None,
    save: Annotated[
        bool, typer.Option("--save/--no-save", help="Save results under data/evaluation/results/.")
    ] = True,
) -> None:
    """Run the small retrieval sanity benchmark against the existing index (read-only)."""
    console = Console()
    err_console = Console(stderr=True)
    try:
        from customer_support.evaluation.sanity import (
            default_dataset_path,
            load_sanity_dataset,
            run_sanity_evaluation,
            save_report,
        )
        from customer_support.knowledge.loader import load_documents
        from customer_support.knowledge.retriever import KnowledgeRetriever, validate_top_k

        settings = load_settings()
        validate_top_k(top_k)
        path = dataset or default_dataset_path(settings.evaluation_dir)
        policy_ids = {doc.doc_id for doc in load_documents(settings.knowledge_base_dir)}
        records = load_sanity_dataset(path, policy_ids)
        retriever = KnowledgeRetriever(settings)
        report = run_sanity_evaluation(
            retriever, records, path, top_k=top_k, use_category=use_category
        )
        saved = save_report(report, settings.evaluation_dir) if save else None
    except ImportError:
        err_console.print(
            f"[bold red]Missing dependencies.[/bold red] {escape(_RETRIEVAL_EXTRAS_HINT)}"
        )
        raise typer.Exit(code=1) from None
    except CustomerSupportError as exc:
        err_console.print(f"[bold red]Sanity evaluation failed:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from None

    agg = report.aggregate
    table = Table(title=f"Retrieval sanity - {agg.query_count} queries, K={agg.k}")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row(f"Precision@{agg.k} (denominator K)", f"{agg.mean_precision_at_k:.3f}")
    table.add_row(f"Recall@{agg.k}", f"{agg.mean_recall_at_k:.3f}")
    table.add_row("MRR", f"{agg.mrr:.3f}")
    table.add_row(f"Hit Rate@{agg.k}", f"{agg.hit_rate_at_k:.3f}")
    table.add_row(f"NDCG@{agg.k}", f"{agg.mean_ndcg_at_k:.3f}")
    console.print(table)
    console.print(
        f"Mode: {'category-filtered' if use_category else 'unfiltered'}; policy-level metrics; "
        "small development dataset, not a benchmark."
    )
    for warning in report.index["warnings"]:
        console.print(f"[yellow]Index warning:[/yellow] {escape(warning)}")

    if details:
        detail = Table(title="Per query")
        for column in ("ID", "Type", "Expected", "Retrieved (policies)", "RR", "Recall"):
            detail.add_column(column)
        for r in report.results:
            detail.add_row(
                r.record.query_id,
                r.record.query_type or "",
                ", ".join(r.record.expected_relevant_policy_ids),
                ", ".join(r.retrieved_policy_ids),
                f"{r.metrics.reciprocal_rank:.2f}",
                f"{r.metrics.recall_at_k:.2f}",
            )
        console.print(detail)
    if saved is not None:
        console.print(f"Results saved to {escape(str(saved))}")


eval_app = typer.Typer(help="Offline and live evaluations (live ones need confirmation).")
app.add_typer(eval_app, name="eval", no_args_is_help=True)


@eval_app.command("triage")
def eval_triage(
    confirm_api_call: Annotated[
        bool,
        typer.Option(
            "--confirm-api-call",
            help="Required to run. One request per ticket is sent to the configured provider.",
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate the dataset and show the plan; send nothing."),
    ] = False,
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            help="Override the manifest baseline model for this run only (recorded in the run).",
        ),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option("--limit", help="Evaluate only the first N tickets (marks the run partial)."),
    ] = None,
    delay_seconds: Annotated[
        float,
        typer.Option("--delay-seconds", min=0.0, help="Pause between requests (never a retry)."),
    ] = 2.0,
    max_consecutive_failures: Annotated[
        int,
        typer.Option(
            "--max-consecutive-failures", min=1, help="Abort after this many failures in a row."
        ),
    ] = 10,
    resume: Annotated[
        str | None,
        typer.Option(
            "--resume",
            help=(
                "Continue an incomplete run (its run id or directory). Completed tickets are "
                "kept and never re-sent; failed and unattempted tickets are requested. The "
                "configuration must match the original exactly. Saves a NEW run directory."
            ),
        ),
    ] = None,
) -> None:
    """Baseline-evaluate the Triage Agent on the test set (PRELIMINARY, AI-annotated labels)."""
    console = Console()
    err_console = Console(stderr=True)
    if resume is not None and limit is not None:
        err_console.print(
            "[bold red]Evaluation not started:[/bold red] --limit cannot be used with --resume."
        )
        raise typer.Exit(code=1)
    resume_plan = None
    try:
        from customer_support.evaluation.triage_eval import (
            PRELIMINARY_LABEL,
            plan_evaluation,
        )
        from customer_support.evaluation.triage_resume import plan_resume

        settings = load_settings()
        if resume is not None:
            resume_plan = plan_resume(
                settings,
                resume,
                model_override=model,
                delay_seconds=delay_seconds,
                max_consecutive_failures=max_consecutive_failures,
                require_key=False,
            )
            plan = resume_plan.plan
        else:
            plan = plan_evaluation(settings, model_override=model, limit=limit, require_key=False)
    except CustomerSupportError as exc:
        err_console.print(f"[bold red]Evaluation not started:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from None

    prepared = plan.prepared
    requests = resume_plan.requests if resume_plan else len(plan.selected)
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold")
    grid.add_column()
    grid.add_row("Provider / model", Text(f"{plan.config.provider} / {plan.config.model}"))
    grid.add_row("Model origin", Text(plan.config.origin))
    grid.add_row("API key", Text("set" if plan.settings.active_api_key else "NOT SET"))
    grid.add_row("Tickets", Text(f"{len(plan.selected)} of {len(prepared.records)}"))
    if resume_plan is not None:
        source = resume_plan.source
        grid.add_row("Resuming run", Text(source.run_id))
        grid.add_row(
            "Source run status",
            Text(
                f"{source.metadata.get('evaluation_status')}: {source.metadata.get('stop_reason')}"
            ),
        )
        limit_info = resume_plan.last_rate_limit
        hints = (
            {
                k: v
                for k, v in limit_info.items()
                if v is not None and k not in {"note", "observed_at_utc", "ticket_id"}
            }
            if limit_info
            else None
        )
        grid.add_row(
            "Provider rate-limit hints",
            Text(
                f"{hints} (as reported {limit_info['observed_at_utc']}; reset time not assumed)"
                if hints
                else "not recorded for the source run"
            ),
        )
        grid.add_row(
            "Preserved (never re-sent)", Text(f"{len(resume_plan.preserved)} completed predictions")
        )
        grid.add_row("To retry", Text(f"{len(resume_plan.retry)} previously failed tickets"))
        grid.add_row("To run", Text(f"{len(resume_plan.fresh)} previously unattempted tickets"))
        grid.add_row(
            "Configuration checks",
            Text(
                f"all {sum(c.blocking for c in resume_plan.checks)} blocking checks match "
                "(dataset, manifest, provider, model, prompt, generation settings, schema)"
            ),
        )
    grid.add_row("Requests", Text(f"{requests} (one per ticket, triage only)"))
    grid.add_row("Pause between requests", Text(f"{delay_seconds:g} s (no retries of our own)"))
    grid.add_row("Dataset sha256", Text(prepared.test_sha256))
    grid.add_row("Manifest sha256", Text(prepared.manifest_sha256))
    grid.add_row("Annotation", Text(f"{prepared.annotation_status_counts}, not human-validated"))
    console.print(Panel(grid, title=PRELIMINARY_LABEL))

    if dry_run:
        console.print(
            "Dry run: the dataset and manifest are valid. [bold]No request was sent.[/bold]"
        )
        raise typer.Exit(code=0 if plan.settings.active_api_key else 1)
    if not confirm_api_call:
        err_console.print(
            "[yellow]No request was sent.[/yellow] This evaluation calls the configured LLM "
            f"provider {requests} times and may use your API quota. Re-run with "
            "[bold]--confirm-api-call[/bold] to proceed."
        )
        raise typer.Exit(code=1)

    try:
        from customer_support.agents.triage import TriageAgent
        from customer_support.evaluation.triage_eval import execute_evaluation, settings_for

        live_settings = settings_for(plan.config, settings)
        plan.settings = live_settings
        agent = TriageAgent(settings=live_settings)

        def progress(done: int, total: int, prediction) -> None:
            console.print(
                f"[{done}/{total}] {prediction.ticket_id} {prediction.status} "
                f"{prediction.latency_seconds or 0:.2f}s"
            )

        run_dir, metadata, report = execute_evaluation(
            plan,
            agent,
            delay_seconds=delay_seconds,
            max_consecutive_failures=max_consecutive_failures,
            on_progress=progress,
            resume=resume_plan.context if resume_plan else None,
        )
    except ImportError:
        err_console.print(
            "[bold red]Missing dependencies.[/bold red] Run: "
            "uv sync --group dev --extra workflow --extra groq"
        )
        raise typer.Exit(code=1) from None
    except CustomerSupportError as exc:
        err_console.print(f"[bold red]Evaluation failed:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from None

    head = report["headline_end_to_end"]
    tickets = report["tickets"]
    console.print(
        f"{PRELIMINARY_LABEL}\nStatus {metadata['evaluation_status']}: "
        f"{tickets['completed']} completed, {tickets['failed']} failed, "
        f"{tickets['not_attempted']} not attempted of {tickets['total']}.\n"
        f"Strict accuracy (failures count as wrong): {head['correct']}/{head['n']}"
    )
    console.print(f"Results saved to {escape(str(run_dir))}")
    lineage = metadata.get("lineage")
    if lineage:
        console.print(escape(lineage["disclosure"]))
    info = metadata.get("rate_limit")
    if info:
        hints = {
            k: v
            for k, v in info.items()
            if v is not None and k not in {"note", "observed_at_utc", "ticket_id"}
        }
        err_console.print(
            f"[bold yellow]Stopped by a provider rate limit (HTTP 429)[/bold yellow] at "
            f"{escape(info['ticket_id'])}; no further request was sent. Provider hints: "
            f"{escape(str(hints)) if hints else 'none given'}. The reset time is not assumed."
        )
    if (
        not metadata.get("baseline_complete", True)
        and metadata["evaluation_status"] != "partial_limit"
    ):
        from customer_support.evaluation.triage_resume import resume_command

        err_console.print(
            "The run is incomplete. After the provider quota has recovered, resume with:\n  "
            f"{escape(resume_command(metadata['run_id']))}"
        )
    if metadata["evaluation_status"] not in {"complete", "partial_limit"}:
        raise typer.Exit(code=1)


@eval_app.command("retrieval")
def eval_retrieval(
    source: Annotated[
        str,
        typer.Option(
            "--source",
            "-s",
            help=(
                "Queries and relevance judgments: sanity (31 hand-written queries), triage-dev "
                "or triage-test (expected_policy_ids of the AI-annotated triage tickets)."
            ),
        ),
    ] = "sanity",
    top_k: Annotated[int, typer.Option("--top-k", "-k", help="Chunks retrieved per query.")] = 5,
    oracle_category_filter: Annotated[
        bool,
        typer.Option(
            "--oracle-category-filter",
            help=(
                "Filter each query by its dataset category (an upper bound: production search "
                "is unfiltered). The category is never used as a relevance label."
            ),
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Validate the dataset and show the plan; load no model and run no retrieval.",
        ),
    ] = False,
    details: Annotated[bool, typer.Option("--details", help="Show per-query results.")] = False,
    dataset: Annotated[
        Path | None,
        typer.Option("--dataset", help="Override the default JSONL file of the chosen source."),
    ] = None,
    save: Annotated[
        bool,
        typer.Option("--save/--no-save", help="Save a new run under data/evaluation/results/."),
    ] = True,
) -> None:
    """Evaluate retrieval alone (no agents, no LLM, no API calls; local embeddings only).

    Relevance judgments are AI-assisted or hand-written and NOT human-validated, so every result
    is preliminary. Results are saved to a new directory and never overwrite an earlier run.
    """
    console = Console()
    err_console = Console(stderr=True)
    try:
        from customer_support.evaluation import retrieval_eval as rev
        from customer_support.evaluation.triage_dataset import policy_ids_from_knowledge_base
        from customer_support.knowledge.retriever import KnowledgeRetriever, validate_top_k

        if source not in rev.SOURCES:
            raise EvaluationError(
                f"Unknown --source {source!r}. Use one of: {', '.join(rev.SOURCES)}."
            )
        settings = load_settings()
        validate_top_k(top_k)
        path = dataset or rev.default_dataset_path(source, settings.evaluation_dir)
        policy_ids = policy_ids_from_knowledge_base(settings.knowledge_base_dir)
        queries = rev.load_queries(source, path, policy_ids)
        description = rev.describe_queries(queries)
        corpus = rev.corpus_fingerprint(settings.knowledge_base_dir)
        cutoffs = rev.cutoffs_for(top_k)
        # Only look for the index file: opening Chroma (even read-only) can refresh its files.
        index_present = (settings.vector_db_dir / "chroma.sqlite3").is_file()
        mode = (
            "oracle category filter (upper bound)"
            if oracle_category_filter
            else "unfiltered (as in production)"
        )

        plan = Table.grid(padding=(0, 2))
        plan.add_column(style="bold")
        plan.add_column()
        plan.add_row("Source", Text(f"{source} ({path.name})"))
        plan.add_row(
            "Queries",
            Text(
                f"{description['queries']} ({description['scorable']} scorable, "
                f"{description['unscorable']} without expected policies - run but not scored)"
            ),
        )
        plan.add_row("Judgments", Text(f"{description['annotation_status_counts']}"))
        plan.add_row("Retrieval", Text(f"top {top_k} chunks, {mode}"))
        plan.add_row("Metric cutoffs", Text(", ".join(f"K={k}" for k in cutoffs)))
        plan.add_row(
            "Corpus", Text(f"{corpus['documents']} documents, {corpus['corpus_sha256'][:16]}...")
        )
        plan.add_row(
            "Index",
            Text(
                f"{settings.chroma_collection_name}: present (opened only by a real run)"
                if index_present
                else "MISSING - run 'kb build' first"
            ),
        )
        plan.add_row("API calls", Text("none (local embeddings and local index only)"))
        console.print(
            Panel(plan, title="Retrieval evaluation plan (PRELIMINARY - not human-validated)")
        )
        if source == "triage-test":
            console.print(
                "[yellow]Test set:[/yellow] do not tune chunking, top-k, embeddings or the corpus "
                "against these results; use triage-dev for that."
            )
        if dry_run:
            console.print("[green]Dry run: nothing was retrieved and nothing was written.[/green]")
            return
        if not index_present:
            raise EvaluationError(
                "The knowledge-base index is missing. Run: customer-support kb build"
            )

        retriever = KnowledgeRetriever(settings)
        info = retriever.index_info
        outcomes = rev.run_queries(
            retriever, queries, top_k=top_k, oracle_category_filter=oracle_category_filter
        )
        summary = rev.summarize(outcomes, top_k=top_k)
        run_id = rev.new_run_id()
        metadata = rev.build_run_metadata(
            run_id=run_id,
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
            source=source,
            dataset_path=path,
            description=description,
            human_validated=rev.manifest_human_validated(source, settings.evaluation_dir),
            corpus=corpus,
            index={
                "collection": info.collection_name,
                "chunk_count": info.chunk_count,
                "embedding_model": info.embedding_model,
                "embedding_dimension": info.embedding_dimension,
                "warnings": list(info.warnings),
            },
            retrieval_config={
                "top_k": top_k,
                "cutoffs": list(cutoffs),
                "category_filter_mode": mode,
                "score_type": "exp(-cosine_distance)",
                "dense_semantic_search_only": True,
                "chunk_size": settings.chunk_size,
                "chunk_overlap": settings.chunk_overlap,
                "embedding_provider": settings.embedding_provider,
                "embedding_model": settings.embedding_model,
                "embedding_device": settings.embedding_device,
                "collection": settings.chroma_collection_name,
                "warmup_query_untimed": True,
            },
        )
        saved = rev.save_run(settings.evaluation_dir, metadata, summary, outcomes) if save else None
    except ImportError:
        err_console.print(
            f"[bold red]Missing dependencies.[/bold red] {escape(_RETRIEVAL_EXTRAS_HINT)}"
        )
        raise typer.Exit(code=1) from None
    except CustomerSupportError as exc:
        err_console.print(f"[bold red]Retrieval evaluation failed:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from None

    table = Table(title=f"Retrieval - {summary['queries_scorable']} scorable queries")
    table.add_column("K", justify="right")
    for column in ("Precision@K", "Recall@K", "MRR", "Hit Rate@K", "NDCG@K"):
        table.add_column(column, justify="right")
    by_k = summary["relevance_metrics_by_k"]
    for k in summary["cutoffs"]:
        m = by_k[str(k)]
        table.add_row(
            str(k),
            f"{m['mean_precision_at_k']:.3f}",
            f"{m['mean_recall_at_k']:.3f}",
            f"{m['mrr']:.3f}",
            f"{m['hit_rate_at_k']:.3f}",
            f"{m['mean_ndcg_at_k']:.3f}",
        )
    console.print(table)
    behaviour, latency = summary["retrieval_behaviour"], summary["latency_ms"]
    console.print(
        f"Empty-result rate {behaviour['empty_result_rate']:.3f}; mean chunks "
        f"{behaviour['mean_chunks_returned']:.2f}; mean distinct policies "
        f"{behaviour['mean_distinct_policies_returned']:.2f}; latency mean "
        f"{latency['mean']:.1f} ms, p95 {latency['p95']:.1f} ms."
    )
    console.print(
        "Precision@K divides by K although K chunks cover fewer distinct policies; compare it only "
        "at equal K. Judgments are not human-validated."
    )
    groups = Table(title="By category (group)")
    for column in ("Group", "Queries", "Scored", f"Recall@{top_k}", "MRR", f"NDCG@{top_k}"):
        groups.add_column(column)
    for name, item in summary["by_group"].items():
        metrics = item["relevance_metrics_by_k"]
        top = metrics[str(top_k)] if metrics else None
        groups.add_row(
            name,
            str(item["queries"]),
            str(item["scorable"]),
            f"{top['mean_recall_at_k']:.3f}" if top else "n/a",
            f"{top['mrr']:.3f}" if top else "n/a",
            f"{top['mean_ndcg_at_k']:.3f}" if top else "n/a",
        )
    console.print(groups)
    for warning in info.warnings:
        console.print(f"[yellow]Index warning:[/yellow] {escape(warning)}")
    if details:
        detail = Table(title="Per query")
        for column in ("ID", "Expected", "Retrieved (policies)", "RR", f"Recall@{top_k}"):
            detail.add_column(column)
        for outcome in outcomes:
            m = outcome.metrics.get(top_k)
            detail.add_row(
                outcome.query.query_id,
                ", ".join(outcome.query.expected_policy_ids) or "-",
                ", ".join(outcome.ranked_policy_ids) or "(none)",
                f"{m.reciprocal_rank:.2f}" if m else "n/a",
                f"{m.recall_at_k:.2f}" if m else "n/a",
            )
        console.print(detail)
    if saved is not None:
        console.print(f"Results saved to {escape(str(saved))}")


@eval_app.command("retrieval-agent")
def eval_retrieval_agent(
    confirm_api_call: Annotated[
        bool,
        typer.Option(
            "--confirm-api-call",
            help="Required to run. One retrieval-agent request per ticket goes to the provider.",
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate inputs and show the plan; send nothing."),
    ] = False,
    triage_run: Annotated[
        str | None,
        typer.Option(
            "--triage-run",
            help="Completed triage run whose stored predictions feed the agent (default: newest).",
        ),
    ] = None,
    baseline_run: Annotated[
        str | None,
        typer.Option(
            "--baseline-run",
            help="Phase 5B.2 unfiltered top-5 test run to compare with (default: newest).",
        ),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit", help="Evaluate only the first N tickets of the fixed random order."
        ),
    ] = None,
    delay_seconds: Annotated[
        float,
        typer.Option("--delay-seconds", min=0.0, help="Pause between requests (never a retry)."),
    ] = 2.0,
    max_consecutive_failures: Annotated[
        int,
        typer.Option("--max-consecutive-failures", min=1, help="Abort after this many in a row."),
    ] = 10,
    details: Annotated[bool, typer.Option("--details", help="Show per-ticket results.")] = False,
    save: Annotated[
        bool,
        typer.Option("--save/--no-save", help="Save a new run under data/evaluation/results/."),
    ] = True,
) -> None:
    """Evaluate the Knowledge Retrieval Agent (PRELIMINARY, AI-annotated relevance judgments).

    One LLM request per ticket: the real agent writes its search query as a tool call; the real
    tool and retriever then search locally. Compared with the Phase 5B.2 retriever baseline.
    """
    console = Console()
    err_console = Console(stderr=True)
    try:
        from customer_support.evaluation import retrieval_agent_eval as rae
        from customer_support.evaluation.retrieval_eval import corpus_fingerprint
        from customer_support.evaluation.triage_eval import settings_for
        from customer_support.llm import factory as llm_factory

        settings = load_settings()
        plan = rae.plan_agent_evaluation(
            settings, triage_run=triage_run, baseline_run=baseline_run, limit=limit
        )
        index_present = (settings.vector_db_dir / "chroma.sqlite3").is_file()
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold")
        grid.add_column()
        grid.add_row("Provider / model", Text(f"{plan.config.provider} / {plan.config.model}"))
        grid.add_row("API key", Text("set" if settings.groq_api_key else "NOT SET"))
        grid.add_row(
            "Tickets",
            Text(f"{len(plan.tickets)} of {plan.scorable_total} scorable test tickets"),
        )
        grid.add_row("Order", Text("fixed pseudo-random (SHA-256 of ticket id)"))
        grid.add_row("Triage input", Text(f"stored predictions of run {plan.triage_source.run_id}"))
        grid.add_row("Compared with", Text(f"retriever baseline {plan.baseline.run_id}"))
        grid.add_row(
            "Requests", Text(f"{len(plan.tickets)} (one per ticket, retrieval agent only)")
        )
        grid.add_row("Pause between requests", Text(f"{delay_seconds:g} s (no retries of our own)"))
        grid.add_row("Headline", Text(f"first {rae.HEADLINE_CHUNKS} chunks, K = {rae.CUTOFFS}"))
        grid.add_row(
            "Index",
            Text("present (opened only by a live run)" if index_present else "MISSING - kb build"),
        )
        grid.add_row("Dataset sha256", Text(plan.prepared.test_sha256))
        console.print(Panel(grid, title=rae.PRELIMINARY_LABEL))
        console.print(
            "[yellow]Test set:[/yellow] do not tune the retrieval prompt or the agent against "
            "these results."
        )
        if dry_run:
            console.print("Dry run: inputs are valid. [bold]No request was sent.[/bold]")
            return
        if not confirm_api_call:
            err_console.print(
                "[yellow]No request was sent.[/yellow] This evaluation calls the configured LLM "
                f"provider {len(plan.tickets)} times and may use your API quota. Re-run with "
                "[bold]--confirm-api-call[/bold] to proceed."
            )
            raise typer.Exit(code=1)
        if not index_present:
            raise EvaluationError(
                "The knowledge-base index is missing. Run: customer-support kb build"
            )

        from customer_support.agents.retrieval import RetrievalAgent
        from customer_support.knowledge.retriever import KnowledgeRetriever
        from customer_support.tools.knowledge_base import create_knowledge_base_tool

        live_settings = settings_for(plan.config, settings)
        retriever = KnowledgeRetriever(live_settings)
        info = retriever.index_info  # local; fails before any quota is spent
        tool = create_knowledge_base_tool(retriever)
        agent = RetrievalAgent(tool, settings=live_settings)
        run_id = rae.new_run_id()

        def progress(done: int, total: int, result) -> None:
            console.print(f"[{done}/{total}] {result.ticket.record.ticket_id} {result.status}")

        run = rae.run_agent_evaluation(
            agent,
            tool,
            plan.tickets,
            run_id=run_id,
            delay_seconds=delay_seconds,
            max_consecutive_failures=max_consecutive_failures,
            limited=plan.limited,
            on_progress=progress,
        )
        summary = rae.summarize_agent(run, plan.baseline)
        metadata = rae.build_run_metadata(
            run_id=run_id,
            plan=plan,
            run=run,
            api_key_set=live_settings.active_api_key is not None,
            generation={
                "temperature": llm_factory.LLM_TEMPERATURE,
                "request_timeout_seconds": llm_factory.LLM_TIMEOUT_SECONDS,
                "provider_sdk_max_retries": llm_factory.LLM_MAX_RETRIES,
                "tool_choice": "search_knowledge_base (forced)",
            },
            corpus=corpus_fingerprint(settings.knowledge_base_dir),
            index={
                "collection": info.collection_name,
                "chunk_count": info.chunk_count,
                "embedding_model": info.embedding_model,
                "embedding_dimension": info.embedding_dimension,
                "warnings": list(info.warnings),
            },
            retrieval_config={
                "tool_category_filter": None,
                "dense_semantic_search_only": True,
                "chunk_size": settings.chunk_size,
                "chunk_overlap": settings.chunk_overlap,
                "embedding_model": settings.embedding_model,
                "embedding_device": settings.embedding_device,
                "collection": settings.chroma_collection_name,
            },
            delay_seconds=delay_seconds,
            max_consecutive_failures=max_consecutive_failures,
        )
        saved = (
            rae.save_agent_run(settings.evaluation_dir, metadata, summary, run) if save else None
        )
    except ImportError:
        err_console.print(
            "[bold red]Missing dependencies.[/bold red] Run: "
            "uv sync --group dev --extra workflow --extra retrieval --extra embeddings "
            "--extra groq"
        )
        raise typer.Exit(code=1) from None
    except CustomerSupportError as exc:
        err_console.print(
            f"[bold red]Retrieval agent evaluation failed:[/bold red] {escape(str(exc))}"
        )
        raise typer.Exit(code=1) from None

    tickets = summary["tickets"]
    console.print(
        f"{rae.PRELIMINARY_LABEL}\nStatus {run.status}: {tickets['completed']} completed, "
        f"{tickets['failed']} failed, {tickets['not_attempted']} not attempted of "
        f"{tickets['selected']}."
    )
    table = Table(title="Agent versus retriever baseline (paired; difference = agent - baseline)")
    for column in ("K", "Metric", "Baseline", "Agent", "Difference", "95% CI", "better/worse/tied"):
        table.add_column(column, justify="right" if column != "Metric" else "left")
    for k, metrics in summary["comparison_with_retriever_baseline"]["by_k"].items():
        for name in ("recall", "reciprocal_rank", "ndcg", "hit", "precision"):
            m = metrics[name]
            table.add_row(
                k,
                name,
                f"{m['baseline_mean']:.3f}",
                f"{m['agent_mean']:.3f}",
                f"{m['mean_difference']:+.3f}",
                f"{m['difference_ci95'][0]:+.3f}..{m['difference_ci95'][1]:+.3f}",
                f"{m['agent_better']}/{m['agent_worse']}/{m['tied']}",
            )
    console.print(table)
    behaviour = summary["agent_behaviour"]
    console.print(
        f"Tool-call success {behaviour['tool_call_success_rate']:.3f}; requested top_k "
        f"{behaviour['requested_top_k']}; queries with PII detected "
        f"{behaviour['queries_with_pii_detected']}; agent step latency mean "
        f"{summary['latency_ms']['mean']:.0f} ms."
    )
    console.print(escape(summary["headline_note"]))
    if details:
        detail = Table(title="Per ticket")
        for column in ("Ticket", "Status", "Expected", "Retrieved (policies)", "Recall@5"):
            detail.add_column(column)
        for r in run.results:
            m = r.outcome.metrics.get(5) if r.outcome else None
            detail.add_row(
                r.ticket.record.ticket_id,
                r.status,
                ", ".join(r.ticket.query.expected_policy_ids),
                ", ".join(r.outcome.ranked_policy_ids) if r.outcome else "-",
                f"{m.recall_at_k:.2f}" if m else "n/a",
            )
        console.print(detail)
    if run.rate_limit is not None:
        err_console.print(
            "[bold yellow]Stopped by a provider rate limit (HTTP 429)[/bold yellow]; no further "
            "request was sent. The result is partial; the reset time is not assumed."
        )
    if saved is not None:
        console.print(f"Results saved to {escape(str(saved))}")
    if run.status not in {"complete", "partial_limit"}:
        raise typer.Exit(code=1)


human_app = typer.Typer(
    help=(
        "Independent human validation of the evaluation labels. Offline: these commands never "
        "call a model or provider. AI-reviewed labels are NOT human-validated."
    )
)
eval_app.add_typer(human_app, name="human", no_args_is_help=True)

SplitName = Literal["test", "dev"]
HUMAN_BANNER = "HUMAN VALIDATION - AI-reviewed labels are not human-validated"


def _human_fail(exc: Exception) -> typer.Exit:
    Console(stderr=True).print(f"[bold red]Not done:[/bold red] {escape(str(exc))}")
    return typer.Exit(code=1)


def _human_context(split: SplitName):
    """Load a split with the settings' evaluation and knowledge-base directories."""
    from customer_support.evaluation.human_validation import load_split_context
    from customer_support.evaluation.triage_dataset import Split

    settings = load_settings()
    return load_split_context(settings.evaluation_dir, settings.knowledge_base_dir, Split(split))


def _default_guidelines() -> Path:
    from customer_support.config import DEFAULT_PROJECT_ROOT

    return DEFAULT_PROJECT_ROOT / "docs" / "evaluation" / "labeling_guidelines.md"


@human_app.command("export")
def human_export(
    annotator: Annotated[
        str, typer.Option("--annotator", help="Pseudonym of the annotator (no names or emails).")
    ],
    split: Annotated[SplitName, typer.Option("--split")] = "test",
    seed: Annotated[
        int | None, typer.Option("--seed", help="Shuffle seed (default: stable).")
    ] = None,
    expose_ticket_ids: Annotated[
        bool,
        typer.Option(
            "--expose-ticket-ids",
            help="Show ticket ids in the sheet. NOT blind: ids are ordered by category.",
        ),
    ] = False,
    guidelines: Annotated[Path | None, typer.Option("--guidelines")] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Show the plan; write nothing.")
    ] = False,
) -> None:
    """Write a blind annotation sheet (ticket text only, shuffled), its key and instructions."""
    from customer_support.evaluation.human_annotation import (
        check_actor_id,
        export_sheet,
        policy_titles_from_knowledge_base,
    )

    console = Console()
    try:
        check_actor_id(annotator, "annotator")
        context = _human_context(split)
        settings = load_settings()
        console.print(
            f"[bold]{HUMAN_BANNER}[/bold]\nExport for annotator [bold]{escape(annotator)}[/bold]: "
            f"{len(context.records)} {split} tickets, shuffled under opaque review ids. The sheet "
            "contains no AI category, flag, rationale, policy ids, slice or status."
        )
        if expose_ticket_ids:
            console.print(
                "[yellow]Warning:[/yellow] ticket ids are ordered by category and can hint at the "
                "answer; this export is NOT blind."
            )
        if dry_run:
            console.print("Dry run: [bold]nothing was written.[/bold]")
            return
        result = export_sheet(
            context.records,
            split=context.split,
            annotator_id=annotator,
            dataset_path=context.source_path,
            guidelines_path=guidelines or _default_guidelines(),
            policies=policy_titles_from_knowledge_base(settings.knowledge_base_dir),
            human_dir=context.human_dir,
            seed=seed,
            expose_ticket_ids=expose_ticket_ids,
        )
    except CustomerSupportError as exc:
        raise _human_fail(exc) from None
    console.print(
        f"Export [bold]{escape(result.export_id)}[/bold] written to "
        f"{escape(str(result.export_dir))}\n"
        f"  sheet: {result.sheet.name} (fill this in)\n  key: {result.key.name} (keep it away from "
        f"the annotator's sheet)\n  instructions: {result.instructions.name}; guidelines: "
        f"{result.guidelines.name}\nThe annotator should not open the dataset files while working."
    )


@human_app.command("validate")
def human_validate(
    sheet: Annotated[Path, typer.Option("--sheet")],
    key: Annotated[Path, typer.Option("--key")],
) -> None:
    """Check a filled sheet without importing it (the same checks as import --dry-run)."""
    _human_import(sheet, key, dry_run=True)


@human_app.command("import")
def human_import(
    sheet: Annotated[Path, typer.Option("--sheet")],
    key: Annotated[Path, typer.Option("--key")],
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Validate only; write nothing.")
    ] = False,
) -> None:
    """Import completed (and in-progress) human annotations into the audit log."""
    _human_import(sheet, key, dry_run=dry_run)


def _human_import(sheet: Path, key: Path, *, dry_run: bool) -> None:
    from customer_support.evaluation.human_annotation import import_sheet, read_key
    from customer_support.evaluation.human_validation import refuse_if_frozen

    console = Console()
    try:
        split = read_key(key)["split"]
        context = _human_context(split)
        refuse_if_frozen(context.eval_dir, context.split)
        result = import_sheet(
            sheet,
            key,
            records=context.records,
            dataset_path=context.source_path,
            valid_policy_ids=context.policy_ids,
            log=context.annotation_log,
            dry_run=dry_run,
        )
        if result.written:
            context.refresh_manifest()
    except CustomerSupportError as exc:
        raise _human_fail(exc) from None
    verb = "Validated (dry run, nothing written)" if dry_run else "Imported"
    console.print(
        f"[bold]{HUMAN_BANNER}[/bold]\n{verb}: annotator {escape(result.annotator_id)}, "
        f"{result.split} split. Complete {result.complete}, in progress {result.in_progress}, "
        f"unchanged {result.unchanged}, untouched {result.untouched}, new revisions of earlier "
        f"annotations {result.revisions}."
    )
    if result.in_progress:
        console.print(
            "In-progress rows are saved but do not count as reviewed until every mandatory field "
            "is filled in."
        )


@human_app.command("status")
def human_status(
    split: Annotated[
        SplitName | None, typer.Option("--split", help="Default: both splits.")
    ] = None,
    min_annotators: Annotated[int, typer.Option("--min-annotators", min=1)] = 1,
) -> None:
    """Show annotation and adjudication progress."""
    from customer_support.evaluation.human_validation import (
        progress_summary,
        read_validation_manifest,
    )

    console = Console()
    try:
        names: list[SplitName] = [split] if split else ["test", "dev"]
        console.print(f"[bold]{HUMAN_BANNER}[/bold]")
        for name in names:
            context = _human_context(name)
            states = context.states(min_annotators)
            summary = progress_summary(states, context.annotation_log.read())
            manifest = read_validation_manifest(context.eval_dir) or {}
            block = manifest.get("splits", {}).get(name, {})
            table = Table(title=f"{name}: {summary['tickets']} tickets")
            table.add_column("State")
            table.add_column("Tickets", justify="right")
            for state, count in summary["states"].items():
                table.add_row(state, str(count))
            console.print(table)
            for annotator, counts in summary["annotators"].items():
                console.print(
                    f"  annotator {escape(annotator)}: {counts['complete']} complete, "
                    f"{counts['in_progress']} in progress, {counts['not_started']} not started"
                )
            adj = summary["adjudication"]
            console.print(
                f"  adjudication: {adj['needed_and_unresolved']} unresolved "
                f"({adj['stale']} stale), {adj['done']} done"
            )
            console.print(
                f"  ready to generate the validated dataset: {summary['ready_to_generate']}; "
                f"human-validated: {bool(block.get('human_validated'))}; "
                f"frozen: {bool(block.get('frozen'))}"
            )
    except CustomerSupportError as exc:
        raise _human_fail(exc) from None


@human_app.command("report")
def human_report(
    split: Annotated[SplitName, typer.Option("--split")] = "test",
    min_annotators: Annotated[int, typer.Option("--min-annotators", min=1)] = 1,
    save: Annotated[bool, typer.Option("--save/--no-save", help="Save JSON and markdown.")] = True,
) -> None:
    """AI-versus-human disagreement report (no ticket text; saved in human_validation/reports)."""
    from customer_support.evaluation.human_validation import build_report, write_report

    console = Console()
    try:
        context = _human_context(split)
        report = build_report(
            context.records,
            context.states(min_annotators),
            split=context.split,
            source_sha256=context.source_sha256,
        )
        saved = write_report(context.human_dir, report) if save else None
    except CustomerSupportError as exc:
        raise _human_fail(exc) from None
    c, t = report["classification"], report["totals"]
    console.print(
        f"[bold]{HUMAN_BANNER}[/bold]\n{escape(report['label'])}\n"
        f"Tickets {report['tickets']}: agreement {c['agreement']}, disagreement "
        f"{c['disagreement']} (adjudicated {c['disagreement_resolved_by_adjudication']}, "
        f"unresolved {c['unresolved_adjudication']}), missing human annotation "
        f"{c['missing_human_annotation']}.\n"
        f"Category disagreements {t['category_disagreements']}, review-flag "
        f"{t['review_flag_disagreements']}, policy references "
        f"{t['policy_reference_disagreements']}, alternates {t['alternates_disagreements']}."
    )
    inter = report["inter_annotator_agreement"]
    console.print(
        "Inter-annotator agreement: "
        + ("see the report" if inter["available"] else f"not available ({escape(inter['reason'])})")
    )
    if saved:
        console.print(f"Saved {escape(saved[0].name)} and {escape(saved[1].name)} in reports/")


@human_app.command("adjudication-sheet")
def human_adjudication_sheet(
    split: Annotated[SplitName, typer.Option("--split")] = "test",
    out: Annotated[Path | None, typer.Option("--out")] = None,
    include_adjudicated: Annotated[bool, typer.Option("--include-adjudicated")] = False,
    min_annotators: Annotated[int, typer.Option("--min-annotators", min=1)] = 1,
) -> None:
    """Write a sheet of the disagreements that need a decision (never overwrites a file)."""
    from datetime import UTC, datetime

    from customer_support.evaluation.human_validation import (
        adjudication_rows,
        write_adjudication_sheet,
    )

    console = Console()
    try:
        context = _human_context(split)
        rows = adjudication_rows(
            context.records, context.states(min_annotators), include_adjudicated=include_adjudicated
        )
        if not rows:
            console.print("No disagreement needs adjudication. Nothing was written.")
            return
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        target = (
            out or context.human_dir / "adjudication_sheets" / f"adjudication_{split}_{stamp}.csv"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        write_adjudication_sheet(target, rows)
    except FileExistsError:
        raise _human_fail(
            RuntimeError("Refusing to overwrite an existing file; choose another --out.")
        ) from None
    except (CustomerSupportError, OSError) as exc:
        raise _human_fail(exc) from None
    console.print(
        f"Wrote {len(rows)} disagreement(s) to {escape(str(target))}. For each row fill `decision` "
        "(ai, human, human:<annotator> or custom) and `adjudication_rationale`; leave undecided "
        "rows blank. Nothing is decided automatically."
    )


@human_app.command("adjudicate")
def human_adjudicate(
    sheet: Annotated[Path, typer.Option("--sheet")],
    adjudicator: Annotated[str, typer.Option("--adjudicator", help="Adjudicator pseudonym.")],
    split: Annotated[SplitName, typer.Option("--split")] = "test",
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
    min_annotators: Annotated[int, typer.Option("--min-annotators", min=1)] = 1,
) -> None:
    """Record the adjudication decisions of a filled adjudication sheet."""
    from customer_support.evaluation.human_validation import (
        import_adjudications,
        refuse_if_frozen,
    )

    console = Console()
    try:
        context = _human_context(split)
        refuse_if_frozen(context.eval_dir, context.split)
        result = import_adjudications(
            sheet,
            records=context.records,
            states=context.states(min_annotators),
            source_sha256=context.source_sha256,
            adjudicator_id=adjudicator,
            valid_policy_ids=context.policy_ids,
            log=context.adjudication_log,
            dry_run=dry_run,
        )
        if result.written:
            context.refresh_manifest(min_annotators=min_annotators)
    except CustomerSupportError as exc:
        raise _human_fail(exc) from None
    console.print(
        f"{'Validated (dry run, nothing written)' if dry_run else 'Recorded'}: "
        f"{result.recorded} decision(s) by {escape(adjudicator)}; {result.undecided} row(s) left "
        "undecided."
    )


@human_app.command("generate")
def human_generate(
    split: Annotated[SplitName, typer.Option("--split")] = "test",
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Check and show; write nothing.")
    ] = False,
    overwrite: Annotated[bool, typer.Option("--overwrite")] = False,
    min_annotators: Annotated[int, typer.Option("--min-annotators", min=1)] = 1,
) -> None:
    """Generate the separate validated dataset (only when every ticket is resolved)."""
    from customer_support.evaluation.human_validation import generate_validated_dataset

    console = Console()
    try:
        context = _human_context(split)
        result = generate_validated_dataset(
            context.eval_dir,
            split=context.split,
            records=context.records,
            states=context.states(min_annotators),
            source_path=context.source_path,
            valid_policy_ids=context.policy_ids,
            annotation_log=context.annotation_log,
            adjudication_log=context.adjudication_log,
            min_annotators=min_annotators,
            overwrite=overwrite,
            dry_run=dry_run,
        )
    except CustomerSupportError as exc:
        raise _human_fail(exc) from None
    console.print(
        f"[bold]{HUMAN_BANNER}[/bold]\n{result.records} {split} records resolved "
        f"({result.human_reviewed} human-reviewed, {result.adjudicated} adjudicated)."
    )
    if dry_run:
        console.print(
            f"Dry run: would write {escape(result.validated_path.name)} and "
            f"{escape(result.provenance_path.name)}. [bold]Nothing was written.[/bold]"
        )
    else:
        console.print(
            f"Wrote {escape(result.validated_path.name)} (sha256 {result.validated_sha256}) and "
            f"{escape(result.provenance_path.name)}. The source dataset is unchanged. Not frozen."
        )


@human_app.command("verify")
def human_verify(split: Annotated[SplitName, typer.Option("--split")] = "test") -> None:
    """Check the audit logs, the validated dataset and the validation manifest."""
    from customer_support.evaluation.human_validation import verify_validation

    console = Console()
    try:
        context = _human_context(split)
        problems = verify_validation(
            context.eval_dir,
            context.human_dir,
            split=context.split,
            valid_policy_ids=context.policy_ids,
        )
    except CustomerSupportError as exc:
        raise _human_fail(exc) from None
    for problem in problems:
        Console(stderr=True).print(f"Problem: {escape(problem)}")
    if problems:
        raise typer.Exit(code=1)
    console.print(f"OK: the {split} validated dataset, its provenance and the logs are consistent.")


@human_app.command("freeze")
def human_freeze(
    split: Annotated[SplitName, typer.Option("--split")] = "test",
    confirm_freeze: Annotated[
        bool, typer.Option("--confirm-freeze", help="Required. Freezing is permanent.")
    ] = False,
) -> None:
    """Freeze a split's human validation (explicit; fails unless every check passes)."""
    from customer_support.evaluation.human_validation import freeze_split

    console = Console()
    if not confirm_freeze:
        Console(stderr=True).print(
            "[yellow]Nothing was frozen.[/yellow] Freezing is permanent for this dataset version; "
            "re-run with [bold]--confirm-freeze[/bold] once `verify` passes."
        )
        raise typer.Exit(code=1)
    try:
        context = _human_context(split)
        block = freeze_split(
            context.eval_dir,
            context.human_dir,
            split=context.split,
            valid_policy_ids=context.policy_ids,
            confirm=True,
        )
    except CustomerSupportError as exc:
        raise _human_fail(exc) from None
    console.print(f"Frozen the {split} human validation at {escape(block['frozen_at'])}.")


def main() -> None:
    """Console-script entry point."""
    try:
        level = load_settings().log_level
    except ConfigurationError:
        level = "INFO"  # `doctor` reports the configuration problem itself
    setup_logging(level)
    get_logger(__name__).debug("CLI started")
    app()


if __name__ == "__main__":
    main()
