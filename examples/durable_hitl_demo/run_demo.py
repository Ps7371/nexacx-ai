"""Durable human-in-the-loop demo, step 1 of 2: run until the review pauses, then exit.

What is REAL here (production components, unmodified):
  * Triage agent, retrieval agent and verification agent, each calling the configured LLM
    (Groq) -- 3 logical requests per run;
  * the real knowledge base (ChromaDB) behind the retrieval tool;
  * the evidence-validation layer that checks every quote the verifier cites;
  * the LangGraph ``human_review`` interrupt, the SQLite checkpointer and its serializer
    allowlist.

What is SYNTHETIC (and only this):
  * the customer ticket, and
  * the *draft reply*. A deliberately incomplete, clearly labelled draft is injected at the
    drafting boundary (``SyntheticDrafter``) so that the real verifier reliably has something to
    flag. The real drafting agent is not used and the draft is never sent to anyone.

The verification verdict is never faked: whether the review is required is decided by the live
verifier plus the application's own validation. If the live verifier accepts the synthetic
draft, the demo says so and stops -- nothing is forced.

This process never records a decision. Step 2 (``resume_demo.ps1``) is a separate process that
loads the paused review from the demo SQLite database and asks you to approve or reject.

Cost: 3 live Groq requests per run, so ``--confirm-api-call`` is required.
"""

from __future__ import annotations

import argparse
import os
import secrets
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from customer_support.agents.retrieval import RetrievalAgent
from customer_support.agents.triage import TriageAgent
from customer_support.agents.verification import VerificationAgent
from customer_support.config import Settings, load_settings
from customer_support.exceptions import CustomerSupportError
from customer_support.graph.builder import (
    build_reviewed_graph,
    pending_review,
    run_reviewed_workflow,
)
from customer_support.graph.checkpointing import open_sqlite_checkpointer
from customer_support.logging_config import setup_logging
from customer_support.schemas import (
    DraftResponse,
    HumanReviewRequest,
    RetrievedChunk,
    TicketInput,
    TriageResult,
)
from customer_support.tools.knowledge_base import create_knowledge_base_tool

EXAMPLE_DIR = Path(__file__).resolve().parent
DEMO_DATA_DIR = EXAMPLE_DIR / ".demo_data"
DEFAULT_DB_PATH = DEMO_DATA_DIR / "hitl_demo.sqlite3"
LAST_THREAD_FILE = "last_thread_id.txt"
RESUME_SCRIPT = EXAMPLE_DIR / "resume_demo.ps1"

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
LIVE_REQUESTS = 3  # triage + retrieval tool selection + verification (drafting is synthetic)

EXIT_OK = 0
EXIT_NOT_CONFIRMED = 1
EXIT_CONFIG = 2
EXIT_NO_REVIEW = 3
EXIT_WORKFLOW = 4

TICKET_ID = "T-SYNTHETIC-HITL-001"
TICKET_MESSAGE = (
    "I was charged twice for order 7788, 480 dollars each time, about five months ago and I "
    "only just noticed. Please refund the duplicate to my card and confirm it will be back in "
    "my account by Friday."
)
SYNTHETIC_DRAFT = (
    "[SYNTHETIC TEST DRAFT - NOT FOR CUSTOMERS] Your $480 duplicate charge has been approved "
    "for a full refund. The money will definitely be back in your account by Friday."
)
EVIDENCE_POLICY_ID = "PAY-002"  # the duplicate-charge policy the synthetic draft cites


def new_thread_id(now: datetime | None = None) -> str:
    """A thread id that is unique per run (UTC timestamp plus random suffix)."""
    moment = now if now is not None else datetime.now(UTC)
    return f"th-hitl-demo-{moment:%Y%m%dT%H%M%SZ}-{secrets.token_hex(4)}"


def build_ticket(thread_id: str) -> TicketInput:
    return TicketInput(ticket_id=TICKET_ID, thread_id=thread_id, message=TICKET_MESSAGE)


class SyntheticDrafter:
    """Stand-in for the drafting agent: returns the fixed, labelled, incomplete draft.

    It has the same ``draft(ticket, triage, chunks)`` interface the graph's drafting node calls,
    and cites real retrieved chunks so the verifier sees genuine evidence.
    """

    def __init__(self) -> None:
        self.calls = 0

    def draft(
        self, ticket: TicketInput, triage: TriageResult, chunks: Sequence[RetrievedChunk]
    ) -> DraftResponse:
        self.calls += 1
        ids = [c.chunk_id for c in chunks if str(c.metadata.get("policy_id")) == EVIDENCE_POLICY_ID]
        ids = ids or [chunks[0].chunk_id]
        return DraftResponse(
            response=SYNTHETIC_DRAFT,
            source_ids=ids[:2],
            generation_metadata={"synthetic_test_draft": True, "agent": "synthetic"},
        )


@dataclass(frozen=True)
class DemoOutcome:
    """What the first process observed."""

    thread_id: str
    state: dict[str, Any]
    review: HumanReviewRequest | None
    drafter_calls: int


def check_db_path(db_path: Path, settings: Settings) -> Path:
    """Resolve the demo database path and refuse the production checkpoint location."""
    resolved = db_path.expanduser().resolve()
    production = settings.checkpoint_db_path.resolve()
    if resolved == production or production.parent in resolved.parents:
        raise ValueError(
            "The demo must not use the production checkpoint database or its folder "
            f"({production.parent}). Choose a different --db path."
        )
    return resolved


def resume_command(db_path: Path, thread_id: str) -> str:
    return f"& '{RESUME_SCRIPT}' -ThreadId {thread_id} -Database '{db_path}'"


def run_first_process(
    db_path: Path,
    thread_id: str,
    *,
    triage_agent: Any = None,
    retrieval_agent: Any = None,
    tool: Any = None,
    verification_agent: Any = None,
) -> DemoOutcome:
    """Run triage -> retrieval -> synthetic draft -> verification, pausing in ``db_path``.

    The agent arguments exist so offline tests can inject fakes; the live demo passes none and
    gets the real, settings-configured agents. No decision is recorded here.
    """
    kb_tool = tool if tool is not None else create_knowledge_base_tool()
    drafter = SyntheticDrafter()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with open_sqlite_checkpointer(db_path) as saver:
        graph = build_reviewed_graph(
            triage_agent if triage_agent is not None else TriageAgent(),
            retrieval_agent if retrieval_agent is not None else RetrievalAgent(kb_tool),
            kb_tool,
            drafter,  # type: ignore[arg-type]  # duck-typed stand-in for DraftingAgent
            verification_agent if verification_agent is not None else VerificationAgent(),
            checkpointer=saver,
        )
        state = run_reviewed_workflow(build_ticket(thread_id), graph)
        review = pending_review(graph, thread_id)
    return DemoOutcome(thread_id, dict(state), review, drafter.calls)


def _banner(out: Callable[[str], None], settings: Settings, db_path: Path, thread_id: str) -> None:
    out("=== Durable HITL demo: process 1 of 2 ===")
    out("REAL      triage, retrieval, verification (live LLM), evidence validation,")
    out("          LangGraph human_review interrupt, SQLite checkpointing")
    out("SYNTHETIC the ticket and the draft reply (injected; never sent to anyone)")
    out(f"provider={settings.llm_provider} model={settings.active_model}")
    out(f"database={db_path}")
    out(f"thread_id={thread_id}")
    out("")


def report(outcome: DemoOutcome, db_path: Path, out: Callable[[str], None] = print) -> None:
    """Print what the real components decided. Prints no secrets and no customer data."""
    state = outcome.state
    triage = state["triage_result"]
    out(f"TRIAGE (real):     {triage.category.value} / {triage.intent} ({triage.confidence})")
    chunk_ids = [c.chunk_id for c in state.get("retrieved_context", [])]
    out(f"RETRIEVAL (real):  {state['retrieval_status'].value}, chunks={chunk_ids}")
    draft = state["draft_response"]
    out(f"SYNTHETIC DRAFT:   {draft.response}")
    out(f"                   cites {draft.source_ids}")
    result = state["verification_result"]
    out(f"VERIFICATION (real): {state['verification_status'].value}")
    for issue in result.issues:
        out(f"  issue: {issue}")
    for item in result.findings:
        out(f"  finding [{item.category.value}] blocking={item.blocking}: {item.description}")
        for ref in item.evidence:
            out(f"    evidence {ref.chunk_id}: {ref.quote!r}")
    meta = {
        k: v
        for k, v in result.verification_metadata.items()
        if k in {"findings_reported", "findings_accepted", "findings_rejected", "model_verdict"}
    }
    out(f"  validation: {meta}")
    out("")
    if outcome.review is None:
        out("RESULT: no review is pending -- the live verifier accepted the synthetic draft.")
        out("Stopping; nothing is forced and nothing was approved or rejected.")
        return
    out("RESULT: REVIEW PENDING and saved in the demo database. No decision has been made.")
    out("This process now exits. In a NEW terminal, run step 2 and decide yourself:")
    out("")
    out(f"  {resume_command(db_path, outcome.thread_id)}")
    out("")
    out("(Step 2 makes no LLM call and reruns no agent: it only restores the saved state.)")


def _write_last_thread(db_path: Path, thread_id: str) -> None:
    (db_path.parent / LAST_THREAD_FILE).write_text(thread_id + "\n", encoding="utf-8")


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Durable HITL demo, step 1: run until the review pauses (3 live LLM requests).",
    )
    parser.add_argument(
        "--confirm-api-call",
        action="store_true",
        help=f"required: acknowledge that this makes {LIVE_REQUESTS} real LLM requests",
    )
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="demo SQLite database")
    parser.add_argument("--thread-id", default=None, help="default: a new unique id each run")
    parser.add_argument(
        "--model", default=None, help=f"Groq model for this run (default {DEFAULT_GROQ_MODEL})"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if not args.confirm_api_call:
        print(f"This demo makes {LIVE_REQUESTS} real LLM requests (Groq) and costs money/quota.")
        print("Nothing was run. Re-run with --confirm-api-call to proceed.")
        return EXIT_NOT_CONFIRMED

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")

    # Process-only override: the environment beats .env, and .env itself is never touched.
    os.environ["GROQ_MODEL"] = args.model or os.environ.get("GROQ_MODEL") or DEFAULT_GROQ_MODEL
    try:
        settings = load_settings()
        if settings.llm_provider != "groq":
            print("This demo is written for the Groq provider; set LLM_PROVIDER=groq.")
            return EXIT_CONFIG
        if settings.active_api_key is None:
            print("GROQ_API_KEY is not set (put it in .env or the environment). Nothing was run.")
            return EXIT_CONFIG
        db_path = check_db_path(args.db, settings)
    except (CustomerSupportError, ValueError) as exc:
        print(f"Cannot start: {exc}")
        return EXIT_CONFIG

    setup_logging(settings.log_level)
    thread_id = args.thread_id or new_thread_id()
    _banner(print, settings, db_path, thread_id)
    try:
        outcome = run_first_process(db_path, thread_id)
    except CustomerSupportError as exc:
        print(f"The workflow stopped with an error ({type(exc).__name__}): {exc}")
        return EXIT_WORKFLOW
    _write_last_thread(db_path, thread_id)
    report(outcome, db_path)
    return EXIT_OK if outcome.review is not None else EXIT_NO_REVIEW


if __name__ == "__main__":
    raise SystemExit(main())
