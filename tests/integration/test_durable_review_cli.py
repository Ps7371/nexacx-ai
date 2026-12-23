"""Phase 4D CLI: ``resume-review`` and ``review-status`` against a SQLite checkpoint database.

A review is first paused in this test process with fake agents (the "first terminal"); the CLI
commands then open the saved database like a fresh run would. No chat model can be created.
One test also uses a real second Python process.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from customer_support.agents.drafting import DraftingAgent
from customer_support.agents.retrieval import RetrievalAgent
from customer_support.agents.triage import TriageAgent
from customer_support.agents.verification import VerificationAgent
from customer_support.cli import app
from customer_support.config import Settings
from customer_support.graph.builder import build_reviewed_graph, run_reviewed_workflow
from customer_support.graph.checkpointing import open_sqlite_checkpointer
from customer_support.schemas import RetrievedChunk, TicketInput
from customer_support.tools.knowledge_base import create_knowledge_base_tool
from fakes import FakeToolCallingModel, finding, triage_payload

runner = CliRunner(env={"COLUMNS": "200", "NO_COLOR": "1"})

CHUNK_ID = "REF-001::chunk-000"
QUOTE = "Policy text for REF-001."
REPLY = "Hello, we will refund you within 3 business days."
FLAGGED = {
    "verdict": "NEEDS_REVIEW",
    "findings": [finding("unsupported_claim", "Refund guaranteed.", CHUNK_ID, QUOTE)],
}


class _Retriever:
    def retrieve(self, query: str, category: Any = None, top_k: int = 5):
        return [
            RetrievedChunk(
                chunk_id=CHUNK_ID,
                text=QUOTE,
                source="refund_policy.md",
                relevance_score=0.8,
                metadata={"policy_id": "REF-001", "category": "REFUND", "rank": 1},
            )
        ]


def pause(db: Path, thread: str, ticket_id: str = "T-1", message: str = "I was charged twice."):
    """Run a flagged ticket to the review pause and close the database."""
    model = FakeToolCallingModel(
        payload=triage_payload("PAYMENT"),
        draft_payload={"response": REPLY, "source_ids": [CHUNK_ID]},
        verify_payload=FLAGGED,
    )
    tool = create_knowledge_base_tool(_Retriever())  # type: ignore[arg-type]
    settings = Settings(_env_file=None, llm_provider="groq", groq_model="groq-test-model")
    with open_sqlite_checkpointer(db) as saver:
        graph = build_reviewed_graph(
            TriageAgent(model),
            RetrievalAgent(tool, model=model),
            tool,
            DraftingAgent(model, settings),
            VerificationAgent(model, settings),
            checkpointer=saver,
        )
        run_reviewed_workflow(
            TicketInput(ticket_id=ticket_id, thread_id=thread, message=message), graph
        )
    return model


@pytest.fixture
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "data" / "checkpoints" / "workflow.sqlite3"
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(path))
    return path


@pytest.fixture(autouse=True)
def no_chat_model_can_be_created(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("resume-review and review-status must never create a chat model")

    for module in ("triage", "retrieval", "drafting", "verification"):
        monkeypatch.setattr(f"customer_support.agents.{module}.create_chat_model", boom)
    monkeypatch.setattr("customer_support.llm.factory.create_chat_model", boom)


# --- resume-review ---------------------------------------------------------------------------


def test_a_pending_review_is_shown_and_can_be_approved_in_a_new_command(db: Path) -> None:
    pause(db, "th-1")

    result = runner.invoke(app, ["resume-review", "--thread-id", "th-1"], input="approve\nOk.\n")

    assert result.exit_code == 0, result.output
    out = result.output
    assert "Human review required" in out and "T-1" in out
    assert "Customer message" in out and "I was charged twice." in out
    assert "Draft under review" in out and REPLY in out
    assert "Refund guaranteed." in out and QUOTE in out and "Evidence passages" in out
    assert "Review completed" in out and "APPROVED by the reviewer" in out
    assert "no message" in out and "Reviewer note" in out


def test_a_pending_review_can_be_rejected(db: Path) -> None:
    pause(db, "th-1")

    result = runner.invoke(app, ["resume-review", "--thread-id", "th-1"], input="reject\n\n")

    assert result.exit_code == 0, result.output
    assert "REJECTED by the reviewer" in result.output and "must not be sent" in result.output
    assert "APPROVED" not in result.output


def test_unclear_answers_are_asked_again_and_never_approve(db: Path) -> None:
    pause(db, "th-1")

    result = runner.invoke(
        app, ["resume-review", "--thread-id", "th-1"], input="yes\n\nok\nreject\n\n"
    )

    assert result.exit_code == 0, result.output
    assert result.output.count("Please type exactly") == 2
    assert "REJECTED by the reviewer" in result.output and "APPROVED" not in result.output


def test_walking_away_leaves_the_review_pending(db: Path) -> None:
    pause(db, "th-1")

    result = runner.invoke(app, ["resume-review", "--thread-id", "th-1"], input="")
    status = runner.invoke(app, ["review-status", "--thread-id", "th-1"])

    assert result.exit_code == 1
    assert "No review decision was recorded" in result.output and "NOT approved" in result.output
    assert "APPROVED by the reviewer" not in result.output
    assert status.exit_code == 0 and "pending_review" in status.output  # nothing was decided


def test_a_decided_review_cannot_be_decided_a_second_time(db: Path) -> None:
    pause(db, "th-1")
    runner.invoke(app, ["resume-review", "--thread-id", "th-1"], input="reject\n\n")

    again = runner.invoke(app, ["resume-review", "--thread-id", "th-1"], input="approve\n\n")

    assert again.exit_code == 1
    assert "already decided (REJECTED)" in again.output
    assert "Draft under review" not in again.output  # not even re-presented
    assert "rejected" in runner.invoke(app, ["review-status", "--thread-id", "th-1"]).output


def test_an_unknown_thread_is_a_clear_error(db: Path) -> None:
    pause(db, "th-1")

    result = runner.invoke(app, ["resume-review", "--thread-id", "th-other"], input="approve\n\n")

    assert result.exit_code == 1
    assert "No workflow with this thread id" in result.output
    assert "APPROVED" not in result.output


def test_a_missing_database_is_a_clear_error_and_is_not_created(db: Path) -> None:
    result = runner.invoke(app, ["resume-review", "--thread-id", "th-1"], input="approve\n")

    assert result.exit_code == 1
    assert "No checkpoint database exists" in result.output
    assert not db.exists()


def test_a_blank_thread_id_is_refused(db: Path) -> None:
    pause(db, "th-1")

    result = runner.invoke(app, ["resume-review", "--thread-id", "  "], input="approve\n")

    assert result.exit_code == 1 and "thread id is required" in result.output


def test_a_thread_that_needed_no_review_cannot_be_resumed(db: Path) -> None:
    model = FakeToolCallingModel(
        payload=triage_payload("PAYMENT"),
        draft_payload={"response": "Hello, we will review it.", "source_ids": [CHUNK_ID]},
        verify_payload={"verdict": "SUPPORTED"},
    )
    tool = create_knowledge_base_tool(_Retriever())  # type: ignore[arg-type]
    settings = Settings(_env_file=None, llm_provider="groq", groq_model="m")
    with open_sqlite_checkpointer(db) as saver:
        graph = build_reviewed_graph(
            TriageAgent(model),
            RetrievalAgent(tool, model=model),
            tool,
            DraftingAgent(model, settings),
            VerificationAgent(model, settings),
            checkpointer=saver,
        )
        run_reviewed_workflow(TicketInput(ticket_id="T-9", thread_id="th-9", message="Hi"), graph)

    result = runner.invoke(app, ["resume-review", "--thread-id", "th-9"], input="approve\n\n")

    assert result.exit_code == 1 and "without needing a human review" in result.output


# --- review-status ---------------------------------------------------------------------------


def test_review_status_lists_every_thread_and_its_state(db: Path) -> None:
    pause(db, "th-A", "T-A")
    pause(db, "th-B", "T-B")
    runner.invoke(app, ["resume-review", "--thread-id", "th-B"], input="approve\n\n")

    result = runner.invoke(app, ["review-status"])

    assert result.exit_code == 0, result.output
    rows = {line for line in result.output.splitlines() if "th-A" in line or "th-B" in line}
    assert any("th-A" in r and "pending_review" in r and "T-A" in r for r in rows)
    assert any("th-B" in r and "approved" in r and "T-B" in r for r in rows)


def test_review_status_for_one_thread_and_for_an_unknown_one(db: Path) -> None:
    pause(db, "th-A")

    known = runner.invoke(app, ["review-status", "--thread-id", "th-A"])
    unknown = runner.invoke(app, ["review-status", "--thread-id", "th-zzz"])

    assert known.exit_code == 0 and "pending_review" in known.output
    assert unknown.exit_code == 1 and "not_found" in unknown.output


def test_review_status_without_a_database_is_a_clear_error(db: Path) -> None:
    result = runner.invoke(app, ["review-status"])

    assert result.exit_code == 1
    assert "No checkpoint database exists" in result.output
    assert not db.exists()


# --- a real second process -------------------------------------------------------------------


def _run_cli(db: Path, *args: str, text: str = "") -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "CHECKPOINT_DB_PATH": str(db),
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "COLUMNS": "200",
        "NO_COLOR": "1",
    }
    for name in ("GROQ_API_KEY", "GOOGLE_API_KEY"):
        env.pop(name, None)
    return subprocess.run(
        [sys.executable, "-c", "from customer_support.cli import main; main()", *args],
        input=text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=120,
        check=False,
    )


def test_a_review_paused_here_is_decided_by_a_separate_python_process(db: Path) -> None:
    pause(db, "th-proc")

    listing = _run_cli(db, "review-status")
    decided = _run_cli(
        db, "resume-review", "--thread-id", "th-proc", text="approve\nFrom a new process.\n"
    )
    again = _run_cli(db, "resume-review", "--thread-id", "th-proc", text="reject\n\n")

    assert listing.returncode == 0, listing.stderr
    assert "th-proc" in listing.stdout and "pending_review" in listing.stdout
    assert decided.returncode == 0, decided.stderr
    assert "APPROVED by the reviewer" in decided.stdout and "From a new process." in decided.stdout
    assert "Deserializing unregistered type" not in decided.stderr
    assert "Blocked deserialization" not in decided.stderr
    assert again.returncode == 1 and "already decided (APPROVED)" in again.stderr + again.stdout
