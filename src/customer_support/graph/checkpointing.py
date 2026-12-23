"""Durable checkpoints for the review workflow (Phase 4D).

Two concerns live here:

* **Serialization safety.** LangGraph stores graph state with msgpack. By default it revives any
  class named in a checkpoint and only logs a warning for unregistered ones ("will be blocked in a
  future version"). A checkpoint database is data on disk that someone else could edit, so this
  module builds a ``JsonPlusSerializer`` with an explicit ``allowed_msgpack_modules`` list: the
  application types that really appear in the state, and nothing else. With an explicit list every
  other custom type is *blocked* (LangGraph's own safe types, such as LangChain messages, stay
  allowed). ``LANGGRAPH_STRICT_MSGPACK`` is not used or changed.
* **SQLite lifecycle.** ``open_sqlite_checkpointer`` opens one connection for the duration of a
  ``with`` block, builds a ``SqliteSaver`` around it with the serializer above, and closes it
  afterwards. The default database is ``Settings.checkpoint_db_path``
  (``data/checkpoints/workflow.sqlite3``).

A checkpoint stores the ticket text, the draft and the retrieved policy passages, so the database
file is sensitive and is excluded from version control with the rest of ``data/checkpoints``.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from customer_support.exceptions import ConfigurationError, PersistenceError
from customer_support.schemas import (
    ApprovalDecision,
    ApprovalStatus,
    DecisionType,
    DraftResponse,
    DraftStatus,
    FindingCategory,
    RetrievalStatus,
    RetrievedChunk,
    TicketInput,
    TriageCategory,
    TriageResult,
    VerificationResult,
    VerificationStatus,
)

# Exactly the application classes that LangGraph writes into a checkpoint for ``SupportState``.
# Nested models (findings, evidence references) are stored as plain data inside their parent, but
# the enums inside them are revived as enums, hence ``FindingCategory`` and ``DecisionType``.
# Adding a state field of a new custom type requires adding it here (a test enforces this).
CHECKPOINT_ALLOWED_TYPES: tuple[type, ...] = (
    TicketInput,
    TriageCategory,
    TriageResult,
    RetrievedChunk,
    RetrievalStatus,
    DraftResponse,
    DraftStatus,
    FindingCategory,
    VerificationResult,
    VerificationStatus,
    ApprovalDecision,
    ApprovalStatus,
    DecisionType,
)


def create_checkpoint_serde() -> JsonPlusSerializer:
    """A serializer that revives only ``CHECKPOINT_ALLOWED_TYPES`` (plus LangGraph's safe types)."""
    return JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_ALLOWED_TYPES)


_EXTRA_HINT = (
    "Durable checkpoints need the checkpointing extra. Run: uv sync --group dev --extra workflow "
    "--extra retrieval --extra embeddings --extra groq --extra gemini --extra checkpointing"
)


@contextmanager
def open_sqlite_checkpointer(db_path: Path, *, create: bool = True) -> Iterator[Any]:
    """Open the SQLite checkpoint database for the duration of the ``with`` block.

    Args:
        db_path: the database file.
        create: if ``False`` the file must already exist (used to resume or inspect; a missing
            database is reported instead of being silently created empty).

    Raises:
        ConfigurationError: the SQLite checkpoint package is not installed.
        PersistenceError: the database is missing (``create=False``), cannot be opened, or is not
            a usable checkpoint database.
    """
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
    except ImportError as exc:
        raise ConfigurationError(_EXTRA_HINT) from exc

    path = Path(db_path)
    if not create and not path.is_file():
        raise PersistenceError(f"No checkpoint database exists at {path}.")
    connection: sqlite3.Connection | None = None
    try:
        if create:
            path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: LangGraph writes checkpoints from a worker thread. The saver
        # serializes access to this single connection with its own lock.
        connection = sqlite3.connect(str(path), check_same_thread=False)
        saver = SqliteSaver(connection, serde=create_checkpoint_serde())
        saver.setup()  # fail here, clearly, if the file is not a usable database
    except (OSError, sqlite3.Error) as exc:
        if connection is not None:
            connection.close()
        raise PersistenceError(
            f"Could not open the checkpoint database at {path} ({type(exc).__name__})."
        ) from exc
    try:
        yield saver
    finally:
        connection.close()


def list_thread_ids(saver: Any) -> list[str]:
    """Every thread id that has at least one checkpoint, in a stable order."""
    seen: dict[str, None] = {}
    for item in saver.list(None):
        thread_id = item.config["configurable"]["thread_id"]
        seen.setdefault(str(thread_id), None)
    return sorted(seen)


class ThreadState(StrEnum):
    """Where a thread stands, as far as human review is concerned."""

    NOT_FOUND = "not_found"
    PENDING = "pending_review"
    APPROVED = "approved"
    REJECTED = "rejected"
    NO_REVIEW_NEEDED = "completed_without_review"
    FAILED = "failed"


@dataclass(frozen=True)
class ThreadStatus:
    thread_id: str
    state: ThreadState
    ticket_id: str | None = None
    verification_status: str | None = None
