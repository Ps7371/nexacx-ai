"""Phase 4D: SQLite checkpoints, restart/resume of a pending review and serializer safety.

"Restart" here means: the first checkpointer, connection and graph are closed and discarded, and a
brand-new set is created on the same database file. (A real second Python process is exercised in
``tests/integration/test_durable_review_cli.py``.) Everything is offline with fake models.
"""

from __future__ import annotations

import logging
import sqlite3
import typing
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde import jsonplus
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from test_human_review import APPROVE, REJECT, make_graph, make_model, ticket

from customer_support.exceptions import PersistenceError, ReviewDecisionError, WorkflowError
from customer_support.graph.builder import (
    build_resume_graph,
    inspect_thread,
    pending_review,
    resume_reviewed_workflow,
    run_reviewed_workflow,
)
from customer_support.graph.checkpointing import (
    CHECKPOINT_ALLOWED_TYPES,
    ThreadState,
    create_checkpoint_serde,
    list_thread_ids,
    open_sqlite_checkpointer,
)
from customer_support.graph.review import REVIEW_NODE
from customer_support.graph.state import SupportState
from customer_support.schemas import (
    ApprovalDecision,
    ApprovalStatus,
    DecisionType,
    DraftResponse,
    HumanReviewRequest,
    RetrievedChunk,
    TicketInput,
    VerificationResult,
    VerificationStatus,
)

SERDE_LOGGER = "langgraph.checkpoint.serde.jsonplus"


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "data" / "checkpoints" / "workflow.sqlite3"


@pytest.fixture(autouse=True)
def fresh_serde_warning_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """LangGraph warns once per type per process; reset that so a test sees its own warnings."""
    monkeypatch.setattr(jsonplus, "_warned_unregistered_types", set())
    monkeypatch.setattr(jsonplus, "_warned_blocked_types", set())


def start_paused(db: Path, thread: str = "th-1", **kwargs: Any):
    """Run a flagged ticket to the review pause on ``db``, then close it; return counters."""
    with open_sqlite_checkpointer(db) as saver:
        graph, model, retriever = make_graph(checkpointer=saver)
        run_reviewed_workflow(ticket(thread, **kwargs), graph)
    return model, retriever


def serde_problems(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if "unregistered type" in r.getMessage() or "Blocked deserialization" in r.getMessage()
    ]


# --- A. SQLite persistence -------------------------------------------------------------------


def test_the_checkpoint_is_saved_to_disk_and_a_new_graph_restores_it(db: Path) -> None:
    start_paused(db)

    assert db.is_file()
    with open_sqlite_checkpointer(db, create=False) as saver:
        graph, _, _ = make_graph(checkpointer=saver)  # new graph, new agents, new connection
        request = pending_review(graph, "th-1")
        saved = graph.get_state({"configurable": {"thread_id": "th-1"}})
        assert tuple(saved.next) == (REVIEW_NODE,)
        values = saved.values

    assert request is not None and request.ticket_id == "T-1"
    assert request.customer_message == "I was charged twice."
    assert values["draft_response"].response.startswith("Hello")
    assert values["verification_status"] is VerificationStatus.REVIEW_REQUIRED


def test_restored_state_holds_real_objects_not_plain_dicts(db: Path) -> None:
    start_paused(db)

    with open_sqlite_checkpointer(db, create=False) as saver:
        values = build_resume_graph(saver).get_state({"configurable": {"thread_id": "th-1"}}).values

    assert isinstance(values["ticket"], TicketInput)
    assert isinstance(values["retrieved_context"][0], RetrievedChunk)
    assert isinstance(values["draft_response"], DraftResponse)
    assert isinstance(values["verification_result"], VerificationResult)
    assert values["verification_result"].findings[0].evidence[0].quote  # nested data intact
    assert values["verification_status"] is VerificationStatus.REVIEW_REQUIRED


def test_the_parent_directory_is_created_and_one_database_is_used(tmp_path: Path) -> None:
    nested = tmp_path / "a" / "b" / "c" / "workflow.sqlite3"

    with open_sqlite_checkpointer(nested) as saver:
        graph, _, _ = make_graph(checkpointer=saver)
        run_reviewed_workflow(ticket("th-A"), graph)
        run_reviewed_workflow(ticket("th-B", "T-B"), graph)

    assert nested.is_file()
    with open_sqlite_checkpointer(nested, create=False) as saver:
        assert list_thread_ids(saver) == ["th-A", "th-B"]


def test_a_missing_database_is_reported_and_not_created(tmp_path: Path) -> None:
    missing = tmp_path / "nothing" / "workflow.sqlite3"

    with (
        pytest.raises(PersistenceError, match="No checkpoint database exists"),
        open_sqlite_checkpointer(missing, create=False),
    ):
        pass

    assert not missing.exists() and not missing.parent.exists()


def test_a_directory_as_the_database_path_is_a_clear_error(tmp_path: Path) -> None:
    with (
        pytest.raises(PersistenceError, match="Could not open the checkpoint database"),
        open_sqlite_checkpointer(tmp_path),
    ):
        pass


def test_a_file_in_place_of_the_parent_directory_is_a_clear_error(tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory")

    with (
        pytest.raises(PersistenceError, match="Could not open the checkpoint database"),
        open_sqlite_checkpointer(blocker / "workflow.sqlite3"),
    ):
        pass


def test_a_file_that_is_not_a_database_is_a_clear_error_and_is_left_alone(tmp_path: Path) -> None:
    bogus = tmp_path / "workflow.sqlite3"
    bogus.write_text("this is not a sqlite database " * 20)

    with pytest.raises(PersistenceError, match="DatabaseError"), open_sqlite_checkpointer(bogus):
        pass

    assert bogus.read_text().startswith("this is not a sqlite database")


def test_the_connection_is_closed_when_the_block_ends(db: Path) -> None:
    with open_sqlite_checkpointer(db) as saver:
        connection = saver.conn

    with pytest.raises(sqlite3.ProgrammingError):
        connection.execute("SELECT 1")


def test_errors_inside_the_block_still_close_the_connection(db: Path) -> None:
    with pytest.raises(RuntimeError), open_sqlite_checkpointer(db) as saver:
        connection = saver.conn
        raise RuntimeError("boom")

    with pytest.raises(sqlite3.ProgrammingError):
        connection.execute("SELECT 1")


# --- B. restart and resume -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("decision", "expected"),
    [(APPROVE, ApprovalStatus.APPROVED), (REJECT, ApprovalStatus.REJECTED)],
)
def test_a_review_survives_a_restart_and_can_be_decided(
    db: Path, decision: dict[str, str], expected: ApprovalStatus
) -> None:
    start_paused(db)  # first "process": paused, everything closed

    with open_sqlite_checkpointer(db, create=False) as saver:  # second "process"
        graph = build_resume_graph(saver)
        assert inspect_thread(graph, "th-1").state is ThreadState.PENDING
        state = resume_reviewed_workflow(graph, "th-1", decision)

    assert state["approval_status"] is expected
    assert state["approval_decision"].reviewer_note == decision["reviewer_note"]
    assert state["verification_status"] is VerificationStatus.REVIEW_REQUIRED  # not rewritten
    assert state["draft_response"].response.startswith("Hello")
    # the final state is persisted too: a third "process" sees the outcome
    with open_sqlite_checkpointer(db, create=False) as saver:
        graph = build_resume_graph(saver)
        assert inspect_thread(graph, "th-1").state.value == expected.value.lower()
        assert pending_review(graph, "th-1") is None


def test_resuming_through_the_full_graph_works_too(db: Path) -> None:
    start_paused(db)

    with open_sqlite_checkpointer(db, create=False) as saver:
        graph, _, _ = make_graph(checkpointer=saver)
        state = resume_reviewed_workflow(graph, "th-1", APPROVE)

    assert state["approval_status"] is ApprovalStatus.APPROVED


# --- C. no repeated execution ----------------------------------------------------------------


def test_resuming_after_a_restart_runs_no_agent_search_or_model(db: Path) -> None:
    first_model, first_retriever = start_paused(db)
    assert (
        len(first_model.calls),
        len(first_model.requests),
        len(first_model.draft_calls),
        len(first_model.verify_calls),
        first_retriever.calls,
    ) == (1, 1, 1, 1, 1)

    with open_sqlite_checkpointer(db, create=False) as saver:
        graph, model, retriever = make_graph(checkpointer=saver)  # fresh counters
        resume_reviewed_workflow(graph, "th-1", APPROVE)

    assert (
        len(model.calls),
        len(model.requests),
        len(model.draft_calls),
        len(model.verify_calls),
        retriever.calls,
    ) == (0, 0, 0, 0, 0)
    assert len(first_model.verify_calls) == 1  # and the original ones did not run again either


def test_the_resume_graph_cannot_run_an_agent_or_build_a_model(db: Path, monkeypatch) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("resuming must not create a chat model")

    monkeypatch.setattr("customer_support.llm.factory.create_chat_model", boom)
    for module in ("triage", "retrieval", "drafting", "verification"):
        monkeypatch.setattr(f"customer_support.agents.{module}.create_chat_model", boom)
    start_paused(db)

    with open_sqlite_checkpointer(db, create=False) as saver:
        graph = build_resume_graph(saver)
        state = resume_reviewed_workflow(graph, "th-1", REJECT)

    assert state["approval_status"] is ApprovalStatus.REJECTED
    with pytest.raises(WorkflowError, match="cannot run agents"):
        build_resume_graph(InMemorySaver())  # any attempt to use an agent is an error
        from customer_support.graph.builder import _DisabledAgent

        _DisabledAgent().triage(None)


# --- D. thread isolation ---------------------------------------------------------------------


def test_threads_stay_independent_across_restarts(db: Path) -> None:
    start_paused(db, "th-A", ticket_id="T-A", message="Message A.")
    start_paused(db, "th-B", ticket_id="T-B", message="Message B.")

    with open_sqlite_checkpointer(db, create=False) as saver:
        graph = build_resume_graph(saver)
        assert list_thread_ids(saver) == ["th-A", "th-B"]
        state_b = resume_reviewed_workflow(graph, "th-B", REJECT)
        assert inspect_thread(graph, "th-A").state is ThreadState.PENDING  # A untouched
        assert inspect_thread(graph, "th-B").state is ThreadState.REJECTED

    with open_sqlite_checkpointer(db, create=False) as saver:  # another restart
        graph = build_resume_graph(saver)
        assert inspect_thread(graph, "th-A").state is ThreadState.PENDING
        state_a = resume_reviewed_workflow(graph, "th-A", APPROVE)

    assert state_a["ticket"].message == "Message A." and state_b["ticket"].message == "Message B."
    assert state_a["approval_status"] is ApprovalStatus.APPROVED
    assert state_b["approval_status"] is ApprovalStatus.REJECTED


# --- E. decision validation and thread rules, durable ----------------------------------------


@pytest.mark.parametrize("bad", [None, "approve", {}, {"decision": "maybe"}, {"decision": "edit"}])
def test_an_invalid_decision_leaves_the_stored_review_pending(db: Path, bad: Any) -> None:
    start_paused(db)

    with open_sqlite_checkpointer(db, create=False) as saver:
        graph = build_resume_graph(saver)
        with pytest.raises(ReviewDecisionError):
            resume_reviewed_workflow(graph, "th-1", bad)

    with open_sqlite_checkpointer(db, create=False) as saver:  # still pending after a restart
        graph = build_resume_graph(saver)
        assert inspect_thread(graph, "th-1").state is ThreadState.PENDING
        assert (
            "approval_status" not in graph.get_state({"configurable": {"thread_id": "th-1"}}).values
        )


def test_a_decided_review_cannot_be_decided_again_even_after_a_restart(db: Path) -> None:
    start_paused(db)
    with open_sqlite_checkpointer(db, create=False) as saver:
        resume_reviewed_workflow(build_resume_graph(saver), "th-1", REJECT)

    with open_sqlite_checkpointer(db, create=False) as saver:
        graph = build_resume_graph(saver)
        with pytest.raises(WorkflowError, match="No review is waiting"):
            resume_reviewed_workflow(graph, "th-1", APPROVE)
        final = graph.get_state({"configurable": {"thread_id": "th-1"}}).values

    assert final["approval_status"] is ApprovalStatus.REJECTED  # not flipped


def test_unknown_and_blank_threads_are_rejected(db: Path) -> None:
    start_paused(db)

    with open_sqlite_checkpointer(db, create=False) as saver:
        graph = build_resume_graph(saver)
        with pytest.raises(WorkflowError, match="No review is waiting"):
            resume_reviewed_workflow(graph, "th-unknown", APPROVE)
        with pytest.raises(WorkflowError, match="thread id is required"):
            resume_reviewed_workflow(graph, "  ", APPROVE)
        assert inspect_thread(graph, "th-unknown").state is ThreadState.NOT_FOUND
        assert inspect_thread(graph, "th-1").state is ThreadState.PENDING


def test_a_thread_that_finished_without_review_cannot_be_resumed(db: Path) -> None:
    with open_sqlite_checkpointer(db) as saver:
        graph, _, _ = make_graph(make_model(verify={"verdict": "SUPPORTED"}), checkpointer=saver)
        run_reviewed_workflow(ticket("th-ok"), graph)

    with open_sqlite_checkpointer(db, create=False) as saver:
        graph = build_resume_graph(saver)
        assert inspect_thread(graph, "th-ok").state is ThreadState.NO_REVIEW_NEEDED
        with pytest.raises(WorkflowError, match="No review is waiting"):
            resume_reviewed_workflow(graph, "th-ok", APPROVE)


def test_a_used_thread_id_cannot_start_another_workflow(db: Path) -> None:
    start_paused(db)

    with open_sqlite_checkpointer(db, create=False) as saver:
        graph, model, _ = make_graph(checkpointer=saver)
        with pytest.raises(WorkflowError, match="already has a review waiting"):
            run_reviewed_workflow(ticket("th-1"), graph)
        resume_reviewed_workflow(graph, "th-1", APPROVE)
        with pytest.raises(WorkflowError, match="already been used"):
            run_reviewed_workflow(ticket("th-1"), graph)
        assert model.calls == []  # neither attempt reached an agent


def test_a_failed_thread_is_reported_as_failed(db: Path) -> None:
    from customer_support.exceptions import RetrievalError

    with open_sqlite_checkpointer(db) as saver:
        graph, _, _ = make_graph(result=RetrievalError("index missing"), checkpointer=saver)
        with pytest.raises(WorkflowError):
            run_reviewed_workflow(ticket("th-bad"), graph)

    with open_sqlite_checkpointer(db, create=False) as saver:
        assert inspect_thread(build_resume_graph(saver), "th-bad").state is ThreadState.FAILED


# --- F. serialization safety -----------------------------------------------------------------


def test_the_allowlist_is_explicit_and_exactly_the_application_state_types() -> None:
    serde = create_checkpoint_serde()
    allowed = serde._allowed_msgpack_modules

    assert allowed is not True and allowed is not None  # neither "allow everything" nor empty
    assert allowed == {(cls.__module__, cls.__name__) for cls in CHECKPOINT_ALLOWED_TYPES}
    assert {name for _, name in allowed} == {
        "TicketInput",
        "TriageCategory",
        "TriageResult",
        "RetrievedChunk",
        "RetrievalStatus",
        "DraftResponse",
        "DraftStatus",
        "FindingCategory",
        "VerificationResult",
        "VerificationStatus",
        "ApprovalDecision",
        "ApprovalStatus",
        "DecisionType",
    }
    assert all(module == "customer_support.schemas" for module, _ in allowed)
    assert serde.pickle_fallback is False


def _schema_classes(annotation: Any) -> set[type]:
    found: set[type] = set()
    if isinstance(annotation, type) and annotation.__module__ == "customer_support.schemas":
        found.add(annotation)
    for arg in typing.get_args(annotation):
        found |= _schema_classes(arg)
    return found


def test_every_application_type_in_the_state_is_allowlisted() -> None:
    hints = typing.get_type_hints(SupportState, include_extras=False)
    needed = set().union(*(_schema_classes(h) for h in hints.values()))

    assert needed  # the check is not vacuous
    assert needed <= set(CHECKPOINT_ALLOWED_TYPES), needed - set(CHECKPOINT_ALLOWED_TYPES)


def test_a_full_sqlite_review_cycle_logs_no_deserialization_warnings(
    db: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)

    start_paused(db)
    with open_sqlite_checkpointer(db, create=False) as saver:
        graph = build_resume_graph(saver)
        pending_review(graph, "th-1")
        inspect_thread(graph, "th-1")
        resume_reviewed_workflow(graph, "th-1", APPROVE)
    with open_sqlite_checkpointer(db, create=False) as saver:
        inspect_thread(build_resume_graph(saver), "th-1")

    assert serde_problems(caplog) == []


def test_the_default_in_memory_checkpointer_is_also_warning_free(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    graph, _, _ = make_graph()

    run_reviewed_workflow(ticket(), graph)
    resume_reviewed_workflow(graph, "th-1", REJECT)

    assert serde_problems(caplog) == []


def test_the_log_check_would_catch_an_unrestricted_serializer(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Control: with LangGraph's default (permissive) serializer the same flow does warn."""
    caplog.set_level(logging.DEBUG)
    graph, _, _ = make_graph(checkpointer=InMemorySaver(serde=JsonPlusSerializer()))

    run_reviewed_workflow(ticket(), graph)
    resume_reviewed_workflow(graph, "th-1", APPROVE)

    assert any(
        "unregistered type customer_support.schemas.TicketInput" in m
        for m in serde_problems(caplog)
    )


def test_types_outside_the_allowlist_are_blocked_not_revived(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    serde = create_checkpoint_serde()
    request = HumanReviewRequest(
        ticket_id="T",
        thread_id="t",
        verification_status="REVIEW_REQUIRED",
        reason="r",
        draft_response="d",
    )
    assert HumanReviewRequest not in CHECKPOINT_ALLOWED_TYPES

    revived = serde.loads_typed(serde.dumps_typed(request))

    assert not isinstance(revived, HumanReviewRequest)  # strictness is on
    assert any(
        "Blocked deserialization of customer_support.schemas.HumanReviewRequest" in m
        for m in serde_problems(caplog)
    )


def test_allowed_types_round_trip_through_the_serializer() -> None:
    serde = create_checkpoint_serde()
    decision = ApprovalDecision(decision=DecisionType.REJECT, reviewer_note="n")

    assert serde.loads_typed(serde.dumps_typed(decision)) == decision
    assert serde.loads_typed(serde.dumps_typed(ApprovalStatus.APPROVED)) is ApprovalStatus.APPROVED


def test_the_serialization_environment_switch_is_not_touched() -> None:
    import os

    assert "LANGGRAPH_STRICT_MSGPACK" not in os.environ
    create_checkpoint_serde()
    assert "LANGGRAPH_STRICT_MSGPACK" not in os.environ
