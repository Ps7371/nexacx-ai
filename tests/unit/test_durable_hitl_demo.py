"""Offline tests for examples/durable_hitl_demo (no live LLM, no network, temp databases only)."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from pydantic import SecretStr

from customer_support.agents.retrieval import RetrievalAgent
from customer_support.agents.triage import TriageAgent
from customer_support.agents.verification import VerificationAgent
from customer_support.config import Settings
from customer_support.exceptions import WorkflowError
from customer_support.graph.builder import (
    build_resume_graph,
    inspect_thread,
    resume_reviewed_workflow,
)
from customer_support.graph.checkpointing import ThreadState, open_sqlite_checkpointer
from customer_support.schemas import (
    ApprovalDecision,
    ApprovalStatus,
    DecisionType,
    DraftResponse,
    RetrievedChunk,
    VerificationStatus,
)
from customer_support.tools.knowledge_base import create_knowledge_base_tool
from fakes import FakeToolCallingModel, finding, triage_payload

EXAMPLE_DIR = Path(__file__).resolve().parents[2] / "examples" / "durable_hitl_demo"
CHUNK_ID = "PAY-002::chunk-000"
CHUNK_TEXT = "Duplicate charges are refunded within 3 business days after approval."


def _load_demo() -> ModuleType:
    name = "durable_hitl_demo_run"
    spec = importlib.util.spec_from_file_location(name, EXAMPLE_DIR / "run_demo.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def demo() -> ModuleType:
    return _load_demo()


class StubRetriever:
    def retrieve(self, query: str, category: Any = None, top_k: int = 5) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk_id=CHUNK_ID,
                text=CHUNK_TEXT,
                source="payment_policy.md",
                relevance_score=0.9,
                metadata={"policy_id": "PAY-002", "category": "PAYMENT", "rank": 1},
            )
        ]


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "project_root": tmp_path,
        "llm_provider": "groq",
        "groq_model": "groq-test-model",
        "groq_api_key": SecretStr("test-key-not-real"),
    }
    values.update(overrides)
    return Settings(**values)


def _fake_agents(settings: Settings) -> tuple[dict[str, Any], FakeToolCallingModel]:
    """Fake triage/retrieval/verification agents; the verifier flags the synthetic draft."""
    model = FakeToolCallingModel(
        payload=triage_payload("REFUND"),
        verify_payload={
            "verdict": "NEEDS_REVIEW",
            "findings": [
                finding(
                    "unsupported_claim",
                    "The refund timing is guaranteed without support.",
                    CHUNK_ID,
                    CHUNK_TEXT,
                )
            ],
        },
    )
    tool = create_knowledge_base_tool(StubRetriever())  # type: ignore[arg-type]
    agents = {
        "triage_agent": TriageAgent(model),
        "retrieval_agent": RetrievalAgent(tool, model=model),
        "tool": tool,
        "verification_agent": VerificationAgent(model, settings),
    }
    return agents, model


# --- identifiers and paths ---------------------------------------------------------------------


def test_thread_ids_are_unique_and_valid(demo: ModuleType) -> None:
    ids = {demo.new_thread_id() for _ in range(50)}

    assert len(ids) == 50
    assert all(re.fullmatch(r"th-hitl-demo-\d{8}T\d{6}Z-[0-9a-f]{8}", i) for i in ids)
    # never collides with a thread id used by earlier phases or live runs
    assert not ids & {"th-4d-live-001", "th-hitl-live-test-001", "th-3001", "th-4c-001"}


def test_default_database_is_inside_the_example_and_not_the_production_one(
    demo: ModuleType,
) -> None:
    production = Settings(_env_file=None).checkpoint_db_path.resolve()

    assert demo.DEFAULT_DB_PATH.parent.parent == EXAMPLE_DIR
    assert demo.DEFAULT_DB_PATH.resolve() != production
    assert production.parent not in demo.DEFAULT_DB_PATH.resolve().parents


def test_production_checkpoint_location_is_refused(demo: ModuleType, tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    production = settings.checkpoint_db_path

    for bad in (production, production.parent / "other.sqlite3"):
        with pytest.raises(ValueError, match="production checkpoint"):
            demo.check_db_path(bad, settings)

    assert demo.check_db_path(tmp_path / "demo" / "x.sqlite3", settings).name == "x.sqlite3"


# --- synthetic drafting boundary ---------------------------------------------------------------


def test_synthetic_draft_is_labelled_and_cites_the_payment_policy(demo: ModuleType) -> None:
    drafter = demo.SyntheticDrafter()
    chunks = [
        RetrievedChunk(
            chunk_id=f"{pid}::chunk-000",
            text="Some policy text here.",
            source="x.md",
            relevance_score=0.5,
            metadata={"policy_id": pid, "category": "PAYMENT", "rank": rank},
        )
        for rank, pid in enumerate(["REF-001", "PAY-002", "CNL-001"], start=1)
    ]

    draft = drafter.draft(None, None, chunks)

    assert isinstance(draft, DraftResponse)
    assert draft.response.startswith("[SYNTHETIC TEST DRAFT - NOT FOR CUSTOMERS]")
    assert draft.source_ids == ["PAY-002::chunk-000"]
    assert draft.generation_metadata == {"synthetic_test_draft": True, "agent": "synthetic"}
    assert drafter.calls == 1


def test_synthetic_draft_falls_back_to_the_first_chunk(demo: ModuleType) -> None:
    chunk = RetrievedChunk(
        chunk_id="REF-001::chunk-000",
        text="Refund text.",
        source="r.md",
        relevance_score=0.5,
        metadata={"policy_id": "REF-001", "category": "REFUND", "rank": 1},
    )

    assert demo.SyntheticDrafter().draft(None, None, [chunk]).source_ids == [chunk.chunk_id]


# --- confirmation gate and configuration -------------------------------------------------------


def _boom(*_a: Any, **_k: Any) -> Any:
    raise AssertionError("must not be constructed or called without confirmation")


def test_without_confirmation_nothing_is_constructed(
    demo: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in ("load_settings", "TriageAgent", "RetrievalAgent", "VerificationAgent"):
        monkeypatch.setattr(demo, name, _boom)
    monkeypatch.setattr(demo, "run_first_process", _boom)
    monkeypatch.setattr(demo, "create_knowledge_base_tool", _boom)

    assert demo.main([]) == demo.EXIT_NOT_CONFIRMED

    out = capsys.readouterr().out
    assert "--confirm-api-call" in out and "Nothing was run" in out


def test_missing_api_key_stops_before_any_run(
    demo: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GROQ_MODEL", "groq-test-model")
    settings = _settings(tmp_path, groq_api_key=None)
    monkeypatch.setattr(demo, "load_settings", lambda: settings)
    monkeypatch.setattr(demo, "run_first_process", _boom)

    assert demo.main(["--confirm-api-call", "--db", str(tmp_path / "d.sqlite3")]) == (
        demo.EXIT_CONFIG
    )


def test_main_refuses_the_production_database(
    demo: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GROQ_MODEL", "groq-test-model")
    settings = _settings(tmp_path)
    monkeypatch.setattr(demo, "load_settings", lambda: settings)
    monkeypatch.setattr(demo, "run_first_process", _boom)

    code = demo.main(["--confirm-api-call", "--db", str(settings.checkpoint_db_path)])

    assert code == demo.EXIT_CONFIG


def test_importing_the_demo_has_no_side_effects(tmp_path: Path) -> None:
    before = set(EXAMPLE_DIR.rglob("*"))

    _load_demo()

    assert set(EXAMPLE_DIR.rglob("*")) == before
    assert not (EXAMPLE_DIR / ".demo_data").exists() or (EXAMPLE_DIR / ".demo_data") in before


# --- offline end-to-end: pause, restore in a fresh graph, decide --------------------------------


def test_first_process_pauses_in_its_own_database_and_never_decides(
    demo: ModuleType, tmp_path: Path
) -> None:
    settings = _settings(tmp_path)
    agents, model = _fake_agents(settings)
    db = tmp_path / "demo" / "hitl_demo.sqlite3"
    thread_id = demo.new_thread_id()

    outcome = demo.run_first_process(db, thread_id, **agents)

    assert db.exists()
    assert outcome.review is not None and outcome.review.thread_id == thread_id
    assert outcome.state["verification_status"] is VerificationStatus.REVIEW_REQUIRED
    assert "approval_status" not in outcome.state and "approval_decision" not in outcome.state
    # the real drafting agent is never used; only the synthetic stand-in
    assert model.draft_calls == [] and outcome.drafter_calls == 1
    assert outcome.state["draft_response"].response == demo.SYNTHETIC_DRAFT
    assert len(model.verify_calls) == 1
    # the review request shows the customer message and the labelled draft to the reviewer
    assert outcome.review.draft_response.startswith("[SYNTHETIC TEST DRAFT")


def test_paused_review_is_restored_from_the_file_and_the_human_decides(
    demo: ModuleType, tmp_path: Path
) -> None:
    settings = _settings(tmp_path)
    agents, model = _fake_agents(settings)
    db = tmp_path / "demo" / "hitl_demo.sqlite3"
    thread_id = demo.new_thread_id()
    demo.run_first_process(db, thread_id, **agents)
    calls_after_first_process = (len(model.calls), len(model.requests), len(model.verify_calls))

    # "process 2": a fresh connection and a graph that has no working agents or model
    with open_sqlite_checkpointer(db, create=False) as saver:
        graph = build_resume_graph(saver)
        assert inspect_thread(graph, thread_id).state is ThreadState.PENDING
        state = resume_reviewed_workflow(
            graph, thread_id, ApprovalDecision(decision=DecisionType.REJECT, reviewer_note="no")
        )
        assert state["approval_status"] is ApprovalStatus.REJECTED
        assert inspect_thread(graph, thread_id).state is ThreadState.REJECTED

    assert state["verification_status"] is VerificationStatus.REVIEW_REQUIRED  # never rewritten
    assert (len(model.calls), len(model.requests), len(model.verify_calls)) == (
        calls_after_first_process
    )  # resuming made no model call


def test_the_approve_path_also_works_offline(demo: ModuleType, tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    agents, _ = _fake_agents(settings)
    db = tmp_path / "hitl_demo.sqlite3"
    thread_id = demo.new_thread_id()
    demo.run_first_process(db, thread_id, **agents)

    with open_sqlite_checkpointer(db, create=False) as saver:
        graph = build_resume_graph(saver)
        state = resume_reviewed_workflow(
            graph, thread_id, ApprovalDecision(decision=DecisionType.APPROVE)
        )
        assert state["approval_status"] is ApprovalStatus.APPROVED


def test_a_used_thread_id_cannot_be_rerun(demo: ModuleType, tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    db = tmp_path / "hitl_demo.sqlite3"
    thread_id = demo.new_thread_id()
    demo.run_first_process(db, thread_id, **_fake_agents(settings)[0])

    with pytest.raises(WorkflowError, match=r"review waiting|already been used"):
        demo.run_first_process(db, thread_id, **_fake_agents(settings)[0])


def test_two_runs_use_separate_threads_in_one_database(demo: ModuleType, tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    db = tmp_path / "hitl_demo.sqlite3"

    first = demo.run_first_process(db, demo.new_thread_id(), **_fake_agents(settings)[0])
    second = demo.run_first_process(db, demo.new_thread_id(), **_fake_agents(settings)[0])

    assert first.thread_id != second.thread_id
    assert first.review is not None and second.review is not None


# --- main(): reporting, exit codes, marker file -------------------------------------------------


def _patched_main_env(
    demo: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[Settings, dict[str, Any]]:
    monkeypatch.setenv("GROQ_MODEL", "groq-test-model")
    settings = _settings(tmp_path)
    monkeypatch.setattr(demo, "load_settings", lambda: settings)
    monkeypatch.setattr(demo, "setup_logging", lambda *_a, **_k: None)
    agents, _ = _fake_agents(settings)
    real_run = demo.run_first_process
    monkeypatch.setattr(demo, "run_first_process", lambda db, tid: real_run(db, tid, **agents))
    return settings, agents


def test_main_pauses_prints_the_resume_command_and_records_the_thread(
    demo: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _patched_main_env(demo, monkeypatch, tmp_path)
    db = tmp_path / "data_dir" / "hitl_demo.sqlite3"

    code = demo.main(["--confirm-api-call", "--db", str(db), "--thread-id", "th-demo-test-1"])

    out = capsys.readouterr().out
    assert code == demo.EXIT_OK
    assert "REVIEW PENDING" in out and "No decision has been made" in out
    assert "SYNTHETIC DRAFT" in out and "REAL" in out
    assert f"-ThreadId th-demo-test-1 -Database '{db.resolve()}'" in out
    assert "test-key-not-real" not in out
    assert (db.parent / demo.LAST_THREAD_FILE).read_text(encoding="utf-8").strip() == (
        "th-demo-test-1"
    )


def test_main_never_records_a_decision(
    demo: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _patched_main_env(demo, monkeypatch, tmp_path)
    db = tmp_path / "hitl_demo.sqlite3"

    demo.main(["--confirm-api-call", "--db", str(db), "--thread-id", "th-demo-test-2"])

    with open_sqlite_checkpointer(db, create=False) as saver:
        status = inspect_thread(build_resume_graph(saver), "th-demo-test-2")
    assert status.state is ThreadState.PENDING


def test_a_verifier_that_accepts_the_draft_stops_without_forcing_a_review(
    demo: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _patched_main_env(demo, monkeypatch, tmp_path)
    real = demo.run_first_process

    def no_review(db: Path, tid: str) -> Any:
        outcome = real(db, tid)
        return demo.DemoOutcome(outcome.thread_id, outcome.state, None, outcome.drafter_calls)

    monkeypatch.setattr(demo, "run_first_process", no_review)

    code = demo.main(["--confirm-api-call", "--db", str(tmp_path / "d.sqlite3")])

    assert code == demo.EXIT_NO_REVIEW
    assert "nothing is forced" in capsys.readouterr().out


# --- the PowerShell resume script and documentation -----------------------------------------------


def test_resume_script_is_interactive_isolated_and_makes_no_llm_call() -> None:
    script = (EXAMPLE_DIR / "resume_demo.ps1").read_text(encoding="utf-8")

    assert "resume-review --thread-id" in script and "review-status" in script
    assert "CHECKPOINT_DB_PATH" in script and "finally" in script
    uv_lines = [ln for ln in script.splitlines() if ln.strip().startswith("uv run")]
    assert len(uv_lines) == 2  # resume-review and review-status, nothing else is launched
    assert not any("--confirm-api-call" in ln for ln in uv_lines)  # resume never calls a model
    # the decision is typed by a human: nothing is piped into the command
    assert not re.search(
        r"(echo|Write-Output|'approve'|'reject'|\"approve\"|\"reject\")\s*\|", script
    )
    assert "<#" in script and script.isascii()


@pytest.mark.parametrize("name", ["run_demo.py", "resume_demo.ps1", "README.md"])
def test_example_files_contain_no_secrets(name: str) -> None:
    text = (EXAMPLE_DIR / name).read_text(encoding="utf-8")

    assert not re.search(r"gsk_[A-Za-z0-9]{10,}|AIza[0-9A-Za-z_\-]{20,}", text)
    assert not re.search(r"(?i)api[_-]?key\s*[=:]\s*['\"][^'\"]{8,}", text)


def test_readme_documents_real_versus_synthetic_and_how_to_run() -> None:
    text = (EXAMPLE_DIR / "README.md").read_text(encoding="utf-8")

    for needle in (
        "Synthetic",
        "Real",
        "--confirm-api-call",
        "resume_demo.ps1",
        "Limitations",
        "reject",
    ):
        assert needle in text
    assert not text.startswith("\ufeff")


def test_demo_data_is_git_ignored() -> None:
    ignore = (EXAMPLE_DIR.parents[1] / ".gitignore").read_text(encoding="utf-8")

    assert "examples/**/.demo_data/" in ignore
