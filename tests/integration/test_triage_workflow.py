"""CLI -> factory -> agent -> LangGraph, with only the chat model faked (fully offline)."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from customer_support import cli
from customer_support.cli import app
from fakes import FakeTriageModel, triage_payload

runner = CliRunner(env={"COLUMNS": "200", "NO_COLOR": "1"})
TICKET_ARGS = [
    "triage",
    "--ticket-id",
    "T-100",
    "--thread-id",
    "th-100",
    "--message",
    "I was charged twice for order 555.",
]


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch, project_root: Path) -> FakeTriageModel:
    model = FakeTriageModel(payload=triage_payload("PAYMENT", intent="report_duplicate_charge"))

    def fail_if_real_provider(*args: object, **kwargs: object) -> None:
        raise AssertionError("the real provider factory must not be used in tests")

    # The agent obtains its model through this name; everything else is real.
    monkeypatch.setattr(
        "customer_support.agents.triage.create_chat_model", lambda settings=None: model
    )
    monkeypatch.setattr("customer_support.llm.factory._create_groq", fail_if_real_provider)
    monkeypatch.setattr("customer_support.llm.factory._create_gemini", fail_if_real_provider)
    return model


def test_triage_requires_explicit_confirmation(fake_model: FakeTriageModel) -> None:
    result = runner.invoke(app, TICKET_ARGS)

    assert result.exit_code == 1
    assert "--confirm-api-call" in result.output
    assert "No request was sent" in result.output
    assert fake_model.calls == []


def test_unconfirmed_triage_does_not_even_build_the_graph(
    monkeypatch: pytest.MonkeyPatch, project_root: Path
) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("graph/model must not be initialized without confirmation")

    monkeypatch.setattr(cli, "_execute_triage", boom)

    result = runner.invoke(app, TICKET_ARGS)

    assert result.exit_code == 1


def test_confirmed_triage_prints_classification(fake_model: FakeTriageModel) -> None:
    result = runner.invoke(app, [*TICKET_ARGS, "--confirm-api-call"])

    assert result.exit_code == 0, result.output
    assert len(fake_model.calls) == 1
    for expected in (
        "PAYMENT",
        "report_duplicate_charge",
        "0.90",
        "not flagged",
        "Clear statement",
    ):
        assert expected in result.output
    assert "T-100" in result.output


def test_unknown_ticket_shows_review_recommendation(
    fake_model: FakeTriageModel,
) -> None:
    fake_model.payload = triage_payload("UNKNOWN", confidence=0.1)

    result = runner.invoke(app, [*TICKET_ARGS, "--confirm-api-call"])

    assert result.exit_code == 0, result.output
    assert "UNKNOWN" in result.output
    assert "recommended" in result.output


def test_model_failure_exits_nonzero_without_leaking_ticket(fake_model: FakeTriageModel) -> None:
    fake_model.payload = RuntimeError("echo: I was charged twice for order 555.")

    result = runner.invoke(app, [*TICKET_ARGS, "--confirm-api-call"])

    assert result.exit_code == 1
    assert "Triage failed" in result.output
    assert "RuntimeError" in result.output
    assert "charged twice" not in result.output


def test_invalid_ticket_is_rejected_before_anything_else(fake_model: FakeTriageModel) -> None:
    args = [
        "triage",
        "--ticket-id",
        "",
        "--thread-id",
        "t",
        "--message",
        "hi",
        "--confirm-api-call",
    ]

    result = runner.invoke(app, args)

    assert result.exit_code == 2
    assert "ticket_id" in result.output
    assert fake_model.calls == []


def test_missing_configuration_is_reported_cleanly(
    monkeypatch: pytest.MonkeyPatch, project_root: Path
) -> None:
    # Real factory, no keys configured (development defaults): must fail before any request.
    result = runner.invoke(app, [*TICKET_ARGS, "--confirm-api-call"])

    assert result.exit_code == 1
    assert "GROQ_API_KEY" in result.output


def test_triage_help_documents_the_confirmation_flag() -> None:
    result = runner.invoke(app, ["triage", "--help"])

    assert result.exit_code == 0
    assert "--confirm-api-call" in result.output
    assert "--ticket-id" in result.output


def test_existing_commands_still_listed() -> None:
    result = runner.invoke(app, ["--help"])

    assert "doctor" in result.output
    assert "triage" in result.output
