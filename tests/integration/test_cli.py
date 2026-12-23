from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from customer_support import __version__
from customer_support.cli import app

runner = CliRunner(env={"COLUMNS": "200", "NO_COLOR": "1"})


def test_help_lists_commands() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "doctor" in result.output
    assert "--version" in result.output


def test_no_arguments_shows_help() -> None:
    result = runner.invoke(app, [])

    assert "doctor" in result.output


def test_version() -> None:
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert __version__ in result.output


def test_doctor_passes_without_api_keys_in_development(project_root: Path) -> None:
    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 0, result.output
    assert "FAIL" not in result.output
    assert "no API key" in result.output
    assert "Python version" in result.output


def test_doctor_fails_when_required_directory_is_missing(project_root: Path) -> None:
    shutil.rmtree(project_root / "data" / "vector_db")

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert "FAIL" in result.output
    assert "vector_db" in result.output
    assert "missing" in result.output


def test_doctor_fails_when_checkpoint_directory_is_missing(project_root: Path) -> None:
    shutil.rmtree(project_root / "data" / "checkpoints")

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert "checkpoints" in result.output


def test_doctor_fails_on_invalid_configuration(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert "Configuration" in result.output
    assert "llm_provider" in result.output


def test_doctor_fails_for_production_without_key(
    project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("APP_ENV", "production")

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert "GROQ_API_KEY" in result.output


def test_doctor_never_prints_api_keys(project_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "gsk_dummy_integration_key_1234567890"
    monkeypatch.setenv("GROQ_API_KEY", secret)

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 0, result.output
    assert secret not in result.output
    assert "API key set" in result.output
