from __future__ import annotations

import logging

import pytest

from customer_support.exceptions import (
    ConfigurationError,
    CustomerSupportError,
    EvaluationError,
    InvalidTicketError,
    KnowledgeBaseError,
    ModelError,
    PersistenceError,
    RetrievalError,
    WorkflowError,
)
from customer_support.logging_config import LOGGER_NAME, get_logger, redact, setup_logging


@pytest.mark.parametrize(
    "error_class",
    [
        ConfigurationError,
        InvalidTicketError,
        KnowledgeBaseError,
        ModelError,
        RetrievalError,
        WorkflowError,
        PersistenceError,
        EvaluationError,
    ],
)
def test_exceptions_share_a_base_and_have_default_messages(
    error_class: type[CustomerSupportError],
) -> None:
    assert issubclass(error_class, CustomerSupportError)
    assert str(error_class())  # meaningful default
    assert str(error_class("custom detail")) == "custom detail"


def test_redact_masks_credentials() -> None:
    text = "key gsk_abcdefghijklmnop1234 and AIzaSyDummyKey_1234567890abcd and api_key=hunter2"

    cleaned = redact(text)

    assert "gsk_abcdefghijklmnop1234" not in cleaned
    assert "AIzaSyDummyKey" not in cleaned
    assert "hunter2" not in cleaned
    assert cleaned.count("[REDACTED]") == 3


def test_setup_logging_is_idempotent_and_sets_level() -> None:
    logger = setup_logging("debug")
    setup_logging("WARNING")

    assert len(logger.handlers) == 1
    assert logger.level == logging.WARNING


def test_setup_logging_rejects_unknown_level() -> None:
    with pytest.raises(ValueError, match="Unknown log level"):
        setup_logging("LOUD")


def test_logged_secrets_are_redacted(capsys: pytest.CaptureFixture[str]) -> None:
    setup_logging("INFO")

    get_logger("tests.secrets").info("calling with %s", "gsk_abcdefghijklmnop1234")

    err = capsys.readouterr().err
    assert "gsk_abcdefghijklmnop1234" not in err
    assert "[REDACTED]" in err
    assert "INFO" in err
    assert f"{LOGGER_NAME}.tests.secrets" in err


def test_get_logger_namespacing() -> None:
    assert get_logger("agents.triage").name == f"{LOGGER_NAME}.agents.triage"
    assert get_logger(f"{LOGGER_NAME}.cli").name == f"{LOGGER_NAME}.cli"
