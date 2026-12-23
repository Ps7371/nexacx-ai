"""Standard-library logging setup.

Guidelines for callers: log identifiers and sizes (e.g. ``ticket_id``,
``len(message)``), never full ticket text or credentials. A redaction filter
masks common credential patterns as a safety net, not as a substitute.
"""

from __future__ import annotations

import logging
import re
import sys

LOGGER_NAME = "customer_support"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s"

_HANDLER_MARKER = "_customer_support_handler"
_SECRET_PATTERNS = (
    re.compile(r"gsk_[A-Za-z0-9]{10,}"),  # Groq keys
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),  # Google API keys
    re.compile(r"(?i)\b(api[_-]?key|token|secret|password)\b(\s*[=:]\s*)\S+"),
)


def redact(text: str) -> str:
    """Mask credential-like substrings in ``text``."""
    text = _SECRET_PATTERNS[0].sub("[REDACTED]", text)
    text = _SECRET_PATTERNS[1].sub("[REDACTED]", text)
    return _SECRET_PATTERNS[2].sub(r"\1\2[REDACTED]", text)


class RedactingFilter(logging.Filter):
    """Masks credential-like substrings in log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact(record.getMessage())
        record.args = None
        return True


def setup_logging(level: str | int = "INFO") -> logging.Logger:
    """Configure the ``customer_support`` logger. Safe to call repeatedly."""
    resolved = logging.getLevelName(level.upper()) if isinstance(level, str) else level
    if not isinstance(resolved, int):
        raise ValueError(f"Unknown log level: {level!r}")

    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(resolved)
    logger.propagate = False

    handler = next((h for h in logger.handlers if getattr(h, _HANDLER_MARKER, False)), None)
    if handler is None:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        handler.addFilter(RedactingFilter())
        setattr(handler, _HANDLER_MARKER, True)
        logger.addHandler(handler)
    handler.setLevel(resolved)
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a logger under the ``customer_support`` namespace."""
    if name == LOGGER_NAME or name.startswith(f"{LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{LOGGER_NAME}.{name}")
