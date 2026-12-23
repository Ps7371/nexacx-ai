"""Application-specific exception hierarchy.

Messages must be safe to log and display: never put API credentials or raw
customer ticket content into an exception message.
"""


class CustomerSupportError(Exception):
    """Base class for all errors raised deliberately by this application."""

    def __init__(self, message: str = "") -> None:
        super().__init__(message or self.default_message)

    default_message = "An unexpected customer-support error occurred."


class ConfigurationError(CustomerSupportError):
    """Settings are missing, malformed or inconsistent."""

    default_message = "The application configuration is invalid."


class InvalidTicketError(CustomerSupportError):
    """A support ticket failed validation."""

    default_message = "The support ticket is invalid."


class KnowledgeBaseError(CustomerSupportError):
    """The knowledge base could not be loaded, built or read."""

    default_message = "The knowledge base is unavailable."


class ModelError(CustomerSupportError):
    """An LLM or embedding model could not be created or returned unusable output."""

    default_message = "A model operation failed."


class RetrievalError(CustomerSupportError):
    """Retrieval of supporting context failed."""

    default_message = "Retrieval of supporting context failed."


class WorkflowError(CustomerSupportError):
    """The agent workflow failed or reached an invalid state."""

    default_message = "The support workflow failed."


class ReviewDecisionError(WorkflowError):
    """A human review decision is missing, malformed or not an explicit approve/reject."""

    default_message = "The review decision is invalid."


class EvaluationError(CustomerSupportError):
    """An evaluation dataset, manifest or review file is invalid or unreadable."""

    default_message = "The evaluation data is invalid."


class PersistenceError(CustomerSupportError):
    """Reading or writing persistent state (e.g. checkpoints) failed."""

    default_message = "A persistence operation failed."
