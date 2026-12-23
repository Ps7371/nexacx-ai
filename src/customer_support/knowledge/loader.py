"""Load and validate Markdown policy documents as LlamaIndex ``Document`` objects.

Each file starts with a small front-matter block::

    ---
    policy_id: PAY-001
    title: Payment Methods and Charging Policy
    category: PAYMENT
    related_categories: REFUND      # optional, comma-separated
    version: "2.0"
    last_updated: 2026-11-02
    ---

Loading is all-or-nothing: if any file is invalid the whole load fails with one
error listing every problem, so a partial knowledge base is never indexed silently.
Document text is never logged.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from datetime import date
from pathlib import Path

from llama_index.core import Document

from customer_support.exceptions import KnowledgeBaseError
from customer_support.logging_config import get_logger
from customer_support.schemas import TriageCategory

logger = get_logger(__name__)

SUPPORTED_SUFFIX = ".md"
REQUIRED_FIELDS = ("policy_id", "title", "category", "version", "last_updated")
OPTIONAL_FIELDS = ("related_categories",)

_POLICY_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,31}$")
_VALID_CATEGORIES = {c.value for c in TriageCategory if c is not TriageCategory.UNKNOWN}

# Metadata that is stored with every chunk but must not influence the embedding text.
_EXCLUDED_FROM_EMBEDDING = [
    "policy_id",
    "related_categories",
    "version",
    "last_updated",
    "source_file",
    "content_sha256",
]
_EXCLUDED_FROM_LLM = ["content_sha256"]


def list_knowledge_base_files(directory: Path) -> list[Path]:
    """Return the Markdown files in ``directory`` (non-recursive, sorted).

    Raises:
        KnowledgeBaseError: the directory is missing, or contains an unsupported file type.
    """
    if not directory.is_dir():
        raise KnowledgeBaseError(f"Knowledge-base directory not found: {directory}")
    try:
        entries = sorted(
            p for p in directory.iterdir() if p.is_file() and not p.name.startswith(".")
        )
    except OSError as exc:
        raise KnowledgeBaseError(
            f"Cannot read knowledge-base directory {directory} ({type(exc).__name__})."
        ) from exc
    unsupported = [p.name for p in entries if p.suffix.lower() != SUPPORTED_SUFFIX]
    if unsupported:
        raise KnowledgeBaseError(
            f"Unsupported file type in {directory}: {', '.join(unsupported)} "
            f"(only {SUPPORTED_SUFFIX} files are supported)."
        )
    return entries


def load_documents(directory: Path) -> list[Document]:
    """Load every Markdown document in ``directory``.

    Raises:
        KnowledgeBaseError: the directory is missing/empty, or any document is invalid
            or duplicates another document's ``policy_id``.
    """
    files = list_knowledge_base_files(directory)
    if not files:
        raise KnowledgeBaseError(f"No {SUPPORTED_SUFFIX} documents found in {directory}.")

    documents: list[Document] = []
    problems: list[str] = []
    for path in files:
        try:
            documents.append(load_document(path, root=directory))
        except KnowledgeBaseError as exc:
            problems.append(f"{path.name}: {exc}")

    seen: dict[str, str] = {}
    for doc in documents:
        source = doc.metadata["source_file"]
        if doc.doc_id in seen:
            problems.append(
                f"{source}: duplicate policy_id '{doc.doc_id}' (also in {seen[doc.doc_id]})"
            )
        else:
            seen[doc.doc_id] = source

    if problems:
        raise KnowledgeBaseError(
            f"{len(problems)} knowledge-base problem(s):\n  - " + "\n  - ".join(problems)
        )
    logger.info("Loaded %d knowledge-base documents from %s", len(documents), directory)
    return documents


def load_document(path: Path, root: Path | None = None) -> Document:
    """Load and validate a single Markdown document."""
    if path.suffix.lower() != SUPPORTED_SUFFIX:
        raise KnowledgeBaseError(f"unsupported file type '{path.suffix}' (only .md is supported)")
    if not path.is_file():
        raise KnowledgeBaseError("file does not exist")
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise KnowledgeBaseError("file is not valid UTF-8 text") from exc
    except OSError as exc:
        raise KnowledgeBaseError(f"file is unreadable ({type(exc).__name__})") from exc

    if not raw.strip():
        raise KnowledgeBaseError("document is empty")

    fields, body = _split_front_matter(raw)
    metadata = _validate_metadata(fields)
    if not body.strip():
        raise KnowledgeBaseError("document has front matter but no content")

    source = path.relative_to(root).as_posix() if root is not None else path.name
    metadata["source_file"] = source
    metadata["content_sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()

    return Document(
        text=body.strip(),
        doc_id=metadata["policy_id"],
        metadata=metadata,
        excluded_embed_metadata_keys=list(_EXCLUDED_FROM_EMBEDDING),
        excluded_llm_metadata_keys=list(_EXCLUDED_FROM_LLM),
    )


def knowledge_base_fingerprint(documents: Iterable[Document]) -> str:
    """Hash identifying the exact set of document versions (used to detect a stale index)."""
    parts = sorted(f"{d.doc_id}:{d.metadata['content_sha256']}" for d in documents)
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def _split_front_matter(raw: str) -> tuple[dict[str, str], str]:
    lines = raw.lstrip("\ufeff").splitlines()
    if not lines or lines[0].strip() != "---":
        raise KnowledgeBaseError("missing front matter (file must start with '---')")
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration:
        raise KnowledgeBaseError("front matter is not closed with '---'") from None

    fields: dict[str, str] = {}
    for number, line in enumerate(lines[1:end], start=2):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, sep, value = line.partition(":")
        key = key.strip()
        if not sep or not key:
            raise KnowledgeBaseError(f"front matter line {number} is not 'key: value'")
        if key in fields:
            raise KnowledgeBaseError(f"front matter key '{key}' appears more than once")
        value = value.split(" #", 1)[0].strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        fields[key] = value
    return fields, "\n".join(lines[end + 1 :])


def _validate_metadata(fields: dict[str, str]) -> dict[str, str]:
    unknown = sorted(set(fields) - set(REQUIRED_FIELDS) - set(OPTIONAL_FIELDS))
    if unknown:
        raise KnowledgeBaseError(f"unknown front matter field(s): {', '.join(unknown)}")
    missing = [name for name in REQUIRED_FIELDS if not fields.get(name)]
    if missing:
        raise KnowledgeBaseError(f"missing front matter field(s): {', '.join(missing)}")

    if not _POLICY_ID.match(fields["policy_id"]):
        raise KnowledgeBaseError("invalid policy_id (use letters, digits, '-' or '_')")
    if fields["category"] not in _VALID_CATEGORIES:
        raise KnowledgeBaseError(f"invalid category '{fields['category']}'")
    related = [c.strip() for c in fields.get("related_categories", "").split(",") if c.strip()]
    bad = [c for c in related if c not in _VALID_CATEGORIES]
    if bad:
        raise KnowledgeBaseError(f"invalid related_categories: {', '.join(bad)}")
    try:
        date.fromisoformat(fields["last_updated"])
    except ValueError:
        raise KnowledgeBaseError("last_updated must be an ISO date (YYYY-MM-DD)") from None

    return {
        "policy_id": fields["policy_id"],
        "title": fields["title"],
        "category": fields["category"],
        "related_categories": ",".join(related),
        "version": fields["version"],
        "last_updated": fields["last_updated"],
    }
