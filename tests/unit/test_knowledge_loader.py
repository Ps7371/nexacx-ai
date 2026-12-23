from __future__ import annotations

from pathlib import Path

import pytest
from llama_index.core.schema import MetadataMode

from customer_support.config import DEFAULT_PROJECT_ROOT
from customer_support.exceptions import KnowledgeBaseError
from customer_support.knowledge.loader import (
    knowledge_base_fingerprint,
    load_document,
    load_documents,
)
from fakes import write_policy

REAL_KB = DEFAULT_PROJECT_ROOT / "data" / "knowledge_base"
EXPECTED_FILES = {
    "account_access.md",
    "payment_policy.md",
    "duplicate_charges.md",
    "refund_policy.md",
    "delivery_policy.md",
    "shipping_address.md",
    "cancellation_policy.md",
    "invoice_policy.md",
    "newsletter_policy.md",
    "feedback_policy.md",
}


# --- the shipped knowledge base ----------------------------------------------------------------


def test_shipped_knowledge_base_loads_ten_valid_documents() -> None:
    documents = load_documents(REAL_KB)

    assert {d.metadata["source_file"] for d in documents} == EXPECTED_FILES
    assert len({d.doc_id for d in documents}) == 10
    for doc in documents:
        assert len(doc.text) > 1500, doc.metadata["source_file"]  # real content, not stubs
        assert "fictional" in doc.text.lower()
        assert "## Escalation" in doc.text


def test_shipped_policy_cross_references_point_at_existing_policies() -> None:
    import re

    documents = load_documents(REAL_KB)
    known = {d.doc_id for d in documents}
    referenced = {ref for d in documents for ref in re.findall(r"\b[A-Z]{3}-\d{3}\b", d.text)}

    assert referenced <= known, referenced - known


# --- valid loading ----------------------------------------------------------------------------


def test_metadata_extraction_and_source_preservation(tmp_path: Path) -> None:
    write_policy(
        tmp_path,
        "a.md",
        "PAY-9",
        category="PAYMENT",
        extra_front_matter="related_categories: REFUND, ORDER\n",
    )

    doc = load_document(tmp_path / "a.md", root=tmp_path)

    assert doc.doc_id == "PAY-9"
    assert doc.metadata["policy_id"] == "PAY-9"
    assert doc.metadata["title"] == "Title of PAY-9"
    assert doc.metadata["category"] == "PAYMENT"
    assert doc.metadata["related_categories"] == "REFUND,ORDER"
    assert doc.metadata["version"] == "1.0"
    assert doc.metadata["last_updated"] == "2026-01-15"
    assert doc.metadata["source_file"] == "a.md"
    assert len(doc.metadata["content_sha256"]) == 64
    assert doc.text.startswith("# Policy PAY-9")
    assert "policy_id: " not in doc.text  # front matter is not part of the text


def test_only_title_and_category_influence_embedding_text(tmp_path: Path) -> None:
    write_policy(tmp_path, "a.md", "PAY-9")

    doc = load_documents(tmp_path)[0]

    embed_view = doc.get_metadata_str(mode=MetadataMode.EMBED)
    assert "Title of PAY-9" in embed_view and "PAYMENT" in embed_view
    assert "source_file" not in embed_view and "content_sha256" not in embed_view


def test_documents_are_loaded_in_sorted_order_and_dotfiles_ignored(tmp_path: Path) -> None:
    write_policy(tmp_path, "b.md", "B-1")
    write_policy(tmp_path, "a.md", "A-1")
    (tmp_path / ".gitkeep").write_text("", encoding="utf-8")

    assert [d.doc_id for d in load_documents(tmp_path)] == ["A-1", "B-1"]


def test_fingerprint_changes_when_content_changes(tmp_path: Path) -> None:
    path = write_policy(tmp_path, "a.md", "A-1")
    before = knowledge_base_fingerprint(load_documents(tmp_path))
    assert before == knowledge_base_fingerprint(load_documents(tmp_path))

    write_policy(tmp_path, path.name, "A-1", body="# Changed\n\nNew rule.\n")

    assert knowledge_base_fingerprint(load_documents(tmp_path)) != before


# --- invalid input -----------------------------------------------------------------------------


def test_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(KnowledgeBaseError, match="not found"):
        load_documents(tmp_path / "nope")


def test_directory_without_documents(tmp_path: Path) -> None:
    (tmp_path / ".gitkeep").write_text("", encoding="utf-8")

    with pytest.raises(KnowledgeBaseError, match=r"No \.md documents"):
        load_documents(tmp_path)


def test_unsupported_file_type_is_rejected_not_skipped(tmp_path: Path) -> None:
    write_policy(tmp_path, "a.md", "A-1")
    (tmp_path / "notes.txt").write_text("hello", encoding="utf-8")

    with pytest.raises(KnowledgeBaseError, match=r"Unsupported file type.*notes\.txt"):
        load_documents(tmp_path)


def test_single_unsupported_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "doc.pdf"
    path.write_bytes(b"%PDF")

    with pytest.raises(KnowledgeBaseError, match="unsupported file type"):
        load_document(path)


@pytest.mark.parametrize("content", ["", "   \n\n  "])
def test_empty_document_is_rejected(tmp_path: Path, content: str) -> None:
    (tmp_path / "empty.md").write_text(content, encoding="utf-8")

    with pytest.raises(KnowledgeBaseError, match=r"empty\.md: document is empty"):
        load_documents(tmp_path)


def test_front_matter_without_body_is_rejected(tmp_path: Path) -> None:
    write_policy(tmp_path, "a.md", "A-1", body="   \n")

    with pytest.raises(KnowledgeBaseError, match="no content"):
        load_documents(tmp_path)


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("# No front matter\n\ntext", "missing front matter"),
        ("---\npolicy_id: A-1\ntext", "not closed"),
        ("---\npolicy_id A-1\n---\nbody", "not 'key: value'"),
        ("---\npolicy_id: A-1\npolicy_id: A-2\n---\nbody", "more than once"),
        ("---\npolicy_id: A-1\ntitle: T\n---\nbody", "missing front matter field"),
    ],
)
def test_malformed_front_matter(tmp_path: Path, raw: str, message: str) -> None:
    (tmp_path / "bad.md").write_text(raw, encoding="utf-8")

    with pytest.raises(KnowledgeBaseError, match=message):
        load_documents(tmp_path)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"category": "WEATHER"}, "invalid category"),
        ({"category": "UNKNOWN"}, "invalid category"),
        ({"extra_front_matter": "related_categories: NOPE\n"}, "invalid related_categories"),
        ({"extra_front_matter": "owner: me\n"}, "unknown front matter field"),
        ({"policy_id": "bad id!"}, "invalid policy_id"),
    ],
)
def test_invalid_metadata_is_rejected(
    tmp_path: Path, overrides: dict[str, str], message: str
) -> None:
    args = {"policy_id": "A-1", **overrides}
    write_policy(tmp_path, "a.md", args.pop("policy_id"), **args)

    with pytest.raises(KnowledgeBaseError, match=message):
        load_documents(tmp_path)


def test_invalid_date_is_rejected(tmp_path: Path) -> None:
    path = write_policy(tmp_path, "a.md", "A-1")
    path.write_text(
        path.read_text(encoding="utf-8").replace("2026-01-15", "15/01/2026"), encoding="utf-8"
    )

    with pytest.raises(KnowledgeBaseError, match="ISO date"):
        load_documents(tmp_path)


def test_duplicate_policy_ids_are_detected(tmp_path: Path) -> None:
    write_policy(tmp_path, "a.md", "SAME-1")
    write_policy(tmp_path, "b.md", "SAME-1")

    with pytest.raises(KnowledgeBaseError, match=r"duplicate policy_id 'SAME-1'.*a\.md"):
        load_documents(tmp_path)


def test_non_utf8_file_is_reported(tmp_path: Path) -> None:
    (tmp_path / "bad.md").write_bytes(b"---\n\xff\xfe\n---\n")

    with pytest.raises(KnowledgeBaseError, match="not valid UTF-8"):
        load_documents(tmp_path)


def test_all_problems_are_reported_together_without_leaking_content(tmp_path: Path) -> None:
    write_policy(tmp_path, "good.md", "OK-1")
    write_policy(tmp_path, "badcat.md", "BAD-1", category="WEATHER", body="# secret body text\n\nx")
    (tmp_path / "empty.md").write_text("", encoding="utf-8")

    with pytest.raises(KnowledgeBaseError) as excinfo:
        load_documents(tmp_path)

    message = str(excinfo.value)
    assert "2 knowledge-base problem(s)" in message
    assert "badcat.md" in message and "empty.md" in message
    assert "secret body text" not in message
