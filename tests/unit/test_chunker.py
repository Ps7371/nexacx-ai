from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import pytest
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import MetadataMode, NodeRelationship
from llama_index.core.utils import get_tokenizer

from customer_support.config import DEFAULT_PROJECT_ROOT
from customer_support.exceptions import KnowledgeBaseError
from customer_support.knowledge.chunker import chunk_documents, chunk_id_for
from customer_support.knowledge.loader import load_documents
from fakes import write_policy


def numbered_text(sentences: int) -> str:
    return " ".join(f"Sentence number {i} states a rule." for i in range(sentences))


def make_doc(tmp_path: Path, policy_id: str, body: str) -> Document:
    write_policy(tmp_path, f"{policy_id}.md", policy_id, body=body)
    return next(d for d in load_documents(tmp_path) if d.doc_id == policy_id)


def test_short_document_becomes_one_chunk(tmp_path: Path) -> None:
    doc = make_doc(tmp_path, "A-1", "# Title\n\nOne short rule.")

    nodes = chunk_documents([doc], chunk_size=400, chunk_overlap=50)

    assert len(nodes) == 1
    assert nodes[0].text == "# Title\n\nOne short rule."
    assert nodes[0].node_id == "A-1::chunk-000"


def test_long_document_is_split_into_multiple_chunks(tmp_path: Path) -> None:
    doc = make_doc(tmp_path, "A-1", numbered_text(120))

    nodes = chunk_documents([doc], chunk_size=64, chunk_overlap=0)

    assert len(nodes) > 3
    assert [n.metadata["chunk_index"] for n in nodes] == list(range(len(nodes)))
    assert all(n.metadata["chunk_count"] == len(nodes) for n in nodes)


def test_overlap_repeats_text_at_chunk_boundaries(tmp_path: Path) -> None:
    doc = make_doc(tmp_path, "A-1", numbered_text(120))

    with_overlap = chunk_documents([doc], chunk_size=64, chunk_overlap=24)
    without = chunk_documents([doc], chunk_size=64, chunk_overlap=0)

    def shares_boundary_sentence(nodes: list) -> int:
        shared = 0
        for prev, nxt in pairwise(nodes):
            last_sentence = prev.text.strip().rsplit("Sentence number", 1)[-1]
            shared += last_sentence in nxt.text
        return shared

    assert shares_boundary_sentence(with_overlap) >= len(with_overlap) - 2
    assert shares_boundary_sentence(without) == 0
    assert len(with_overlap) >= len(without)


def test_metadata_and_source_are_preserved_on_every_chunk(tmp_path: Path) -> None:
    doc = make_doc(tmp_path, "REF-7", numbered_text(100))

    nodes = chunk_documents([doc], chunk_size=64, chunk_overlap=8)

    for node in nodes:
        assert node.metadata["policy_id"] == "REF-7"
        assert node.metadata["category"] == "PAYMENT"
        assert node.metadata["title"] == "Title of REF-7"
        assert node.metadata["source_file"] == "REF-7.md"
        assert node.metadata["version"] == "1.0"
        assert node.metadata["chunk_id"] == node.node_id
        assert node.relationships[NodeRelationship.SOURCE].node_id == "REF-7"


def test_chunk_ids_are_stable_unique_and_linked(tmp_path: Path) -> None:
    docs = [
        make_doc(tmp_path, "A-1", numbered_text(90)),
        make_doc(tmp_path, "B-2", numbered_text(90)),
    ]

    first = chunk_documents(docs, chunk_size=64, chunk_overlap=8)
    second = chunk_documents(docs, chunk_size=64, chunk_overlap=8)

    ids = [n.node_id for n in first]
    assert ids == [n.node_id for n in second]
    assert len(set(ids)) == len(ids)
    assert ids[0] == chunk_id_for("A-1", 0)
    assert any(i.startswith("B-2::chunk-") for i in ids)
    a_nodes = [n for n in first if n.metadata["policy_id"] == "A-1"]
    assert NodeRelationship.PREVIOUS not in a_nodes[0].relationships
    assert a_nodes[0].relationships[NodeRelationship.NEXT].node_id == a_nodes[1].node_id
    assert a_nodes[1].relationships[NodeRelationship.PREVIOUS].node_id == a_nodes[0].node_id
    assert NodeRelationship.NEXT not in a_nodes[-1].relationships


def test_no_chunk_is_empty(tmp_path: Path) -> None:
    doc = make_doc(tmp_path, "A-1", "Paragraph one.\n\n\n\n   \n\nParagraph two.\n\n\n")

    nodes = chunk_documents([doc], chunk_size=32, chunk_overlap=4)

    assert nodes
    assert all(n.text.strip() for n in nodes)


def test_duplicate_chunks_within_a_document_are_dropped(tmp_path: Path) -> None:
    body = "Alpha policy rule applies to everyone.\n\n" * 20
    doc = make_doc(tmp_path, "A-1", body)
    splitter = SentenceSplitter(chunk_size=32, chunk_overlap=0)
    raw = [
        t.strip()
        for t in splitter.split_text_metadata_aware(
            doc.text, doc.get_metadata_str(mode=MetadataMode.EMBED)
        )
    ]
    assert len(raw) != len(set(raw)), "test setup must produce duplicate raw chunks"

    nodes = chunk_documents([doc], chunk_size=32, chunk_overlap=0)

    texts = [n.text for n in nodes]
    assert len(set(texts)) == len(texts)
    assert [n.metadata["chunk_index"] for n in nodes] == list(range(len(nodes)))


def test_whitespace_only_document_is_an_error() -> None:
    with pytest.raises(KnowledgeBaseError, match="produced no chunks"):
        chunk_documents([Document(text="  \n ", doc_id="X-1", metadata={})])


def test_overlap_must_be_smaller_than_chunk_size(tmp_path: Path) -> None:
    doc = make_doc(tmp_path, "A-1", "text")

    with pytest.raises(KnowledgeBaseError, match="chunk_overlap"):
        chunk_documents([doc], chunk_size=50, chunk_overlap=50)


def test_embedding_text_has_title_and_category_but_no_bookkeeping(tmp_path: Path) -> None:
    doc = make_doc(tmp_path, "A-1", "Rule text here.")

    node = chunk_documents([doc])[0]
    embed_text = node.get_content(metadata_mode=MetadataMode.EMBED)

    assert (
        "Title of A-1" in embed_text and "PAYMENT" in embed_text and "Rule text here." in embed_text
    )
    for hidden in ("chunk_index", "chunk_id", "source_file", "content_sha256", "version"):
        assert hidden not in embed_text


def test_shipped_knowledge_base_chunks_cleanly_at_default_settings() -> None:
    documents = load_documents(DEFAULT_PROJECT_ROOT / "data" / "knowledge_base")

    nodes = chunk_documents(documents)

    tokenize = get_tokenizer()
    assert {n.metadata["policy_id"] for n in nodes} == {d.doc_id for d in documents}
    assert all(n.text.strip() for n in nodes)
    assert all(len(tokenize(n.get_content(MetadataMode.EMBED))) <= 400 for n in nodes)
    assert len({n.node_id for n in nodes}) == len(nodes)
