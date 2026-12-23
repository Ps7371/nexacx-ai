"""Split documents into chunk nodes with stable identifiers.

Defaults (400 tokens, 50 overlap) are an initial baseline, not tuned values; revisit
them after retrieval evaluation. Token counts use LlamaIndex's bundled tokenizer, so
no download is needed.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import MetadataMode, NodeRelationship, TextNode

from customer_support.exceptions import KnowledgeBaseError
from customer_support.logging_config import get_logger

logger = get_logger(__name__)

DEFAULT_CHUNK_SIZE = 400
DEFAULT_CHUNK_OVERLAP = 50

# Chunk bookkeeping stored on each node, never part of the embedded text.
_CHUNK_KEYS = ["chunk_id", "chunk_index", "chunk_count"]


def chunk_id_for(doc_id: str, index: int) -> str:
    """Stable chunk identifier: unchanged text in an unchanged document keeps its id."""
    return f"{doc_id}::chunk-{index:03d}"


def chunk_documents(
    documents: Sequence[Document],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[TextNode]:
    """Split ``documents`` into ``TextNode`` chunks.

    Every chunk keeps its document's metadata (policy id, title, category, source file,
    ...) plus ``chunk_id``, ``chunk_index`` and ``chunk_count``. Whitespace-only chunks
    and exact duplicate chunks within one document are dropped.

    Raises:
        KnowledgeBaseError: invalid chunk settings or a document that yields no chunks.
    """
    if chunk_overlap >= chunk_size:
        raise KnowledgeBaseError("chunk_overlap must be smaller than chunk_size.")
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    nodes: list[TextNode] = []
    for doc in documents:
        nodes.extend(_chunk_document(doc, splitter))
    logger.info("Created %d chunks from %d documents", len(nodes), len(documents))
    return nodes


def _chunk_document(doc: Document, splitter: SentenceSplitter) -> list[TextNode]:
    metadata_text = doc.get_metadata_str(mode=MetadataMode.EMBED)
    try:
        pieces = splitter.split_text_metadata_aware(doc.text, metadata_text)
    except ValueError as exc:  # metadata longer than the chunk size
        raise KnowledgeBaseError(
            f"Document {doc.doc_id} cannot be chunked with this chunk size ({exc})."
        ) from exc

    texts: list[str] = []
    seen: set[str] = set()
    for piece in pieces:
        text = piece.strip()
        key = " ".join(text.split())
        if not text or key in seen:
            continue
        seen.add(key)
        texts.append(text)
    if not texts:
        raise KnowledgeBaseError(f"Document {doc.doc_id} produced no chunks.")

    ids = [chunk_id_for(doc.doc_id, i) for i in range(len(texts))]
    nodes: list[TextNode] = []
    for i, text in enumerate(texts):
        node = TextNode(
            id_=ids[i],
            text=text,
            metadata={
                **doc.metadata,
                "chunk_id": ids[i],
                "chunk_index": i,
                "chunk_count": len(texts),
            },
            excluded_embed_metadata_keys=[*doc.excluded_embed_metadata_keys, *_CHUNK_KEYS],
            excluded_llm_metadata_keys=list(doc.excluded_llm_metadata_keys),
        )
        node.relationships[NodeRelationship.SOURCE] = doc.as_related_node_info()
        nodes.append(node)
    for prev, nxt in pairwise(nodes):
        prev.relationships[NodeRelationship.NEXT] = nxt.as_related_node_info()
        nxt.relationships[NodeRelationship.PREVIOUS] = prev.as_related_node_info()
    return nodes
