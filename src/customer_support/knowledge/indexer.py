"""Persistent ChromaDB indexing through LlamaIndex.

Only the collection named by ``CHROMA_COLLECTION_NAME`` (default ``customer_support_kb``)
is ever created, replaced or deleted here. Other collections and files in the vector
database directory are never touched.

Build strategy (kept deliberately simple):

* Default build: if the collection already holds chunks it is left unchanged
  (no duplicates, and the embedding model is not even loaded).
* ``rebuild=True``: all chunk embeddings are computed *first*; only then is the
  designated collection replaced, so an embedding failure never destroys a working index.
* A failure while writing removes the incomplete collection instead of leaving it behind.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import NotFoundError
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import MetadataMode, TextNode
from llama_index.vector_stores.chroma import ChromaVectorStore

from customer_support.config import Settings, load_settings
from customer_support.exceptions import CustomerSupportError, KnowledgeBaseError, PersistenceError
from customer_support.knowledge.chunker import chunk_documents
from customer_support.knowledge.embeddings import create_embedding_model, embedding_dimension
from customer_support.knowledge.loader import knowledge_base_fingerprint, load_documents
from customer_support.logging_config import get_logger

if TYPE_CHECKING:
    from llama_index.core.base.embeddings.base import BaseEmbedding

logger = get_logger(__name__)

CHROMA_SQLITE_FILE = "chroma.sqlite3"


@dataclass(frozen=True)
class IndexStatus:
    collection_name: str
    vector_db_dir: Path
    exists: bool
    chunk_count: int = 0
    embedding_model: str | None = None
    embedding_dimension: int | None = None


@dataclass(frozen=True)
class BuildResult:
    status: Literal["built", "skipped"]
    collection_name: str
    document_count: int
    chunk_count: int
    warnings: tuple[str, ...] = field(default_factory=tuple)


def open_chroma_client(vector_db_dir: Path) -> Any:
    """Open (creating if needed) a persistent Chroma client. Telemetry is disabled."""
    try:
        vector_db_dir.mkdir(parents=True, exist_ok=True)
        return chromadb.PersistentClient(
            path=str(vector_db_dir), settings=ChromaSettings(anonymized_telemetry=False)
        )
    except Exception as exc:
        raise PersistenceError(
            f"Could not open the vector database at {vector_db_dir} ({type(exc).__name__}). "
            "Check folder permissions; if the files are corrupted, back up and remove the "
            "contents of that folder yourself, then run 'kb build' again."
        ) from exc


def get_index_status(settings: Settings | None = None) -> IndexStatus:
    """Report the collection state without loading any embedding model.

    A vector database that was never created is reported as "does not exist" and is
    not created by this call.
    """
    settings = settings or load_settings()
    name = settings.chroma_collection_name
    db_dir = settings.vector_db_dir
    if not (db_dir / CHROMA_SQLITE_FILE).is_file():
        return IndexStatus(name, db_dir, exists=False)

    client = open_chroma_client(db_dir)
    collection = _get_collection(client, name)
    if collection is None:
        return IndexStatus(name, db_dir, exists=False)
    try:
        count = collection.count()
        meta = collection.metadata or {}
    except Exception as exc:
        raise PersistenceError(
            f"Collection '{name}' could not be read ({type(exc).__name__}); "
            "it may be corrupted. Run 'kb build --rebuild'."
        ) from exc
    dimension = meta.get("embedding_dimension")
    return IndexStatus(
        name,
        db_dir,
        exists=True,
        chunk_count=count,
        embedding_model=meta.get("embedding_model"),
        embedding_dimension=dimension if isinstance(dimension, int) else None,
    )


def build_knowledge_base(
    settings: Settings | None = None,
    *,
    embed_model: BaseEmbedding | None = None,
    rebuild: bool = False,
) -> BuildResult:
    """Load, chunk, embed and index the knowledge-base documents.

    Args:
        embed_model: Embedding model to use. Defaults to the configured local Hugging Face
            model (loaded only if embedding is actually needed).
        rebuild: Replace the designated collection with a fresh index.

    Raises:
        KnowledgeBaseError: invalid documents, or an index incompatible with the configuration.
        ModelError: the embedding model failed.
        PersistenceError: ChromaDB failed.
    """
    settings = settings or load_settings()
    name = settings.chroma_collection_name

    documents = load_documents(settings.knowledge_base_dir)
    nodes = chunk_documents(
        documents, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )
    fingerprint = knowledge_base_fingerprint(documents)

    client = open_chroma_client(settings.vector_db_dir)
    existing = _get_collection(client, name)
    existing_count = _count(existing, name) if existing is not None else 0

    if existing_count > 0 and not rebuild:
        warnings = _compatibility_warnings(existing, settings, fingerprint)
        logger.info("Collection %s already holds %d chunks; build skipped", name, existing_count)
        return BuildResult("skipped", name, len(documents), existing_count, tuple(warnings))

    model = embed_model if embed_model is not None else create_embedding_model(settings)
    texts = [node.get_content(metadata_mode=MetadataMode.EMBED) for node in nodes]
    try:
        vectors = model.get_text_embedding_batch(texts)
    except Exception as exc:
        raise KnowledgeBaseError(
            f"Embedding the knowledge base failed ({type(exc).__name__}); "
            "the existing index, if any, was not changed."
        ) from exc
    if len(vectors) != len(nodes) or not vectors:
        raise KnowledgeBaseError("The embedding model returned an unexpected number of vectors.")
    for node, vector in zip(nodes, vectors, strict=True):
        node.embedding = vector
    dimension = len(vectors[0])

    metadata: dict[str, Any] = {
        "hnsw:space": "cosine",
        "embedding_model": settings.embedding_model,
        "embedding_dimension": dimension,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "kb_fingerprint": fingerprint,
    }
    chunk_count = _write_collection(
        client, name, nodes, metadata, model, replace=existing is not None
    )
    logger.info("Indexed %d chunks from %d documents into %s", chunk_count, len(documents), name)
    return BuildResult("built", name, len(documents), chunk_count)


@dataclass(frozen=True)
class LoadedIndex:
    """A validated, retriever-ready index plus facts about the stored collection."""

    index: VectorStoreIndex
    collection_name: str
    chunk_count: int
    embedding_model: str | None
    embedding_dimension: int | None
    warnings: tuple[str, ...] = field(default_factory=tuple)


def open_index(settings: Settings, embed_model: BaseEmbedding) -> LoadedIndex:
    """Reopen the persisted collection as a ``VectorStoreIndex`` after validating it.

    Nothing is created, modified or re-embedded: a missing or empty collection is an error,
    never rebuilt automatically. Hard errors (``KnowledgeBaseError``): collection missing or
    empty, stored embedding model differs from the configured one, stored vector dimension
    differs from the model's actual output. Soft problems (documents or chunk settings changed
    since the build) are returned in ``warnings`` because the stored index is still consistent.
    """
    name = settings.chroma_collection_name
    collection = None
    if (settings.vector_db_dir / CHROMA_SQLITE_FILE).is_file():  # never create a database here
        collection = _get_collection(open_chroma_client(settings.vector_db_dir), name)
    count = _count(collection, name) if collection is not None else 0
    if collection is None or count == 0:
        raise KnowledgeBaseError(
            f"Collection '{name}' is missing or empty. Build it first with: "
            "uv run customer-support kb build"
        )

    meta = collection.metadata or {}
    try:
        fingerprint = knowledge_base_fingerprint(load_documents(settings.knowledge_base_dir))
    except KnowledgeBaseError:
        fingerprint = None
    # Raises if the stored embedding model differs from the configured one.
    warnings = _compatibility_warnings(collection, settings, fingerprint)
    if fingerprint is None:
        warnings.append("Knowledge-base files could not be read, so index freshness is unverified.")

    stored_dimension = meta.get("embedding_dimension")
    actual_dimension = embedding_dimension(embed_model)
    if isinstance(stored_dimension, int) and stored_dimension != actual_dimension:
        raise KnowledgeBaseError(
            f"The index stores {stored_dimension}-dimensional vectors but the embedding model "
            f"produces {actual_dimension}-dimensional vectors. Run 'kb build --rebuild'."
        )

    for warning in warnings:
        logger.warning("Index check: %s", warning)
    vector_store = ChromaVectorStore(chroma_collection=collection)
    index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)
    return LoadedIndex(
        index=index,
        collection_name=name,
        chunk_count=count,
        embedding_model=meta.get("embedding_model"),
        embedding_dimension=stored_dimension if isinstance(stored_dimension, int) else None,
        warnings=tuple(warnings),
    )


def load_index(settings: Settings, embed_model: BaseEmbedding) -> VectorStoreIndex:
    """Open the existing collection as a ``VectorStoreIndex`` (no re-embedding)."""
    return open_index(settings, embed_model).index


def _write_collection(
    client: Any,
    name: str,
    nodes: list[TextNode],
    metadata: dict[str, Any],
    embed_model: BaseEmbedding,
    *,
    replace: bool,
) -> int:
    try:
        if replace:
            client.delete_collection(name)  # only the designated collection
        collection = client.create_collection(name, metadata=metadata)
    except Exception as exc:
        raise PersistenceError(
            f"Could not create collection '{name}' ({type(exc).__name__})."
        ) from exc

    try:
        vector_store = ChromaVectorStore(chroma_collection=collection)
        storage = StorageContext.from_defaults(vector_store=vector_store)
        # Nodes already carry embeddings, so none are recomputed here.
        VectorStoreIndex(nodes=nodes, storage_context=storage, embed_model=embed_model)
        stored = collection.count()
        if stored != len(nodes):
            raise KnowledgeBaseError(
                f"Index is incomplete: {stored} of {len(nodes)} chunks were stored."
            )
    except Exception as exc:
        _discard_collection(client, name)
        if isinstance(exc, CustomerSupportError):
            raise
        raise PersistenceError(
            f"Indexing into '{name}' failed ({type(exc).__name__}); the incomplete collection "
            "was removed. Run 'kb build' again."
        ) from exc
    return stored


def _discard_collection(client: Any, name: str) -> None:
    try:
        client.delete_collection(name)
    except Exception:
        logger.warning("Could not remove incomplete collection %s", name)


def _get_collection(client: Any, name: str) -> Any | None:
    try:
        return client.get_collection(name)
    except NotFoundError:
        return None
    except Exception as exc:
        raise PersistenceError(
            f"Could not read collection '{name}' ({type(exc).__name__}). The vector database "
            "may be corrupted or incompatible."
        ) from exc


def _count(collection: Any, name: str) -> int:
    try:
        return int(collection.count())
    except Exception as exc:
        raise PersistenceError(
            f"Collection '{name}' could not be read ({type(exc).__name__}); it may be corrupted. "
            "Run 'kb build --rebuild'."
        ) from exc


def _compatibility_warnings(
    collection: Any, settings: Settings, fingerprint: str | None
) -> list[str]:
    """Explain why an existing, populated index might not match the current configuration."""
    meta = collection.metadata or {}
    stored_model = meta.get("embedding_model")
    if stored_model and stored_model != settings.embedding_model:
        raise KnowledgeBaseError(
            f"The existing index was built with embedding model '{stored_model}', but "
            f"'{settings.embedding_model}' is configured. Queries would not match the stored "
            "vectors; run 'kb build --rebuild'."
        )
    warnings: list[str] = []
    if fingerprint is not None and meta.get("kb_fingerprint") not in (None, fingerprint):
        warnings.append("Knowledge-base files changed since the index was built; run --rebuild.")
    if (meta.get("chunk_size"), meta.get("chunk_overlap")) not in (
        (None, None),
        (settings.chunk_size, settings.chunk_overlap),
    ):
        warnings.append("Chunk settings differ from those used for the index; run --rebuild.")
    return warnings
