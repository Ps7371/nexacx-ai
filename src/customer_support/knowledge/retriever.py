"""Query-time retrieval over the persisted knowledge-base index.

``KnowledgeRetriever.retrieve`` embeds the query locally, searches the existing Chroma
collection through LlamaIndex and returns ``RetrievedChunk`` objects in ranking order.
Nothing is written: a missing collection is an error, never rebuilt.

Query embedding: the embedding model applies the BGE query instruction itself (see
``knowledge/embeddings.py``); this module passes the raw query text, so the instruction is
applied exactly once and never to stored passages.

Score semantics (``RetrievedChunk.relevance_score``)
----------------------------------------------------
The collection uses cosine *distance* ``d`` (``d = 1 - cosine_similarity``, range 0..2). The
installed LlamaIndex Chroma adapter reports ``score = exp(-d)``, not similarity. We keep that
backend value unchanged as ``relevance_score``:

* higher is better and ranking order is preserved (``exp(-d)`` is strictly decreasing in ``d``);
* the range is (e^-2, 1] ~ (0.135, 1]; 1.0 means identical direction;
* it is **not** a cosine similarity and **not** a probability or confidence;
* it is only meaningful for comparing chunks within one query and one embedding model.

The exact inverse is stored in each chunk's metadata: ``cosine_distance = -ln(score)`` and
``cosine_similarity = 1 - cosine_distance``, plus ``score_type`` naming the transform.
Floating-point noise above 1.0 (a distance of about -1e-7 for a near-identical vector) is
clamped to 1.0; the unclamped value stays in ``backend_score``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from llama_index.core.schema import NodeWithScore
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters
from pydantic import ValidationError

from customer_support.config import Settings, load_settings
from customer_support.exceptions import CustomerSupportError, RetrievalError
from customer_support.knowledge.embeddings import create_embedding_model
from customer_support.knowledge.indexer import LoadedIndex, open_index
from customer_support.logging_config import get_logger
from customer_support.schemas import RetrievedChunk, TriageCategory

if TYPE_CHECKING:
    from llama_index.core.base.embeddings.base import BaseEmbedding

logger = get_logger(__name__)

DEFAULT_TOP_K = 5
MAX_TOP_K = 20
MAX_QUERY_CHARS = 2000
CATEGORY_METADATA_KEY = "category"  # the real field stored by the Phase 3A indexer
SCORE_TYPE = "exp(-cosine_distance)"

_FLOAT_NOISE = 1e-6
_REQUIRED_METADATA = ("policy_id", CATEGORY_METADATA_KEY, "source_file")
_PASSTHROUGH_METADATA = (
    "policy_id",
    "title",
    CATEGORY_METADATA_KEY,
    "related_categories",
    "version",
    "last_updated",
    "chunk_index",
    "chunk_count",
    "content_sha256",
)


def normalize_category(category: str | TriageCategory | None) -> str | None:
    """Validate a category filter.

    Returns ``None`` (no filter) for a missing category and for ``UNKNOWN``, because filtering
    on "unknown" would hide every policy.
    """
    if category is None:
        return None
    value = (
        category.value if isinstance(category, TriageCategory) else str(category).strip().upper()
    )
    try:
        parsed = TriageCategory(value)
    except ValueError:
        valid = ", ".join(c.value for c in TriageCategory)
        raise RetrievalError(f"Invalid category {value!r}. Use one of: {valid}.") from None
    return None if parsed is TriageCategory.UNKNOWN else parsed.value


def validate_query(query: str) -> str:
    if not isinstance(query, str) or not query.strip():
        raise RetrievalError("The query must be a non-empty string.")
    query = query.strip()
    if len(query) > MAX_QUERY_CHARS:
        raise RetrievalError(
            f"The query is too long ({len(query)} > {MAX_QUERY_CHARS} characters)."
        )
    return query


def validate_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise RetrievalError("top_k must be a positive integer.")
    if top_k > MAX_TOP_K:
        raise RetrievalError(f"top_k must be at most {MAX_TOP_K}.")
    return top_k


class KnowledgeRetriever:
    """Reusable retrieval service. The index and embedding model load on first use."""

    def __init__(
        self, settings: Settings | None = None, embed_model: BaseEmbedding | None = None
    ) -> None:
        self._settings = settings or load_settings()
        self._embed_model = embed_model
        self._loaded: LoadedIndex | None = None

    @property
    def index_info(self) -> LoadedIndex:
        """The validated index (loads it if needed)."""
        return self._ensure_loaded()

    def retrieve(
        self,
        query: str,
        category: str | TriageCategory | None = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[RetrievedChunk]:
        """Return up to ``top_k`` chunks, best first.

        Args:
            query: Customer question (raw text; no query instruction needed).
            category: Optional triage category. Only chunks whose primary ``category`` equals
                it are searched. ``None`` and ``UNKNOWN`` mean unfiltered. If nothing matches
                the filter the result is empty - there is no fallback to unfiltered search.
            top_k: Number of chunks, 1..``MAX_TOP_K``.

        Raises:
            RetrievalError: invalid arguments, a backend failure or malformed index metadata.
            KnowledgeBaseError: the index is missing, empty or incompatible.
            ModelError: the local embedding model cannot be loaded.
        """
        query = validate_query(query)
        top_k = validate_top_k(top_k)
        category_value = normalize_category(category)

        loaded = self._ensure_loaded()
        filters = None
        if category_value is not None:
            filters = MetadataFilters(
                filters=[
                    MetadataFilter(
                        key=CATEGORY_METADATA_KEY, value=category_value, operator=FilterOperator.EQ
                    )
                ]
            )
        try:
            retriever = loaded.index.as_retriever(similarity_top_k=top_k, filters=filters)
            results = retriever.retrieve(query)
        except CustomerSupportError:
            raise
        except Exception as exc:
            raise RetrievalError(
                f"The vector search failed ({type(exc).__name__}). The index may be unavailable "
                "or corrupted; check it with: uv run customer-support kb status"
            ) from exc

        chunks = [_to_chunk(item, rank) for rank, item in enumerate(results, start=1)]
        logger.info(
            "Retrieved %d chunks (top_k=%d, category=%s, query_chars=%d)",
            len(chunks),
            top_k,
            category_value or "none",
            len(query),
        )
        return chunks

    def _ensure_loaded(self) -> LoadedIndex:
        if self._loaded is None:
            if self._embed_model is None:
                self._embed_model = create_embedding_model(self._settings)
            self._loaded = open_index(self._settings, self._embed_model)
        return self._loaded


def _to_chunk(item: NodeWithScore, rank: int) -> RetrievedChunk:
    node = item.node
    metadata: dict[str, Any] = dict(node.metadata)
    missing = [key for key in _REQUIRED_METADATA if not metadata.get(key)]
    if missing:
        raise RetrievalError(
            f"Indexed chunk {node.node_id} is missing metadata: {', '.join(missing)}. "
            "Rebuild the index with: uv run customer-support kb build --rebuild"
        )
    raw = item.score
    if raw is None or not math.isfinite(raw) or raw <= 0:
        raise RetrievalError(f"Chunk {node.node_id} came back without a usable backend score.")
    if raw > 1 + _FLOAT_NOISE:
        raise RetrievalError(f"Chunk {node.node_id} has an out-of-range backend score ({raw}).")
    score = min(raw, 1.0)
    distance = max(0.0, -math.log(score))

    chunk_metadata = {key: metadata[key] for key in _PASSTHROUGH_METADATA if key in metadata}
    chunk_metadata.update(
        rank=rank,
        score_type=SCORE_TYPE,
        backend_score=raw,
        cosine_distance=distance,
        cosine_similarity=1.0 - distance,
    )
    try:
        return RetrievedChunk(
            chunk_id=node.node_id,
            text=node.get_content(),
            source=str(metadata["source_file"]),
            relevance_score=score,
            metadata=chunk_metadata,
        )
    except ValidationError as exc:
        fields = ", ".join(sorted({".".join(map(str, e["loc"])) for e in exc.errors()}))
        raise RetrievalError(f"Chunk {node.node_id} is not a valid result ({fields}).") from exc
