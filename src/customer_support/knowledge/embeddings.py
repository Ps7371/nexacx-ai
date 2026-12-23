"""Local Hugging Face embedding factory.

Embeddings are computed locally with ``HuggingFaceEmbedding``. The model is loaded
(and downloaded into ``MODEL_CACHE_DIR`` on first use) only when
``create_embedding_model`` is called, never at import time. The model is injected
into LlamaIndex components explicitly; global ``llama_index.core.Settings`` is not
modified. There is deliberately no fallback to any other embedding provider.

Query instruction: BGE models are trained to embed short *queries* with the prefix
``BGE_QUERY_INSTRUCTION`` while documents are embedded without one. The prefix is set
on the model here, so indexing (documents) and later retrieval (queries) use the same
model object/configuration and each gets the correct treatment. Embedding scores are
cosine similarities and are not probabilities.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from customer_support.config import Settings, load_settings
from customer_support.exceptions import ConfigurationError, ModelError
from customer_support.logging_config import get_logger

if TYPE_CHECKING:
    from llama_index.core.base.embeddings.base import BaseEmbedding

logger = get_logger(__name__)

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# Output dimensions of models we know; unknown models are only recorded, not checked.
KNOWN_EMBEDDING_DIMENSIONS = {"BAAI/bge-small-en-v1.5": 384}

_SMOKE_TEXT = "embedding dimension check"


def create_embedding_model(
    settings: Settings | None = None, *, verify_dimension: bool = True
) -> BaseEmbedding:
    """Load the configured local embedding model.

    Raises:
        ConfigurationError: unsupported embedding provider.
        ModelError: the package is missing, the model cannot be loaded, or its output
            dimension is not the expected one.
    """
    settings = settings or load_settings()
    if settings.embedding_provider != "huggingface":  # pragma: no cover - restricted by Settings
        raise ConfigurationError(
            f"Unsupported embedding provider: {settings.embedding_provider!r} (only 'huggingface')."
        )

    try:
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    except ImportError as exc:
        raise ModelError(
            "The local embedding packages are not installed. Run: "
            "uv sync --group dev --extra workflow --extra retrieval --extra embeddings"
        ) from exc

    name = settings.embedding_model
    kwargs: dict[str, object] = {
        "model_name": name,
        "device": settings.embedding_device,
        "cache_folder": str(settings.model_cache_dir),
        "embed_batch_size": settings.embedding_batch_size,
    }
    if name.startswith("BAAI/bge-"):
        kwargs["query_instruction"] = BGE_QUERY_INSTRUCTION

    logger.info("Loading embedding model %s on %s", name, settings.embedding_device)
    try:
        model = HuggingFaceEmbedding(**kwargs)
    except Exception as exc:
        raise ModelError(
            f"Could not load embedding model '{name}' ({type(exc).__name__}). The first load "
            f"downloads the model into {settings.model_cache_dir}, which needs internet access "
            "once; afterwards it works offline. Check the model name, network and disk space."
        ) from exc

    if verify_dimension:
        check_embedding_dimension(model, KNOWN_EMBEDDING_DIMENSIONS.get(name), name)
    return model


def embedding_dimension(model: BaseEmbedding) -> int:
    """Embed a short text and return the vector length."""
    try:
        return len(model.get_text_embedding(_SMOKE_TEXT))
    except Exception as exc:
        raise ModelError(
            f"The embedding model failed on a test input ({type(exc).__name__})."
        ) from exc


def check_embedding_dimension(model: BaseEmbedding, expected: int | None, name: str = "") -> int:
    """Smoke-test ``model``; raise ``ModelError`` if the dimension differs from ``expected``."""
    actual = embedding_dimension(model)
    if expected is not None and actual != expected:
        raise ModelError(
            f"Embedding model '{name}' returned {actual}-dimensional vectors; expected {expected}."
        )
    return actual
