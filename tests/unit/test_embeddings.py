from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from llama_index.core import Settings as LlamaSettings

from customer_support.config import Settings
from customer_support.exceptions import ModelError
from customer_support.knowledge.embeddings import (
    BGE_QUERY_INSTRUCTION,
    check_embedding_dimension,
    create_embedding_model,
)


class RecordingEmbedding:
    """Stand-in for HuggingFaceEmbedding: records kwargs, returns fixed-size vectors."""

    instances: list[RecordingEmbedding] = []  # noqa: RUF012
    dimension = 384

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        type(self).instances.append(self)

    def get_text_embedding(self, text: str) -> list[float]:
        return [0.0] * self.dimension


@pytest.fixture
def fake_hf(monkeypatch: pytest.MonkeyPatch) -> type[RecordingEmbedding]:
    cls = type("FakeHF", (RecordingEmbedding,), {"instances": [], "dimension": 384})
    monkeypatch.setattr("llama_index.embeddings.huggingface.HuggingFaceEmbedding", cls)
    return cls


def settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_default_model_device_cache_and_batch_size(fake_hf: type[RecordingEmbedding]) -> None:
    s = settings(embedding_batch_size=16)

    model = create_embedding_model(s)

    assert isinstance(model, fake_hf)
    assert len(fake_hf.instances) == 1
    kwargs = fake_hf.instances[0].kwargs
    assert kwargs["model_name"] == "BAAI/bge-small-en-v1.5"
    assert kwargs["device"] == "cpu"
    assert kwargs["cache_folder"] == str(s.model_cache_dir)
    assert kwargs["embed_batch_size"] == 16
    assert kwargs["query_instruction"] == BGE_QUERY_INSTRUCTION


def test_custom_cache_directory_and_device(
    fake_hf: type[RecordingEmbedding], tmp_path: Path
) -> None:
    s = settings(model_cache_dir=tmp_path / "hf-cache", embedding_device="cuda")

    create_embedding_model(s)

    kwargs = fake_hf.instances[0].kwargs
    assert kwargs["cache_folder"] == str(tmp_path / "hf-cache")
    assert kwargs["device"] == "cuda"


def test_other_models_get_no_bge_instruction_and_no_dimension_check(
    fake_hf: type[RecordingEmbedding],
) -> None:
    fake_hf.dimension = 7

    create_embedding_model(settings(embedding_model="some/other-model"))

    assert "query_instruction" not in fake_hf.instances[0].kwargs


def test_wrong_dimension_is_rejected(fake_hf: type[RecordingEmbedding]) -> None:
    fake_hf.dimension = 768

    with pytest.raises(ModelError, match=r"768-dimensional.*expected 384"):
        create_embedding_model(settings())


def test_dimension_check_can_be_skipped(fake_hf: type[RecordingEmbedding]) -> None:
    fake_hf.dimension = 768

    assert create_embedding_model(settings(), verify_dimension=False) is not None


def test_check_embedding_dimension_returns_actual_size() -> None:
    assert check_embedding_dimension(RecordingEmbedding(), None) == 384
    with pytest.raises(ModelError):
        check_embedding_dimension(RecordingEmbedding(), 10, "m")


def test_initialization_failure_is_a_model_error_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts: list[dict[str, Any]] = []

    class Exploding:
        def __init__(self, **kwargs: Any) -> None:
            attempts.append(kwargs)
            raise OSError("no such file: secret/path/token")

    monkeypatch.setattr("llama_index.embeddings.huggingface.HuggingFaceEmbedding", Exploding)

    with pytest.raises(ModelError) as excinfo:
        create_embedding_model(settings())

    assert len(attempts) == 1  # no retry with another model/provider
    assert attempts[0]["model_name"] == "BAAI/bge-small-en-v1.5"
    message = str(excinfo.value)
    assert "BAAI/bge-small-en-v1.5" in message and "OSError" in message
    assert "secret/path/token" not in message


def test_missing_package_gives_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "llama_index.embeddings.huggingface", None)

    with pytest.raises(ModelError, match="--extra embeddings"):
        create_embedding_model(settings())


def test_embedding_setup_is_independent_of_llm_configuration(
    fake_hf: type[RecordingEmbedding],
) -> None:
    s = settings(llm_provider="gemini", google_api_key=None, groq_api_key=None)

    assert create_embedding_model(s) is not None


def test_global_llamaindex_settings_are_not_modified(fake_hf: type[RecordingEmbedding]) -> None:
    create_embedding_model(settings())

    assert LlamaSettings._embed_model is None


def test_importing_modules_never_loads_the_model_stack() -> None:
    code = (
        "import sys\n"
        "import customer_support.cli, customer_support.knowledge.embeddings\n"
        "heavy = ('sentence_transformers', 'torch', 'transformers', 'chromadb', 'llama_index')\n"
        "for name in heavy:\n"
        "    assert name not in sys.modules, name\n"
    )
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert completed.returncode == 0, completed.stderr
