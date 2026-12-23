# Multi-Agent Customer Support: one image, two roles (FastAPI backend, Streamlit dashboard).
#
# Built and run on Docker Desktop (linux/amd64) in Phase 6D: build, knowledge-base build into a
# volume, API and dashboard health, and restart persistence were verified, and one live invoice
# ticket ran through the container (draft, verification, human review, approval; a single smoke
# test, not an evaluation). NOT verified in Docker: rejecting a review, more than one ticket,
# memory under load, arm64. The steps mirror the verified local `uv sync --locked` +
# `uvicorn` / `streamlit run` flow.
#
#   docker compose build         # or: docker build -t customer-support:local .
#   docker compose up -d         # see docker-compose.yml
#
# Secrets are never baked into the image: pass GROQ_API_KEY / GOOGLE_API_KEY at run time.
# On Linux, torch is the CPU-only wheel (see [tool.uv.sources] in pyproject.toml): the PyPI wheel
# would add about 3 GB of CUDA libraries that the CPU embedding model never uses.
# UV_NO_CACHE below keeps uv's download cache (about 1.9 GB) out of the image layers.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/app/data/models \
    MODEL_CACHE_DIR=/app/data/models

RUN pip install uv==0.12.7

WORKDIR /app

# Dependency layer first (cached until pyproject.toml or uv.lock change). README.md is part of
# the package metadata, so the project itself is installed in the second step below.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project \
    --extra workflow --extra retrieval --extra embeddings \
    --extra groq --extra gemini --extra checkpointing \
    --extra api --extra ui

# Application code, the Streamlit entry point and theme, and the ten policy documents.
COPY src ./src
COPY frontend ./frontend
COPY .streamlit ./.streamlit
COPY data/knowledge_base ./data/knowledge_base
RUN uv sync --locked --no-dev \
    --extra workflow --extra retrieval --extra embeddings \
    --extra groq --extra gemini --extra checkpointing \
    --extra api --extra ui

# Runtime state lives in volumes, never in the image: the Chroma index, the SQLite checkpoint
# database (also the ticket history), and the downloaded embedding model. The three named volumes
# are declared in docker-compose.yml only (there is deliberately no VOLUME instruction: it made
# every container without a mapping, such as the dashboard, create three unused anonymous
# volumes). These directories exist and belong to appuser so that a new named volume mounted
# on them inherits that ownership. Outside Compose, mount them yourself with -v.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p data/vector_db data/checkpoints data/models \
    && chown -R appuser:appuser /app/data
USER appuser

EXPOSE 8000 8501

# Default role: the API. docker-compose.yml overrides the command for the dashboard.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "customer_support.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
