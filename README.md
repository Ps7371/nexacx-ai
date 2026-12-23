# NexaCX AI

### Multi-Agent Customer Support Intelligence Platform

**Intelligent customer support through collaborative AI agents, RAG, response verification, and human-in-the-loop automation.**

NexaCX AI is a four-agent multi-agent customer support system built with Python, LangGraph,
LangChain and LlamaIndex. It triages customer support tickets, retrieves answers from a
knowledge base, drafts replies, verifies them against their sources and routes uncertain
cases to a human reviewer.

> **Naming note.** NexaCX AI is the project's public name. The code, Python package
> (`customer_support`), CLI command (`customer-support`), environment variables, Docker image
> and folders keep their original names, so every command in this README works unchanged.

> **Status: Phases 1, 2, 3A, 3B, 3C, 4A, 4B, 4C and 4D are implemented and tested offline.** Four agents
> run in one LangGraph graph: **Triage**, **Retrieval** (forced LLM tool call through a `ToolNode`),
> **Drafting** (evidence-grounded reply) and **Verification** (model-assisted check of the draft
> against the evidence). A flagged draft can pause for an explicit human approve/reject
> (`support --review`; the pause is saved in SQLite and can be finished later with `resume-review`;
> **nothing is ever sent to a customer**). Verification is not a guarantee of factual
> correctness. Live testing so far is a handful of manual Groq runs (all four agents have run live; the
> durable review pause/resume was validated once in a controlled test with a synthetic draft); there is
> no accuracy or reliability measurement yet. See
> [Current implementation status](#current-implementation-status).
>
> **Phase 6 adds a FastAPI backend and a Streamlit dashboard** around the same workflow, with no
> change to the agents, prompts, graph, knowledge base or CLI. Both are covered by offline tests; no
> live model run has gone through them yet. See [Phase 6](#phase-6-fastapi-backend-and-streamlit-dashboard).

## Objective

Build a reliable, reproducible customer-support pipeline that runs on free and open-source
infrastructure: local embeddings, a local vector store and a local checkpoint database. The only
external services are the LLM APIs (Groq or Gemini), used with your own credentials and quotas.

## Technology stack

| Component | Technology |
|---|---|
| Language | Python 3.11 |
| Package / environment manager | [uv](https://docs.astral.sh/uv/) |
| Agent orchestration | LangGraph |
| LLM integration | LangChain |
| LLM providers | Groq API, Gemini API (selectable) |
| Knowledge base | LlamaIndex |
| Embeddings | `BAAI/bge-small-en-v1.5` via Hugging Face (local) |
| Vector database | ChromaDB (local persistence) |
| Checkpoints | SQLite |
| Validation | Pydantic |
| CLI | Typer + Rich |
| Tests / quality | Pytest, Ruff |

No OpenAI APIs and no paid cloud services are used.

## Architecture overview

Planned flow (full detail in [docs/architecture.md](docs/architecture.md)):

```text
Ticket -> Triage -> Retrieval -> Drafting -> Verification -> (Human approval) -> Final reply
```

LangGraph orchestrates four agents; LlamaIndex + ChromaDB + local Hugging Face embeddings
provide retrieval; Groq or Gemini (via LangChain) provide generation; SQLite persists workflow
checkpoints so that human review can pause and resume a run.

## Current implementation status

| Area | Status |
|---|---|
| Project layout, `pyproject.toml`, `uv.lock` | Implemented (Phase 1) |
| Configuration (`config.py`, `.env` support) | Implemented (Phase 1) |
| Pydantic schemas (`schemas.py`) | Implemented (Phase 1) |
| Exceptions, logging | Implemented (Phase 1) |
| CLI: `--help`, `--version`, `doctor` | Implemented (Phase 1) |
| Unit and integration tests | Implemented (Phases 1-2) |
| LLM provider factory (Groq / Gemini) | Implemented (Phase 2) |
| Ticket Triage agent (structured output) | Implemented (Phase 2) |
| LangGraph state + graph (`START -> triage -> END`) | Implemented (Phase 2) |
| CLI: `triage` command (requires `--confirm-api-call`) | Implemented (Phase 2) |
| Knowledge base: 10 fictional policy documents | Implemented (Phase 3A) |
| Document loading/validation, chunking | Implemented (Phase 3A) |
| Local Hugging Face embeddings integration (BGE-small) | Implemented (Phase 3A) |
| Persistent ChromaDB index + CLI `kb build` / `kb status` | Implemented (Phase 3A) |
| Persistent index loading + validation, query-time retrieval service | Implemented (Phase 3B) |
| Category filtering, `RetrievedChunk` conversion, score handling | Implemented (Phase 3B) |
| Retrieval metrics + 31-query sanity dataset, CLI `kb query` / `kb sanity` | Implemented (Phase 3B) |
| LangChain tool `search_knowledge_base` (unfiltered full-KB search, JSON results) | Implemented (Phase 3C) |
| Retrieval agent (Agent 2): forced LLM tool call | Implemented (Phase 3C) |
| LangGraph: `triage -> retrieval_agent -> ToolNode -> capture`; CLI `retrieve` | Implemented (Phase 3C) |
| Drafting agent (Agent 3): evidence-grounded `DraftResponse` with validated source ids | Implemented (Phase 4A) |
| LangGraph: conditional edge after retrieval -> `drafting_agent`; CLI `support` | Implemented (Phase 4A) |
| Verification agent (Agent 4): `VerificationResult`, review-required routing; `support` shows it | Implemented (Phase 4B; evidence-traceable findings in 4B.1) |
| Human-in-the-loop approval (`interrupt` / resume, in-memory checkpointer; `support --review`) | Implemented (Phase 4C) |
| SQLite checkpointing: a pending review survives closing the terminal (`resume-review`, `review-status`) | Implemented (Phase 4D) |
| Triage evaluation dataset (200 test + 40 dev tickets), classification metrics, blind-review tool | Implemented (Phase 5A). The labels are **AI-reviewed, not human-validated**; the preliminary baseline is described under Phase 5B.1 |
| Independent human validation workflow (blind export, import, disagreement report, adjudication, validated dataset, freeze safeguards) | Implemented (Phase 5A.2) as infrastructure. **No human annotation has been performed; nothing is human-validated** |
| Retrieval evaluation framework (ticket-level, local, no API) | Implemented (Phase 5B.2): `eval retrieval`; judgments are AI-assisted or hand-written, **not human-validated**. See `docs/evaluation/retrieval_evaluation.md` |
| Retrieval agent evaluation (query construction, tool call) | Implemented (Phase 5B.3): `eval retrieval-agent`; needs a confirmed live run (one LLM request per ticket), **not yet run** |
| Evaluation runs (triage accuracy, verification, end to end) | Triage baseline completed across four sessions (Phase 5B.1, preliminary); verification and end-to-end evaluations planned (Phase 5B.4 and later). Results so far are **preliminary, on AI-annotated labels, and not verified** |
| FastAPI backend (`/health`, `/tickets`, `/reviews/...`, `/docs`) | Implemented (Phase 6); 50 offline tests. The live LLM path through the API has **not been run** |
| Streamlit dashboard (6 pages, 7-sample library, human review) | Implemented (Phase 6); 40 offline tests plus one headless-browser check on seeded scratch data. Not run against a live model |
| `Dockerfile`, `docker-compose.yml` | Built and run on Docker Desktop (Phase 6D, linux/amd64): image build, knowledge-base build into a volume, API and dashboard health, dashboard-to-API connection and restart persistence are verified, and **one live ticket** ran through the container (triage, retrieval, draft, verification, human review, approval; one smoke test, not an evaluation) |

All four agents exist, but the complete product does not: a human can approve or reject a flagged
draft, even from a new terminal (the pause is checkpointed in SQLite), and nothing is sent to customers. Verification only reports; it
never rewrites or sends a draft.
The automated tests use fake chat models (for Agent 2 they emit genuine LangChain `AIMessage` tool
calls that run through the real `ToolNode`).

**Live validation so far** is limited to a few manual runs against Groq `openai/gpt-oss-120b`.
Gemini has been tried live twice and never completed a ticket (both attempts returned HTTP 503 on
the first request). The API and dashboard live runs are in [Live end-to-end test](#live-end-to-end-test).

- Phase 4A: one run of Agents 1-3 (triage, retrieval, drafting).
- Agent 4 (verification) has since run live: a Phase 4B run, two Phase 4C runs and one Phase 4D run.
  The three later runs ended `VERIFIED`, so no review pause occurred in them.
- **Durable human review, controlled test (2026-12-20).** Because the real drafting agent had not yet
  produced a draft that the verifier sent to review, one deliberately incomplete, labelled *synthetic*
  draft was injected at the drafting boundary. Triage, retrieval and the verifier were real. The
  verifier returned `REVIEW_REQUIRED` (2 of 3 reported findings passed evidence validation), the
  pending review was saved to SQLite and the process exited. A **separate** process restored it, a
  person typed `reject`, the decision was stored, a second resume was refused, and the resume process
  logged no agent activity (no LLM call). The production checkpoint database was not used.
  A reproducible version is in [examples/durable_hitl_demo/](examples/durable_hitl_demo/).

These were single runs showing that the pieces work together. They are **not an evaluation**: they say
nothing about accuracy or reliability. In this controlled test only the *reject* path was exercised
live, with a synthetic draft, on one Windows machine with a local SQLite file. Later live runs through
the API and dashboard, with real drafts, are in [Live human review](#live-human-review-rejection-and-restart-persistence).

## Prerequisites

- Windows PowerShell (commands below), or any shell with uv available.
- [uv](https://docs.astral.sh/uv/getting-started/installation/). uv is the only tool used for
  Python, virtual environments and dependencies. Do not use `pip`, `venv`, `virtualenv` or `conda`.

### Install uv

```powershell
winget install --id=astral-sh.uv -e
# or
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

uv --version
```

### Install Python 3.11

```powershell
uv python find 3.11        # is it already available?
uv python install 3.11     # only if the line above found nothing
```

## Setup

Run from the project root:

```powershell
# Create the virtual environment (.venv) with Python 3.11 (skip if .venv already exists)
uv venv --python 3.11

# Resolve dependencies and write/refresh uv.lock
uv lock

# Install core + development dependencies (no optional extras)
uv sync --group dev
```

Activating the environment is optional - every command below uses `uv run`. If you want to
activate it anyway: `.venv\Scripts\Activate.ps1`.

### Configure `.env`

```powershell
Copy-Item .env.example .env
```

Then edit `.env`. API keys are **not** needed for Phase 1, development mode, the CLI or the
tests. When `APP_ENV=production`, the API key for the selected `LLM_PROVIDER` is required
(`GROQ_API_KEY` for `groq`, `GOOGLE_API_KEY` for `gemini`). `.env` is git-ignored; never commit it.

Embedding settings (`EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, `EMBEDDING_DEVICE`) are independent of
the LLM provider. Phase 1 only records them; no embedding model is downloaded.

## Usage

```powershell
uv run customer-support --help
uv run customer-support --version
uv run customer-support doctor      # local checks only: no network, no models, no API keys needed
uv run python -m customer_support --help
```

`doctor` exits with a non-zero status if a required check fails (unsupported Python, invalid
configuration, a missing or non-writable data directory).

## Phase 2: LLM providers and ticket triage

### Install the Phase 2 dependencies

```powershell
uv sync --group dev --extra workflow --extra groq --extra gemini
```

This installs LangGraph/LangChain and both provider integrations. It does **not** install
LlamaIndex, ChromaDB or any embedding package. (Install only the provider you use, if you prefer:
drop `--extra gemini` or `--extra groq`.)

### Configure a provider

The provider is chosen purely by configuration; the triage agent is provider-independent.
Model names are deliberately **not** hard-coded - set a model your account supports.

| Variable | Used when | Notes |
|---|---|---|
| `LLM_PROVIDER` | always | `groq` (default) or `gemini` |
| `GROQ_API_KEY`, `GROQ_MODEL` | `LLM_PROVIDER=groq` | Groq console key and model id |
| `GOOGLE_API_KEY`, `GEMINI_MODEL` | `LLM_PROVIDER=gemini` | Gemini key (`GOOGLE_API_KEY` is canonical) and model id |

```powershell
# .env  (copy from .env.example first: Copy-Item .env.example .env)
LLM_PROVIDER=groq
GROQ_API_KEY=<your key>
GROQ_MODEL=<a Groq model id that supports structured output>
```

**Switch providers** by changing `LLM_PROVIDER` (and having that provider's key and model set):

```powershell
# one-off, current PowerShell session
$env:LLM_PROVIDER = "gemini"
```

There is no silent fallback: if the selected provider's key or model is missing the command
fails with a clear message. Triage uses LangChain structured output, so choose a model that
supports it; an unsupported model produces a clear error rather than a guessed result.

### Run the triage command

`triage` sends **one request** to the configured provider, so it refuses to run unless you pass
`--confirm-api-call`. Without the flag nothing is initialized or sent.

```powershell
uv run customer-support triage `
  --ticket-id T-1001 --thread-id th-1001 `
  --message "I was charged twice for order 8841 and need the extra payment returned." `
  --confirm-api-call
```

Illustrative output (actual values depend on the model; confidence is a model-reported
heuristic, not a calibrated probability):

```text
+------------------- Triage result - ticket T-1001 --------------------+
| Category      PAYMENT                                               |
| Intent        report_duplicate_charge                               |
| Confidence    0.92 (model-reported heuristic)                       |
| Human review  not flagged                                           |
| Rationale     Customer reports a duplicate charge on one order.     |
+---------------------------------------------------------------------+
```

`UNKNOWN` classifications are always flagged for human review. Errors (missing configuration,
provider failure, invalid model output) exit with status 1 and never print a fabricated result.
Ticket text is never logged.

## Phase 3A: knowledge base and local vector index

Phase 3A prepares the knowledge for the future retrieval agent. **Nothing in this phase answers
queries**: there is no retrieval service, retrieval tool or retrieval agent yet, and the triage
graph is unchanged. No LLM is used and no Groq/Gemini key is needed.

```text
data/knowledge_base/*.md -> loader (validate + metadata) -> chunker (SentenceSplitter)
   -> local BGE-small embeddings (Hugging Face) -> ChromaDB collection `customer_support_kb`
      (persisted under data/vector_db/)
```

### Install the Phase 3A dependencies

```powershell
uv sync --group dev --extra workflow --extra retrieval --extra embeddings --extra groq --extra gemini
```

This adds LlamaIndex, ChromaDB, sentence-transformers (and therefore PyTorch - a large install)
and the Hugging Face LlamaIndex integration. The embedding **model weights are not downloaded
by installing**.

### Knowledge-base documents

Ten Markdown policies for a **fictional** company (Lumora Marketplace) live in
`data/knowledge_base/`: `account_access`, `payment_policy`, `duplicate_charges`,
`refund_policy`, `delivery_policy`, `shipping_address`, `cancellation_policy`, `invoice_policy`,
`newsletter_policy` and `feedback_policy`. They share consistent facts (time windows, fees,
escalation tiers) and each has eligibility rules, exceptions and escalation instructions.

Every file starts with front matter that the loader validates:

```text
---
policy_id: PAY-001            # unique; becomes the document id
title: Payment Methods and Charging Policy
category: PAYMENT             # a triage category (not UNKNOWN)
related_categories: REFUND    # optional, comma-separated triage categories
version: "2.0"
last_updated: 2026-11-02      # ISO date
---
```

Loading is all-or-nothing: an empty file, missing/unknown front-matter field, invalid category,
duplicate `policy_id`, unreadable file or non-`.md` file stops the build with one message listing
every problem. Each chunk keeps `policy_id`, `title`, `category`, `related_categories`,
`version`, `last_updated`, `source_file` (relative path), `content_sha256`, plus `chunk_id`
(`PAY-001::chunk-003`, stable), `chunk_index` and `chunk_count`. Only the title and category are
added to the text that gets embedded.

### Chunking

LlamaIndex `SentenceSplitter`, **400 tokens with 50 overlap** (`CHUNK_SIZE`, `CHUNK_OVERLAP`).
This is an **initial baseline, not a tuned or optimal setting**; revisit it after retrieval
evaluation. Whitespace-only chunks and exact duplicate chunks within a document are dropped.

### Embeddings (local, Hugging Face)

`BAAI/bge-small-en-v1.5` (384 dimensions) runs locally on CPU through LlamaIndex's
`HuggingFaceEmbedding`, configured by `EMBEDDING_MODEL`, `EMBEDDING_DEVICE`,
`EMBEDDING_BATCH_SIZE` and `MODEL_CACHE_DIR` (default `data/models`). It is independent of
`LLM_PROVIDER`, never falls back to another provider, and does not change LlamaIndex's global
settings. After loading, a smoke test checks the vector size is 384. BGE models embed *queries*
with the prefix `Represent this sentence for searching relevant passages: ` and documents
without it; the prefix is configured on the model, so future retrieval will use the same model
object/configuration as indexing. Similarity scores are not probabilities.

**Download behaviour:** the model is downloaded (about 130 MB, one time, internet needed) only
when you run `kb build` and the model is not already in `MODEL_CACHE_DIR`. `--help`, `--version`,
`doctor`, `kb status` and all tests never load or download it. To reuse weights you already have
in the standard Hugging Face cache, point `MODEL_CACHE_DIR` at that cache's `hub` folder.

### ChromaDB persistence and commands

The index lives in a local persistent ChromaDB at `VECTOR_DB_DIR` (`data/vector_db/`), in the
collection `customer_support_kb` (`CHROMA_COLLECTION_NAME`), cosine distance, telemetry disabled.
The collection records the embedding model, dimension, chunk settings and a fingerprint of the
documents.

```powershell
uv run customer-support kb status           # no model load; shows collection, path, chunk count
uv run customer-support kb build            # first run: indexes; later runs: leaves a populated index alone
uv run customer-support kb build --rebuild  # replaces the customer_support_kb collection
```

- **Duplicate protection:** `kb build` on a populated collection changes nothing (and does not
  load the model). It warns if the documents or chunk settings changed since the index was built,
  and refuses if the configured embedding model differs from the one used for the index.
- **`--rebuild`** replaces **only** the `customer_support_kb` collection. All embeddings are
  computed before the old collection is removed, so an embedding failure keeps the old index. It
  never deletes the data directory, other collections, SQLite files or any other file.
- If writing fails midway, the incomplete collection is removed rather than reported as success.
- If the vector database is corrupted, the error tells you to back up and remove its folder
  yourself; the tool never deletes it.

## Phase 3B: query-time retrieval and retrieval evaluation

Phase 3B lets you search the index built in Phase 3A. It is a **service and two CLI commands
only**: there is no LangChain retrieval tool, no retrieval agent, no LLM tool calling and no
change to the LangGraph graph. No LLM (Groq/Gemini) is used; embeddings are local.

```text
query -> validate -> BGE-small query embedding (local, cached model, CPU)
      -> LlamaIndex retriever over the persisted Chroma collection (optional category filter)
      -> RetrievedChunk list, best first
```

### Persistent index loading

`open_index` (in `knowledge/indexer.py`) reopens the existing `customer_support_kb` collection
with a fresh Chroma client and checks it before returning a retriever-ready `VectorStoreIndex`:

- the database and collection exist and hold chunks, otherwise `KnowledgeBaseError` telling you to
  run `uv run customer-support kb build`. Retrieval **never** creates a database or collection and
  never rebuilds anything;
- the stored embedding model equals the configured one, otherwise the mismatch is reported and
  you must `kb build --rebuild` yourself (models are never switched silently);
- the stored vector dimension equals the model's real output size;
- the document fingerprint and chunk settings recorded at build time still match the current
  files; a mismatch is only a **warning** (shown by `kb sanity`), because the stored index is
  still self-consistent.

Stored vectors are not re-embedded. Only the *query* is embedded, with the same local model.
The model applies the BGE query instruction itself, exactly once; passages were embedded
without it. Use it from Python:

```python
from customer_support.knowledge.retriever import KnowledgeRetriever

chunks = KnowledgeRetriever().retrieve("My payment was deducted twice", category="PAYMENT", top_k=5)
```

### Top-K and category filtering

- `top_k`: integer from 1 to 20 (default 5). `query` must be non-blank and at most 2000 characters.
- `category`: one of the triage categories. It filters on each chunk's **primary** `category`
  field (the field stored by the indexer; `related_categories` is not used), deterministically
  and without an LLM. A missing category or `UNKNOWN` means **no filter**. A valid category with
  no matching chunk returns an **empty list** - there is no fallback to unfiltered search. For
  example `ORDER` currently matches nothing, because no policy has `ORDER` as its primary
  category (CNL-001 and DEL-001 only list it as related).

### `RetrievedChunk` and score semantics

| Field | Content |
|---|---|
| `chunk_id` | stable id such as `PAY-002::chunk-001` |
| `text` | the stored chunk text |
| `source` | policy file name, e.g. `duplicate_charges.md` |
| `relevance_score` | the backend score, see below |
| `metadata` | `policy_id`, `title`, `category`, `related_categories`, `version`, `last_updated`, `chunk_index`, `chunk_count`, `rank` (1 = best), `score_type`, `backend_score`, `cosine_distance`, `cosine_similarity` |

The collection stores **cosine distance** `d` (0 = identical direction). The installed LlamaIndex
Chroma adapter returns `exp(-d)` as its score, which is what `relevance_score` holds
(`score_type = "exp(-cosine_distance)"`). So the score is **higher = more similar**, lies in about
0.135-1.0, keeps Chroma's ranking order, and is **not** cosine similarity and **not** a
probability or confidence: 0.76 does not mean 76% likely to be right. Use it only to compare
chunks within one query with one model; do not set thresholds on it without evaluation. For
convenience each chunk carries the exact inverse in metadata: `cosine_distance = -ln(score)` and
`cosine_similarity = 1 - cosine_distance` (a test checks both against Chroma's raw distances).
Floating-point noise slightly above 1.0 is clamped to 1.0; the raw value stays in `backend_score`.
No schema change was needed.

### Query command

```powershell
uv run customer-support kb query --query "My payment was deducted twice" --category PAYMENT --top-k 5
uv run customer-support kb query -q "where is my parcel" -k 3
```

It loads the cached embedding model locally (no download is expected once the model is cached;
set `$env:HF_HUB_OFFLINE = "1"` to guarantee there is no network access), reads the index, and
prints the query, the filter, then for each result its rank, chunk id, source file, policy id,
category, score (with the cosine similarity) and text. It never writes to the index.

### Retrieval sanity evaluation

`data/evaluation/retrieval_sanity.jsonl` holds 31 hand-written queries (fields `query_id`,
`query`, optional `category`, `expected_relevant_policy_ids`, `query_type`) covering direct
questions, paraphrases, short complaints, multi-policy questions, ambiguous ones, similar
categories and policy-specific questions; every policy is a target of at least one query.

```powershell
uv run customer-support kb sanity --top-k 5                 # unfiltered retrieval
uv run customer-support kb sanity --top-k 5 --use-category  # apply each record's category filter
uv run customer-support kb sanity --top-k 5 --details       # per-query table
```

Each run validates the dataset (unknown policy ids, bad JSON and duplicate ids are errors), runs
every query, prints aggregate metrics and saves
`data/evaluation/results/sanity_<UTC timestamp>-<id>.json` (a new file per run, never
overwritten; `--no-save` skips it). **The command is never run by tests, `doctor` or startup.**

**Metrics** (policy level; several chunks of one policy count once, at its best rank; K is the
requested `--top-k`):

| Metric | Definition |
|---|---|
| Precision@K | relevant policies in the top K / **K** (K even if fewer policies were returned) |
| Recall@K | relevant policies in the top K / number of expected policies |
| MRR | mean of 1 / rank of the first relevant policy (0 if none in the top K) |
| Hit Rate@K | queries with at least one relevant policy in the top K / queries |
| NDCG@K | binary relevance; DCG = sum 1/log2(rank+1), divided by the ideal DCG |

Because K *chunks* usually cover fewer than K distinct *policies*, Precision@K cannot reach 1.0
for queries with one or two expected policies; compare it only between runs with the same K.
Reported values are whatever a run measures; there are no targets.

**Limitations:** 31 queries written by one person, labelled at policy level, over a 22-chunk
index of 10 fictional documents, with soft labels for the ambiguous queries. It is a development
smoke check for catching retrieval regressions, not a benchmark and not evidence of production
quality. The final benchmark is a later phase.

### Troubleshooting

| Message | Meaning / fix |
|---|---|
| `Collection 'customer_support_kb' is missing or empty` | Build first: `uv run customer-support kb build` |
| `index was built with embedding model ... but ... is configured` | `EMBEDDING_MODEL` changed; restore it or `kb build --rebuild` |
| `stores N-dimensional vectors but the embedding model produces M` | Wrong model for this index; same remedy |
| `Could not load embedding model` | Model not in `MODEL_CACHE_DIR` (needs one online `kb build`/query), or wrong path/name |
| `Knowledge-base files changed since the index was built` (warning) | Documents edited after the build; results come from the old index until `kb build --rebuild` |
| `Chunk ... is missing metadata` | Index built by something other than `kb build`; rebuild it |
| `The vector search failed` | Chroma problem; check `kb status`, then rebuild if it is corrupted |

Note: opening a Chroma database (even `kb status`) makes Chroma rewrite its internal files, so
file hashes and timestamps change on every open although the stored data does not.

## Phase 3C: Agent 2 - knowledge retrieval through an LLM tool call

```text
START -> triage -> retrieval_agent --(tool_calls)--> tools (ToolNode) -> retrieval_capture -> END
              \________ error ________/        \__ no tool call / error __/
```

**What Agent 2 does.** It receives the ticket and the triage result, writes a targeted search query
and asks the configured chat model (Groq or Gemini, via the same `create_chat_model` as triage) to
call the tool `search_knowledge_base`. It does not draft a reply, summarize policy or answer the
customer. The graph's real LangGraph `ToolNode` then executes the tool, which calls the existing
`KnowledgeRetriever`.

**The tool.** `search_knowledge_base(query: str, top_k: int = 5)` - these are the only arguments the
model can set (`top_k` is 1-20). It returns a JSON string with `status`, `query`, `count`,
`score_type` and `results`; each result has `rank`, `chunk_id`, `text`, `source`,
`relevance_score`, `policy_id`, `category` and `metadata`. Zero results is a normal successful
answer (`count: 0`); a failure (missing index, invalid arguments, backend error) is a tool error
(`ToolMessage.status == "error"`), so the two cannot be confused.

**Forced tool calling.** The agent uses `chat_model.bind_tools([tool], tool_choice="search_knowledge_base")`.
The installed `langchain-groq` and `langchain-google-genai` both translate a bare tool name into
their native "must call this function" mode, so one code path serves both providers. Success
requires a real `AIMessage` with exactly one tool call that has the expected name, a non-empty id
and valid arguments. Anything else (no call, several calls, wrong tool, bad arguments) is a clear
`ModelError`; nothing is fabricated and there is no fallback to another provider.

**State.** `SupportState` gains `retrieval_messages` (the AIMessage and the ToolMessage, merged with
`add_messages`; the ToolNode is configured with `messages_key="retrieval_messages"`),
`retrieval_query`, `retrieved_context` (validated `RetrievedChunk` list), `retrieval_status`,
`tool_call_count` (counted from ToolMessages that actually exist) and `workflow_error`.
`retrieval_status` is one of `SUCCESS`, `NO_RESULTS` (search worked, nothing found - not an error)
or `FAILED`. The capture node checks that the ToolMessage's `tool_call_id` matches the AIMessage's
tool call, parses the JSON and validates every chunk; a malformed result fails the workflow instead
of being dropped.

**Why the search is unfiltered by default.** The preliminary development baseline (31 queries, K=5,
not a final benchmark) showed that filtering by the triage category lowered recall and NDCG:

| Mode | P@5 | R@5 | MRR | Hit@5 | NDCG@5 |
|---|---|---|---|---|---|
| Unfiltered (full KB) | 0.245 | 0.962 | 0.968 | 1.000 | 0.937 |
| Primary-category filter | 0.206 | 0.866 | 0.984 | 1.000 | 0.884 |

So the tool always calls `retrieve(query, category=None, top_k)`. The triage category and intent
only help the LLM word a better query. Category filtering remains available through
`KnowledgeRetriever` and `kb query --category`.

### Run it (makes real LLM calls)

```powershell
uv sync --group dev --extra workflow --extra retrieval --extra embeddings --extra groq --extra gemini

# Groq:    LLM_PROVIDER=groq    + GROQ_API_KEY
# Gemini:  LLM_PROVIDER=gemini  + GOOGLE_API_KEY   (canonical name; not GEMINI_API_KEY)
uv run customer-support retrieve --ticket-id T-001 --thread-id th-001 `
  --message "I was charged twice for my order and want the extra charge refunded." `
  --confirm-api-call
```

A run makes about **two** LLM requests (triage, then tool-call selection) and sends the ticket text
to your configured provider twice. Without `--confirm-api-call` the command refuses before it builds
a model or graph. The output shows the ticket id, triage category and intent, the retrieval query,
provider, tool name, tool invocation count, retrieval status, chunk count, source files, policy ids,
relevance scores and the evidence text. The knowledge base index must exist first (`kb build`).

### Error handling and troubleshooting

| Message | Meaning / fix |
|---|---|
| `The model did not request the knowledge-base search tool` | The model answered in text. Try another model for the provider |
| `The model requested N tool calls; exactly one search is allowed` | Rejected on purpose (no unbounded tool use) |
| `does not support tool calling` | Choose a model that supports tool calling (`GROQ_MODEL` / `GEMINI_MODEL`) |
| `RetrievalError: ... has not been built` | Run `uv run customer-support kb build` |
| `Retrieved result #N is malformed` | The tool output failed validation; nothing was partly accepted |
| `ConfigurationError ... GOOGLE_API_KEY` | Gemini needs `GOOGLE_API_KEY`; set it or switch `LLM_PROVIDER` |

## Phase 4A: Agent 3 - evidence-grounded response drafting

```text
START -> triage -> retrieval_agent -> tools (ToolNode) -> retrieval_capture
                                                              |
                  SUCCESS with chunks --> drafting_agent --> END
                  NO_RESULTS ----------------------------> END   (draft_status NO_EVIDENCE)
                  FAILED --------------------------------> END   (draft_status FAILED, workflow_error kept)
```

**What Agent 3 does.** It receives the ticket, the triage result and the `RetrievedChunk` list that
Agent 2 stored in graph state, and writes the customer-facing reply. It never retrieves anything: it
does not open ChromaDB or call `KnowledgeRetriever`, so it can only use the evidence in state.

**Grounded generation.** The prompt requires every company-specific statement (policies, timelines,
fees, steps) to be supported by the supplied evidence; forbids invented numbers, dates, guarantees
and exceptions; forbids promising or claiming refunds, reversals or other actions; says the agent
cannot see accounts or transactions; and tells it to ask the customer for missing information rather
than assume it. A prompt cannot guarantee this, so Phase 4B adds a verification agent that checks
drafts; it is itself model-assisted, so a person should still read drafts before they are sent.

**Structured output.** The model fills a small schema (`response`, `source_ids`) through LangChain
`with_structured_output`. The application then builds the existing `DraftResponse`:

- `source_ids` must be a non-empty list of `chunk_id` values that were actually supplied. Any id that
  was not retrieved (a fabricated or stale id) fails the whole draft with a `ModelError`.
- `generation_metadata` is added by the application, never by the model: `provider`, configured
  `model`, UTC `generated_at`, `evidence_chunks_supplied` and `token_usage` (only when the provider
  reports it, otherwise `null`).
- An empty or over-long reply, malformed output or a provider error is a `ModelError`; no draft is
  ever produced from a failed generation.

**Retrieval outcomes.**

| `retrieval_status` | Drafting LLM called? | `draft_status` | `draft_response` | Result |
|---|---|---|---|---|
| `SUCCESS` (with chunks) | yes (1 request) | `GENERATED` | set | draft shown |
| `NO_RESULTS` (search worked, nothing found) | **no** | `NO_EVIDENCE` | absent | CLI says drafting was skipped; escalate to a human |
| `FAILED` (or triage/agent failure) | **no** | `FAILED` | absent | `workflow_error` preserved, CLI exits 1 |

A drafting failure also gives `draft_status = FAILED` with the retrieved evidence kept in state.

### Run it (makes real LLM calls)

```powershell
uv sync --group dev --extra workflow --extra retrieval --extra embeddings --extra groq --extra gemini

# Groq:    LLM_PROVIDER=groq    + GROQ_API_KEY
# Gemini:  LLM_PROVIDER=gemini  + GOOGLE_API_KEY   (canonical name; not GEMINI_API_KEY)
uv run customer-support support --ticket-id T-3001 --thread-id th-3001 `
  --message "My payment was deducted twice, but my order is still pending." `
  --confirm-api-call
```

As of Phase 4B this command also verifies the draft, so a full run makes **four** LLM requests
(triage, retrieval tool-call selection, drafting, verification); with no evidence it makes two. The
knowledge-base search itself is local. The ticket text goes to your provider in each request.
Without `--confirm-api-call` the command refuses before building any model or graph. `retrieve` is
unchanged (still two requests, no drafting). The output shows ticket id, triage category and intent,
retrieval query, tool invocation count, retrieval status, retrieved chunk ids, draft status, draft
source ids, the verification outcome (see Phase 4B below), the LLM provider and the drafted reply.

Troubleshooting: `cited N source id(s) that were not in the retrieved evidence` and
`cited no evidence` mean the model broke the grounding contract (nothing is saved; run again or try
another model); `does not match the draft schema` means the provider returned unusable structured
output.

Tests for this phase use deterministic fake chat models only:

```powershell
uv run pytest tests/unit/test_drafting_agent.py tests/unit/test_drafting_graph.py tests/integration/test_drafting_workflow.py -v
```

## Phase 4B: Agent 4 - response verification

```text
... -> retrieval_capture -> SUCCESS -> drafting_agent -> verification_agent -> END
                            NO_RESULTS -> END (NO_EVIDENCE)         VERIFIED         (review not needed)
                            FAILED     -> END (error kept)          REVIEW_REQUIRED  (needs a human check)
                                                                    FAILED           (verifier error)
```

**What Agent 4 does.** It receives the ticket, the triage result, **all** retrieved chunks and the
draft, and judges whether each company-specific claim in the draft is established by that
evidence. It does not retrieve anything, does not rewrite the draft and does not approve or send
it. It runs only when a draft exists: `NO_RESULTS`, a failed retrieval or a failed draft skip it.

**Output.** The model fills a small schema: `verdict` (`SUPPORTED` / `NEEDS_REVIEW`), a list of
evidence-backed `findings` (see Phase 4B.1 below) and `completeness_notes`. The application turns
that into the existing `VerificationResult`:

| `VerificationResult` field | Filled from |
|---|---|
| `unsupported_claims` | descriptions of accepted unsupported-claim findings, plus numbers the deterministic check flags |
| `issues` | `Contradiction: ...`, `Missing qualification: ...`, `Evidence validation failed ...` for a rejected finding, or a note that the draft cites a source that is not in the evidence |
| `missing_information` | completeness notes (accurate but incomplete; does **not** fail the draft) |
| `passed` / `review_required` | decided by the application, never taken from the model |
| `findings` (Phase 4B.1, optional) | the accepted, evidence-backed findings (typed `VerificationFinding`); the string lists above are derived from them |
| `verification_metadata` (optional) | provider and model from configuration, UTC time, evidence count, draft source ids, model verdict, deterministic flag count, finding counts (reported / accepted / rejected / duplicates / truncated / non-blocking) and rejection reason codes, provider-reported token usage |

**Decision rules.** Any unsupported claim, contradiction, missing qualification or draft/evidence
mismatch gives `passed=false, review_required=true`. A `NEEDS_REVIEW` verdict with no stated reason
also requires review: the verifier never approves by default. `passed=true` needs a `SUPPORTED`
verdict and no findings. A deterministic check also flags any number in the reply (digits, or a
spelled-out number before a time unit such as "three business days") that appears in neither the
retrieved evidence nor the ticket, so a lenient model cannot pass an invented timeline.

**Failure behaviour.** If verification itself fails (provider error, malformed output), the state
gets `verification_status=FAILED` and a `workflow_error`; there is no `verification_result` and the
draft is **never** reported as verified. The draft and evidence stay in state. `run_verified_workflow`
raises, and `support` exits 1 without showing the reply.

**State.** `SupportState` adds `verification_result` and `verification_status`
(`VERIFIED`, `REVIEW_REQUIRED`, `FAILED`). They are absent when verification did not run.

**`support` output.** Adds the verification status, whether review is required and the number of
unsupported claims / issues / completeness notes. For `REVIEW_REQUIRED` it prints a warning and the
findings above the draft. It always notes that verification is model-assisted.

### Phase 4B.1: evidence traceability and conditional policies

Phase 4B.1 hardens the same agent (no new agent, no new dependency, no retrieval change).

**Findings carry provenance.** Every finding the model reports must have a category
(`unsupported_claim`, `contradiction`, `missing_qualification`), a description, one to five
evidence references (`chunk_id` + an exact `quote`) and a short explanation. For an unsupported
claim the quote is the nearest related passage, so a reader can see what the evidence says.

**The application validates every reference** (`agents/verification_evidence.py`), deterministically:

- the `chunk_id` must be one of the chunks supplied to the verifier;
- the quote must be an exact substring of **that** chunk. Only a small, documented normalization is
  applied to both sides: Unicode NFC, curly quotes to ASCII, removal of markdown `*` and backticks
  (chunks contain `**$200**`), and whitespace collapsing. Case, punctuation and wording are
  untouched; there is **no fuzzy matching**, so a paraphrase, an ellipsis or a changed number is
  rejected;
- quotes must be 12-400 characters; a finding may cite at most five references; every reference is
  checked, and one bad reference rejects the whole finding;
- a quote that exists only in a *different* chunk is rejected as such. The application never
  re-points a finding to another chunk.

**Effect on the outcome.** A rejected finding is never silently accepted or dropped: it becomes a
visible `Evidence validation failed for a <category> finding (<reason>); finding not accepted: ...`
issue, so the result is `REVIEW_REQUIRED` and can never be `VERIFIED`, even if the model said
`SUPPORTED`. This is a normal review outcome, not a workflow failure; `FAILED` is still reserved for
provider errors and malformed output. Duplicate findings (same category and description) are merged,
and at most 10 findings are processed (the excess is reported as an issue).

**Traceability, not truth.** Validation proves that a finding points at text that really exists in
the cited chunk. It does not prove the finding is correct, relevant or complete: a real quotation can
still be misread by the model. Confirming that is the model's job and a human's.

**Conditional policies (prompt guidance).** The verifier prompt now says to state a rule exactly as
the evidence does ("requires supervisor review" is not "not eligible"; do not invent what a day limit
is measured from; a threshold such as "above $200" applies only above it, and an unknown amount is
not a violation; an exception such as a bank dispute matters only if the ticket establishes it). For
each missing qualification the model also states `applicability` (`established` / `conditional`) and
`customer_facing_material`. The application then decides: unsupported claims and contradictions
always require review; a missing qualification requires review unless it is **conditional and not
customer-facing material**, in which case it is kept as a visible note
(`Conditional policy not stated: ...` in `missing_information` and a `blocking=false` finding) and
does not fail the reply by itself. A genuine policy requirement is therefore not discarded, only not
treated as a customer-facing failure. Those two flags are asserted by the model; the application
cannot check them.

### Limits (please read)

- Verification is model-assisted and **not a guarantee** of factual correctness; a verifier can miss
  a problem or raise a false alarm.
- The number check tests presence, not meaning: a number that appears anywhere in the retrieved
  evidence (for example "48 hours" from a cancellation chunk) is not flagged even if it is the wrong
  policy for the claim. It only catches numbers found nowhere in the evidence or ticket.
- Verification judges only against the retrieved chunks, so it cannot detect a missing policy that
  retrieval failed to fetch.
- A reply with only completeness gaps passes; a person may still want a fuller answer.
- Quote validation is traceability only (see Phase 4B.1). Requiring a quote for an unsupported claim
  means a claim with no related passage in the evidence cannot yield a valid finding: it is rejected
  and shown as an evidence-validation failure, which still requires review.
- Whether a real model classifies a rule as conditional vs established is prompt-level behaviour. It
  is covered offline by scripted fakes and has only been observed in a few manual live runs; it has
  not been evaluated systematically.
- Not implemented here: rewriting a rejected draft. (Durable checkpointing arrived in Phase 4D; the
  agent has run live in a few manual Groq runs since, which are not an evaluation - see
  *Current implementation status*.)

Tests (all offline, fake chat models):

```powershell
uv run pytest tests/unit/test_verification_agent.py tests/unit/test_verification_evidence.py tests/unit/test_verification_findings.py tests/unit/test_verification_graph.py tests/integration/test_verification_workflow.py -v
```

## Phase 4C: human review (approve / reject)

```text
... -> drafting_agent -> verification_agent -> VERIFIED ------------------------> END
                                          \-> REVIEW_REQUIRED -> human_review (interrupt) -> END
                                                                  approve -> approval_status APPROVED
                                                                  reject  -> approval_status REJECTED
```

Human review is **workflow control, not a fifth agent**: the `human_review` node calls no model.
It exists only in graphs built with `human_review=True` (`build_reviewed_graph`); the Phase 4B
graph and `support` without `--review` are unchanged.

**How it pauses.** After verification, a router sends the run to `human_review` only when
`verification_status` is `REVIEW_REQUIRED` and the result says `review_required`. (That includes a
finding rejected by evidence validation: it cannot reach `VERIFIED`, so it cannot skip review. No new
confidence threshold was introduced; the existing verification result decides.) The node calls
LangGraph `interrupt()` with a `HumanReviewRequest`: draft, source ids, unsupported claims, issues,
completeness notes, the evidence-backed findings and the text of every chunk the draft or a finding
cites. Nothing is approved while the run is paused.

**How it resumes.** `resume_reviewed_workflow(graph, thread_id, decision)` validates the decision,
checks that this thread really is waiting, then resumes with `Command(resume=...)`. Only the review
node runs again: triage, tool call, search, drafting and verification are not re-executed (tests
count the model and search calls).

**Decisions.** Only an explicit `approve` or `reject` is accepted (an `ApprovalDecision`, or a dict
with the same fields; optional `reviewer_note`). Missing, `None`, wrong type, unknown or differently
cased values, extra fields and `edit` (not available yet) are refused: the helper raises
`ReviewDecisionError` and the review stays pending; if someone resumes the graph directly with a bad
value, the node asks again (`HumanReviewRequest.error`) instead of continuing. Nothing is ever read as
approval by default, and a finished review cannot be decided a second time.

**State.** Adds `approval_decision` (the existing `ApprovalDecision`) and `approval_status`
(`APPROVED` / `REJECTED`). They are absent when no review was required (a verified draft is *not*
"human approved") and while a review is pending. `verification_status`, the draft and the findings
are never rewritten by a review. `APPROVED` only records the reviewer's decision.

**Threads.** The ticket's `thread_id` is the checkpoint key and is required to start, inspect and
resume (blank or missing ids are refused before any model call). Threads are independent; resuming
`th-B` cannot touch `th-A`; starting a thread that is already waiting is refused. The graph
builders default to an in-memory `InMemorySaver`; the CLI uses SQLite (Phase 4D, below).

**CLI.** `support ... --confirm-api-call --review` runs the workflow (still four provider calls). If
the draft needs review it shows the draft, the findings, their evidence quotes and the cited passages,
then asks you to type `approve` or `reject` (anything else is asked again, up to five times; closing
input records nothing and exits 1 - and, since Phase 4D, the review stays pending in SQLite). Without
`--review` the command behaves exactly as in Phase 4B.

### Limits (Phase 4C)

- **Durability:** with the default in-memory checkpointer the paused workflow lives only in the process.
  The CLI uses SQLite since Phase 4D (see below).
- **Nothing is sent.** There is no customer-messaging integration; `APPROVED` is a recorded decision.
- No editing of a draft, no reviewer identity or audit trail beyond the decision and note, no web UI.
- `Command(resume=None)` is rejected by LangGraph itself (an error, not an approval); an empty dict
  resume is ignored by LangGraph and leaves the review pending.
- Not exercised against a live model or provider (tests use fakes).

Tests (offline):

```powershell
uv run pytest tests/unit/test_human_review.py tests/integration/test_verification_workflow.py -v
```

## Phase 4D: durable reviews (SQLite checkpoints)

A paused review is now saved to a SQLite database, so you can close the terminal and decide it later,
from a new process, with the same thread id. Human review is still a workflow node, not an agent.

**Database.** `Settings.checkpoint_db_path`, default `data/checkpoints/workflow.sqlite3` (override
with `CHECKPOINT_DB_PATH`; relative paths are resolved against the project root). The parent
directory is created when a workflow starts. It uses the `checkpointing` extra
(`langgraph-checkpoint-sqlite`, already locked; install with `uv sync --group dev --extra workflow
--extra retrieval --extra embeddings --extra groq --extra gemini --extra checkpointing`). The
database holds ticket text, drafts and policy passages, so treat it as sensitive.

**Lifecycle.** `open_sqlite_checkpointer(path)` (`graph/checkpointing.py`) opens one connection for a
`with` block, wraps it in LangGraph's synchronous `SqliteSaver`, and always closes it. The CLI
is synchronous, so the async saver is not used. `check_same_thread=False` is needed because LangGraph
writes checkpoints from a worker thread; the saver serializes access with its own lock, and each
command uses one connection. Opening to resume or inspect never creates a database: a missing file is
reported. Invalid paths and files that are not SQLite databases give a clear error.

**Serialization safety.** The checkpoint serializer is
`JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_ALLOWED_TYPES)`: an explicit list of the 13
application classes that appear in the state (`TicketInput`, `TriageCategory`, `TriageResult`,
`RetrievedChunk`, `RetrievalStatus`, `DraftResponse`, `DraftStatus`, `FindingCategory`,
`VerificationResult`, `VerificationStatus`, `ApprovalDecision`, `ApprovalStatus`, `DecisionType`).
With an explicit list LangGraph blocks every other custom type instead of reviving it (verified:
a type outside the list is not restored and logs "Blocked deserialization"). The environment switch
`LANGGRAPH_STRICT_MSGPACK` is neither set nor needed, and pickle fallback stays off. This removed the
"Deserializing unregistered type ..." warnings. If a new custom type is added to the state it must be
added to the list; a test checks that every schema type in `SupportState` is listed, and others
check that a full pause/restart/resume cycle logs no unregistered-type or blocked-type messages.

**Commands.**

```powershell
# 1. start (four provider calls); a review-required draft pauses and is saved
uv run customer-support support --ticket-id T-4D-001 --thread-id th-4d-001 --message "..." --confirm-api-call --review
#    at the prompt you may decide now, or close the terminal: the review stays pending

# 2. later, in any terminal: list saved workflows, then decide the pending one (no LLM, no API key needed)
uv run customer-support review-status
uv run customer-support review-status --thread-id th-4d-001
uv run customer-support resume-review --thread-id th-4d-001
```

`resume-review` loads the checkpoint, shows the customer message, the draft, the findings with their
evidence quotes and the cited passages, asks for an explicit `approve` or `reject` (anything else is
asked again; closing input records nothing and exits 1) and finishes the workflow from the
`human_review` step. It runs on a graph whose agents are disabled, so it cannot create a chat model,
call a provider or run triage, retrieval, drafting or verification again (counters in the tests stay
at zero). The decision and final state are saved; a decided review cannot be decided again.
`review-status` shows each saved thread as `pending_review`, `approved`, `rejected`,
`completed_without_review`, `failed` or `not_found`.

**Thread ids.** The thread id is the key for every checkpoint: it identifies one workflow and keeps
workflows independent. Because state is now durable, a thread id can be used for one workflow only:
starting `support --review` on an id that is waiting for review, or was already used (decided,
verified, or failed), is refused before any model call - use a new `--thread-id` for each run.

### Limits (Phase 4D)

- Local single-user SQLite file. There is no locking between two terminals deciding the same thread
  at once, no encryption, retention or cleanup of old checkpoints, and no reviewer identity.
- A run interrupted by a crash *before* it reaches the review pause is not resumed by any command; the
  thread id is then marked used and a new one is needed.
- `review-status` and `resume-review` cannot see an in-memory (non-CLI) checkpointer.
- Restart/resume is tested offline with fake models, including a real second Python process for the
  CLI. It was also validated live **once** (controlled test, 2026-12-20; see *Current implementation
  status*): a separate process restored a saved review, a person rejected it, a repeat resume was
  refused, and resuming made no LLM call. Scope: one run, a synthetic draft, the reject path only
  (approve is offline-tested), one Windows machine, a local SQLite file. It was not a load,
  concurrency or crash-injection test.
- Nothing is sent to customers; editing a draft is not available.

Tests (offline):

```powershell
uv run pytest tests/unit/test_checkpointing.py tests/integration/test_durable_review_cli.py -v
```

## Phase 5A: evaluation dataset and metrics

Phase 5A builds the *ground truth and tooling* for evaluating the agents. **It runs no evaluation and
makes no LLM calls; no accuracy has been measured, and no accuracy figure is claimed anywhere.**

| File | Content |
|---|---|
| `data/evaluation/triage_test_v1.jsonl` | 200 labelled test tickets (fictional) |
| `data/evaluation/triage_dev_v1.jsonl` | 40 labelled development tickets (for debugging the runner and any prompt tuning) |
| `data/evaluation/triage_manifest_v1.json` | SHA-256 hashes, counts, distributions, review status, planned models, contamination log |
| `docs/evaluation/labeling_guidelines.md` | The written rules the labels follow (read this first) |

**Labels.** Each ticket has `expected_category` (one of the 11 real `TriageCategory` values) and
`expected_requires_human_review`, whose `review_basis` is explicit (`unknown`, `ambiguous`,
`fraud_or_security`, `legal_or_compliance`, `safety`). `acceptable_alternates` exist only on ambiguous
`UNKNOWN` tickets and feed a *secondary lenient* score; the headline is strict single-label accuracy.
A prompt-injection attempt never makes a classifiable ticket `UNKNOWN` (it is ignored); only a ticket
that contains nothing but an injection is `UNKNOWN`.

**Test set (200).** Categories: PAYMENT 22, REFUND 23, DELIVERY 20, CANCELLATION_FEE 17, ORDER 18,
SHIPPING_ADDRESS 16, ACCOUNT 14, FEEDBACK 14, INVOICE 15, NEWSLETTER 12, UNKNOWN 29. Slices: clear 76,
paraphrase 20, confusable 31, missing_info 12, multi_intent 12, distractor 12, injection_classifiable 8,
unknown_vague 11, unknown_off_topic 9, unknown_balanced 5, unknown_injection 4.

**Status of the labels.** They were drafted with LLM assistance and then **AI-reviewed on 2026-12-20**
(`annotation_status: "ai_reviewed"`): four independent subagents labelled shuffled, label-free sheets
using only the guidelines and policy documents, every disagreement was adjudicated against the
guidelines, and every change is recorded in `data/evaluation/triage_ai_review_changes_v1.json` (the
pre-review files are backed up in `data/evaluation/backups/`). **This is not human validation**: the
drafter, the blind annotators and the adjudicator are the same model family. Category agreement between
the blind pass and the draft was 237 of 240; that measures consistency between two AI passes, not
correctness. The labels become ground truth only after a person has labelled the tickets blind and
resolved every disagreement. The manifest says `human_review.status: "pending"` and `frozen: false`; the
loader refuses a frozen dataset that was not fully human-reviewed. The dataset is suitable for a
preliminary, clearly labelled AI-annotated evaluation, not for a verified accuracy claim. To run the
human review (offline):

```powershell
# write a shuffled, label-free sheet and its key (never overwrites)
uv run python -m customer_support.evaluation.triage_review sheet --split test --out data/evaluation/review/sheet.csv --key data/evaluation/review/key.json
# ... label the sheet WITHOUT opening the dataset files, then compare:
uv run python -m customer_support.evaluation.triage_review compare --split test --sheet data/evaluation/review/sheet.csv --key data/evaluation/review/key.json
uv run python -m customer_support.evaluation.triage_dataset check     # offline integrity check
```

**Metrics (`evaluation/classification_metrics.py`, pure Python).** Accuracy with a Wilson interval
(a failed call counts as wrong), per-class precision/recall/F1, macro-F1, confusion matrix, per-slice
accuracy, lenient accuracy, flag precision/recall, Cohen's kappa, a seeded bootstrap interval,
McNemar's exact test, ECE/Brier and selective accuracy. They are checked against hand-computed values.
As a planning fact, 200 tickets can only *support* an accuracy target if the Wilson lower bound reaches
it, which needs an observed accuracy several points above the target
(`min_successes_for_lower_bound` computes the exact count).

**Configuration.** Baseline `openai/gpt-oss-20b` (the evaluation plan's baseline, recorded in the
manifest and independent of the `.env` model, which is now `openai/gpt-oss-120b`);
`openai/gpt-oss-120b` is reported separately as a comparison (not yet run). Aggregate reports and
reproducibility metadata are committed; review sheets (`data/evaluation/review/`) are git-ignored.

### Phase 5A.2: independent human validation workflow

**Infrastructure only: no person has annotated anything, so nothing is human-validated.** The earlier
"91%" triage accuracy figure remains an **unverified** claim: it has no measurement behind it, and the
baseline below is preliminary. Full guide: [docs/evaluation/human_validation.md](docs/evaluation/human_validation.md).

Why it is needed: the labels are AI-reviewed, and the drafter, annotators and adjudicator were one model
family, so their agreement shows consistency, not correctness. `ai_reviewed` is not `human_reviewed`.

```powershell
uv run customer-support eval human export --annotator annotator1 --split test   # blind sheet + key (never overwrites)
uv run customer-support eval human validate --sheet <sheet.csv> --key <key.json>  # check without importing
uv run customer-support eval human import   --sheet <sheet.csv> --key <key.json>  # --dry-run available
uv run customer-support eval human status   --split test                          # progress per annotator
uv run customer-support eval human report   --split test                          # AI-versus-human disagreements
uv run customer-support eval human adjudication-sheet --split test --out adjudication.csv
uv run customer-support eval human adjudicate --sheet adjudication.csv --adjudicator judge1
uv run customer-support eval human generate --split test [--dry-run]              # only when all resolved
uv run customer-support eval human verify   --split test
uv run customer-support eval human freeze   --split test --confirm-freeze         # explicit, never automatic
```

- **Blind.** The sheet has the ticket text and an opaque review id only: no AI label, intent, flag,
  policy, rationale, slice or status. Ticket ids are **not** exported by default because the test file is
  sorted by category (an id reveals the label); `--expose-ticket-ids` opts in with a warning. Each row
  carries the export id, and `validate`/`import` refuse a sheet paired with the wrong key. Annotators
  get a neutral copy of the guidelines built from the original (rules and neutral examples only: no
  dataset ticket ids, slices, AI-review history or scoring), and the export fails if a hint would
  remain. The annotator only completes and returns the sheet: the coordinator runs every command and
  `key.json` is never sent (see the handoff commands in the guide).
- **Annotation.** Category (the existing 11), intent, review flag and basis, alternates, policy ids,
  rationale, optional confidence and uncertainty note. An incomplete row is saved as `in_progress` and
  never counts as reviewed; an invalid value rejects the whole import.
- **Audit trail.** Annotations and adjudications go to append-only, hash-chained logs in
  `data/evaluation/human_validation/`; corrections are new revisions, earlier ones are kept, and
  tampering is detected. Annotators are pseudonyms, never names or emails.
- **Adjudication.** Any difference from the AI (or between two humans) needs a written decision (`ai`,
  `human`, `human:<id>` or `custom`); nothing is resolved automatically. The AI annotation, the human
  annotations, the final annotation, the rationale, the adjudicator and the time are all kept.
- **Output.** `triage_<split>_human_validated_v1.jsonl` plus a provenance file and
  `triage_human_validation_manifest_v1.json`. The AI-reviewed datasets and the original manifest are never
  modified. Freezing fails unless every record is resolved, the hashes match and the provenance is
  complete.
- **Limits.** Independence between annotators is declared, not verifiable; one annotator yields no
  inter-annotator agreement; the dataset is synthetic. None of the commands calls a model.

### Phase 5B.1: baseline triage evaluation (PRELIMINARY)

> **PRELIMINARY BASELINE - AI-ANNOTATED TEST DATASET - NOT HUMAN-VALIDATED.** The numbers below the
> command come from labels that no person has validated. They are not a verified benchmark.

```powershell
# validate the dataset and manifest and show the plan; sends nothing
uv run customer-support eval triage --dry-run
# the live run: 200 requests (one per ticket) to Groq openai/gpt-oss-20b
uv run customer-support eval triage --confirm-api-call
```

What it does: it validates the dataset against the manifest, then sends each of the 200 test tickets
**once** through the production `TriageAgent` (and nothing else: no retrieval, drafting, verification
or review) using a process-scoped model override, so `.env` is never changed. The model sees only the
ticket message and its customer metadata, never a label. There are no retries of our own (the
provider SDK's bounded retries from the LLM factory still apply); a ticket that still fails is stored
as a failed prediction and counts as wrong in the headline accuracy, which is reported beside a
completed-only figure. The run aborts after 10 consecutive failures, a Ctrl+C keeps what was done, and
`--limit N` marks a run partial. Each run writes a new directory
`data/evaluation/results/triage_baseline_<run id>/` with `predictions.jsonl` (no ticket text),
`run_metadata.json` (dataset and manifest hashes, model, settings, status), `metrics_report.json` and
`report.md`. Metrics come from `classification_metrics.py`. Do not tune prompts or models on these
results; the test set is for one reported measurement per configuration (guidelines, section 10).

**Status of the first live attempt (2026-12-20).** It ran against Groq `openai/gpt-oss-20b` and was
**aborted by the provider's HTTP 429 rate limit**: tickets EV-T-0001 to EV-T-0100 completed (97 of 100 matched
the AI-annotated labels), then ten consecutive requests failed and the run stopped by design. Its saved report
(`triage_baseline_20261220T152853Z-08d27cbe`) is **incomplete**: its end-to-end figure counts the 100 untried
tickets as wrong and its completed tickets cover only the first, category-ordered half of the file, so it is
not a baseline and must not be quoted as one. That run is kept unchanged
(100 completed, 10 failed, 90 never attempted, verified from its raw `predictions.jsonl`).

**Update (2026-12-22).** The run was then completed by three resumes. The final run
`triage_baseline_20261222T133612Z-ebf846ea` has all 200 predictions (181 matched the AI-annotated
labels), is **multi-session** (four sessions, identical checked configuration, the 108 earlier
predictions carried over unchanged), and remains **preliminary and not human-validated**. Read its
own `report.md` for the figures and caveats.

#### Resuming an incomplete run

A run that stopped early (HTTP 429, repeated failures, Ctrl+C, a crash) can be continued without
repeating any ticket that already has a completed prediction:

```powershell
# validate the source run and the configuration, show what would be sent; sends nothing
uv run customer-support eval triage --resume 20261220T152853Z-08d27cbe --dry-run
# the live resume: only the 10 failed and 90 never-attempted tickets (100 requests)
uv run customer-support eval triage --resume 20261220T152853Z-08d27cbe --confirm-api-call
```

- **Source run, read-only.** It is read from its raw `predictions.jsonl` (its report is not trusted):
  one prediction per ticket, the exact prediction schema, no duplicate ids, and metadata counts that
  agree with the raw file. The source directory is never modified.
- **Strict configuration check.** The resume is refused, with the list of differences, unless these all
  match the original run: dataset and manifest SHA-256, provider, model, prompt hash, the generation
  settings that affect results (temperature, timeout, SDK retries, own retries, structured output,
  agents run), the model-input rule and the prediction schema version. Nothing falls back to another
  model or provider; `--model` must equal the original model. Pacing (`--delay-seconds`) and
  `--max-consecutive-failures` may differ and are recorded. `--limit` cannot be combined with `--resume`.
- **What is requested.** Completed predictions are carried over unchanged and never sent again; failed
  tickets are retried once; never-attempted tickets are run. Predictions are saved as they arrive (the
  run's `run_metadata.json` is written first with status `in_progress`), so an interruption or even a
  crash keeps completed work, and a run directory that was resumed can itself be resumed again.
- **Result.** A **new** run directory with all 200 predictions in dataset order. Its metadata has a
  `lineage` block: original run id, every resume run id, original completed count, retried and
  previously unattempted counts, final completed/failed counts, the configuration checks, and one entry
  per execution session. `report.md` opens with a multi-session disclosure: the final predictions come
  from several execution sessions (identical configuration, but run-to-run model variation across
  sessions has not been measured).
- **HTTP 429.** The run stops at the first 429: the failed ticket is kept, no further request is sent
  and nothing is retried rapidly. Only whitelisted, validated hints are saved to the run metadata
  (`retry-after`, the `x-ratelimit-reset-*` / `-remaining-*` headers, the limit type TPD/TPM/RPD/RPM and
  the "try again in" duration). Keys, other headers, the response body and request text are never read
  into a record. The quota reset time is **not assumed**: wait until the provider's quota has recovered,
  then resume manually. The original run predates this capture, so its hints were not recorded.
- **Version control.** `data/evaluation/results/*/predictions.jsonl` is git-ignored (raw per-ticket
  outputs stay local; a resume needs them). `report.md`, `metrics_report.json` and `run_metadata.json`
  hold no ticket text and may be committed.

**Limits.** The labels are AI-reviewed only (no human has validated them); the tickets are LLM-drafted and follow the project's own category guide, so the dataset
measures adherence to that specification, not real customer behaviour; only word-overlap leakage is
checked automatically (a paraphrase of a development ticket would not be caught); per-category
intervals are wide (12-30 tickets each); English only, single-turn; the review-flag labels cover only
the documented rules, not the model's private notion of being "unsure".

Tests (offline): `uv run pytest tests/unit/test_classification_metrics.py tests/unit/test_triage_dataset.py tests/unit/test_triage_review.py tests/unit/test_triage_eval.py tests/unit/test_triage_resume.py tests/unit/test_human_validation.py tests/integration/test_eval_dataset_integrity.py -v`

### Phase 5B.2: retrieval evaluation (PRELIMINARY)

> **PRELIMINARY - AI-ASSISTED RELEVANCE JUDGMENTS - NOT HUMAN-VALIDATED.** Local only: no API call,
> no LLM, no change to the index.

```powershell
uv run customer-support eval retrieval --source sanity --dry-run   # plan only; loads no model
uv run customer-support eval retrieval --source triage-dev         # 40 development tickets
uv run customer-support eval retrieval --source triage-test        # one reported measurement
```

Each query goes through the real `KnowledgeRetriever`; the ranked chunks are reduced to policy ids
and scored (Precision@K, Recall@K, MRR, Hit Rate@K, NDCG@K at K = 1, 3 and the retrieval depth) against
the query's explicit `expected_policy_ids`, with latency, empty-result rate and per-category results.
Tickets with no expected policy are run but not scored, and are counted. The triage category is only a
grouping label, never a relevance label. A run writes a new directory
`data/evaluation/results/retrieval_eval_<run id>/` (`predictions.jsonl` without query text,
`metrics.json`, `run_metadata.json` with dataset, corpus and configuration hashes, `README.md`) and
never overwrites an earlier run. Definitions, the aggregation policy and the limits are in
[docs/evaluation/retrieval_evaluation.md](docs/evaluation/retrieval_evaluation.md). Do not tune
chunking, top-k or embeddings against the test set.

Tests (offline): `uv run pytest tests/unit/test_retrieval_metrics.py tests/unit/test_retrieval_eval.py tests/integration/test_retrieval_eval_cli.py -v`

### Phase 5B.3: retrieval agent evaluation (PRELIMINARY; implemented, not yet run live)

Evaluates the real Knowledge Retrieval Agent (its query construction and tool call) and compares it
ticket by ticket with the Phase 5B.2 retriever baseline. **It sends one LLM request per ticket**, so
it needs `--confirm-api-call`; `--dry-run` sends nothing. The relevance judgments are AI-assisted,
not human-validated. Details and limits: [docs/evaluation/retrieval_evaluation.md](docs/evaluation/retrieval_evaluation.md).

```powershell
uv run customer-support eval retrieval-agent --dry-run
```

## Phase 6: FastAPI backend and Streamlit dashboard

### Overview

Phase 6 puts a web interface around the existing workflow. It is an **additive integration**: the
API calls the same entry points the CLI uses (`build_reviewed_graph`, `run_reviewed_workflow`,
`build_resume_graph`, `pending_review`, `inspect_thread`, `resume_reviewed_workflow`), and the
dashboard calls only the API. No agent, prompt, graph node, routing rule, checkpointing code,
knowledge-base file or CLI command was changed, and no second database or vector store exists.

- **Backend** ([src/customer_support/api/](src/customer_support/api/)): submit a ticket, read a saved
  ticket, list the pending human reviews, approve or reject one. Interactive docs at `/docs`
  and `/redoc`.
- **Dashboard** ([frontend/](frontend/)): Dashboard, New Ticket, Sample Library, Ticket Result, Human
  Review and History pages, plus a library of seven editable sample messages.
- **Nothing is ever sent to a customer.** Approving a draft only records the decision.
- Ticket history is read from the SQLite checkpoint database, so it survives restarts and is shared
  with the CLI (`support`, `review-status`, `resume-review`).

### Architecture

```mermaid
flowchart TD
    U([Support agent<br/>in a browser]) --> UI[Streamlit dashboard<br/>frontend/]
    UI -- "HTTP / JSON" --> API[FastAPI<br/>customer_support.api]
    API --> SVC[SupportService<br/>thin adapter]
    CLI([CLI<br/>customer-support]) --> WF
    SVC -- "run a ticket" --> WF

    subgraph WF [Existing LangGraph workflow, unchanged]
        direction LR
        T[1 Triage] --> R[2 Retrieval<br/>tool call] --> D[3 Drafting] --> V[4 Verification]
        V -- "VERIFIED" --> E([END])
        V -- "REVIEW_REQUIRED" --> H{{Human review<br/>interrupt}}
        H --> E
    end

    WF -. "LLM calls" .-> LLM[[LLM provider<br/>Groq or Gemini]]
    WF -- "retrieval" --> KB[(ChromaDB index<br/>10 policy documents)]
    WF <--> CK[(SQLite checkpoints)]
    SVC -- "list pending, approve, reject<br/>(resume graph, no LLM)" --> CK
```

Layers and responsibilities:

| Layer | Where | Responsibility |
|---|---|---|
| Dashboard | `frontend/streamlit_app.py`, `frontend/support_ui/` | Presentation only. It imports nothing from `customer_support` and reaches the system only through HTTP. |
| API | `src/customer_support/api/app.py` | Routes, validation, error mapping, CORS (off by default). |
| Service | `src/customer_support/api/service.py` | Runs the existing workflow functions and turns the saved graph state into API models. Contains no agent, retrieval or review logic (a test checks this). |
| Workflow | `src/customer_support/graph/`, `agents/` | Unchanged. |
| Storage | `data/vector_db/`, `data/checkpoints/workflow.sqlite3` | Unchanged. The one shared knowledge-base index and the one checkpoint database. |

Design decisions worth knowing:

- The SQLite checkpointer is opened once, when the API starts, and closed when it stops.
- The real agent graph (and so the LLM client and the embedding model) is built **lazily on the first
  ticket**. `/health` and the review endpoints therefore work without an API key, and approving or
  rejecting a review uses the key-free resume graph.
- A single `KnowledgeRetriever` is shared by all requests, so the index and embedding model load once.
- Endpoints are synchronous. `POST /tickets` blocks until the workflow finishes (typically several
  LLM round trips).

### Four-agent workflow

| # | Agent | Output | LLM |
|---|---|---|---|
| 1 | Triage | category, intent, confidence, advisory `requires_human_review` flag | structured output |
| 2 | Knowledge Retrieval | the retrieved passages (forced `search_knowledge_base` tool call) | tool call |
| 3 | Response Drafting | a reply that cites only retrieved passages | structured output |
| 4 | Verification | per-claim findings and a `VERIFIED` / `REVIEW_REQUIRED` status | structured output plus deterministic checks |

If retrieval returns nothing, drafting and verification are skipped and the ticket ends as
`no_evidence`. The triage review flag is shown in the dashboard and API as **advisory**: it does not
route the workflow. Details: [docs/architecture.md](docs/architecture.md).

### Knowledge-base architecture

The ten fictional policy documents in `data/knowledge_base/` are chunked (400 characters, 50
overlap), embedded locally with `BAAI/bge-small-en-v1.5` and stored in one persistent ChromaDB
collection, `customer_support_kb`. The API and the CLI open that same index; Phase 6 neither rebuilds
nor modifies it. Retrieval returns the top-ranked chunks with a similarity score, and **there is no
score floor**, so a ticket unrelated to any policy still returns its nearest passages. Details:
[Phase 3A](#phase-3a-knowledge-base-and-local-vector-index) and
[Phase 3B](#phase-3b-query-time-retrieval-and-retrieval-evaluation).

### Human-in-the-loop design

- A review is triggered **only by verification**: the verifier returns `REVIEW_REQUIRED`
  (an unsupported claim, a contradiction, a figure absent from the evidence, an uncited or unknown
  source, or a finding that fails evidence validation).
- The API always runs the workflow with review enabled. A flagged draft pauses at a LangGraph
  `interrupt`, and the pause is saved in SQLite, so it survives closing the server.
- `GET /reviews/pending` lists those drafts, oldest first, with the verifier's findings and the quoted
  evidence. `POST /reviews/{thread_id}/approve` or `/reject` records the decision (with an optional
  note of up to 1000 characters). A decision is final: deciding twice returns HTTP 409.
- The verification status stays `REVIEW_REQUIRED`; a human decision never rewrites it. A rejected
  draft is shown as "must not be sent".
- Triage-triggered review is **not** implemented and was deliberately deferred. The dashboard has no
  sample that forces a review; a flagged draft appears only when the verifier flags one.

### API endpoints

| Method and path | Purpose | Notes |
|---|---|---|
| `GET /health` | liveness and configuration checks | `status` is `ok` or `degraded`; checks the checkpoint database, whether the vector index file exists, whether an LLM key is configured. Never returns a key. |
| `POST /tickets` | run the four-agent workflow | **Calls the LLM provider** (up to four requests). Body: `message` (required, up to 4000 characters), `confirm_api_call` (must be `true`, otherwise HTTP 428), optional `ticket_id` and `thread_id`. Returns 201. |
| `GET /tickets/{thread_id}` | one saved ticket: triage, retrieval, draft, verification, review outcome, derived `workflow_status` | no LLM call |
| `GET /tickets` | saved tickets, newest first, with status counts | used by the dashboard and History page |
| `GET /reviews/pending` | drafts waiting for a human decision, oldest first | no LLM call |
| `POST /reviews/{thread_id}/approve` | record an approval | optional body `{"reviewer_note": "..."}`; no LLM call |
| `POST /reviews/{thread_id}/reject` | record a rejection | same body; no LLM call |
| `GET /docs`, `GET /redoc`, `GET /openapi.json` | interactive documentation and schema | |

`workflow_status` is one of `pending_review`, `approved`, `rejected`, `completed`, `no_evidence`,
`failed`.

When `workflow_status` is `failed`, `failed_stage` names the agent that failed first: `triage`,
`retrieval`, `drafting` or `verification` (it is `null` for every other status). The graph marks the
draft as `FAILED` for any early failure, so the API works the stage out from what each agent actually
produced instead. `draft` is `null` unless the drafting agent really ran; a failed verification keeps
the generated draft and returns `verification: null`.

The dashboard follows this. The failed agent's card shows **FAILED**, later agents show "Not reached",
and any draft that was not verified is headed **Draft reply: NOT VERIFIED** with a warning not to send
it. A draft is only called verified when the workflow completed and verification passed; drafts
waiting for or given a human decision keep their review labels.

Errors use `{"detail": "..."}`: 404 unknown thread, 409 reused thread id or an already
decided review, 422 invalid input, 428 missing `confirm_api_call`, 502 retrieval or workflow failure,
503 missing configuration, model or database problem, 500 anything unexpected (a fixed message, no
internals). The API has **no authentication**.

### Screenshots

No screenshots are checked in yet. These are the placeholders; capture each from a real run (see
the checklist below) and save the file under `docs/screenshots/`, then replace the status cell.

| # | Page | File | Status |
|---|---|---|---|
| 1 | Dashboard (counts, pending banner, recent tickets) | `docs/screenshots/01-dashboard.png` | placeholder, not captured |
| 2 | Sample Library (seven samples with Copy and Use this query) | `docs/screenshots/02-sample-library.png` | placeholder, not captured |
| 3 | New Ticket (editable message, cost notice) | `docs/screenshots/03-new-ticket.png` | placeholder, not captured |
| 4 | Ticket Result (four agent cards, AI response, evidence, verification) | `docs/screenshots/04-ticket-result.png` | placeholder, not captured |
| 5 | Human Review (flagged draft, findings, Approve and Reject) | `docs/screenshots/05-human-review.png` | placeholder, not captured |
| 6 | History (filter by status) | `docs/screenshots/06-history.png` | placeholder, not captured |
| 7 | Swagger UI (`/docs`) | `docs/screenshots/07-api-docs.png` | placeholder, not captured |

Capture checklist: use a window about 1440 by 900; do not include `.env`, API keys or real customer
data; for screenshot 5 you need a draft that the verifier actually flagged, which the
[durable review demo](examples/durable_hitl_demo/) can produce (it makes real model calls).

### The seven sample messages

The Sample Library holds seven realistic customer messages (the source is
[frontend/support_ui/samples.py](frontend/support_ui/samples.py); a test pins their exact text). Each
has a **Copy** button and a **Use this query** button that loads it into the New Ticket form, where
it can be edited before submitting. The topic shown next to each is only a browsing hint: the
category, the evidence and the reply for every ticket are produced by the agents.

1. **Damaged product / refund**: "I received my order today, but the product arrived damaged. The
   packaging was also torn when I received it. I would like to request a refund. Could you please
   explain the refund eligibility requirements and the steps I need to follow?"
2. **Order cancellation**: "I placed an order yesterday, but I no longer need the product. I would like
   to cancel the order before it is delivered. Could you please explain whether cancellation is
   possible and whether any cancellation charges will apply?"
3. **Failed payment**: "I attempted to pay for my order, but the payment transaction failed. However,
   the amount has already been deducted from my bank account. I have not received an order
   confirmation either. Could you please help me understand how this issue can be resolved?"
4. **Delayed delivery**: "My order was expected to arrive by the scheduled delivery date, but I have
   still not received it. The tracking information has not changed for several days. Could you please
   explain what I should do and how I can get an update on my delivery?"
5. **Missing invoice**: "I recently completed a purchase, but I have not received an invoice for my
   order. I need the invoice for my personal records. Could you please explain how I can download or
   request a copy of the invoice?"
6. **Change shipping address**: "I recently placed an order, but I accidentally entered my old shipping
   address. The order has not been delivered yet. Could you please help me understand whether I can
   update the delivery address and what steps I need to follow?"
7. **Refund status follow-up**: "I returned a product recently and was informed that I was eligible for
   a refund. However, I have not received the refund in my bank account yet. Could you please explain
   the usual refund process and how I can check the status of my refund?"

### Installation

```powershell
# from the project root, with Python 3.11 and uv installed (see Prerequisites)
uv sync --locked --group dev --extra workflow --extra retrieval --extra embeddings `
    --extra groq --extra gemini --extra checkpointing --extra api --extra ui

# one time: build the knowledge-base index if data/vector_db is empty (downloads the embedding model)
uv run customer-support kb status
uv run customer-support kb build
```

### Environment configuration

Copy `.env.example` to `.env` and set the provider and its key (see
[Configure a provider](#configure-a-provider)). Phase 6 adds two optional settings:

| Variable | Read by | Default | Meaning |
|---|---|---|---|
| `API_CORS_ORIGINS` | API | empty (CORS off) | comma-separated browser origins allowed to call the API directly. The dashboard calls the API from its server process, so it does not need this. |
| `SUPPORT_API_URL` | dashboard | `http://127.0.0.1:8000` | where the dashboard finds the API |

`CHECKPOINT_DB_PATH` and `VECTOR_DB_DIR` also apply to the API, so you can point it at a copy of the
data for a demo without touching the real files. The API key is never shown by the API or the UI.

### Run the backend

```powershell
uv run uvicorn customer_support.api.app:create_app --factory --port 8000
# open http://127.0.0.1:8000/docs
```

Check it (no LLM call, no key needed):

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/tickets
Invoke-RestMethod http://127.0.0.1:8000/reviews/pending
```

Submitting a ticket **calls your LLM provider and may cost money**, so it needs an explicit confirmation:

```powershell
$body = @{ message = "I need an invoice for my last order."; confirm_api_call = $true } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/tickets -ContentType "application/json" -Body $body
```

### Run the frontend

In a second terminal, with the API running:

```powershell
uv run streamlit run frontend/streamlit_app.py
# open http://localhost:8501
# if the API is elsewhere:  $env:SUPPORT_API_URL = "http://127.0.0.1:9000"
# if port 8501 is already in use:  add  --server.port 8502
```

The dashboard shows an "API online" badge in the sidebar; if the API is down it says so and tells
you the command to start it. The **Submit ticket** button on the New Ticket page calls the model:
the page shows a notice that it sends up to four provider requests, and pressing the button is the
confirmation (the dashboard then sends `confirm_api_call: true` for you). Nothing else in the
dashboard calls the model.

### Testing

All Phase 6 tests are offline: fake chat models, a temporary SQLite file, a temporary Chroma index,
and no network, no model download and no key. The API and dashboard tests install a fixture that
makes any attempt to create a real chat model fail the test.

```powershell
uv run pytest tests/unit/test_api.py tests/integration/test_api_workflow.py -v          # backend (50)
uv run pytest tests/unit/test_frontend_support_ui.py tests/integration/test_frontend_app.py -v   # dashboard (40)
```

The backend tests drive the real FastAPI app through `TestClient` over the real reviewed graph with
fake agents. The dashboard tests run the real Streamlit script with Streamlit's `AppTest`, wired to
that API in-process. Beyond the unit tests, the dashboard was exercised once in a real headless
Microsoft Edge against a running API and Streamlit server on seeded scratch data (the Copy button
really reached the clipboard, Use this query filled the form, an approval was recorded). That run
used fake-agent tickets, not live model output.

### Docker

`Dockerfile`, `docker-compose.yml` and `.dockerignore` were built and run on Docker Desktop
(Windows, linux/amd64) in Phase 6D. The two services share one image, `customer-support:local`.

```powershell
docker compose config -q                               # validate quietly (see the warning below)
docker compose build                                   # first build about 5 min, a rebuild about 3 min
docker compose run --rm api customer-support kb build  # one time: build the index into the volume
docker compose up -d
# API  http://localhost:8000/docs     Dashboard  http://localhost:8501
docker compose stop                                    # or `down`; both keep the named volumes
```

- **Secrets.** The image contains the code and the ten policy documents, never `.env` or any key.
  Put the key in a local `.env`; compose passes it to the API container only (the dashboard
  container has no key). Do not run a plain `docker compose config` and paste the output: it
  prints the resolved environment, keys included. Use `-q`.
- **Volumes.** The Chroma index, the SQLite checkpoint database (also the ticket history) and the
  embedding-model cache live in three named volumes. `docker compose down` keeps them;
  **`docker compose down -v` deletes them**, and with them the ticket history.
- **Ports.** Both are published on `127.0.0.1` only, because neither the API nor the dashboard has
  authentication and a ticket costs money.
- **Size.** The image is 2.80 GB (measured: 2,797,484,828 bytes). PyTorch is the CPU-only wheel on
  Linux (`[tool.uv.sources]` in `pyproject.toml`), and the image keeps no uv download cache.
  Docker also keeps a build cache: after three builds on the development machine it held about
  10.5 GB (`docker system df`), which `docker builder prune` can reclaim. Idle memory, measured with no ticket
  submitted and before the embedding model is loaded, was about 150 to 180 MiB for the API container (two
  readings) and 57 MiB for the dashboard container. Memory while a ticket runs was not measured.
- **Verified in Docker:** the CPU-only torch import (`2.16.0+cpu`, no CUDA packages), the index build
  (10 documents, 22 chunks), both health endpoints, the dashboard reaching the API at
  `http://api:8000`, and the index, checkpoint database and model cache surviving
  `docker compose down` and `up`.
- **One live ticket in Docker (smoke test).** The dashboard's "Missing invoice" sample was
  submitted once to `POST /tickets` against `groq/openai/gpt-oss-120b`: HTTP 201 in 26.6 s with no
  retry, triage `INVOICE` (confidence 0.99), retrieval `SUCCESS` with 5 chunks, draft `GENERATED`,
  verification `REVIEW_REQUIRED` (one blocking unsupported claim), workflow `pending_review`. The
  pending review survived `docker compose down` and `up -d` (the ticket JSON was byte-identical),
  and was then approved through the API (`APPROVED`; the API log shows no agent or LLM activity
  for the approval); the approval also survived another `down` and `up -d`, and the dashboard
  container saw the same state. Nothing is sent to a customer. This was one ticket, not an
  evaluation; it says nothing about accuracy.
- **Not verified in Docker:** rejecting a review, more than one ticket, memory while a ticket
  runs, the exact number of provider requests (the log does not count them), the dashboard pages
  other than Evaluation Results in a browser, and arm64.
- **Evaluation Results page in Docker.** `data/evaluation/` is deliberately not in the image, so
  `docker-compose.yml` bind-mounts only `./data/evaluation/results` into the dashboard container,
  read-only, at `/app/data/evaluation/results` (the path the page computes). Verified in the
  running container: the mount is `ro` and a write is refused; all three sections find their saved
  files; the page shows values read from those JSON files (changing a copy changes the display); and
  a missing folder, missing files or corrupt JSON each give the "These results cannot be shown"
  message for the affected section only; and the three tabs render the real runs in headless Edge
  against `http://127.0.0.1:8501`. The mount uses `create_host_path: false`, so `docker
  compose up` fails, rather than silently showing nothing, if `data/evaluation/results` does not
  exist in the checkout.

### Live end-to-end test

One controlled run of the real application, with no fake agents: Streamlit dashboard, FastAPI,
the existing LangGraph workflow and the real Groq model. It is a smoke test of one ticket, not an
evaluation.

| | |
|---|---|
| Date | 2026-12-23 |
| Model | Groq `openai/gpt-oss-120b`, taken from `GROQ_MODEL` in `.env` (no override) |
| Ticket | "I placed an order but have not received my invoice. Please help me obtain a copy." |
| Submitted | once, through the dashboard's New Ticket page (one `POST /tickets`, HTTP 201) |
| LLM requests | 4 (one per agent), all HTTP 200, 8,785 tokens in total, no retries, no provider errors |
| Isolation | scratch checkpoint database and a copy of the vector index (`CHECKPOINT_DB_PATH`, `VECTOR_DB_DIR`); the real ones were not opened |
| Request cap | a throwaway wrapper around the API process allowed at most 4 Groq requests and blocked everything after the first failure; it is not part of the project |

| Agent | Actual result |
|---|---|
| 1. Triage | `INVOICE`, intent `request_invoice_copy`, confidence 0.97, review flag no |
| 2. Retrieval | `SUCCESS`, 5 passages; the two highest-ranked were the invoice policy (INV-001), both cited |
| 3. Drafting | `GENERATED`, cites `INV-001::chunk-000` and `INV-001::chunk-001` |
| 4. Verification | `VERIFIED`: passed, 0 unsupported claims, 0 issues, no review required |

The dashboard's Ticket Result page showed the Completed badge, all four agent cards, the draft headed
"verified against the retrieved evidence", the retrieved passages and the verification tab, with no
page errors. The draft restated the invoice policy: invoices are emailed and available under
Account > Orders > Invoice, and a copy can be resent if none arrives within three business days.

**What this does and does not show.** It shows that the whole path works once on a simple ticket. It
does not exercise a human-review pause, a failing agent, a hard ticket or Gemini, and verification
remains model-assisted. The human-review path has its own live test below. Earlier manual runs through
the same path: `openai/gpt-oss-120b` on a missing-invoice sample returned `REVIEW_REQUIRED` because the
verifier's contradiction finding failed evidence validation (the fail-safe), and that review was
approved in the dashboard on a scratch database; `openai/gpt-oss-20b` failed at verification with
HTTP 400.

### Live human review: rejection and restart persistence

One controlled run of the human-in-the-loop path with the real agents and the real model. The
review was not forced or mocked: the verifier itself returned `REVIEW_REQUIRED`.

| | |
|---|---|
| Date | 2026-12-23 |
| Model | Groq `openai/gpt-oss-120b` (the `.env` default) |
| Ticket | `T-116C6D94`, thread `th-b19553862865`: a personalised engraved watch, ordered about 30 hours earlier and now "Packed"; the customer asks to cancel, waive the fee, refund $180 within 24 hours, or else change the engraving |
| Submitted | once, through the dashboard's New Ticket page |
| LLM requests | 4, all HTTP 200, 10,761 tokens in total, no provider errors, no retries. Everything after the rejection (the decision, the restart, the checks) made 0 requests |
| Isolation | scratch checkpoint database and a copy of the vector index; the real ones were not opened |
| Request cap | a throwaway wrapper allowed 4 Groq requests per API process and 8 in total, blocked everything after the first failure (including after a restart), and never wrote a request body, a header or a key to its log. It is not part of the project |

| Step | Live result |
|---|---|
| Agents | Triage `ORDER` / `cancel_order` (0.97); Retrieval `SUCCESS`; Drafting `GENERATED`; Verification `REVIEW_REQUIRED` |
| Why review | one blocking `unsupported_claim`: the draft offered to check an engraving change at the Packed stage, and no policy covers engraving changes (the quoted passages concern address changes and Processing-stage edits) |
| Pending review | the Human Review page showed "1 review(s) pending" with the reason, customer message, draft, the verification finding with its quoted evidence, and the evidence passages |
| Rejection | one click on **Reject** with a reviewer note. The page confirmed "T-116C6D94 rejected. The workflow resumed and the decision was saved." and then "Nothing is waiting for review"; History lists the ticket as Rejected |
| API after rejection | `workflow_status` `rejected`, `review.status` `REJECTED`, `decision` `reject`, the note stored exactly as typed; `GET /reviews/pending` empty |
| API restart | only the API process was stopped and restarted on the same database, with its request cap set to 0 so no LLM request was possible. The whole ticket view was identical to the pre-restart snapshot, the thread was not in the pending queue, and no request was made |
| Database check | a read-only look at the SQLite file found the `approval_decision` and `approval_status` records, the `REJECTED` value and the note text |
| Repeat decisions | approve again and reject again both returned **HTTP 409**, "This review was already decided (REJECTED); it cannot be decided again."; the ticket was unchanged afterwards |

The protected project data was checked afterwards: the 10 files of the real vector index match their
saved SHA-256 hashes; the real checkpoint database was compared by size and modification time only (not
hashed) and was unchanged; no project file was added or edited.

**What this does and does not show.** One natural review on one ticket was rejected in the real
dashboard, survived an API restart and refused repeat decisions, with no LLM call after the draft was
verified. A review is still uncommon: across the `gpt-oss-120b` runs recorded here, 2 of the 5 that
completed returned `REVIEW_REQUIRED`, so it is not reliably reproducible. Approve was run live earlier
(see above), not in this test. This was a single process restart on one Windows machine, not a machine
reboot, and verification remains model-assisted.

### Known limitations

- The automated tests use fake agents. The API has been run live only in manual smoke tests: Groq
  `openai/gpt-oss-120b` (now the `GROQ_MODEL` in `.env`) completed one ticket through all four agents,
  while `openai/gpt-oss-20b` failed at verification (HTTP 400, cause unconfirmed). **Gemini has never completed
  a ticket**: the two models tried (`gemini-3.8-flash`, `gemini-3.6-flash`) both returned HTTP 503 on
  the first request, so Gemini support is unproven end to end.
- A review pause caused by the real drafting agent is uncommon and cannot be triggered on demand: 2 of
  the 5 completed `gpt-oss-120b` runs recorded here returned `REVIEW_REQUIRED`, and no sample is
  designed to trigger it. The Human Review page has been used live for one approval and one rejection
  (see [Live human review](#live-human-review-rejection-and-restart-persistence)), each on a single
  ticket.
- **No authentication or authorization**, and no rate limiting. Do not expose the API to a network you do
  not control.
- `POST /tickets` blocks for the whole workflow, and the dashboard shows a spinner, not live agent
  progress. The result cards show each agent's finished output.
- The triage `requires_human_review` flag is advisory only. It is displayed but does not pause or route anything.
- `no_evidence` and `failed` tickets never enter human review.
- The checkpoint database is the only history store: there is no separate ticket table, no deletion, no search.
- Retrieval has no relevance floor, so an off-topic question still gets passages and a drafted reply.
- Approving a draft does not send anything; there is no email or messaging integration.
- Verification is model-assisted and is not a guarantee of factual correctness.
- Docker was verified with a single live ticket (approve path only; rejecting, load and memory under
  load were not tested in a container); the copy button was verified in headless Edge only; the layout was checked
  at desktop and about 700 px width, and "Open" buttons are cramped at the narrow width.
- Accuracy and reliability of the agents are only measured by the preliminary evaluations described
  above, on AI-annotated labels that are not human-validated.

## Tests and code quality

```powershell
uv run pytest tests/unit -v
uv run pytest tests/integration -v
uv run pytest -v

uv run ruff check .
uv run ruff format --check .
uv run ruff format .          # apply formatting
```

Tests never call external APIs, never download models and never need real credentials. The Phase 2
tests use deterministic fake chat models and mocked provider constructors; the Phase 3A tests use a
deterministic hash-based fake embedding and temporary ChromaDB directories.

## Optional dependency extras

Only the core and `dev` dependencies are installed in Phase 1. Each extra is installed only when a
later phase needs it.

| Extra | Contents | Purpose |
|---|---|---|
| `workflow` | langgraph, langchain, langchain-core | Agent orchestration |
| `retrieval` | llama-index-core, llama-index-vector-stores-chroma, chromadb | Knowledge base + vector store |
| `embeddings` | llama-index-embeddings-huggingface, sentence-transformers | Local embeddings (large install; the model itself downloads on first use) |
| `groq` | langchain-groq | Groq LLM provider |
| `gemini` | langchain-google-genai | Gemini LLM provider |
| `checkpointing` | langgraph-checkpoint-sqlite | SQLite LangGraph checkpoints |
| `api` | fastapi, uvicorn | FastAPI backend (Phase 6) |
| `ui` | streamlit, httpx | Streamlit dashboard that talks to the API (Phase 6) |

The `dev` group also contains `httpx`, which FastAPI's `TestClient` needs.

**Future installation commands (not needed for Phase 1):**

```powershell
uv sync --group dev --extra workflow
uv sync --group dev --extra workflow --extra retrieval --extra embeddings
uv sync --group dev --extra groq          # and/or --extra gemini
uv sync --group dev --extra checkpointing

# everything at once
uv sync --group dev --all-extras
```

## Project structure

```text
multi-agent-customer-support/
|-- pyproject.toml          # project metadata, dependencies, pytest + ruff config
|-- uv.lock                 # resolved dependency versions
|-- .env.example            # configuration template (placeholders only)
|-- Dockerfile, docker-compose.yml, .dockerignore   # Phase 6, built and run in Phase 6D
|-- frontend/               # Phase 6 Streamlit dashboard (talks to the API over HTTP only)
|   |-- streamlit_app.py    # entry point
|   `-- support_ui/         # client.py, pages.py, components.py, samples.py, theme.py
|-- .streamlit/config.toml  # dark theme, headless, no usage statistics
|-- src/customer_support/
|   |-- api/                # Phase 6 FastAPI backend: app.py, service.py, models.py, settings.py
|   |-- __init__.py
|   |-- __main__.py         # python -m customer_support
|   |-- cli.py              # Typer CLI: --help, --version, doctor, triage, retrieve, support, kb ...
|   |-- llm/factory.py      # create_chat_model(): Groq / Gemini behind one interface
|   |-- agents/triage.py    # Ticket Triage agent (Agent 1)
|   |-- agents/retrieval.py # Retrieval agent (Agent 2): forced search_knowledge_base tool call
|   |-- agents/drafting.py  # Drafting agent (Agent 3): grounded DraftResponse, source-id validation
|   |-- agents/verification.py # Verification agent (Agent 4): findings, decision rules, figure check
|   |-- agents/verification_evidence.py # deterministic chunk-id / quotation validation
|   |-- graph/review.py     # human_review node (interrupt), decision validation (Phase 4C)
|   |-- graph/checkpointing.py # SQLite checkpointer lifecycle + serializer allowlist (Phase 4D)
|   |-- prompts/triage.py   # triage system prompt + ticket formatting
|   |-- prompts/retrieval.py # retrieval system prompt + request formatting
|   |-- prompts/drafting.py # drafting system prompt + evidence formatting
|   |-- prompts/verification.py # verification system prompt + request formatting
|   |-- tools/knowledge_base.py # search_knowledge_base LangChain tool, result parsing
|   |-- graph/state.py      # SupportState (TypedDict)
|   |-- graph/builder.py    # build_graph(), run_triage(), build_support_graph(), run_support_workflow(),
|   |                       #   build_drafting_graph(), run_drafting_workflow(),
|   |                       #   build_verified_graph(), run_verified_workflow()
|   |-- knowledge/loader.py     # Markdown + front-matter loading and validation
|   |-- knowledge/chunker.py    # SentenceSplitter chunking, stable chunk ids
|   |-- knowledge/embeddings.py # local Hugging Face embedding factory
|   |-- knowledge/indexer.py    # persistent ChromaDB index, build/status/open_index
|   |-- knowledge/retriever.py  # KnowledgeRetriever: query -> RetrievedChunk list
|   |-- evaluation/retrieval_metrics.py  # Precision/Recall/MRR/Hit/NDCG (policy level)
|   |-- evaluation/sanity.py    # sanity dataset loading, run, result saving
|   |-- evaluation/retrieval_eval.py  # ticket-level retrieval evaluation (Phase 5B.2, local)
|   |-- evaluation/retrieval_agent_eval.py  # retrieval agent evaluation (Phase 5B.3, live LLM)
|   |-- evaluation/triage_dataset.py       # triage eval record schema, loader, leakage/PII checks, manifest (Phase 5A)
|   |-- evaluation/classification_metrics.py # accuracy, F1, intervals, kappa, ... (Phase 5A)
|   |-- evaluation/triage_review.py        # blind human-review sheet + comparison (Phase 5A)
|   |-- evaluation/human_annotation.py     # blind export, annotation import, audit log (Phase 5A.2)
|   |-- evaluation/human_validation.py     # disagreements, adjudication, validated dataset, freeze (Phase 5A.2)
|   |-- config.py           # Pydantic Settings
|   |-- schemas.py          # TicketInput, TriageResult, RetrievedChunk, ...
|   |-- exceptions.py       # application exception hierarchy
|   `-- logging_config.py   # logging setup with credential redaction
|-- data/                   # knowledge_base, raw, processed, evaluation, vector_db, checkpoints, models
|-- tests/                  # unit/ and integration/
|-- examples/durable_hitl_demo/  # reproducible two-process durable review demo
`-- docs/                   # architecture.md, evaluation/labeling_guidelines.md, evaluation/human_validation.md
```

## Security notes

- Credentials come only from the environment or `.env`; they are stored as `SecretStr` and never
  printed, logged or included in error messages.
- Ticket message text is excluded from model representations and must not be logged in full.
- Ticket data leaves the machine only through `customer-support triage --confirm-api-call` and
  `customer-support retrieve --confirm-api-call` and `customer-support support --confirm-api-call`,
  to the provider you configured. `doctor`, the tests and construction of a model never send
  requests.
- Provider error messages are reduced to the exception type and HTTP status, so echoed request
  content or credentials cannot surface in CLI output.
- The API sends ticket text to the provider only for `POST /tickets` with `confirm_api_call: true`.
  It has **no authentication**; bind it to localhost or put it behind your own gateway. API error
  bodies carry no stack traces, secrets or ticket text, and `/health` reports only whether a key is
  configured, never its value.
