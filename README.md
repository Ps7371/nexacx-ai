<div align="center">

# NexaCX AI

### Multi-Agent Customer Support Intelligence Platform

**Intelligent customer support through collaborative AI agents, RAG, response verification, and human-in-the-loop automation.**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![LangGraph](https://img.shields.io/badge/LangGraph-orchestration-1C3C3C)](#system-architecture)
[![LangChain](https://img.shields.io/badge/LangChain-LLM%20access-1C3C3C)](#technology-stack)
[![LlamaIndex](https://img.shields.io/badge/LlamaIndex-knowledge%20base-8B5CF6)](#rag-pipeline)
[![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)](#human-in-the-loop-and-sqlite-checkpointing)
[![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)](#dashboard)
[![Groq](https://img.shields.io/badge/Groq-gpt--oss--120b-F55036)](#technology-stack)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](#docker)
[![Labels](https://img.shields.io/badge/Eval%20labels-AI--annotated%2C%20not%20human--validated-F59E0B)](#evaluation)

<img src="docs/screenshots/dashboard-overview.png" alt="NexaCX AI dashboard showing saved tickets and the review queue" width="860">

</div>

> **Read this first.** NexaCX AI is a working prototype, not a production service. The full path has been
> run live only as a few single-ticket smoke tests, the evaluation labels are AI-annotated and not
> human-validated, the agent-level retrieval evaluation is incomplete, and the API has no authentication.
> Nothing is ever sent to a customer: approving a draft only records the decision.
> See [Limitations](#limitations-and-future-work).

## Contents

[Overview](#overview) · [Key features](#key-features) · [Dashboard](#dashboard) ·
[System architecture](#system-architecture) · [Four-agent workflow](#four-agent-workflow) ·
[RAG pipeline](#rag-pipeline) · [Human-in-the-loop](#human-in-the-loop-and-sqlite-checkpointing) ·
[Technology stack](#technology-stack) · [Live validation](#live-validation) · [Evaluation](#evaluation) ·
[Quick start](#quick-start) · [Configuration](#configuration) · [Docker](#docker) · [Testing](#testing) ·
[Project structure](#project-structure) · [Limitations](#limitations-and-future-work) ·
[Documentation](#documentation)

## Overview

NexaCX AI is a four-agent multi-agent customer support system built with Python, LangGraph, LangChain and
LlamaIndex. A customer message passes through four cooperating agents that triage it, retrieve the relevant
policy passages from a local knowledge base, draft a reply that may cite only that evidence, and verify
the draft against the evidence. A draft the verifier cannot confirm pauses for a human to approve or reject,
and the pause is saved in SQLite so it survives closing the server.

A FastAPI backend and a Streamlit dashboard wrap the workflow. The current application model is Groq
`openai/gpt-oss-120b`; Gemini is selectable but has not completed a live ticket (see
[Live validation](#live-validation)).

## Key features

- **Four agents in one LangGraph graph**: triage, retrieval, drafting and verification, each with a
  Pydantic-validated output.
- **Retrieval-augmented drafting**: a forced `search_knowledge_base` tool call over a local ChromaDB index,
  with LlamaIndex chunking and local `BAAI/bge-small-en-v1.5` embeddings.
- **Evidence-grounded replies**: a draft may cite only the passages that were retrieved, and cited ids are
  validated.
- **Verification beyond a single prompt**: the verifier's model-based claim check is combined with
  deterministic checks of chunk ids, quotations and figures.
- **Durable human review**: a flagged draft pauses at a LangGraph `interrupt`; approve or reject works from the
  CLI, the API and the dashboard, and deciding calls no LLM.
- **Dashboard and API**: seven Streamlit pages, a seven-message sample library, and a FastAPI backend with
  interactive `/docs`.
- **Evaluation framework**: reproducible triage, retrieval-engine and retrieval-agent evaluations with a
  read-only results page in the dashboard.
- **Cost and safety guards**: every call to the model needs an explicit confirmation
  (`--confirm-api-call` or `confirm_api_call: true`), credentials are held as `SecretStr` and never logged.
- **Docker Compose** setup with named volumes for the index, the checkpoints and the model cache.

## Dashboard

The Streamlit dashboard has seven pages: **Dashboard**, **New Ticket**, **Sample Library**, **Ticket Result**,
**Human Review**, **History** and **Evaluation Results**. It talks to the API over HTTP only.

<table>
<tr>
<td width="50%">
<img src="docs/screenshots/new-ticket.png" alt="New Ticket page with a sample message loaded into the form">
<br>
<sub><b>New ticket.</b> An editable message (here a sample loaded from the library) and a notice that submitting sends up to four provider requests.</sub>
</td>
<td width="50%">
<img src="docs/screenshots/sample-library.png" alt="Sample Library page listing realistic customer messages">
<br>
<sub><b>Sample library.</b> Seven editable customer messages with Copy and Use this query buttons.</sub>
</td>
</tr>
<tr>
<td width="50%">
<img src="docs/screenshots/ticket-result-verified.png" alt="Ticket Result page showing four agent cards and a verified draft reply">
<br>
<sub><b>Ticket result.</b> One card per agent, then the draft reply, headed as verified against the retrieved evidence.</sub>
</td>
<td width="50%">
<img src="docs/screenshots/retrieved-evidence.png" alt="Retrieved knowledge tab showing the search query and a cited policy passage">
<br>
<sub><b>Retrieved evidence.</b> The search query the retrieval agent chose and the ranked policy passages, with scores and which were cited.</sub>
</td>
</tr>
<tr>
<td width="50%">
<img src="docs/screenshots/human-review-pending.png" alt="Human Review page with one pending review, the reason it needs review, the customer message and the draft under review">
<br>
<sub><b>Review queue.</b> A draft the verifier could not confirm, waiting for a person: why it needs review, the customer message, and the draft. Produced from a deliberately contrived ticket (see below).</sub>
</td>
<td width="50%">
<img src="docs/screenshots/human-review-decision.png" alt="Ticket Result page for a ticket whose review was approved by a reviewer">
<br>
<sub><b>Review decision.</b> A draft the verifier flagged as REVIEW_REQUIRED, after a reviewer approved it. The decision is recorded; nothing is sent.</sub>
</td>
</tr>
<tr>
<td width="50%">
<img src="docs/screenshots/history.png" alt="History page listing saved tickets">
<br>
<sub><b>History.</b> Every ticket saved in the checkpoint database, newest first, filterable by status.</sub>
</td>
<td width="50%"></td>
</tr>
</table>

The screenshots were taken from the running application (Streamlit, FastAPI and the LangGraph workflow) on
saved results of live runs. The ticket-result and evidence screenshots show a saved ticket from a live run;
the review-decision screenshot shows the approved review from the Docker smoke test described under
[Live validation](#live-validation). The review-queue screenshot comes from a separate live run on a
**deliberately contrived ticket** (it demands a specific refund amount, a goodwill credit and a manager's name that
no policy contains) so that the verifier would flag the draft; it is not a typical ticket. The review was left
pending and nothing was decided. The New Ticket form is shown filled in but not submitted.

## System architecture

```mermaid
flowchart LR
    U(["Support agent<br/>in a browser"]) --> UI["Streamlit dashboard<br/>7 pages"]
    UI -- "HTTP / JSON" --> API["FastAPI backend<br/>SupportService"]
    API --> WF

    subgraph WF ["LangGraph workflow"]
        direction LR
        T["1 Triage"] --> R["2 Retrieval<br/>forced tool call"] --> D["3 Drafting"] --> V["4 Verification"]
        V -- "VERIFIED" --> E(["End"])
        V -- "REVIEW_REQUIRED" --> H{{"Human review<br/>interrupt"}} --> E
    end

    R --> KB[("ChromaDB<br/>10 policy documents")]
    WF -.-> LLM[["Groq gpt-oss-120b<br/>or Gemini"]]
    WF <--> CK[("SQLite<br/>checkpoints")]
    API -- "approve / reject<br/>(no LLM call)" --> CK
```

The same workflow is also reachable from the `customer-support` command line. The dashboard imports nothing from
the application package and reaches it only through the API; the API's service layer calls the existing
workflow functions and contains no agent, retrieval or review logic. Details:
[docs/architecture.md](docs/architecture.md).

## Four-agent workflow

| # | Agent | Input | Output | Model call |
|---|---|---|---|---|
| 1 | **Triage** | ticket id and message | one of 11 categories (`ACCOUNT`, `CANCELLATION_FEE`, `DELIVERY`, `FEEDBACK`, `INVOICE`, `NEWSLETTER`, `ORDER`, `PAYMENT`, `REFUND`, `SHIPPING_ADDRESS`, `UNKNOWN`), intent, confidence, an advisory review flag | structured output |
| 2 | **Knowledge Retrieval** | message and triage context | the search query it chose, ranked policy passages with scores, status `SUCCESS` / `NO_RESULTS` / `FAILED` | forced `search_knowledge_base` tool call, run by LangGraph's `ToolNode` |
| 3 | **Response Drafting** | message, triage, retrieved evidence | a draft reply with the ids of the sources it cites | structured output |
| 4 | **Verification** | message, triage, evidence, draft | per-claim findings and a status: `VERIFIED`, `REVIEW_REQUIRED` or `FAILED` | structured output plus deterministic evidence checks |

Routing rules:

- Drafting runs only when retrieval returned passages. With no evidence the ticket ends as `no_evidence`, and
  drafting and verification are skipped.
- Human review is triggered **only** by verification returning `REVIEW_REQUIRED`. The triage review flag is
  displayed but advisory: it does not pause or route anything.
- Verification only reports. It never rewrites or sends a draft.

## RAG pipeline

```mermaid
flowchart LR
    A["10 policy documents<br/>Markdown + front matter"] --> B["Chunking<br/>400 characters, 50 overlap"]
    B --> C["Local embeddings<br/>BAAI/bge-small-en-v1.5"]
    C --> D[("ChromaDB<br/>customer_support_kb")]
    Q["Retrieval agent<br/>search query + top_k"] --> E["Vector search<br/>top 5 by default"]
    D --> E
    E --> F["Ranked passages<br/>chunk id, policy id, score"]
    F --> G["Drafting and verification<br/>cite and check chunk ids"]
```

- **Knowledge base:** ten fictional policy documents in `data/knowledge_base/` (account access, cancellation,
  delivery, duplicate charges, feedback, invoice, newsletter, payment, refund, shipping address).
- **Indexing:** LlamaIndex splits each document into chunks with stable ids (`policy_id::chunk-NNN`); embeddings are
  computed locally; the index is a persistent ChromaDB collection built once with `kb build`.
- **Retrieval:** the retrieval agent writes its own search query and calls the tool. The search is
  unfiltered over the whole index and has **no relevance floor**, so an off-topic question still returns its
  nearest passages.
- **Grounding:** drafting sees only the retrieved chunks, and verification checks the draft against the same
  chunks; the dashboard shows which passages were cited.

## Human-in-the-loop and SQLite checkpointing

- A review is requested only when the verifier returns `REVIEW_REQUIRED` (for example an unsupported claim, a
  contradiction, a figure absent from the evidence, an unknown source, or a finding that fails evidence
  validation).
- The workflow then pauses at a LangGraph `interrupt`. The state is saved by a SQLite checkpointer, so the
  pending review survives closing the terminal, the API or the container.
- **Approve and reject call no LLM.** They resume the saved workflow through a key-free graph. A decision is
  final: deciding twice returns HTTP 409. The verification status stays `REVIEW_REQUIRED`; a decision never
  rewrites it.
- Ticket history is read from the same checkpoint database and is shared by the CLI, the API and the dashboard.

| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness and configuration checks; never returns a key |
| `POST /tickets` | run the four-agent workflow (**calls the LLM**, up to four requests; needs `confirm_api_call: true`) |
| `GET /tickets`, `GET /tickets/{thread_id}` | saved tickets and one ticket's full result (no LLM call) |
| `GET /reviews/pending` | drafts waiting for a human decision (no LLM call) |
| `POST /reviews/{thread_id}/approve`, `.../reject` | record the decision, with an optional note (no LLM call) |
| `GET /docs`, `/redoc`, `/openapi.json` | interactive documentation and schema |

## Technology stack

| Layer | Technology |
|---|---|
| Language, packaging | Python 3.11, [uv](https://docs.astral.sh/uv/) |
| Orchestration, LLM access | LangGraph, LangChain |
| Knowledge base | LlamaIndex, ChromaDB, `BAAI/bge-small-en-v1.5` embeddings (local, Hugging Face) |
| LLM providers | Groq (current application model: `openai/gpt-oss-120b`); Gemini (selectable, not live-validated) |
| Workflow state | SQLite checkpoints |
| Backend, dashboard | FastAPI, Streamlit |
| Validation, CLI | Pydantic, Typer + Rich |
| Quality | Pytest, Ruff |
| Deployment | Docker, Docker Compose |

The only external services are the LLM provider APIs, used with your own key and quota.

## Live validation

Controlled runs of the real application, with no fake agents, against Groq `openai/gpt-oss-120b`. Each is a
**single-ticket smoke test, not an evaluation**: it shows the path works and says nothing about accuracy or
reliability. The automated test suite below is separate and uses fake models.

| Run | What was exercised | Result |
|---|---|---|
| Streamlit → FastAPI → LangGraph (2026-12-23) | One invoice ticket submitted from the dashboard; all four agents ran live. | 4 LLM requests, all HTTP 200, 8,785 tokens, no retries. Triage `INVOICE` (confidence 0.97), retrieval `SUCCESS` (5 passages), draft `GENERATED`, verification `VERIFIED` (0 unsupported claims). |
| Live human review (2026-12-23) | The verifier itself returned `REVIEW_REQUIRED` on a cancellation ticket; the review was rejected in the dashboard, then the API was restarted. | 4 LLM requests, 10,761 tokens. The rejection and its note were saved; the ticket was identical after the restart with no LLM request; approving or rejecting again returned HTTP 409. |
| Docker, Docker Desktop on linux/amd64 (2026-12-23) | One invoice ticket through the containers, then `docker compose down` and `up`. | HTTP 201 in 26.6 s. Triage `INVOICE` (0.99), retrieval `SUCCESS`, verification `REVIEW_REQUIRED` (one blocking unsupported claim). The pending review survived the restart, was approved through the API with no LLM activity, and the approval survived another restart. |
| Review queue, contrived ticket (2026-12-24) | One deliberately unreasonable refund ticket submitted through the API on a copy of the ticket database, to obtain a pending review for the screenshot. | All four agents ran live. Triage `REFUND` (0.97); verification `REVIEW_REQUIRED` (0 unsupported claims, 1 issue); the review appeared in the pending queue and was left undecided. The draft itself declined the unsupported requests. |

**Gemini has never completed a ticket.** Both Gemini models tried returned HTTP 503 on the first request, so
Gemini support is unproven end to end. An earlier `gpt-oss-20b` run through the application failed at
verification with HTTP 400 (cause unconfirmed).

**Not verified:** rejecting a review inside Docker, more than one ticket in Docker, memory use while a ticket
runs, and arm64. A review requested by the real verifier is uncommon on ordinary tickets, and it was not possible to
trigger it on demand with a realistic message; the 2026-12-24 review needed a deliberately contrived one.

## Evaluation

**Method.** Three evaluations, each separate from the application workflow:

- **Triage** scores Agent 1 alone on 200 fictional test tickets (a further 40 are held for development).
- **Retrieval engine** scores the local retriever with the raw ticket text as the query, with no LLM involved.
- **Retrieval agent** scores Agent 2 (its own query and tool call) and compares it with the retriever baseline on
  the same tickets.

The labels are **AI-reviewed, not human-validated.** The tickets are LLM-drafted and follow the project's
written category guide, so the scores measure adherence to that guide, not real customer behaviour. The
repository contains the workflow for independent human validation, but no human annotation has been performed.
The datasets and raw per-ticket predictions are private; only the aggregate reports of the three runs below are
published under `data/evaluation/results/`.

**Model note.** The triage and agent-level runs used Groq `openai/gpt-oss-20b`, the baseline model named in the
evaluation manifest. That is a historical evaluation configuration, not the current application model
(`openai/gpt-oss-120b`), so these numbers do not describe the model the application now uses.

**Results** (all on AI-annotated labels):

| Evaluation | Scope | Result |
|---|---|---|
| **Triage** (Agent 1) | 200 tickets completed over four execution sessions with an identical checked configuration | **Strict accuracy 90.5%** (181/200, Wilson 95% CI 85.6% to 93.8%); macro-precision 91.5%, macro-recall 92.4%, macro-F1 91.7% |
| **Retrieval engine** | 176 scorable queries (200 run, 24 without an expected policy), 5 chunks retrieved | see the table below |
| **Retrieval agent** | **Incomplete:** 83 of 176 selected tickets completed (1 failed, 92 not attempted) before the provider's rate limit (HTTP 429) stopped the run | on the 84 attempted tickets at K=5: Recall 0.911, MRR 0.885, NDCG 0.867, against 0.934, 0.889 and 0.879 for the retriever on the same tickets; the 95% intervals of the differences include zero |

Retrieval engine, per cutoff K:

| K | Precision@K | Recall@K | MRR | Hit Rate@K | NDCG@K |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.847 | 0.772 | 0.847 | 0.847 | 0.847 |
| 3 | 0.354 | 0.935 | 0.902 | 0.972 | 0.892 |
| **5** | **0.216** | **0.946** | **0.903** | **0.977** | **0.897** |

Precision@K divides by K even though K chunks cover fewer than K distinct policies, so it cannot reach 1.0; compare
it only between runs with the same K.

**What the results say.**

- Triage: 90.5% strict accuracy against 200 AI-reviewed labels, from one configuration. Per-category intervals
  are wide because each category has only 12 to 30 tickets.
- Retrieval engine: the expected policy appeared in the top five for 97.7% of the 176 scorable queries
  (Hit Rate@5 0.977), on a small ten-document knowledge base.
- The agent-level run is **not** a completed evaluation and must not be read as a result over all 176 tickets.

**Not evaluated:** the verification agent's accuracy, drafting quality, end-to-end behaviour, Gemini, and the current
`gpt-oss-120b` application model.

<div align="center">
<img src="docs/screenshots/evaluation-results.png" alt="Evaluation Results page showing the triage evaluation" width="760">
<br>
<sub><b>Evaluation Results page.</b> A read-only view of the saved reports; nothing is recalculated and no model is called.</sub>
</div>

Methods and limits: [docs/evaluation/retrieval_evaluation.md](docs/evaluation/retrieval_evaluation.md),
[docs/evaluation/labeling_guidelines.md](docs/evaluation/labeling_guidelines.md) and
[docs/evaluation/human_validation.md](docs/evaluation/human_validation.md).

## Quick start

**Prerequisites:** [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.11
(`uv python install 3.11`). The commands use Windows PowerShell; replace `Copy-Item` with `cp` on other shells.
A Groq API key is needed only to submit tickets.

```powershell
git clone https://github.com/Ps7371/nexacx-ai.git
cd nexacx-ai

# install the application, the dashboard and the development tools
uv sync --locked --group dev --extra workflow --extra retrieval --extra embeddings --extra groq --extra gemini --extra checkpointing --extra api --extra ui

# configure: copy the template, then set GROQ_API_KEY and GROQ_MODEL=openai/gpt-oss-120b in .env
Copy-Item .env.example .env

# check the setup (local checks only: no network, no key needed)
uv run customer-support doctor

# build the knowledge-base index once (downloads the embedding model on first use)
uv run customer-support kb build
```

Run the backend and the dashboard in two terminals:

```powershell
uv run uvicorn customer_support.api.app:create_app --factory --port 8000   # API docs: http://127.0.0.1:8000/docs
uv run streamlit run frontend/streamlit_app.py                              # dashboard: http://localhost:8501
```

**Submitting a ticket calls your LLM provider (up to four requests) and may cost money.** The dashboard's
*Submit ticket* button and `POST /tickets` with `confirm_api_call: true` are the only entry points to the model;
everything else in the dashboard and the API makes no LLM call.

The command line offers the same workflow (this also calls the provider):

```powershell
uv run customer-support support --ticket-id T-001 --thread-id th-001 --message "I have not received my invoice." --confirm-api-call --review
uv run customer-support review-status                       # list reviews waiting for a decision (no LLM)
uv run customer-support resume-review --thread-id th-001    # decide a saved review (no LLM)
```

## Configuration

Copy `.env.example` to `.env`. `.env` is git-ignored; never commit it. Relative paths resolve against the project root.

| Variable | Default in `.env.example` | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `groq` | `groq` or `gemini` |
| `GROQ_API_KEY`, `GROQ_MODEL` | placeholders | Groq credentials and model; set the model to `openai/gpt-oss-120b` |
| `GOOGLE_API_KEY`, `GEMINI_MODEL` | placeholders | Gemini credentials and model (not live-validated) |
| `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL` | `huggingface`, `BAAI/bge-small-en-v1.5` | local embeddings |
| `EMBEDDING_DEVICE`, `EMBEDDING_BATCH_SIZE` | `cpu`, `32` | embedding runtime |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | `400`, `50` | knowledge-base chunking |
| `CHROMA_COLLECTION_NAME` | `customer_support_kb` | vector collection name |
| `KNOWLEDGE_BASE_DIR`, `VECTOR_DB_DIR`, `CHECKPOINT_DB_PATH`, `EVALUATION_DIR`, `MODEL_CACHE_DIR` | under `data/` | storage locations |
| `API_CORS_ORIGINS` | empty | browser origins allowed to call the API directly (CORS is off by default) |
| `SUPPORT_API_URL` | `http://127.0.0.1:8000` | where the dashboard finds the API |
| `APP_ENV`, `LOG_LEVEL` | `development`, `INFO` | in `production`, the key for the selected provider is required |

## Docker

```powershell
docker compose build
docker compose run --rm api customer-support kb build   # one time: build the index into the volume
docker compose up -d                                    # API http://localhost:8000/docs, dashboard http://localhost:8501
```

What was verified on Docker Desktop (linux/amd64): the image build (2.80 GB, CPU-only PyTorch on Linux), the
index build into a volume, health checks for both services, the dashboard reaching the API, the index, checkpoint
database and model cache surviving `docker compose down` and `up`, one live ticket with approval, and the
read-only evaluation-results mount used by the dashboard.

- The compose file reads your local `.env` for the **API container only** and publishes both ports on `127.0.0.1`,
  because neither service has authentication.
- Three named volumes hold the index, the SQLite checkpoints and the model cache. `docker compose down` keeps
  them; `down -v` deletes them, including the ticket history.
- Do not paste the output of a plain `docker compose config`, which prints resolved environment values; use
  `docker compose config -q`.
- Not verified in Docker: rejecting a review, more than one ticket, memory while a ticket runs, and arm64.

## Testing

```powershell
uv run pytest -v
uv run ruff check .
uv run ruff format --check .
```

The suite is offline: it uses fakes and temporary directories, so it makes no live model calls. The most recent
local run collected 1,240 tests: **1,239 passed and 1 failed**. The failure is
`test_nothing_in_the_real_evaluation_directory_was_written_by_these_tests`, a guard that fails when a
`human_validation/` folder already exists under the local `data/evaluation/`. That folder is a leftover of earlier
local work and is Git-ignored, so the failure reflects the state of one machine, not a defect in the code.

The live Streamlit, FastAPI and LangGraph runs in [Live validation](#live-validation) were manual and are not part
of this suite. Test counts change as the project changes; re-run the suite for the current figure.

## Project structure

```text
nexacx-ai/
├── src/customer_support/         # Python package (package and CLI keep their original names)
│   ├── agents/                   #   triage, retrieval, drafting, verification
│   ├── graph/                    #   LangGraph workflow, human review, SQLite checkpointing
│   ├── knowledge/                #   loading, chunking, embeddings, ChromaDB index, retriever
│   ├── api/                      #   FastAPI backend and service layer
│   ├── evaluation/               #   datasets, metrics, evaluation runners
│   ├── llm/, prompts/, tools/    #   provider factory, agent prompts, the search tool
│   └── cli.py                    #   `customer-support` command
├── frontend/                     # Streamlit dashboard (talks to the API over HTTP only)
├── data/
│   ├── knowledge_base/           #   10 fictional policy documents
│   └── evaluation/results/       #   published aggregate reports for three evaluation runs
├── docs/                         # architecture, evaluation documentation, screenshots
├── examples/durable_hitl_demo/   # reproducible two-process review pause-and-resume demo
├── tests/                        # unit and integration tests (offline)
├── Dockerfile, docker-compose.yml
└── pyproject.toml, uv.lock, .env.example
```

## Limitations and future work

**Limitations**

- **No authentication or authorization, and no rate limiting.** Run the API and dashboard on localhost (the Docker
  setup binds `127.0.0.1`) or behind your own gateway. A submitted ticket costs money.
- **Gemini has not completed a live ticket.** Its support is implemented but unverified end to end.
- **Verification is model-assisted.** It is not a guarantee of factual correctness, and human review appears only
  when the verifier asks for it.
- **The triage review flag is advisory.** It is shown but does not trigger human review on its own.
- **Live validation is small:** single-ticket smoke tests. The automated tests use fake chat models and do not
  measure model behaviour.
- **Evaluation is preliminary:** AI-reviewed labels, LLM-drafted English single-turn tickets, one run per
  configuration, and an **incomplete** agent-level retrieval evaluation (83 of 176 tickets).
- Retrieval has no relevance floor; `no_evidence` and `failed` tickets never enter human review.
- No email or messaging integration and no draft editing; the checkpoint database is the only history store
  (no deletion, no search).

**Possible next steps (not started)**

- Add API authentication and rate limiting.
- Complete the 176-ticket agent-level retrieval evaluation (it needs paid provider calls and a quota that lasts).
- Validate Gemini end to end, and re-run the evaluations with the current application model.
- Have people validate the evaluation labels, using the human-validation workflow already in the repository.
- Add evaluations for verification and for the end-to-end workflow.
- Route triage-flagged tickets to human review (deliberately deferred).

## Documentation

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | component-level architecture and data contracts |
| [docs/evaluation/retrieval_evaluation.md](docs/evaluation/retrieval_evaluation.md) | retrieval metrics, aggregation policy and limits |
| [docs/evaluation/labeling_guidelines.md](docs/evaluation/labeling_guidelines.md) | the written rules the triage labels follow |
| [docs/evaluation/human_validation.md](docs/evaluation/human_validation.md) | the independent human-validation workflow |
| [examples/durable_hitl_demo/](examples/durable_hitl_demo/) | a reproducible two-process review pause and resume |
| [data/evaluation/results/](data/evaluation/results/) | the published aggregate evaluation reports |

`pyproject.toml` declares the MIT license; a separate `LICENSE` file has not been added yet.
