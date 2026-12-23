# NexaCX AI

### Multi-Agent Customer Support Intelligence Platform

**Intelligent customer support through collaborative AI agents, RAG, response verification, and human-in-the-loop automation.**

![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-1c3c3c)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Streamlit](https://img.shields.io/badge/dashboard-Streamlit-ff4b4b)

NexaCX AI is a four-agent multi-agent customer support system built with Python, LangGraph,
LangChain and LlamaIndex. It triages a customer ticket, retrieves the relevant policy passages from a
knowledge base, drafts a reply that cites only that evidence, verifies the draft against the evidence,
and sends anything uncertain to a human reviewer. **Nothing is ever sent to a customer**: approving a
draft only records the decision.

> **Status: working prototype.** The full path (dashboard, API, four agents, human review, Docker) has
> been run live, but only as a handful of single-ticket smoke tests. The evaluation results below are
> preliminary and use AI-assisted labels that no person has validated. See [Limitations](#limitations).

## How it works

```mermaid
flowchart TD
    U([Support agent]) --> UI[Streamlit dashboard]
    UI -- "HTTP / JSON" --> API[FastAPI backend]
    API --> WF

    subgraph WF [LangGraph workflow]
        direction LR
        A1[1 Triage] --> A2[2 Retrieval<br/>forced tool call] --> A3[3 Drafting] --> A4[4 Verification]
        A4 -- "VERIFIED" --> E([End])
        A4 -- "REVIEW_REQUIRED" --> H{{Human review<br/>approve or reject}} --> E
    end

    WF -.-> LLM[[Groq or Gemini]]
    WF --> KB[(ChromaDB<br/>10 policy documents)]
    WF <--> CK[(SQLite checkpoints)]
```

| # | Agent | What it does |
|---|---|---|
| 1 | **Triage** | Classifies the ticket: category, intent, confidence and an advisory review flag. |
| 2 | **Knowledge Retrieval** | Makes a forced `search_knowledge_base` tool call and returns the top-ranked policy passages. |
| 3 | **Response Drafting** | Writes a reply that may cite only the retrieved passages. |
| 4 | **Verification** | Checks the draft claim by claim against the evidence and returns `VERIFIED` or `REVIEW_REQUIRED`. |

- **Human review is conditional.** It is triggered only when verification returns `REVIEW_REQUIRED`. The
  workflow pauses at a LangGraph `interrupt`, and the pause is saved in SQLite, so it survives closing
  the server or the terminal.
- **Deciding a review calls no LLM.** Approve or reject resumes the saved workflow without re-running any
  agent. A decision is final; deciding twice returns HTTP 409.
- If retrieval finds nothing, drafting and verification are skipped and the ticket ends as `no_evidence`.

## Key features

- Four cooperating agents in one LangGraph graph, each with a structured, validated output (Pydantic).
- Retrieval-augmented generation over a local knowledge base: LlamaIndex, ChromaDB and local
  `BAAI/bge-small-en-v1.5` embeddings. No paid cloud services beyond your chosen LLM provider.
- Evidence-grounded drafting with source ids, and a verifier that adds deterministic checks (chunk ids,
  quotations, figures) to its model-based review.
- Durable human-in-the-loop approval backed by SQLite checkpoints, available from the CLI, the API and the
  dashboard.
- FastAPI backend (`/tickets`, `/reviews/...`, `/health`, interactive `/docs`) and a Streamlit dashboard
  with a library of seven sample tickets and a read-only evaluation-results page.
- A reproducible evaluation framework for triage and retrieval (see [Evaluation](#evaluation)).
- Docker Compose setup with named volumes for the index, the checkpoints and the model cache.
- Credentials are held as `SecretStr` and are never printed or logged. The CLI refuses to call an LLM
  without an explicit `--confirm-api-call`.

## Technology stack

| Layer | Technology |
|---|---|
| Language, packaging | Python 3.11, [uv](https://docs.astral.sh/uv/) |
| Orchestration, LLM access | LangGraph, LangChain |
| LLM providers | Groq (current application model: `openai/gpt-oss-120b`); Gemini is supported but unproven (see [Limitations](#limitations)) |
| Knowledge base | LlamaIndex, ChromaDB, `BAAI/bge-small-en-v1.5` embeddings (local) |
| Workflow state | SQLite checkpoints |
| Backend, dashboard | FastAPI, Streamlit |
| Validation, CLI | Pydantic, Typer + Rich |
| Quality | Pytest, Ruff |
| Packaging for deployment | Docker, Docker Compose |

## Live validation

Controlled runs of the real application (no fake agents) against Groq `openai/gpt-oss-120b`. Each is a
**smoke test of a single ticket, not an evaluation**: it shows that the path works, and says nothing about
accuracy or reliability.

| Run | What was exercised | Result |
|---|---|---|
| Dashboard → API → workflow (2026-12-23) | One ticket submitted from the dashboard; all four agents ran live. | 4 LLM requests, all HTTP 200, no retries. Triage `INVOICE` (confidence 0.97), retrieval `SUCCESS` (5 passages), draft `GENERATED`, verification `VERIFIED`. |
| Live human review (2026-12-23) | The verifier itself returned `REVIEW_REQUIRED` on a cancellation ticket; the review was rejected in the dashboard, then the API was restarted. | Rejection and note were saved; the ticket was identical after the restart with no LLM request; approving or rejecting again returned HTTP 409. |
| Docker (Docker Desktop, linux/amd64) | One ticket through the containers, then `docker compose down` and `up`. | Triage `INVOICE`, retrieval `SUCCESS`, verification `REVIEW_REQUIRED`; the pending review survived the restart, was approved through the API with no LLM activity, and the approval survived another restart. The image is 2.80 GB. |

Not verified: rejecting a review inside Docker, more than one ticket in Docker, memory use while a ticket
runs, arm64, and Gemini end to end.

## Evaluation

All evaluation results are **preliminary**: the labels and relevance judgments are AI-assisted, and **no
human has validated them**. They are not a verified benchmark. The evaluation datasets and raw
per-ticket predictions are kept private and are not in this repository; only the aggregate reports for the
three runs below are published, under `data/evaluation/results/`.

| Evaluation | Scope | Headline result |
|---|---|---|
| **Triage** (Agent 1) | 200 fictional tickets, Groq `openai/gpt-oss-20b` (the baseline named in the evaluation manifest) | Strict accuracy 90.5% (181/200, Wilson 95% CI 85.6% to 93.8%); macro-F1 91.7%. Completed over four execution sessions with an identical checked configuration. |
| **Retrieval engine** (local, no LLM) | 176 scorable queries, 5 chunks retrieved | Recall@5 0.946, Hit Rate@5 0.977, MRR 0.903, NDCG@5 0.897. |
| **Retrieval agent** (Agent 2) | 176 tickets selected, `openai/gpt-oss-20b` | **Incomplete.** The run stopped at the provider's rate limit (HTTP 429): 83 of 176 tickets completed, 1 failed, 92 not attempted. On the tickets reached, Recall@5 0.911 and MRR 0.885, against 0.934 and 0.889 for the retriever baseline on the same tickets. The 95% intervals of those differences include zero. |

The dashboard's **Evaluation Results** page shows these three reports read-only. The datasets are
fictional, LLM-drafted and follow the project's own category guide, so they measure adherence to that
specification, not real customer behaviour. Methods and limits: [docs/evaluation/](docs/evaluation/).

## Getting started

**Prerequisites:** [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.11
(`uv python install 3.11`). The commands below use Windows PowerShell; on other shells, replace
`Copy-Item` with `cp`. A Groq API key is needed only to submit tickets.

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
*Submit ticket* button and `POST /tickets` (with `confirm_api_call: true`) are the only entry points to
the model; everything else in the dashboard and API makes no LLM call.

Or use the command line (this also calls the provider):

```powershell
uv run customer-support support --ticket-id T-001 --thread-id th-001 --message "I have not received my invoice." --confirm-api-call --review
uv run customer-support review-status          # list reviews waiting for a decision (no LLM)
uv run customer-support resume-review --thread-id th-001   # decide a saved review (no LLM)
```

### Docker

```powershell
docker compose build
docker compose run --rm api customer-support kb build   # one time: build the index into the volume
docker compose up -d                                    # API http://localhost:8000/docs, dashboard http://localhost:8501
```

The compose file reads your local `.env` for the API container only and publishes both ports on
`127.0.0.1`. `docker compose down` keeps the named volumes; `down -v` deletes them, including the ticket
history. Do not paste the output of a plain `docker compose config`, which prints resolved environment
values; use `docker compose config -q`.

### Tests

```powershell
uv run pytest -v
uv run ruff check .
```

The suite uses fake chat models and makes no network calls, so it needs no API key. In the latest full
run on the development machine, **1,238 tests passed and 1 failed**. The failing test checks the
repository's own `.gitignore` rules and predates the current ignore policy; it is awaiting a fix.
The private evaluation datasets are not in this repository, so the roughly 90 tests that read them
cannot pass in a fresh clone (they need those files); the rest do.

## Project structure

```text
nexacx-ai/
├── src/customer_support/     # Python package (the package and CLI keep their original names)
│   ├── agents/               #   triage, retrieval, drafting, verification
│   ├── graph/                #   LangGraph workflow, human review, SQLite checkpointing
│   ├── knowledge/            #   loading, chunking, embeddings, ChromaDB index, retriever
│   ├── api/                  #   FastAPI backend
│   ├── evaluation/           #   datasets, metrics, evaluation runners
│   ├── llm/, prompts/, tools/#   provider factory, agent prompts, the knowledge-base search tool
│   └── cli.py                #   `customer-support` command
├── frontend/                 # Streamlit dashboard (talks to the API over HTTP only)
├── data/
│   ├── knowledge_base/       #   10 fictional policy documents
│   └── evaluation/results/   #   published aggregate reports for three evaluation runs
├── docs/                     # architecture and evaluation documentation
├── examples/durable_hitl_demo/   # reproducible two-process review pause and resume demo
├── tests/                    # unit and integration tests (offline)
├── Dockerfile, docker-compose.yml
└── pyproject.toml, uv.lock, .env.example
```

Further reading: [docs/architecture.md](docs/architecture.md),
[docs/evaluation/retrieval_evaluation.md](docs/evaluation/retrieval_evaluation.md),
[docs/evaluation/labeling_guidelines.md](docs/evaluation/labeling_guidelines.md),
[docs/evaluation/human_validation.md](docs/evaluation/human_validation.md) and
[examples/durable_hitl_demo/](examples/durable_hitl_demo/).

## Limitations

- **No authentication or authorization, and no rate limiting.** Run the API and dashboard on localhost (the
  Docker setup binds `127.0.0.1`) or behind your own gateway. A submitted ticket costs money.
- **Verification is model-assisted.** It is not a guarantee of factual correctness. Human review appears
  only when the verifier asks for it; this is uncommon and cannot be triggered on demand.
- **Live validation is small:** single-ticket smoke tests on Groq `openai/gpt-oss-120b`. Gemini has never
  completed a ticket (the two models tried returned HTTP 503), so Gemini support is unproven end to end.
- **Evaluation is preliminary.** Labels are AI-assisted and not human-validated, the datasets are
  LLM-drafted, English-only and single-turn, and the agent-level retrieval evaluation is incomplete
  (83 of 176 tickets).
- The tests use fake chat models, so they do not measure model behaviour.
- Retrieval has no relevance floor, so an off-topic question still receives its nearest passages and a
  drafted reply. The triage review flag is advisory and does not route the workflow.
- There is no email or messaging integration, no draft editing, and no history store apart from the
  checkpoint database (no deletion, no search).
- The evaluation datasets and per-ticket predictions are not published (see [Tests](#tests) for the
  effect on a fresh clone), and the dashboard's agent-level section needs the unpublished
  per-ticket file, so in a fresh clone that tab shows "These results cannot be shown".
