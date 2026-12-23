# Architecture

Legend: **[Phase 1]**, **[Phase 2]**, **[Phase 3A]**, **[Phase 3B]**, **[Phase 3C]**, **[Phase 4A]**, **[Phase 4B]** and **[Phase 4C]** and **[Phase 4D]** = implemented. **[Planned]** = designed but not
yet implemented; nothing marked *Planned* exists in the code today. All four agents (triage,
retrieval, drafting, verification) exist and a flagged draft can pause for a human approve/reject
(Phase 4C) and the pause is checkpointed in SQLite so it survives a restart (Phase 4D); customer
sending and draft editing do not exist, so the full system is **not** finished.

## 1. Overview

A ticket flows through four cooperating agents orchestrated as a LangGraph state graph. Retrieval
uses a local LlamaIndex knowledge base backed by ChromaDB with local Hugging Face embeddings.
Generation uses Groq or Gemini through LangChain. **[Phase 4C]** A reviewer can approve or reject a
flagged draft (the run pauses with `interrupt()`) **[Phase 4D]** and the checkpoint is stored in
SQLite, so a paused run survives a restart. **[Planned]** Editing a draft does not exist yet (the
diagram below shows the target design).

```text
            +--------+   +-----------+   +---------+   +--------------+
 Ticket --> | Triage |-->| Retrieval |-->| Drafting|-->| Verification |--+
            +--------+   +-----------+   +---------+   +--------------+  |
                 |                                           |           |
                 | low confidence / UNKNOWN                  | failed or |
                 v                                           v uncertain |
            +--------------------- Human approval <------------+         |
                                   (approve / reject / edit)             |
                                          |                              |
                                          +-------------> Final reply <--+ (passed)
```

## 2. What exists in Phase 1

| Component | File | Notes |
|---|---|---|
| Settings | `config.py` | Pydantic Settings; env + `.env`; path resolution from project root; production key validation. **[Phase 1]** |
| Schemas | `schemas.py` | `TicketInput`, `TriageResult`, `RetrievedChunk`, `DraftResponse`, `VerificationResult`, `ApprovalDecision`. **[Phase 1]** |
| Exceptions | `exceptions.py` | `CustomerSupportError` hierarchy. **[Phase 1]** |
| Logging | `logging_config.py` | Stdlib logging with credential redaction. **[Phase 1]** |
| CLI | `cli.py`, `__main__.py` | `--help`, `--version`, `doctor` (local checks only). **[Phase 1]** |

The schemas are intentionally plain Pydantic models so they can later be used as (parts of) the
LangGraph state.

## 2b. What exists in Phase 2

```text
 CLI `triage --confirm-api-call`
        |
        v
 graph.builder.build_graph() ----> StateGraph(SupportState):  START -> triage -> END
        |                                         |
        | creates                                 | triage node calls
        v                                         v
 agents.triage.TriageAgent  <-------------- agent.triage(ticket)
        |  uses prompts.triage (system prompt + ticket formatting)
        |  chat_model.with_structured_output(TriageResult, include_raw=True)
        v
 llm.factory.create_chat_model(settings)       <- the only provider-aware code
        |-- langchain_groq.ChatGroq                  (LLM_PROVIDER=groq)
        `-- langchain_google_genai.ChatGoogleGenerativeAI   (LLM_PROVIDER=gemini)
```

| Component | File | Notes |
|---|---|---|
| Provider factory | `llm/factory.py` | One function, `create_chat_model`. Imports only the selected provider lazily; validates key + model (`ConfigurationError`); wraps init failures in `ModelError`; temperature 0, 30 s timeout, 2 bounded retries; no network on construction; no provider fallback. **[Phase 2]** |
| Provider adapters | `langchain_groq`, `langchain_google_genai` | Third-party LangChain integrations, used unchanged behind the factory. **[Phase 2]** |
| Triage agent | `agents/triage.py` | Provider-independent. Validates structured output against `TriageResult`; empty, malformed or invalid output and provider errors raise `ModelError` (message contains the exception type/HTTP status only). `UNKNOWN` forces `requires_human_review=True`. Confidence is the model's heuristic; no threshold is applied. **[Phase 2]** |
| Triage prompt | `prompts/triage.py` | System prompt kept apart from logic; ticket text is wrapped in tags and treated as data. **[Phase 2]** |
| Graph state | `graph/state.py` | `SupportState` TypedDict: `ticket`, `triage_result`, `workflow_error` (all optional). **[Phase 2]** |
| Graph | `graph/builder.py` | `build_graph(agent=None)` compiles the graph; `run_triage(ticket, graph)` runs it. Expected failures (`CustomerSupportError`) are recorded in `workflow_error` with no fabricated result; `run_triage` turns them into `WorkflowError`. No checkpointer, no interrupts. **[Phase 2]** |
| CLI | `cli.py` | `triage` command; refuses to initialize or call any model without `--confirm-api-call`. **[Phase 2]** |

Extending the graph: later phases add fields to `SupportState` (retrieved context, draft,
verification result, approval status) and register more nodes/edges in `build_graph`, taking the
shared `create_chat_model` for any LLM-backed agent.

Structured-output compatibility depends on the selected model, not just the provider; this is
verified only by live use, which the automated tests deliberately never do.

## 2c. What exists in Phase 3A: ingestion and indexing only

```text
 data/knowledge_base/*.md                                  (10 fictional policies)
        |  knowledge/loader.py     validate front matter, stable ids, all-or-nothing
        v
 LlamaIndex Document (doc_id = policy_id, metadata: category, source_file, version, ...)
        |  knowledge/chunker.py    SentenceSplitter 400 / 50 (initial baseline), stable chunk ids
        v
 TextNode chunks  (policy_id::chunk-NNN, metadata preserved, SOURCE/PREV/NEXT links)
        |  knowledge/embeddings.py HuggingFaceEmbedding(BAAI/bge-small-en-v1.5), local, CPU
        v                          (injected explicitly; global LlamaIndex Settings untouched)
 vectors computed first, then
        |  knowledge/indexer.py    chromadb.PersistentClient + ChromaVectorStore + VectorStoreIndex
        v
 data/vector_db/  collection `customer_support_kb` (cosine; records model, dimension, chunking,
                  document fingerprint)
```

| Component | Behaviour |
|---|---|
| Loader | Rejects empty files, bad/missing/unknown front matter, invalid categories (must be a triage category, not `UNKNOWN`), duplicate `policy_id`s, unreadable and non-`.md` files. Reports all problems at once; never logs document text. |
| Chunker | Per-document chunks, whitespace and exact-duplicate chunks dropped, ids stable across runs. Settings from `CHUNK_SIZE` / `CHUNK_OVERLAP`. |
| Embeddings | Lazy import and load; missing package, unavailable model files and wrong dimension raise `ModelError`; no fallback provider. BGE query instruction is configured on the model for future query embedding; documents are embedded without it. |
| Indexer | `build_knowledge_base`, `get_index_status`, `load_index`. Default build skips a populated collection (model not loaded) and warns about stale documents/settings; refuses an index built with a different embedding model; `rebuild` embeds first, then replaces only the designated collection; failed writes remove the incomplete collection. |
| CLI | `kb build [--rebuild]`, `kb status` (status never loads the model). |

Not part of Phase 3A: query-time retrieval (added in 3B, below).

## 2d. What exists in Phase 3B: retrieval service and evaluation

```text
 kb query / kb sanity / KnowledgeRetriever.retrieve(query, category, top_k)
        |  validate query (non-blank, <= 2000 chars), top_k (1..20), category
        v
 knowledge/retriever.py  KnowledgeRetriever
        |  loads once:  embeddings.create_embedding_model  (local BGE-small, cached weights)
        |               indexer.open_index  (validates, never creates/rebuilds anything)
        v
 LlamaIndex VectorIndexRetriever(similarity_top_k, MetadataFilters(category == X))
        |  query embedded with the model's own BGE query instruction (applied once)
        v
 ChromaVectorStore.query  (cosine distance d)  ->  adapter score = exp(-d)
        v
 list[RetrievedChunk]   rank, source, policy_id, category, score + exact distance/similarity
```

| Component | Behaviour |
|---|---|
| `indexer.open_index` | Opens the persisted collection with a new Chroma client. Errors: missing/empty collection (message names `kb build`), stored embedding model != configured, stored dimension != model output. Warnings: documents or chunk settings changed since the build. Does not create a database when none exists. `load_index` is a thin wrapper kept for Phase 3A callers. |
| `retriever.KnowledgeRetriever` | Lazy-loads model + index on first valid call. Invalid arguments are rejected before anything is loaded. Backend failures become `RetrievalError` without the underlying message; chunks lacking `policy_id`/`category`/`source_file` are an error, not skipped. |
| Category filtering | Equality filter on the stored primary `category` metadata. `None`/`UNKNOWN` = unfiltered; no match = empty result (no fallback). `related_categories` is stored but not used for filtering. |
| Scores | Chroma stores cosine distance; the installed LlamaIndex adapter returns `exp(-distance)`. That is `relevance_score` (higher = better, ~0.135-1, order preserved, not a probability). Raw `backend_score`, `cosine_distance`, `cosine_similarity` and `score_type` are kept in metadata. `RetrievedChunk` was not changed. |
| `evaluation/retrieval_metrics.py` | Precision@K (denominator K), Recall@K, MRR, Hit Rate@K, binary NDCG@K at policy level (chunks de-duplicated to the best-ranked occurrence). Invalid input (no expected labels, bad K) raises. |
| `evaluation/sanity.py` + `data/evaluation/retrieval_sanity.jsonl` | 31 curated queries, validated against the real policy ids; each run writes a new `data/evaluation/results/sanity_<run id>.json` and never overwrites. A development smoke check, not the final benchmark. |
| CLI | `kb query`, `kb sanity` (explicit commands; never run by `doctor`, startup or tests). |

Note on files: Chroma rewrites its internal files whenever a database is opened (even for
`kb status`), so file hashes change without any change to the stored data; logical content is
what counts and is unchanged by retrieval.

Not part of Phase 3B (the tool, agent and graph nodes arrived in 3C, below): score thresholds,
reranking, and chunk-level evaluation remain unimplemented.

## 2e. What exists in Phase 3C: Agent 2 and LLM tool calling

```text
 TicketInput
     v
 triage (Agent 1, with_structured_output)  ->  TriageResult
     |  workflow_error -> END
     v
 retrieval_agent (Agent 2)   chat_model.bind_tools([search_knowledge_base], tool_choice="search_knowledge_base")
     |  the model's real AIMessage with exactly one tool call  ->  state.retrieval_messages
     |  no/invalid/multiple tool calls -> workflow_error, retrieval_status=FAILED -> END
     v
 tools = langgraph.prebuilt.ToolNode(messages_key="retrieval_messages")
     |  runs search_knowledge_base(query, top_k) -> KnowledgeRetriever.retrieve(query, category=None, top_k)
     |  appends ToolMessage(tool_call_id = the AIMessage's call id)
     v
 retrieval_capture
        validates the ToolMessage, parses JSON, builds RetrievedChunk objects
        SUCCESS | NO_RESULTS (successful, empty) | FAILED (tool error / invalid output)
```

| Component | Behaviour |
|---|---|
| `tools/knowledge_base.py` | `search_knowledge_base`; model-visible args `query` and `top_k` (1-20, default 5) only. Output: JSON `{status, query, top_k, category_filter: null, count, score_type, results[...]}`. Empty retrieval is `count: 0` (successful). Failures raise `ToolException` with sanitized messages (no ticket text, no secrets). `parse_search_result` re-validates the output into `RetrievedChunk`, rejecting malformed results rather than dropping them. |
| `agents/retrieval.py` | `RetrievalAgent` uses `create_chat_model(settings)` (shared with triage) and a forced named tool choice. Accepts only an `AIMessage` with exactly one tool call: expected name, non-empty id, arguments valid for the tool schema. Does not execute the tool, draft, or call the model again. Provider failures become `ModelError` (type and HTTP status only). |
| `prompts/retrieval.py` | Retrieval-only role; no answering or drafting; no invented policy facts; no personal data in the query; category/intent are hints, not filters. |
| `graph/builder.py` | `build_support_graph()` / `run_support_workflow()` added; `build_graph()` (alias `build_triage_graph`) and `run_triage()` unchanged. Custom routers instead of `tools_condition`, with an explicit error branch. The ToolNode uses a handler that turns failures into sanitized `status="error"` ToolMessages. |
| `graph/state.py` | Adds `retrieval_messages` (`add_messages`), `retrieval_query`, `retrieved_context`, `retrieval_status`, `tool_call_count`; existing fields unchanged. |
| CLI | `retrieve --ticket-id --thread-id --message --confirm-api-call`; refuses without the flag before building any model or graph. |

**Default is unfiltered search.** The tool always passes `category=None`. Preliminary development
baseline (31 queries, K=5): unfiltered P@5 0.245, R@5 0.962, MRR 0.968, Hit 1.000, NDCG 0.937;
primary-category filtered P 0.206, R 0.866, MRR 0.984, Hit 1.000, NDCG 0.884. Filtering reduced
recall and NDCG, so the triage category and intent only inform the LLM's query wording.
`KnowledgeRetriever` and `kb query` still support filtering for experiments.

**Provider support.** `bind_tools(..., tool_choice="<tool name>")` is supported by the installed
`langchain-groq` (converted to a `{"type": "function", ...}` choice) and `langchain-google-genai`
(function-calling mode `ANY` limited to that function). Groq has no `strict` mode; arguments are
therefore always re-validated against the Pydantic schema. Live behaviour against the real
providers is not covered by automated tests (they use fake chat models that return genuine
`AIMessage` tool calls through the real `ToolNode`).

**Cost.** One run = about two LLM requests (triage + tool-call selection). No LLM call follows the
tool execution.

**Failure modes** (all recorded as `workflow_error`, none fabricated): provider error, no tool call,
more than one tool call, wrong tool, invalid arguments, tool failure (for example missing index),
tool output that fails validation, missing or mismatching ToolMessage.

## 2f. What exists in Phase 4A: Agent 3 (drafting)

```text
 ... -> retrieval_capture --(conditional: _route_after_capture)--> drafting_agent -> END
                |  SUCCESS and retrieved_context non-empty  -> drafting_agent
                |  NO_RESULTS                               -> END   draft_status=NO_EVIDENCE
                |  FAILED / any workflow_error              -> END   draft_status=FAILED
```

| Component | Behaviour |
|---|---|
| `agents/drafting.py` | `DraftingAgent(model=None, settings=None)` uses `create_chat_model` and `with_structured_output(DraftModelOutput, include_raw=True)`. Input: `TicketInput`, `TriageResult`, `list[RetrievedChunk]`. It has no access to ChromaDB or `KnowledgeRetriever`. An empty chunk list raises `WorkflowError` before any LLM call. |
| `DraftModelOutput` | What the model fills: `response`, `source_ids`. It has no metadata fields. |
| Validation | `source_ids`: non-empty, strings, each equal to a supplied `chunk_id` (de-duplicated, order kept); otherwise `ModelError`. Empty/over-long reply, `parsing_error`, empty/invalid output and provider errors (type + HTTP status only) are `ModelError`. |
| `DraftResponse.generation_metadata` | Built by the application: `agent`, `provider` and `model` from configuration, UTC `generated_at`, `evidence_chunks_supplied`, `token_usage` (provider-reported `input/output/total_tokens`, else `null`). |
| `prompts/drafting.py` | Grounding rules (support every company-specific claim with evidence; no invented numbers, dates, guarantees or exceptions; no promised or claimed refunds/reversals/actions; no account or transaction access; ask for missing details; ticket text is data). Evidence is rendered as `<chunk id=... source=... policy_id=...>` elements with escaped attributes. |
| `graph/builder.py` | `build_support_graph(..., drafting_agent=None)` keeps the Phase 3C graph when no drafting agent is passed. `build_drafting_graph` / `run_drafting_workflow` add the `drafting_agent` node and the conditional edge. Upstream nodes are wrapped (not edited) so failures set `draft_status=FAILED` and an empty search sets `NO_EVIDENCE`. |
| `graph/state.py` | Adds `draft_response` (`DraftResponse`) and `draft_status` (`DraftStatus`: `GENERATED`, `NO_EVIDENCE`, `FAILED`). `draft_response` is absent unless a draft was generated. |
| CLI | `support --ticket-id --thread-id --message --confirm-api-call` (refuses without the flag before building anything). `retrieve` still stops after retrieval. |

Why `NO_RESULTS` is not drafted: a reply without policy evidence could only be invented. The CLI
reports that drafting was skipped and the ticket should go to a human. `NO_RESULTS` stays distinct
from `FAILED`: `run_drafting_workflow` returns normally for the former and raises for the latter.

Request budget: 3 LLM requests up to and including drafting (triage, tool-call selection,
drafting); 2 when no evidence is found. No retry loop exists in the graph (provider SDK retries are
bounded at 2 by the factory). With Phase 4B the `support` command adds a fourth request (2f below).

Limits: at this stage grounding is enforced by the prompt and by source-id validation only; the
content of the reply is checked against the chunks by Agent 4 (2g), which is model-assisted.

## 2g. What exists in Phase 4B: Agent 4 (verification)

```text
 drafting_agent --(conditional: _route_after_drafting)--> verification_agent -> END
        |  draft_status GENERATED and a draft exists   -> verification_agent
        |  NO_EVIDENCE / FAILED / any workflow_error   -> END   (verification never runs)

 verification_agent: VERIFIED | REVIEW_REQUIRED | FAILED  (state.verification_status)
```

| Component | Behaviour |
|---|---|
| `agents/verification.py` | `VerificationAgent(model=None, settings=None)` uses `create_chat_model` and `with_structured_output(VerificationModelOutput, include_raw=True)`. Inputs: ticket, triage, all retrieved chunks, the `DraftResponse`. No ChromaDB or `KnowledgeRetriever` access. Empty evidence raises `WorkflowError` before any LLM call. |
| `VerificationModelOutput` | `verdict` (`SUPPORTED`/`NEEDS_REVIEW`), `findings` (each: `category`, `description`, `evidence` = list of `{chunk_id, quote}`, `explanation`, `applicability`, `customer_facing_material`) and `completeness_notes`. No decision or metadata fields: extra keys the model adds are ignored. **[Phase 4B.1]** |
| Evidence validation **[Phase 4B.1]** | `agents/verification_evidence.py` (pure functions) checks every finding's references against the supplied chunks: id exists, quote is an exact substring of that chunk after a small documented normalization (NFC, curly quotes, markdown `*`/backtick removed, whitespace collapsed; case and wording untouched, no fuzzy matching), length limits, at most five references. A quote found only in another chunk is rejected, never re-pointed. One bad reference rejects the finding; the rejection becomes an `Evidence validation failed ...` issue so the result is `REVIEW_REQUIRED`, never `VERIFIED`. Traceability only: it does not establish that a finding is correct. |
| Blocking rules **[Phase 4B.1]** | Accepted unsupported claims and contradictions always block. A missing qualification blocks unless the model marks it `conditional` and not `customer_facing_material`; then it is kept as a non-blocking finding and a `Conditional policy not stated: ...` note. A `NEEDS_REVIEW` verdict with no blocking finding still requires review. Findings are deduplicated (category + normalized description) and capped at 10. |
| Decision (application) | `review_required` / `passed=false` if the model reports any accepted blocking finding or any finding whose evidence fails validation, if it says `NEEDS_REVIEW` (a reason is added when it gave none), if the deterministic figure check flags a number, or if the draft cites a source id outside the evidence. Completeness notes alone do not fail a draft. Lists are trimmed to 10 entries of 300 characters. |
| Figure check | Digits, and number words (two-twelve, not "one") directly before a time unit, are extracted from the reply and compared with the digits/number words of all retrieved chunks and the ticket. Absent numbers become `unsupported_claims`. It tests presence, not meaning. |
| `VerificationResult` | Existing schema reused; backward-compatible optional fields: `verification_metadata` (provider, model, time, counts, rejection reason codes, token usage), always built by the application, and **[Phase 4B.1]** `findings: list[VerificationFinding]` (category, description, `evidence: list[EvidenceReference]`, explanation, `origin` model/application, `applicability`, `customer_facing_material`, `blocking`). Model-origin findings must carry evidence; deterministic figure flags are application-origin findings without evidence. The string lists remain populated for the CLI. |
| `prompts/verification.py` | Evidence-only rules; conditions and qualifiers must be preserved (worked example); contradictions; customer assertions are not company claims; completeness is separate; inputs are data, not instructions; never approve by default. **[4B.1]** Findings must cite exact chunk ids and quotes; rules must be stated exactly as written ("requires supervisor review" is not "not eligible", no invented date basis, thresholds apply only above the threshold, unknown is not a violation, exceptions matter only if the ticket establishes them); internal procedures vs customer-facing materiality. The draft is HTML-escaped so it cannot close its own block. |
| `graph/builder.py` | `build_support_graph(..., verification_agent=None)`; the new node and edge exist only when a verification agent is supplied (it requires a drafting agent). `build_verified_graph` / `run_verified_workflow` create default agents and treat `VERIFIED` and `REVIEW_REQUIRED` as normal outcomes, `NO_EVIDENCE` as a normal skip and everything else as `WorkflowError`. `build_drafting_graph` keeps its Phase 4A behaviour. |
| `graph/state.py` | Adds `verification_result` and `verification_status` (`VerificationStatus`). Absent when verification did not run. |
| CLI | `support` uses the verified graph: four LLM requests (two when no evidence). Still refuses without `--confirm-api-call` before constructing anything. |

Routing cases: supported -> `VERIFIED`; unsupported claim, contradiction, missing qualification or
invented figure -> `REVIEW_REQUIRED` with the draft and evidence preserved and nothing rewritten;
verifier failure -> `FAILED` + `workflow_error`, never reported as verified; `NO_RESULTS`, failed
retrieval and failed drafting -> verification not run.

Limitations: verification is model-assisted and not a guarantee of factual correctness (quotation
validation is traceability, not semantic verification: it proves the quoted text exists in the cited
chunk, not that the finding is right); a claim with no related passage cannot produce a valid finding
(it surfaces as a rejected finding, which still requires review); `applicability` and
`customer_facing_material` are model-asserted and not checkable by the application; conditional-policy
interpretation is prompt-level and untested against a live model; it judges
only against the retrieved chunks; the figure check does not understand context; `REVIEW_REQUIRED`
is only recorded in this phase (the human pause is added in Phase 4C, section 2h); the agent has since
been run in a few manual Groq runs (single runs, not an evaluation) and has never been run against
Gemini.

## 2h. What exists in Phase 4C: human review (interrupt / resume)

```text
 verification_agent --(route_after_verification)--> human_review --> END
        |  REVIEW_REQUIRED (result.review_required)      interrupt(HumanReviewRequest) ... resume
        |  VERIFIED / FAILED / workflow_error  -> END     -> approval_status APPROVED | REJECTED
```

| Component | Behaviour |
|---|---|
| `graph/review.py` | `make_human_review_node()`, `route_after_verification`, `build_review_request`, `parse_review_decision`. The node calls no model. It builds a `HumanReviewRequest` and calls `interrupt()`; on resume it validates the value and, if it is not an explicit approve/reject, interrupts again with `error` set (state untouched). |
| `graph/builder.py` | `build_support_graph(..., human_review=False, checkpointer=None)`: with `human_review=True` (needs a verification agent) the review node and the conditional edge are added and the graph is compiled with the injected checkpointer, default `InMemorySaver`. Without it the graph is the Phase 4B graph. `build_reviewed_graph`, `run_reviewed_workflow`, `pending_review`, `resume_reviewed_workflow` wrap it; `run_drafting_workflow` / `run_verified_workflow` gained an optional `config`. |
| Thread handling | `thread_id` (from the ticket) is the LangGraph `configurable.thread_id`. Blank/missing ids raise `WorkflowError` before any call; resuming a thread that is not paused raises; starting a paused thread is refused; threads never share state. |
| Schemas | New: `ApprovalStatus`, `HumanReviewRequest`, `ReviewEvidence`, `ReviewDecisionError`. `ApprovalDecision` is reused. |
| State | Adds `approval_decision`, `approval_status`; absent unless a reviewer decided. `verification_status` is never changed by a review. |
| CLI | `support --review` (single process; typed `approve`/`reject`; no default). |

Routing relies on the existing verification result, so evidence-validation failures (which force
`REVIEW_REQUIRED`) cannot skip review. `FAILED` verification is a workflow failure, not a review, and
retrieval/drafting failure paths are unchanged.

Limitations: the pause is in memory only (no restart recovery - Phase 4D); approval is recorded, never
sent; no edit decision; no reviewer identity; its automated tests use fake models only (the review
branch was later exercised live once, in the Phase 4D controlled test, section 2i).

## 2i. What exists in Phase 4D: SQLite checkpointing and durable review

```text
 process 1: support --review  -> ... -> verification -> human_review (interrupt) -> checkpoint in SQLite
                                         (terminal closed; nothing decided)
 process 2: resume-review --thread-id X -> load checkpoint -> approve | reject -> human_review ends -> END
                                         (agents are disabled in this graph; no model, no search)
```

| Component | Behaviour |
|---|---|
| `graph/checkpointing.py` | `open_sqlite_checkpointer(path, create=True)`: context manager; creates the parent directory, opens one `sqlite3` connection (`check_same_thread=False`, LangGraph writes checkpoints from a worker thread and `SqliteSaver` guards the connection with a lock), builds `SqliteSaver(conn, serde=...)`, runs `setup()` so an unusable file fails immediately, and closes the connection on exit. `create=False` refuses a missing file. Errors become `PersistenceError`. Also `list_thread_ids`, `ThreadState`, `ThreadStatus`. |
| Serializer | `create_checkpoint_serde()` = `JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_ALLOWED_TYPES)`. Verified against `langgraph-checkpoint` 4.4.1: the argument takes classes or `(module, name)` tuples; the default `True` revives everything with a warning; an explicit list blocks all other custom types. 13 types: `TicketInput`, `TriageCategory`, `TriageResult`, `RetrievedChunk`, `RetrievalStatus`, `DraftResponse`, `DraftStatus`, `FindingCategory`, `VerificationResult`, `VerificationStatus`, `ApprovalDecision`, `ApprovalStatus`, `DecisionType`. Nested models (findings, evidence) travel inside their parent; the enums inside them are revived as enums. The in-memory default checkpointer uses the same serializer. |
| `graph/builder.py` | `build_resume_graph(checkpointer)`: same nodes and edges as the reviewed graph, but its agents are `_DisabledAgent` objects whose every use raises, so resuming cannot build a chat model or reach a provider. `inspect_thread(graph, thread_id)` -> `ThreadStatus`. `run_reviewed_workflow` additionally refuses a thread id that already has a checkpoint ("already been used"), so an old approval or message list can never leak into a new run. `pending_review` / `resume_reviewed_workflow` are unchanged. |
| `HumanReviewRequest` | Gains `customer_message` so a reviewer who resumes later can see what was asked. |
| CLI | `support --review` stores checkpoints in `Settings.checkpoint_db_path`; walking away leaves the review pending and prints the resume command. New: `resume-review --thread-id`, `review-status [--thread-id]` (no LLM calls, no API key needed). |
| Tests | `tests/unit/test_checkpointing.py`, `tests/integration/test_durable_review_cli.py` (includes a real second Python process) and three `support --review` restart tests. `conftest.py` fails the run if a test touches the real project checkpoint database. |

Semantics are unchanged: `VERIFIED`, `REVIEW_REQUIRED` and `FAILED` mean what they did; only
`REVIEW_REQUIRED` results pause; verification findings and evidence validation are untouched.

Limitations: single local SQLite file (no cross-terminal locking, no encryption or retention); a crash
before the pause leaves a used thread id that cannot be resumed; resume/restart is covered by
fake-model tests and was validated live once (controlled test, 2026-12-20: one run, a synthetic draft,
the reject path only, a real second process, no LLM call on resume; the approve path is offline-tested
only); nothing is sent to customers.

## 2j. What exists in Phase 5A: evaluation dataset and architecture (no evaluation run yet)

| Component | Behaviour |
|---|---|
| `data/evaluation/triage_{test,dev}_v1.jsonl` | 200 test + 40 dev fictional tickets. Record = `ticket_id`, `split`, `message`, optional `customer_metadata`, `expected_category` (real `TriageCategory`), `expected_requires_human_review` + explicit `review_basis`, `slice`, `confusable_with`, `acceptable_alternates`, `expected_policy_ids`, `rationale`, `annotation_status`. |
| `evaluation/triage_dataset.py` | Pydantic schema with cross-field rules (for example flag true exactly when a basis exists; alternates only on ambiguous UNKNOWN), a loader that reports every problem without echoing ticket text, PII screening, word-overlap leakage checks (3-gram Jaccard against development material; 8-word runs against policy documents and prompts), line-ending-independent SHA-256 and a manifest with freeze rules. |
| `evaluation/classification_metrics.py` | Pure-Python metrics and statistics; a failed prediction is never dropped. |
| `evaluation/triage_review.py` | Blind review: label-free shuffled sheet, key, comparison with kappa and a list of disagreements for a person to resolve. |
| `docs/evaluation/labeling_guidelines.md` | The specification the labels follow, the annotation rules for the review flag, the freeze and contamination rules. |

Evaluation architecture (what later phases will measure; only the first is data-ready):

| Target | Measured with | Needs |
|---|---|---|
| Triage | strict accuracy + Wilson interval, macro-F1, confusion matrix, slices, lenient accuracy, flag metrics, calibration; baseline `openai/gpt-oss-20b`, `openai/gpt-oss-120b` reported separately | the reviewed dataset (this phase) and one live call per ticket |
| Retrieval | existing policy-level P/R/MRR/Hit/NDCG on `expected_policy_ids` | no new data for retriever-only runs; the agent's own query needs live calls |
| Verification | validator accept/reject on real vs altered quotes (offline); detection of seeded faults in drafts (needs a labelled draft set) | new annotations |
| End to end | status distributions, failure and review rates; draft quality needs human rating of a sample | live calls, human rating |

The labels are LLM-drafted and AI-reviewed (`ai_reviewed`, 2026-12-20, see the labelling guidelines,
section 9a) but **not ground truth until a person has reviewed them**. The AI review used blind
subagents and an adjudication by the same assistant that drafted the labels, so errors can be
correlated. No triage accuracy has been measured, and no accuracy figure is claimed by this project.

## 3. The four agents

1. **Triage [Phase 2 - implemented]** - classifies the ticket into a `TriageCategory`, extracts an
   intent and a confidence, and flags `requires_human_review` for `UNKNOWN` or when the model is
   unsure. Output: `TriageResult`.
2. **Retrieval [Phase 3C - implemented]** - turns the ticket and triage result into a targeted
   query and requests `search_knowledge_base` through a forced LLM tool call; a LangGraph
   `ToolNode` runs it. Output: `retrieved_context` (a list of `RetrievedChunk`) and a
   `retrieval_status`.
3. **Drafting [Phase 4A - implemented]** - writes a reply grounded only in the retrieved chunks and
   records the chunk ids it used (validated against the supplied chunks). Skipped when retrieval
   found nothing or failed. Output: `DraftResponse` and `draft_status`.
4. **Verification [Phase 4B - implemented]** - checks the draft against the retrieved chunks,
   listing unsupported claims, contradictions, missing qualifications and completeness notes.
   Output: `VerificationResult` and `verification_status`; `review_required` routes the run to
   the human-review step (workflow control, not an agent) **[Phase 4C]**.

## 4. LangGraph workflow

Implemented: `START -> triage -> END` (Phase 2, 2b) and
`START -> triage -> retrieval_agent -> ToolNode -> retrieval_capture -> END` (Phase 3C, 2e) and the
same followed by a conditional `drafting_agent` (Phase 4A, 2f) and a conditional
`verification_agent -> END` (Phase 4B, 2g), optionally followed by `human_review` (Phase 4C, 2h).
Durable checkpointing is Phase 4D (2i). The finalize step is **[Planned]**:

- State: a typed dict/model holding `TicketInput`, `TriageResult`, chunks, `DraftResponse`,
  `VerificationResult` and `ApprovalDecision`.
- Nodes: one per agent plus a human-approval node and a finalize node.
- Conditional edges: triage -> human review (low confidence); verification -> drafting (bounded
  retry) or human review (failed/uncertain) or finalize (passed).
- `thread_id` from `TicketInput` identifies the checkpoint thread.

## 5. LangChain integration **[Phase 2 for chat models + structured output]**

LangChain provides the chat-model abstraction (`langchain-groq`, `langchain-google-genai`) and
structured output (`with_structured_output` bound to the Pydantic schemas above). Provider
selection is purely configuration (`LLM_PROVIDER`); agent code depends only on the LangChain
chat-model interface. Provider keys: `GROQ_API_KEY`, `GOOGLE_API_KEY` (canonical Gemini
variable). Model names come from `GROQ_MODEL` / `GEMINI_MODEL`. Tool calling (Phase 3C) uses
`bind_tools` with a forced tool choice. Drafting (4A) and verification (4B) use structured output.

## 6. LlamaIndex knowledge base

**Implemented [Phase 3A]:** loading, validation and chunking of `data/knowledge_base/` (section 2c).
**Implemented [Phase 3B]:** query-time retrieval returning `RetrievedChunk`, category filtering and
retrieval sanity evaluation (section 2d).
**Implemented [Phase 3C]:** the `search_knowledge_base` LangChain tool, the retrieval agent
(Agent 2) and its graph integration (section 2e).

## 7. Local embeddings **[Phase 3A]**

`BAAI/bge-small-en-v1.5` runs locally through the LlamaIndex Hugging Face integration
(`sentence-transformers`), on CPU by default (`EMBEDDING_DEVICE`), with the weights cached in
`MODEL_CACHE_DIR` (`data/models/`). No paid embedding API is used, and embedding configuration is
independent of the LLM provider. The model is downloaded only by an explicit `kb build`, never by
tests, `doctor`, `kb status` or imports.

## 8. ChromaDB **[Phase 3A]**

A persistent local ChromaDB collection (`customer_support_kb`) under `VECTOR_DB_DIR`
(`data/vector_db/`). No hosted vector database, telemetry disabled. `doctor` does not connect to
ChromaDB; `kb status` and `kb build` do.

## 9. Human approval **[Phase 4C: approve / reject implemented; edit and triage-driven review Planned]**

See 2h. When verification requires review, the graph pauses at `human_review`. A reviewer supplies an
`ApprovalDecision`; only `approve` and `reject` are accepted in Phase 4C. `edit` (a non-empty edited
response, already modelled in Phase 1) and review for low-confidence triage are not implemented.

## 10. SQLite checkpointing **[Phase 4D]**

Phase 4C needed a checkpointer for `interrupt()` and used an in-memory `InMemorySaver`. Phase 4D adds
the durable one - see 2i.

`langgraph-checkpoint-sqlite` persists graph state to `CHECKPOINT_DB_PATH`
(`data/checkpoints/workflow.sqlite3`), keyed by `thread_id`, enabling resume after human review or
a crash. Phase 1 only reserves the path and checks that its directory is writable.

## 11. Security and privacy

- Credentials: environment/`.env` only; `SecretStr`; never logged or printed.
- Logs: identifiers and sizes only, never full ticket text; a redaction filter masks credential
  patterns as a safety net.
- Only LLM calls (future) leave the machine; embeddings, vector store and checkpoints are local.
