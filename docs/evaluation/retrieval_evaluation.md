# Retrieval evaluation (Phase 5B.2)

> **PRELIMINARY - the relevance judgments are AI-assisted or hand-written and NOT human-validated.**
> Nothing here is a verified benchmark, and no figure from this framework should be quoted without
> its dataset, mode, K and this caveat.

This evaluates the **retriever** (`KnowledgeRetriever`) on its own: no agents, no LLM, no API
calls. Query embedding uses the local `BAAI/bge-small-en-v1.5` model and the existing ChromaDB
index. It is separate from the triage baseline (Phase 5B.1) and does not touch it.

## What is measured

Each evaluation query is sent once, as raw text, through the real `KnowledgeRetriever.retrieve`
(top-K chunks, dense semantic search, no reranking, no query rewriting). The ranked chunks are
reduced to **policy documents** (a policy appears once, at the position of its best chunk) and
compared with the query's **expected relevant policy ids**.

Because the production Knowledge Retrieval Agent writes its own search query, this measures the
retriever, **not** the agent's end-to-end retrieval behaviour (a later phase).

## Relevance judgments (traceable, explicit, AI-assisted)

| `--source` | File | Queries | Where the judgments come from |
|---|---|---|---|
| `sanity` | `data/evaluation/retrieval_sanity.jsonl` | 31 | Hand-written development queries (Phase 3B), `expected_relevant_policy_ids` per query. |
| `triage-dev` | `data/evaluation/triage_dev_v1.jsonl` | 40 | `expected_policy_ids` of each ticket (AI-drafted, then AI-reviewed). |
| `triage-test` | `data/evaluation/triage_test_v1.jsonl` | 200 | Same field. Treat as a one-shot measurement; do not tune against it. |

- The triage `expected_policy_ids` are written per ticket as "the policies a good answer would
  draw on" (`labeling_guidelines.md`, section 7). They are **not** derived from the ticket's
  category: a REFUND ticket may cite one policy, two or - for UNKNOWN tickets - none, and
  "every policy of the category" is never assumed.
- The triage **category is used only to group results** (and, with `--oracle-category-filter`, as
  a retrieval filter). It is never used as a relevance label.
- Judgments are **binary at policy level**. Graded relevance is not used: nothing in the existing
  annotations justifies grades.
- Every run records the dataset SHA-256, the annotation-status counts and
  `human_validated` (from the manifest, `false`).
- The drafter, the AI reviewers and the adjudicator are the same model family, so errors can be
  correlated. Agreement between AI passes is not accuracy.

## Metrics

All definitions are in `evaluation/retrieval_metrics.py` (reused, not duplicated). For one query
with cutoff K, ranked policy list `ranked` (distinct, best first) and relevant set `R` (`|R| >= 1`):

| Metric | Definition |
|---|---|
| Precision@K | `|ranked[:K] ∩ R| / K` (denominator is K even if fewer policies were returned) |
| Recall@K | `|ranked[:K] ∩ R| / |R|` |
| Reciprocal rank | `1 / rank of the first relevant policy within K`, else 0; its mean is **MRR** |
| Hit Rate@K | share of queries with at least one relevant policy in `ranked[:K]` |
| NDCG@K | binary-relevance DCG / ideal DCG, discount `1 / log2(position + 1)` |

Additionally reported: retrieval **latency** (mean, median, nearest-rank p95, min, max, in ms, after
one untimed warm-up query), **chunks returned** and **distinct policies returned** per query,
the **empty-result rate**, and the top similarity score (`exp(-cosine distance)`; comparable only
within one embedding model) for scorable versus unscorable queries.

One retrieval of `--top-k` chunks serves every cutoff. Cutoffs are 1, 3 and 5 where they fit,
plus the retrieval depth itself. Metric@K takes the first K *distinct policies* of the ranked
list. Precision@K therefore cannot reach 1.0 for a small expected set (K chunks cover fewer than K
policies); compare it only at equal K.

## Aggregation policy

- **Scorable query**: at least one expected policy. Relevance metrics are plain means over
  scorable queries (a mean over queries, not over categories).
- **Unscorable query** (no expected policy, e.g. a vague UNKNOWN ticket): Recall and NDCG are
  undefined, so it is **excluded from the relevance means and counted** (`queries_unscorable`).
  It is still executed, so it contributes to latency, empty-result rate, chunks/policies returned
  and the top-score comparison. `retrieval_metrics` itself raises for an empty expected set; it is
  never silently scored as 0 or 1.
- **Category-wise results** group by the dataset's category (`UNSPECIFIED` for sanity queries that
  have none). A group with no scorable query reports no relevance metrics rather than zeros.
- **Empty-result rate** = queries returning no chunk / all executed queries.
- A retrieval failure aborts the run (nothing is saved): retrieval is local and deterministic, so
  a failure is systemic, and there is no partial-result bookkeeping to maintain.

## Running it

```powershell
# validate the dataset, show the plan and the index state; loads no model, retrieves nothing
uv run customer-support eval retrieval --source sanity --dry-run

uv run customer-support eval retrieval --source sanity                 # 31 hand-written queries
uv run customer-support eval retrieval --source triage-dev             # development tickets
uv run customer-support eval retrieval --source triage-test            # one reported measurement
uv run customer-support eval retrieval --source triage-dev --top-k 3 --details
uv run customer-support eval retrieval --source triage-dev --oracle-category-filter
uv run customer-support eval retrieval --source sanity --no-save       # print only
```

No `--confirm-api-call` exists because nothing is sent to an LLM provider and no key is used. The
embedding model must already be cached (`kb build` downloads it once); loading it from the cache
may still make an unauthenticated metadata request to the Hugging Face Hub (the loader prints a
warning about it). The command never builds or modifies the index, and `--dry-run` does not open
it at all (opening a Chroma index, even to read, can refresh its file timestamps). To keep the real
`data/vector_db/` untouched you can point `VECTOR_DB_DIR` at a copy.

## Stored results

Each run writes a **new** directory `data/evaluation/results/retrieval_eval_<run id>/` (an existing
directory is never reused or overwritten):

| File | Content |
|---|---|
| `predictions.jsonl` | per query: id, group, expected policies, ranked chunk/policy ids, scores, latency, per-K metrics, query SHA-256 and length - **never the query text** |
| `metrics.json` | overall, per-cutoff and per-group metrics, latency, empty-result and behaviour statistics |
| `run_metadata.json` | label, run id, UTC time, dataset hash and annotation counts, corpus hash (per file and combined), index info (collection, chunk count, embedding model and dimension), retrieval configuration, metric definitions, environment, limitations |
| `README.md` | human-readable summary with the preliminary label |

Result directories are matched by the existing `predictions.jsonl` ignore rule for evaluation
results; they contain ids and hashes only.

## Agent-level evaluation (Phase 5B.3)

`eval retrieval-agent` evaluates the **Knowledge Retrieval Agent** itself: the real `RetrievalAgent`
writes its search query as a forced `search_knowledge_base` tool call, the real tool and
`KnowledgeRetriever` then search locally, and the result is scored with the metrics above and
compared **ticket by ticket** with the retriever baseline (the unfiltered top-5 `triage-test` run of
`eval retrieval`). **It makes one LLM request per ticket**, so it needs `--confirm-api-call`.

- **Input.** Ticket message and metadata plus the triage category and intent, taken from the stored
  predictions of a completed triage run (no triage request; triage mistakes are part of the input).
- **Tickets.** The scorable test tickets only, in a fixed pseudo-random order (SHA-256 of the ticket
  id), so `--limit N` and an interrupted run are unbiased samples of the category-ordered file.
- **Headline.** The first 5 chunks of the tool result, the baseline's chunk budget. The agent may ask
  for up to 8; its choices are reported separately.
- **Failures.** A failed agent step (provider error, no valid tool call, tool error) is an empty
  result with zero relevance and is counted as failed. HTTP 429 stops the run at once; the saved
  result is partial and labelled so. There is no resume: a partial run is reported as partial.
- **Stored text.** `predictions.jsonl` (git-ignored) holds each generated query. PII detection
  (email, phone, card, SSN, URL, any 4+ digit number) runs first; a flagged query is not stored, only
  its hash, length and the detected kinds. Ticket text is never stored.
- **Reported.** Paired metric differences (agent minus baseline, bootstrap 95% CI, better/worse/tied),
  tool-call success rate, requested `top_k`, query length, PII detections, agent-step latency, results
  by category and by triage correctness.
- **Confounds.** The agent also sees triage hints and the baseline did not, so a difference reflects
  the whole agent step. Do not tune the retrieval prompt against the test set.

```powershell
uv run customer-support eval retrieval-agent --dry-run            # validates inputs, sends nothing
uv run customer-support eval retrieval-agent --confirm-api-call --limit 5   # smoke run
uv run customer-support eval retrieval-agent --confirm-api-call             # all scorable tickets
```

Tests (offline, fake chat model): `uv run pytest tests/unit/test_retrieval_agent_eval.py tests/integration/test_retrieval_agent_eval_cli.py -v`

## Limitations

- AI-assisted or hand-written, not independently validated judgments; a single judge family.
- Policy-level, binary relevance; a ticket that needs a secondary policy the annotator omitted is
  scored as if that policy were irrelevant.
- 10 policy documents / 22 chunks: small corpus, so Hit Rate at K=5 is easy to reach and the
  numbers saturate; differences between configurations will be small and noisy.
- Raw ticket text, not the agent's query. Dense search only (no BM25/hybrid, no reranker).
- Latency is wall-clock on one machine and is not deterministic; every other number is.
- If the test set (`triage-test`) is used to choose chunking, top-k or embeddings, it stops being a
  held-out measurement. Use `triage-dev` for tuning decisions.

Tests (offline): `uv run pytest tests/unit/test_retrieval_metrics.py tests/unit/test_retrieval_eval.py tests/integration/test_retrieval_eval_cli.py -v`
