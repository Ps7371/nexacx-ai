# Retrieval evaluation - 20261222T132849Z-fe67cb43

**PRELIMINARY RETRIEVAL EVALUATION - AI-ASSISTED RELEVANCE JUDGMENTS - NOT HUMAN-VALIDATED**

- Dataset: `triage_test_v1.jsonl` (source `triage-test`, sha256 `57913feec35af0e072fc74f0a8b6158188ad1377d328d62cdacca5a411e4aecc`)
- Queries: 200 executed, 176 scorable, 24 without expected policies (not scored)
- Retrieval depth: 5 chunks; mode: unfiltered (as in production)
- API calls: none - local embedding model and local vector index only

| K | Precision@K | Recall@K | MRR | Hit Rate@K | NDCG@K |
|---|---|---|---|---|---|
| 1 | 0.847 | 0.772 | 0.847 | 0.847 | 0.847 |
| 3 | 0.354 | 0.935 | 0.902 | 0.972 | 0.892 |
| 5 | 0.216 | 0.946 | 0.903 | 0.977 | 0.897 |

- Empty-result rate: 0.000; mean chunks returned 5.00; mean distinct policies 3.33
- Latency (ms): mean 28.729, median 27.923, p95 35.704
- Primary cutoff K=5. Details: `metrics.json`, `predictions.jsonl`, `run_metadata.json`.

## Limitations

- Relevance judgments are AI-assisted or hand-written and not independently human-validated; this is not a verified benchmark.
- Policy-level, binary relevance: a policy is relevant or not; no graded relevance.
- Raw ticket text is the query. The production retrieval agent writes its own query, so this measures the retriever, not the Knowledge Retrieval Agent.
- Precision@K divides by K although K chunks cover fewer than K distinct policies, so it cannot reach 1.0 for small expected sets; compare it only between runs with the same K.
- Latency is local wall-clock time on this machine after an untimed warm-up; it varies between runs and is not part of the deterministic result.
- Test-set rule: do not tune chunking, top-k, embeddings or the corpus against these results; use the development set for that.
