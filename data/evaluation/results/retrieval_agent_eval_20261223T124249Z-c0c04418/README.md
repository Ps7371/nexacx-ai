# Retrieval agent evaluation - 20261223T124249Z-c0c04418

**PRELIMINARY AGENT-LEVEL RETRIEVAL EVALUATION - AI-ASSISTED RELEVANCE JUDGMENTS - NOT HUMAN-VALIDATED**

- Status: rate_limited (provider rate limit (HTTP 429) at EV-T-0030; stopped without further requests)
- Tickets: 84 attempted of 176 selected (83 completed, 1 failed, 92 not attempted)
- Model: groq / openai/gpt-oss-20b; triage input from run `20261222T133612Z-ebf846ea`; compared with retriever baseline `20261222T132849Z-fe67cb43`
- API calls: one retrieval-agent LLM request per ticket; query embedding and search are local

| K | Metric | Retriever baseline | Agent | Difference (95% CI) | Agent better / worse / tied |
|---|---|---|---|---|---|
| 1 | recall | 0.732 | 0.738 | +0.006 (-0.077, +0.083) | 7 / 6 / 71 |
| 1 | reciprocal_rank | 0.821 | 0.833 | +0.012 (-0.071, +0.095) | 7 / 6 / 71 |
| 1 | ndcg | 0.821 | 0.833 | +0.012 (-0.071, +0.095) | 7 / 6 / 71 |
| 3 | recall | 0.923 | 0.911 | -0.012 (-0.059, +0.030) | 2 / 3 / 79 |
| 3 | reciprocal_rank | 0.889 | 0.885 | -0.004 (-0.061, +0.054) | 7 / 11 / 66 |
| 3 | ndcg | 0.873 | 0.867 | -0.006 (-0.056, +0.044) | 9 / 13 / 62 |
| 5 | recall | 0.934 | 0.911 | -0.024 (-0.071, +0.018) | 2 / 5 / 77 |
| 5 | reciprocal_rank | 0.889 | 0.885 | -0.004 (-0.061, +0.054) | 7 / 11 / 66 |
| 5 | ndcg | 0.879 | 0.867 | -0.012 (-0.062, +0.036) | 8 / 15 / 61 |

- Tool-call success rate: 0.988; requested top_k: {'5': 83}; queries with PII detected: 0
- metrics use the first 5 chunks of each tool result; latency_ms is the whole agent step (LLM request plus local search); failed tickets count as empty results

## Limitations

- Relevance judgments are AI-assisted and not human-validated; this is not a verified benchmark.
- The agent also receives the triage category and intent; the retriever baseline used the raw ticket text only, so a difference reflects the whole agent step, not query rewriting alone. Triage mistakes (from the stored run) are part of the input.
- Single run at the configured temperature; run-to-run variation is not measured.
- Headline metrics use the first 5 chunks; the agent may request up to 8.
- PII detection of generated queries is a heuristic; a flagged query is not stored.
- The test set must not be used to tune the retrieval prompt or the agent.
