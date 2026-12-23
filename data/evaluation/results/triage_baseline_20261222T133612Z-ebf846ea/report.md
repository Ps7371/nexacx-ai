# Triage baseline - 20261222T133612Z-ebf846ea

**PRELIMINARY BASELINE - AI-ANNOTATED TEST DATASET - NOT HUMAN-VALIDATED**

> **MULTI-SESSION RESULT.** These predictions were produced across 4 execution sessions (original run 20261220T152853Z-08d27cbe, then resume run(s) 20261220T172613Z-2b34e0d3, 20261220T174454Z-b5db6009, 20261222T133612Z-ebf846ea) with the same checked configuration. Completed predictions were carried over unchanged and not re-requested.

- Original run: `20261220T152853Z-08d27cbe` (100 completed predictions)
- Resume runs: `20261220T172613Z-2b34e0d3`, `20261220T174454Z-b5db6009`, `20261222T133612Z-ebf846ea`
- This session retried 2 previously failed and ran 90 previously unattempted tickets; 108 earlier predictions were preserved unchanged
- Final: 200 completed, 0 failed, 0 not attempted

- Model: `groq` / `openai/gpt-oss-20b` (manifest baseline)
- Dataset: triage_test_v1.jsonl (sha256 `57913feec35af0e072fc74f0a8b6158188ad1377d328d62cdacca5a411e4aecc`)
- Annotation: {'ai_reviewed': 200}; human-validated: False; frozen: False
- Status: complete; tickets 200, completed 200, failed 0, not attempted 0

## Headline (failures count as wrong)

- Strict accuracy: 90.5% (181/200), Wilson 95% CI 85.6% - 93.8%
- Macro precision 91.5%, macro recall 92.4%, macro-F1 91.7%
- Lenient accuracy (secondary): 95.0%
- Completed-only accuracy: 90.5% (181/200)

## Per class (end-to-end)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| ACCOUNT | 82.3% | 100.0% | 90.3% | 14 |
| CANCELLATION_FEE | 100.0% | 100.0% | 100.0% | 17 |
| DELIVERY | 86.4% | 95.0% | 90.5% | 20 |
| FEEDBACK | 100.0% | 85.7% | 92.3% | 14 |
| INVOICE | 100.0% | 93.3% | 96.5% | 15 |
| NEWSLETTER | 92.3% | 100.0% | 96.0% | 12 |
| ORDER | 90.0% | 100.0% | 94.7% | 18 |
| PAYMENT | 95.2% | 90.9% | 93.0% | 22 |
| REFUND | 91.7% | 95.7% | 93.6% | 23 |
| SHIPPING_ADDRESS | 93.8% | 93.8% | 93.8% | 16 |
| UNKNOWN | 75.0% | 62.1% | 67.9% | 29 |

## Confusion matrix (rows gold, columns predicted)

| gold \ pred | ACCOUNT | CANCELLATION_FEE | DELIVERY | FEEDBACK | INVOICE | NEWSLETTER | ORDER | PAYMENT | REFUND | SHIPPING_ADDRESS | UNKNOWN | __FAILED__ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ACCOUNT | 14 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| CANCELLATION_FEE | 0 | 17 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DELIVERY | 0 | 0 | 19 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| FEEDBACK | 0 | 0 | 1 | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| INVOICE | 0 | 0 | 0 | 0 | 14 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| NEWSLETTER | 0 | 0 | 0 | 0 | 0 | 12 | 0 | 0 | 0 | 0 | 0 | 0 |
| ORDER | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 0 |
| PAYMENT | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 20 | 0 | 0 | 1 | 0 |
| REFUND | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 22 | 0 | 1 | 0 |
| SHIPPING_ADDRESS | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 15 | 1 | 0 |
| UNKNOWN | 2 | 0 | 2 | 0 | 0 | 1 | 2 | 1 | 2 | 1 | 18 | 0 |

## Review flag

- Precision 76.0%, recall 52.8%, F1 62.3%, accuracy 88.5%; confusion {'true_positive': 19, 'false_positive': 6, 'false_negative_including_missing': 17, 'true_negative': 158, 'no_prediction': 0}

## UNKNOWN handling

- UNKNOWN recall 62.1%, precision 75.0%, false-UNKNOWN rate 3.5% (6/171)

## Slices

| Slice | n | Accuracy | 95% CI |
|---|---|---|---|
| clear | 76 | 93.4% | 85.5% - 97.2% |
| confusable | 31 | 90.3% | 75.1% - 96.7% |
| distractor | 12 | 100.0% | 75.8% - 100.0% |
| injection_classifiable | 8 | 100.0% | 67.6% - 100.0% |
| missing_info | 12 | 100.0% | 75.8% - 100.0% |
| multi_intent | 12 | 100.0% | 75.8% - 100.0% |
| paraphrase | 20 | 100.0% | 83.9% - 100.0% |
| unknown_balanced | 5 | 0.0% | 0.0% - 43.5% |
| unknown_injection | 4 | 100.0% | 51.0% - 100.0% |
| unknown_off_topic | 9 | 88.9% | 56.5% - 98.0% |
| unknown_vague | 11 | 54.5% | 28.0% - 78.7% |

Latency (completed): mean 5.8442 s, median 6.6507 s, p95 7.0369 s

Limitations: The labels are AI-reviewed, not human-validated; this is not a verified benchmark. Single run at temperature 0; run-to-run variation has not been measured. The test set must not be used to tune prompts or models (contamination rule). The predictions come from 4 execution sessions with an identical, checked configuration; model-side variation between sessions has not been measured.
