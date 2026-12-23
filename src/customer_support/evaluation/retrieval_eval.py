"""Phase 5B.2 - systematic, offline evaluation of the retrieval component.

This evaluates ``KnowledgeRetriever`` on its own (no agents, no LLM, no provider API call):
every evaluation query goes through the real retriever and the ranked policy ids are compared
with the **expected relevant policy ids** of that query.

Relevance judgments
-------------------
* ``sanity``: ``retrieval_sanity.jsonl``, 31 hand-written development queries (Phase 3B).
* ``triage-dev`` / ``triage-test``: the ``expected_policy_ids`` of the triage datasets. Those are
  per-ticket, policy-level judgments written during the AI annotation / AI review (see
  ``docs/evaluation/labeling_guidelines.md`` section 7). They are **not** the triage category and
  are never derived from it. The ticket's category is used only to *group* the results (and, in the
  optional oracle mode, as a retrieval filter).

All judgments are AI-assisted or hand-written and **not independently human-validated**; every run
says so in its metadata.

Metric definitions live in ``retrieval_metrics`` (Precision@K with denominator K, Recall@K, MRR,
Hit Rate@K, binary-relevance NDCG@K over de-duplicated policy ids). The aggregation policy added
here is documented in ``docs/evaluation/retrieval_evaluation.md`` and repeated in every run's
``run_metadata.json``:

* Relevance metrics are the plain mean over the *scorable* queries (>= 1 expected policy). A query
  without expected policies cannot be scored (Recall and NDCG are undefined), so it is excluded
  from those means and counted in ``queries_unscorable``; it is still executed, so it contributes
  to latency, empty-result rate and the number of documents returned.
* Group means (per category) are means over that group's scorable queries; the overall mean is over
  queries, not over groups.
* Empty-result rate = queries that returned no chunk / all executed queries.

Results are written to a new directory under ``<evaluation_dir>/results/`` and never overwrite an
earlier run. Result files contain ids, scores and hashes - never the query text.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import statistics
import time
import uuid
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Protocol

from customer_support.evaluation.retrieval_metrics import (
    QueryMetrics,
    aggregate,
    evaluate_query,
    unique_in_order,
)
from customer_support.evaluation.triage_dataset import (
    Split,
    dataset_sha256,
    load_triage_dataset,
)
from customer_support.exceptions import EvaluationError, PersistenceError
from customer_support.logging_config import get_logger
from customer_support.schemas import TriageCategory

logger = get_logger(__name__)

RESULTS_DIRNAME = "results"
RUN_PREFIX = "retrieval_eval_"
SCHEMA_VERSION = 1
PREDICTIONS_FILENAME = "predictions.jsonl"
METRICS_FILENAME = "metrics.json"
METADATA_FILENAME = "run_metadata.json"
README_FILENAME = "README.md"

PRELIMINARY_LABEL = (
    "PRELIMINARY RETRIEVAL EVALUATION - AI-ASSISTED RELEVANCE JUDGMENTS - NOT HUMAN-VALIDATED"
)
SOURCES = ("sanity", "triage-dev", "triage-test")
DEFAULT_CUTOFFS = (1, 3, 5)
UNSPECIFIED_GROUP = "UNSPECIFIED"
WARMUP_QUERY = "warm-up query, not part of the evaluation"
SANITY_FILENAME = "retrieval_sanity.jsonl"
TRIAGE_FILENAMES = {"triage-dev": "triage_dev_v1.jsonl", "triage-test": "triage_test_v1.jsonl"}
TRIAGE_MANIFEST_FILENAME = "triage_manifest_v1.json"

_JUDGMENT_DESCRIPTIONS = {
    "sanity": (
        "Hand-written policy-level judgments for the Phase 3B development queries "
        "(retrieval_sanity.jsonl). No independent validation."
    ),
    "triage": (
        "expected_policy_ids of the AI-annotated triage dataset: policy-level, per-ticket "
        "judgments written during AI annotation and AI review (annotation_status counts are in "
        "the dataset block). Separate from the triage category, which is used only to group "
        "results. Not human-validated."
    ),
}


# --- queries ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class RetrievalQuery:
    """One evaluation query with its explicit relevance judgment."""

    query_id: str
    text: str
    group: str  # category used to group results (never a relevance label)
    expected_policy_ids: tuple[str, ...]
    annotation_status: str

    @property
    def scorable(self) -> bool:
        return bool(self.expected_policy_ids)


def default_dataset_path(source: str, evaluation_dir: Path) -> Path:
    if source == "sanity":
        return evaluation_dir / SANITY_FILENAME
    if source in TRIAGE_FILENAMES:
        return evaluation_dir / TRIAGE_FILENAMES[source]
    raise EvaluationError(f"Unknown source {source!r}. Use one of: {', '.join(SOURCES)}.")


def load_queries(source: str, path: Path, valid_policy_ids: Iterable[str]) -> list[RetrievalQuery]:
    """Load and validate the queries of ``source``; every problem is reported together."""
    valid = set(valid_policy_ids)
    if source == "sanity":
        from customer_support.evaluation.sanity import load_sanity_dataset

        records = load_sanity_dataset(path, valid)
        return [
            RetrievalQuery(
                query_id=r.query_id,
                text=r.query,
                group=r.category or UNSPECIFIED_GROUP,
                expected_policy_ids=tuple(r.expected_relevant_policy_ids),
                annotation_status="hand_written",
            )
            for r in records
        ]
    if source in TRIAGE_FILENAMES:
        split = Split.DEV if source == "triage-dev" else Split.TEST
        triage = load_triage_dataset(path, expected_split=split, valid_policy_ids=valid)
        return [
            RetrievalQuery(
                query_id=r.ticket_id,
                text=r.message,
                group=r.expected_category.value,
                expected_policy_ids=tuple(r.expected_policy_ids),
                annotation_status=r.annotation_status.value,
            )
            for r in triage
        ]
    raise EvaluationError(f"Unknown source {source!r}. Use one of: {', '.join(SOURCES)}.")


def manifest_human_validated(source: str, evaluation_dir: Path) -> bool:
    """Whether the triage manifest says the labels are human-validated (False when unknown).

    The sanity queries are hand-written development data and never count as validated.
    """
    if source == "sanity":
        return False
    try:
        manifest = json.loads((evaluation_dir / TRIAGE_MANIFEST_FILENAME).read_text("utf-8"))
        return bool(manifest.get("annotation", {}).get("ai_review", {}).get("human_validated"))
    except (OSError, ValueError, AttributeError):
        return False


def describe_queries(queries: Sequence[RetrievalQuery]) -> dict[str, Any]:
    """Counts used by the dry-run and the run metadata."""
    groups: dict[str, dict[str, int]] = defaultdict(lambda: {"queries": 0, "scorable": 0})
    for q in queries:
        groups[q.group]["queries"] += 1
        groups[q.group]["scorable"] += q.scorable
    statuses: dict[str, int] = defaultdict(int)
    for q in queries:
        statuses[q.annotation_status] += 1
    scorable = sum(q.scorable for q in queries)
    return {
        "queries": len(queries),
        "scorable": scorable,
        "unscorable": len(queries) - scorable,
        "groups": {k: dict(v) for k, v in sorted(groups.items())},
        "annotation_status_counts": dict(sorted(statuses.items())),
    }


# --- corpus hash ------------------------------------------------------------------------------


def corpus_fingerprint(knowledge_base_dir: Path) -> dict[str, Any]:
    """Per-file and combined SHA-256 of the policy documents (CRLF-normalised, read-only)."""
    try:
        files = sorted(knowledge_base_dir.glob("*.md"))
        hashes = {
            p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in files
        }
    except OSError as exc:
        raise EvaluationError(
            f"Cannot read the knowledge-base documents ({type(exc).__name__})."
        ) from exc
    combined = hashlib.sha256(
        "".join(f"{name}:{digest}\n" for name, digest in hashes.items()).encode("utf-8")
    ).hexdigest()
    return {"documents": len(hashes), "files": hashes, "corpus_sha256": combined}


# --- execution --------------------------------------------------------------------------------


class SupportsRetrieve(Protocol):
    def retrieve(self, query: str, category: Any = ..., top_k: int = ...) -> Sequence[Any]: ...


@dataclass(frozen=True)
class QueryOutcome:
    query: RetrievalQuery
    category_filter: str | None
    chunk_ids: tuple[str, ...]
    chunk_policy_ids: tuple[str, ...]  # one per chunk, ranked, duplicates kept
    scores: tuple[float, ...]
    latency_ms: float
    metrics: dict[int, QueryMetrics] = field(default_factory=dict)  # empty if not scorable

    @property
    def ranked_policy_ids(self) -> list[str]:
        return unique_in_order(self.chunk_policy_ids)


def cutoffs_for(top_k: int) -> tuple[int, ...]:
    """Metric cutoffs: 1, 3 and 5 where they fit, plus the retrieval depth itself."""
    return tuple(sorted({c for c in DEFAULT_CUTOFFS if c <= top_k} | {top_k}))


def run_queries(
    retriever: SupportsRetrieve,
    queries: Sequence[RetrievalQuery],
    *,
    top_k: int,
    oracle_category_filter: bool = False,
    clock: Callable[[], float] = time.perf_counter,
    warmup: bool = True,
) -> list[QueryOutcome]:
    """Run every query through ``retriever`` once and score the ranked policies.

    One retrieval of ``top_k`` chunks per query serves every cutoff: the chunk list is reduced to
    its distinct policies (best rank first) and metric@K uses the first K of them.

    ``warmup`` runs one untimed throw-away query so index/model loading and first-call overhead do
    not distort the latency of the first real query.
    """
    from customer_support.knowledge.retriever import validate_top_k

    validate_top_k(top_k)
    if not queries:
        raise EvaluationError("There are no evaluation queries to run.")
    cutoffs = cutoffs_for(top_k)
    known_categories = {c.value for c in TriageCategory} - {TriageCategory.UNKNOWN.value}

    if warmup:
        retriever.retrieve(WARMUP_QUERY, None, top_k)

    outcomes: list[QueryOutcome] = []
    for query in queries:
        category = (
            query.group if oracle_category_filter and query.group in known_categories else None
        )
        started = clock()
        chunks = list(retriever.retrieve(query.text, category, top_k))
        latency_ms = (clock() - started) * 1000.0
        policy_ids = tuple(str(chunk.metadata["policy_id"]) for chunk in chunks)
        metrics = (
            {k: evaluate_query(policy_ids, query.expected_policy_ids, k) for k in cutoffs}
            if query.scorable
            else {}
        )
        outcomes.append(
            QueryOutcome(
                query=query,
                category_filter=category,
                chunk_ids=tuple(chunk.chunk_id for chunk in chunks),
                chunk_policy_ids=policy_ids,
                scores=tuple(float(chunk.relevance_score) for chunk in chunks),
                latency_ms=latency_ms,
                metrics=metrics,
            )
        )
    return outcomes


# --- aggregation ------------------------------------------------------------------------------


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (``q`` in 0..100) of an ascending, non-empty sequence."""
    rank = max(1, math.ceil(q / 100.0 * len(sorted_values)))
    return sorted_values[rank - 1]


def _latency(values: Sequence[float]) -> dict[str, float | int]:
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "mean": round(statistics.fmean(ordered), 3),
        "median": round(statistics.median(ordered), 3),
        "p95": round(_percentile(ordered, 95), 3),
        "min": round(ordered[0], 3),
        "max": round(ordered[-1], 3),
    }


def _top_scores(outcomes: Sequence[QueryOutcome]) -> dict[str, float | int] | None:
    tops = [o.scores[0] for o in outcomes if o.scores]
    if not tops:
        return None
    return {
        "count": len(tops),
        "mean": round(statistics.fmean(tops), 4),
        "min": round(min(tops), 4),
        "max": round(max(tops), 4),
    }


def _relevance(outcomes: Sequence[QueryOutcome], cutoffs: Sequence[int]) -> dict[str, Any] | None:
    scorable = [o for o in outcomes if o.query.scorable]
    if not scorable:
        return None
    return {str(k): aggregate([o.metrics[k] for o in scorable]).as_dict() for k in cutoffs}


def _behaviour(outcomes: Sequence[QueryOutcome]) -> dict[str, Any]:
    n = len(outcomes)
    empty = sum(not o.chunk_ids for o in outcomes)
    return {
        "executed": n,
        "empty_result_count": empty,
        "empty_result_rate": round(empty / n, 6),
        "mean_chunks_returned": round(statistics.fmean(len(o.chunk_ids) for o in outcomes), 4),
        "mean_distinct_policies_returned": round(
            statistics.fmean(len(o.ranked_policy_ids) for o in outcomes), 4
        ),
    }


def summarize(outcomes: Sequence[QueryOutcome], *, top_k: int) -> dict[str, Any]:
    """Overall and per-group metrics, latency and retrieval-behaviour statistics."""
    if not outcomes:
        raise EvaluationError("There are no outcomes to summarize.")
    cutoffs = cutoffs_for(top_k)
    by_group: dict[str, list[QueryOutcome]] = defaultdict(list)
    for outcome in outcomes:
        by_group[outcome.query.group].append(outcome)

    scorable = [o for o in outcomes if o.query.scorable]
    unscorable = [o for o in outcomes if not o.query.scorable]
    return {
        "cutoffs": list(cutoffs),
        "primary_k": top_k,
        "queries_total": len(outcomes),
        "queries_scorable": len(scorable),
        "queries_unscorable": len(unscorable),
        "relevance_metrics_by_k": _relevance(outcomes, cutoffs),
        "retrieval_behaviour": _behaviour(outcomes),
        "latency_ms": _latency([o.latency_ms for o in outcomes]),
        "top_score": {
            "scorable_queries": _top_scores(scorable),
            "unscorable_queries": _top_scores(unscorable),
            "note": "score = exp(-cosine distance); comparable only within one embedding model",
        },
        "by_group": {
            group: {
                "queries": len(items),
                "scorable": sum(o.query.scorable for o in items),
                "relevance_metrics_by_k": _relevance(items, cutoffs),
                "retrieval_behaviour": _behaviour(items),
                "latency_ms_mean": round(statistics.fmean(o.latency_ms for o in items), 3),
            }
            for group, items in sorted(by_group.items())
        },
    }


# --- persistence ------------------------------------------------------------------------------


def new_run_id(now: datetime | None = None) -> str:
    stamp = now or datetime.now(UTC)
    return f"{stamp:%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"


def _package_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def build_run_metadata(
    *,
    run_id: str,
    created_at: str,
    source: str,
    dataset_path: Path,
    description: Mapping[str, Any],
    human_validated: bool,
    corpus: Mapping[str, Any],
    index: Mapping[str, Any],
    retrieval_config: Mapping[str, Any],
) -> dict[str, Any]:
    judgments = _JUDGMENT_DESCRIPTIONS["sanity" if source == "sanity" else "triage"]
    limitations = [
        "Relevance judgments are AI-assisted or hand-written and not independently human-validated;"
        " this is not a verified benchmark.",
        "Policy-level, binary relevance: a policy is relevant or not; no graded relevance.",
        "Raw ticket text is the query. The production retrieval agent writes its own query, so this"
        " measures the retriever, not the Knowledge Retrieval Agent.",
        "Precision@K divides by K although K chunks cover fewer than K distinct policies, so it"
        " cannot reach 1.0 for small expected sets; compare it only between runs with the same K.",
        "Latency is local wall-clock time on this machine after an untimed warm-up; it varies"
        " between runs and is not part of the deterministic result.",
    ]
    if source == "triage-test":
        limitations.append(
            "Test-set rule: do not tune chunking, top-k, embeddings or the corpus against these "
            "results; use the development set for that."
        )
    return {
        "label": PRELIMINARY_LABEL,
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "created_at_utc": created_at,
        "api_calls": "none - local embedding model and local vector index only",
        "dataset": {
            "source": source,
            "file": dataset_path.name,
            "sha256": dataset_sha256(dataset_path),
            "human_validated": human_validated,
            "relevance_judgments": judgments,
            **dict(description),
        },
        "corpus": dict(corpus),
        "index": dict(index),
        "retrieval_config": dict(retrieval_config),
        "metric_definitions": {
            "level": "policy (chunks de-duplicated to their best-ranked policy)",
            "precision_at_k": "|ranked[:K] intersect relevant| / K",
            "recall_at_k": "|ranked[:K] intersect relevant| / |relevant|",
            "mrr": "mean of 1 / rank of the first relevant policy (0 if none within K)",
            "hit_rate_at_k": "share of queries with at least one relevant policy in ranked[:K]",
            "ndcg_at_k": "binary-relevance DCG / ideal DCG, log2(position + 1) discount",
            "aggregation": (
                "plain mean over scorable queries (>= 1 expected policy); groups likewise; "
                "unscorable queries are excluded from relevance means and counted"
            ),
            "empty_result_rate": "queries with no chunk returned / all executed queries",
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.system(),
            "llama-index-core": _package_version("llama-index-core"),
            "chromadb": _package_version("chromadb"),
        },
        "limitations": limitations,
    }


def prediction_record(outcome: QueryOutcome) -> dict[str, Any]:
    text = outcome.query.text
    record: dict[str, Any] = {
        "query_id": outcome.query.query_id,
        "group": outcome.query.group,
        "annotation_status": outcome.query.annotation_status,
        "query_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "query_chars": len(text),
        "category_filter": outcome.category_filter,
        "expected_policy_ids": list(outcome.query.expected_policy_ids),
        "scorable": outcome.query.scorable,
        "retrieved_chunk_ids": list(outcome.chunk_ids),
        "retrieved_chunk_policy_ids": list(outcome.chunk_policy_ids),
        "ranked_policy_ids": outcome.ranked_policy_ids,
        "scores": [round(s, 6) for s in outcome.scores],
        "chunks_returned": len(outcome.chunk_ids),
        "latency_ms": round(outcome.latency_ms, 3),
        "metrics_by_k": {
            str(k): {
                "precision": m.precision_at_k,
                "recall": m.recall_at_k,
                "reciprocal_rank": m.reciprocal_rank,
                "hit": m.hit_at_k,
                "ndcg": m.ndcg_at_k,
            }
            for k, m in outcome.metrics.items()
        }
        or None,
    }
    return record


def _atomic_write(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def render_readme(metadata: Mapping[str, Any], summary: Mapping[str, Any]) -> str:
    primary = str(summary["primary_k"])
    lines = [
        f"# Retrieval evaluation - {metadata['run_id']}",
        "",
        f"**{metadata['label']}**",
        "",
        f"- Dataset: `{metadata['dataset']['file']}` (source `{metadata['dataset']['source']}`, "
        f"sha256 `{metadata['dataset']['sha256']}`)",
        f"- Queries: {summary['queries_total']} executed, {summary['queries_scorable']} scorable, "
        f"{summary['queries_unscorable']} without expected policies (not scored)",
        f"- Retrieval depth: {metadata['retrieval_config']['top_k']} chunks; mode: "
        f"{metadata['retrieval_config']['category_filter_mode']}",
        f"- API calls: {metadata['api_calls']}",
        "",
    ]
    metrics = summary["relevance_metrics_by_k"]
    if metrics:
        lines += [
            "| K | Precision@K | Recall@K | MRR | Hit Rate@K | NDCG@K |",
            "|---|---|---|---|---|---|",
        ]
        for k in summary["cutoffs"]:
            m = metrics[str(k)]
            lines.append(
                f"| {k} | {m['mean_precision_at_k']:.3f} | {m['mean_recall_at_k']:.3f} | "
                f"{m['mrr']:.3f} | {m['hit_rate_at_k']:.3f} | {m['mean_ndcg_at_k']:.3f} |"
            )
        lines.append("")
    behaviour = summary["retrieval_behaviour"]
    latency = summary["latency_ms"]
    lines += [
        f"- Empty-result rate: {behaviour['empty_result_rate']:.3f}; mean chunks returned "
        f"{behaviour['mean_chunks_returned']:.2f}; mean distinct policies "
        f"{behaviour['mean_distinct_policies_returned']:.2f}",
        f"- Latency (ms): mean {latency['mean']}, median {latency['median']}, p95 {latency['p95']}",
        f"- Primary cutoff K={primary}. Details: `{METRICS_FILENAME}`, `{PREDICTIONS_FILENAME}`, "
        f"`{METADATA_FILENAME}`.",
        "",
        "## Limitations",
        "",
        *[f"- {item}" for item in metadata["limitations"]],
        "",
    ]
    return "\n".join(lines)


def save_run(
    evaluation_dir: Path,
    metadata: Mapping[str, Any],
    summary: Mapping[str, Any],
    outcomes: Sequence[QueryOutcome],
) -> Path:
    """Write a new run directory (``exist_ok=False``: an earlier run is never overwritten)."""
    run_dir = evaluation_dir / RESULTS_DIRNAME / f"{RUN_PREFIX}{metadata['run_id']}"
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
        lines = "".join(
            json.dumps(prediction_record(o), ensure_ascii=True) + "\n" for o in outcomes
        )
        _atomic_write(run_dir / PREDICTIONS_FILENAME, lines)
        _atomic_write(
            run_dir / METRICS_FILENAME,
            json.dumps(
                {"label": metadata["label"], "run_id": metadata["run_id"], **summary},
                indent=2,
                ensure_ascii=True,
            )
            + "\n",
        )
        _atomic_write(
            run_dir / METADATA_FILENAME, json.dumps(metadata, indent=2, ensure_ascii=True) + "\n"
        )
        _atomic_write(run_dir / README_FILENAME, render_readme(metadata, summary))
    except OSError as exc:
        raise PersistenceError(
            f"Could not save the retrieval evaluation ({type(exc).__name__})."
        ) from exc
    logger.info("Saved retrieval evaluation %s", metadata["run_id"])
    return run_dir
