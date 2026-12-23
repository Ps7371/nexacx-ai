"""Development sanity benchmark for retrieval.

This is a *small, hand-curated* smoke check of retrieval quality against the ten policy
documents - not the final benchmark. Labels are policy-level (which policies a good answer
should draw on). Results are written to a new JSON file per run and never overwrite earlier runs.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from customer_support.evaluation.retrieval_metrics import (
    AggregateMetrics,
    QueryMetrics,
    aggregate,
    evaluate_query,
    unique_in_order,
)
from customer_support.exceptions import KnowledgeBaseError, PersistenceError
from customer_support.knowledge.retriever import SCORE_TYPE, KnowledgeRetriever, normalize_category
from customer_support.logging_config import get_logger
from customer_support.schemas import TriageCategory

logger = get_logger(__name__)

DATASET_FILENAME = "retrieval_sanity.jsonl"
RESULTS_DIRNAME = "results"


class SanityRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    category: str | None = None
    expected_relevant_policy_ids: list[str] = Field(min_length=1)
    query_type: str | None = None

    @field_validator("category")
    @classmethod
    def _valid_category(cls, value: str | None) -> str | None:
        if value is not None and value not in {c.value for c in TriageCategory}:
            raise ValueError(f"unknown category {value!r}")
        return value

    @field_validator("expected_relevant_policy_ids")
    @classmethod
    def _unique_ids(cls, value: list[str]) -> list[str]:
        if any(not v.strip() for v in value):
            raise ValueError("policy ids must be non-empty")
        if len(set(value)) != len(value):
            raise ValueError("duplicate policy ids")
        return value


@dataclass(frozen=True)
class QueryResult:
    record: SanityRecord
    category_filter: str | None
    retrieved_policy_ids: list[str]  # de-duplicated, best first
    retrieved_chunk_ids: list[str]
    scores: list[float]
    metrics: QueryMetrics


@dataclass(frozen=True)
class SanityReport:
    run_id: str
    created_at: str
    top_k: int
    use_category: bool
    dataset_path: str
    dataset_sha256: str
    index: dict[str, Any]
    aggregate: AggregateMetrics
    by_query_type: dict[str, AggregateMetrics]
    results: list[QueryResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "created_at": self.created_at,
            "top_k": self.top_k,
            "use_category_filter": self.use_category,
            "level": "policy (chunks de-duplicated to their best-ranked policy)",
            "score_type": SCORE_TYPE,
            "dataset": {"path": self.dataset_path, "sha256": self.dataset_sha256},
            "index": self.index,
            "aggregate": self.aggregate.as_dict(),
            "by_query_type": {k: v.as_dict() for k, v in sorted(self.by_query_type.items())},
            "queries": [
                {
                    "query_id": r.record.query_id,
                    "query": r.record.query,
                    "query_type": r.record.query_type,
                    "category_filter": r.category_filter,
                    "expected_policy_ids": r.record.expected_relevant_policy_ids,
                    "retrieved_policy_ids": r.retrieved_policy_ids,
                    "retrieved_chunk_ids": r.retrieved_chunk_ids,
                    "scores": r.scores,
                    "metrics": {
                        "precision_at_k": r.metrics.precision_at_k,
                        "recall_at_k": r.metrics.recall_at_k,
                        "reciprocal_rank": r.metrics.reciprocal_rank,
                        "hit_at_k": r.metrics.hit_at_k,
                        "ndcg_at_k": r.metrics.ndcg_at_k,
                    },
                }
                for r in self.results
            ],
        }


def default_dataset_path(evaluation_dir: Path) -> Path:
    return evaluation_dir / DATASET_FILENAME


def load_sanity_dataset(path: Path, valid_policy_ids: Iterable[str]) -> list[SanityRecord]:
    """Load and validate the JSONL dataset; every problem is reported together."""
    valid = set(valid_policy_ids)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise KnowledgeBaseError(
            f"Cannot read the sanity dataset {path} ({type(exc).__name__})."
        ) from exc

    records: list[SanityRecord] = []
    problems: list[str] = []
    seen_ids: set[str] = set()
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = SanityRecord.model_validate(json.loads(line))
        except json.JSONDecodeError:
            problems.append(f"line {number}: not valid JSON")
            continue
        except ValidationError as exc:
            fields = ", ".join(
                sorted({".".join(map(str, e["loc"])) or "record" for e in exc.errors()})
            )
            problems.append(f"line {number}: invalid record ({fields})")
            continue
        if record.query_id in seen_ids:
            problems.append(f"line {number}: duplicate query_id {record.query_id}")
        seen_ids.add(record.query_id)
        unknown = [p for p in record.expected_relevant_policy_ids if p not in valid]
        if unknown:
            problems.append(f"line {number} ({record.query_id}): unknown policy id(s) {unknown}")
        records.append(record)

    if not records and not problems:
        problems.append("the dataset contains no records")
    if problems:
        raise KnowledgeBaseError(
            f"{len(problems)} problem(s) in {path.name}:\n  - " + "\n  - ".join(problems)
        )
    return records


def run_sanity_evaluation(
    retriever: KnowledgeRetriever,
    records: list[SanityRecord],
    dataset_path: Path,
    *,
    top_k: int,
    use_category: bool = False,
) -> SanityReport:
    """Run every record through ``retriever`` and compute policy-level metrics.

    With ``use_category`` a record's own ``category`` becomes a retrieval filter; otherwise all
    queries are unfiltered (pure semantic retrieval).
    """
    if not records:
        raise KnowledgeBaseError("There are no sanity records to evaluate.")

    results: list[QueryResult] = []
    for record in records:
        category = normalize_category(record.category) if use_category else None
        chunks = retriever.retrieve(record.query, category=category, top_k=top_k)
        policy_ids = [chunk.metadata["policy_id"] for chunk in chunks]
        metrics = evaluate_query(policy_ids, record.expected_relevant_policy_ids, top_k)
        results.append(
            QueryResult(
                record=record,
                category_filter=category,
                retrieved_policy_ids=unique_in_order(policy_ids),
                retrieved_chunk_ids=[c.chunk_id for c in chunks],
                scores=[c.relevance_score for c in chunks],
                metrics=metrics,
            )
        )

    grouped: dict[str, list[QueryMetrics]] = defaultdict(list)
    for r in results:
        grouped[r.record.query_type or "untyped"].append(r.metrics)

    info = retriever.index_info
    now = datetime.now(UTC)
    return SanityReport(
        run_id=f"{now:%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}",
        created_at=now.isoformat(timespec="seconds"),
        top_k=top_k,
        use_category=use_category,
        dataset_path=dataset_path.name,
        dataset_sha256=hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        index={
            "collection": info.collection_name,
            "chunk_count": info.chunk_count,
            "embedding_model": info.embedding_model,
            "embedding_dimension": info.embedding_dimension,
            "warnings": list(info.warnings),
        },
        aggregate=aggregate([r.metrics for r in results]),
        by_query_type={k: aggregate(v) for k, v in grouped.items()},
        results=results,
    )


def save_report(report: SanityReport, evaluation_dir: Path) -> Path:
    """Write the report to a new file under ``<evaluation_dir>/results/`` (never overwrites)."""
    directory = evaluation_dir / RESULTS_DIRNAME
    path = directory / f"sanity_{report.run_id}.json"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:  # "x": fail rather than overwrite
            json.dump(report.to_dict(), handle, indent=2, ensure_ascii=False)
            handle.write("\n")
    except OSError as exc:
        raise PersistenceError(
            f"Could not save the evaluation results to {directory} ({type(exc).__name__})."
        ) from exc
    logger.info("Saved sanity evaluation %s", report.run_id)
    return path
