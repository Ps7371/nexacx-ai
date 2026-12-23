"""Policy-level retrieval metrics.

Evaluation is at the **policy-document** level: a retrieval result is a ranked list of
policy ids derived from the retrieved chunks. Several chunks of the same policy count once,
at the position of its highest-ranked chunk (``unique_in_order``).

Definitions, for one query with ``K`` the cutoff, ``ranked`` the de-duplicated policy list
truncated to its first ``K`` entries and ``R`` the set of expected relevant policies (|R| >= 1):

* Precision@K = |ranked ∩ R| / K            (denominator is always K, even if fewer than K
                                             policies were returned)
* Recall@K    = |ranked ∩ R| / |R|
* RR          = 1 / rank of the first relevant policy in ``ranked`` (0 if none)
* Hit@K       = 1 if |ranked ∩ R| >= 1 else 0
* NDCG@K      = DCG / IDCG with binary relevance; DCG = Σ rel_i / log2(i + 1), i = 1-based
                position in ``ranked``; IDCG = Σ_{i=1..min(|R|, K)} 1 / log2(i + 1)

Aggregates over N queries are plain means: mean precision, mean recall, MRR (mean RR),
Hit Rate@K (mean Hit@K) and mean NDCG@K. An empty ranking scores 0 everywhere. A query
without expected policies is invalid and raises ``ValueError`` instead of being scored.

Because retrieval is chunk-level, K chunks usually cover fewer than K distinct policies, so
Precision@K (denominator K) cannot reach 1.0 when the expected set is small. That is a property
of the metric definition, not a retrieval fault; compare it only between runs with the same K.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class QueryMetrics:
    k: int
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    hit_at_k: float
    ndcg_at_k: float


@dataclass(frozen=True)
class AggregateMetrics:
    k: int
    query_count: int
    mean_precision_at_k: float
    mean_recall_at_k: float
    mrr: float
    hit_rate_at_k: float
    mean_ndcg_at_k: float

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def unique_in_order(policy_ids: Iterable[str]) -> list[str]:
    """Drop repeated policy ids, keeping each one's first (highest-ranked) occurrence."""
    seen: set[str] = set()
    ordered: list[str] = []
    for policy_id in policy_ids:
        if policy_id not in seen:
            seen.add(policy_id)
            ordered.append(policy_id)
    return ordered


def _prepare(
    retrieved: Sequence[str], relevant: Iterable[str], k: int
) -> tuple[list[str], set[str]]:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    relevant_set = set(relevant)
    if not relevant_set:
        raise ValueError("expected_relevant_policy_ids must not be empty")
    for policy_id in (*retrieved, *relevant_set):
        if not isinstance(policy_id, str) or not policy_id.strip():
            raise ValueError("policy ids must be non-empty strings")
    return unique_in_order(retrieved)[:k], relevant_set


def precision_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    ranked, relevant_set = _prepare(retrieved, relevant, k)
    return sum(p in relevant_set for p in ranked) / k


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    ranked, relevant_set = _prepare(retrieved, relevant, k)
    return sum(p in relevant_set for p in ranked) / len(relevant_set)


def reciprocal_rank(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    ranked, relevant_set = _prepare(retrieved, relevant, k)
    for position, policy_id in enumerate(ranked, start=1):
        if policy_id in relevant_set:
            return 1.0 / position
    return 0.0


def hit_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    ranked, relevant_set = _prepare(retrieved, relevant, k)
    return 1.0 if any(p in relevant_set for p in ranked) else 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    ranked, relevant_set = _prepare(retrieved, relevant, k)
    dcg = sum(1.0 / math.log2(i + 1) for i, p in enumerate(ranked, start=1) if p in relevant_set)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant_set), k) + 1))
    return dcg / ideal


def evaluate_query(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> QueryMetrics:
    """All metrics for one query. ``retrieved`` may contain repeated policy ids."""
    relevant_set = set(relevant)
    return QueryMetrics(
        k=k,
        precision_at_k=precision_at_k(retrieved, relevant_set, k),
        recall_at_k=recall_at_k(retrieved, relevant_set, k),
        reciprocal_rank=reciprocal_rank(retrieved, relevant_set, k),
        hit_at_k=hit_at_k(retrieved, relevant_set, k),
        ndcg_at_k=ndcg_at_k(retrieved, relevant_set, k),
    )


def aggregate(results: Sequence[QueryMetrics]) -> AggregateMetrics:
    """Mean of per-query metrics. All results must share the same ``k``."""
    if not results:
        raise ValueError("cannot aggregate zero queries")
    ks = {r.k for r in results}
    if len(ks) != 1:
        raise ValueError(f"all queries must use the same k, got {sorted(ks)}")
    n = len(results)
    return AggregateMetrics(
        k=ks.pop(),
        query_count=n,
        mean_precision_at_k=sum(r.precision_at_k for r in results) / n,
        mean_recall_at_k=sum(r.recall_at_k for r in results) / n,
        mrr=sum(r.reciprocal_rank for r in results) / n,
        hit_rate_at_k=sum(r.hit_at_k for r in results) / n,
        mean_ndcg_at_k=sum(r.ndcg_at_k for r in results) / n,
    )
