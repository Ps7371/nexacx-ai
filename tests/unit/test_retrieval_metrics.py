from __future__ import annotations

import math

import pytest

from customer_support.evaluation.retrieval_metrics import (
    QueryMetrics,
    aggregate,
    evaluate_query,
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    unique_in_order,
)

# Worked example used throughout: ranking A, B, C; relevant {B, D}; K = 3.
RETRIEVED = ["A", "B", "C"]
RELEVANT = {"B", "D"}


def test_precision_uses_k_as_denominator() -> None:
    assert precision_at_k(RETRIEVED, RELEVANT, 3) == pytest.approx(1 / 3)
    assert precision_at_k(RETRIEVED, RELEVANT, 2) == pytest.approx(1 / 2)


def test_recall_uses_number_of_relevant_policies_as_denominator() -> None:
    assert recall_at_k(RETRIEVED, RELEVANT, 3) == pytest.approx(1 / 2)
    assert recall_at_k(["B", "D"], RELEVANT, 3) == 1.0


def test_reciprocal_rank_is_one_over_first_relevant_position() -> None:
    assert reciprocal_rank(RETRIEVED, RELEVANT, 3) == pytest.approx(1 / 2)
    assert reciprocal_rank(["B", "A"], RELEVANT, 3) == 1.0
    assert reciprocal_rank(["X", "Y", "D"], RELEVANT, 3) == pytest.approx(1 / 3)


def test_hit_at_k() -> None:
    assert hit_at_k(RETRIEVED, RELEVANT, 3) == 1.0
    assert hit_at_k(["X", "Y"], RELEVANT, 3) == 0.0


def test_ndcg_binary_relevance() -> None:
    dcg = 1 / math.log2(3)  # relevant policy at position 2
    ideal = 1 / math.log2(2) + 1 / math.log2(3)  # two relevant policies fill positions 1-2
    assert ndcg_at_k(RETRIEVED, RELEVANT, 3) == pytest.approx(dcg / ideal)


def test_ndcg_is_one_for_a_perfect_ranking_and_depends_on_position() -> None:
    assert ndcg_at_k(["B", "D", "X"], RELEVANT, 3) == pytest.approx(1.0)
    assert ndcg_at_k(["X", "B", "D"], RELEVANT, 3) < ndcg_at_k(["B", "X", "D"], RELEVANT, 3) < 1.0


def test_ndcg_ideal_is_capped_by_k() -> None:
    relevant = {"A", "B", "C", "D"}
    assert ndcg_at_k(["A", "B"], relevant, 2) == pytest.approx(1.0)  # best possible at K=2


def test_results_beyond_k_are_ignored() -> None:
    ranking = ["X", "Y", "B"]

    assert precision_at_k(ranking, {"B"}, 2) == 0.0
    assert recall_at_k(ranking, {"B"}, 2) == 0.0
    assert reciprocal_rank(ranking, {"B"}, 2) == 0.0
    assert hit_at_k(ranking, {"B"}, 2) == 0.0
    assert ndcg_at_k(ranking, {"B"}, 2) == 0.0
    assert reciprocal_rank(ranking, {"B"}, 3) == pytest.approx(1 / 3)


def test_duplicate_policies_count_once_at_their_best_rank() -> None:
    chunk_level = ["A", "A", "B", "B", "B"]

    assert unique_in_order(chunk_level) == ["A", "B"]
    assert precision_at_k(chunk_level, {"B"}, 5) == pytest.approx(1 / 5)  # B counted once
    assert recall_at_k(chunk_level, {"B"}, 5) == 1.0
    assert reciprocal_rank(chunk_level, {"B"}, 5) == pytest.approx(1 / 2)  # rank among policies
    assert reciprocal_rank(["B", "B", "A"], {"A"}, 3) == pytest.approx(1 / 2)


def test_duplicate_expected_ids_are_a_set() -> None:
    assert recall_at_k(["B"], ["B", "B", "D"], 3) == pytest.approx(1 / 2)


def test_k_larger_than_number_of_results() -> None:
    metrics = evaluate_query(["A"], {"A"}, 5)

    assert metrics.precision_at_k == pytest.approx(1 / 5)  # still divided by K
    assert metrics.recall_at_k == 1.0
    assert metrics.reciprocal_rank == 1.0
    assert metrics.ndcg_at_k == pytest.approx(1.0)


def test_empty_retrieval_scores_zero() -> None:
    metrics = evaluate_query([], {"A"}, 5)

    assert metrics == QueryMetrics(
        k=5, precision_at_k=0, recall_at_k=0, reciprocal_rank=0, hit_at_k=0, ndcg_at_k=0
    )


def test_no_relevant_policy_retrieved_scores_zero() -> None:
    metrics = evaluate_query(["X", "Y", "Z"], {"A", "B"}, 3)

    assert (metrics.precision_at_k, metrics.recall_at_k, metrics.reciprocal_rank) == (0, 0, 0)
    assert (metrics.hit_at_k, metrics.ndcg_at_k) == (0, 0)


@pytest.mark.parametrize("relevant", [[], set()])
def test_missing_expected_labels_are_rejected(relevant: object) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        evaluate_query(["A"], relevant, 3)  # type: ignore[arg-type]


@pytest.mark.parametrize("k", [0, -1, 2.5, True, "3"])
def test_invalid_k_is_rejected(k: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        precision_at_k(["A"], {"A"}, k)  # type: ignore[arg-type]


def test_blank_policy_ids_are_rejected() -> None:
    with pytest.raises(ValueError, match="non-empty strings"):
        precision_at_k(["A", " "], {"A"}, 3)
    with pytest.raises(ValueError, match="non-empty strings"):
        precision_at_k(["A"], {""}, 3)


def test_aggregate_computes_means_over_queries() -> None:
    hit = evaluate_query(["A", "X"], {"A"}, 2)  # P=.5 R=1 RR=1 hit=1 ndcg=1
    miss = evaluate_query(["X", "Y"], {"A"}, 2)  # all zero
    half = evaluate_query(["X", "A"], {"A"}, 2)  # P=.5 R=1 RR=.5 hit=1

    result = aggregate([hit, miss, half])

    assert result.query_count == 3 and result.k == 2
    assert result.mean_precision_at_k == pytest.approx((0.5 + 0 + 0.5) / 3)
    assert result.mean_recall_at_k == pytest.approx(2 / 3)
    assert result.mrr == pytest.approx((1 + 0 + 0.5) / 3)
    assert result.hit_rate_at_k == pytest.approx(2 / 3)
    assert result.mean_ndcg_at_k == pytest.approx((1 + 0 + 1 / math.log2(3)) / 3)
    assert result.as_dict()["query_count"] == 3


def test_aggregate_rejects_empty_and_mixed_k() -> None:
    with pytest.raises(ValueError, match="zero queries"):
        aggregate([])
    with pytest.raises(ValueError, match="same k"):
        aggregate([evaluate_query(["A"], {"A"}, 1), evaluate_query(["A"], {"A"}, 2)])
