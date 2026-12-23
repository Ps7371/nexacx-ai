"""Phase 5B.2 retrieval evaluation: pure logic with a fake retriever (unit tests only).

The metric definitions themselves are tested in ``test_retrieval_metrics.py``; these tests cover
how the evaluation applies them: queries without expected policies, empty results, duplicate
chunks of one policy, group aggregation, latency, serialization, determinism and storage.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from customer_support.evaluation import retrieval_eval as rev
from customer_support.exceptions import EvaluationError, PersistenceError


@dataclass
class Chunk:
    chunk_id: str
    metadata: dict[str, Any]
    relevance_score: float


@dataclass
class FakeRetriever:
    """Returns a scripted list of (policy_id, score) chunks per query text."""

    script: dict[str, list[tuple[str, float]]]
    calls: list[tuple[str, Any, int]] = field(default_factory=list)

    def retrieve(self, query: str, category: Any = None, top_k: int = 5) -> list[Chunk]:
        self.calls.append((query, category, top_k))
        rows = self.script.get(query, [])
        return [
            Chunk(f"{policy}::chunk-{i:03d}", {"policy_id": policy}, score)
            for i, (policy, score) in enumerate(rows[:top_k])
        ]


def query(
    query_id: str, text: str, group: str, expected: tuple[str, ...], status: str = "ai_reviewed"
) -> rev.RetrievalQuery:
    return rev.RetrievalQuery(query_id, text, group, expected, status)


QUERIES = [
    query("Q1", "refund please", "REFUND", ("REF-001",)),
    query("Q2", "double charged", "PAYMENT", ("PAY-002", "REF-001")),
    query("Q3", "where is my parcel", "DELIVERY", ("DEL-001",)),
    query("Q4", "hello there", "UNKNOWN", ()),
    query("Q5", "nothing matches", "DELIVERY", ("DEL-001",)),
]
SCRIPT = {
    # relevant policy first, a second chunk of the same policy later (duplicate id)
    "refund please": [("REF-001", 0.9), ("PAY-001", 0.7), ("REF-001", 0.6)],
    # relevant policy only at rank 2; second expected policy at rank 3
    "double charged": [("PAY-001", 0.8), ("PAY-002", 0.75), ("REF-001", 0.5)],
    "where is my parcel": [("SHP-001", 0.8), ("INV-001", 0.7), ("PAY-001", 0.6)],
    "hello there": [("ACC-001", 0.4)],
    "nothing matches": [],  # empty result
}


@pytest.fixture
def outcomes() -> list[rev.QueryOutcome]:
    return rev.run_queries(FakeRetriever(SCRIPT), QUERIES, top_k=5)


# --- execution --------------------------------------------------------------------------------


def test_cutoffs_include_the_retrieval_depth() -> None:
    assert rev.cutoffs_for(5) == (1, 3, 5)
    assert rev.cutoffs_for(4) == (1, 3, 4)
    assert rev.cutoffs_for(2) == (1, 2)
    assert rev.cutoffs_for(1) == (1,)
    assert rev.cutoffs_for(10) == (1, 3, 5, 10)


def test_each_query_is_retrieved_once_after_one_untimed_warmup() -> None:
    retriever = FakeRetriever(SCRIPT)
    rev.run_queries(retriever, QUERIES, top_k=5)

    texts = [c[0] for c in retriever.calls]
    assert texts[0] == rev.WARMUP_QUERY
    assert texts[1:] == [q.text for q in QUERIES]
    assert all(c[2] == 5 for c in retriever.calls)
    assert all(c[1] is None for c in retriever.calls)  # unfiltered by default


def test_warmup_can_be_disabled() -> None:
    retriever = FakeRetriever(SCRIPT)
    rev.run_queries(retriever, QUERIES, top_k=5, warmup=False)
    assert len(retriever.calls) == len(QUERIES)


def test_oracle_category_filter_uses_group_but_not_unknown_or_unspecified() -> None:
    retriever = FakeRetriever(SCRIPT)
    queries = [*QUERIES, query("Q6", "x", rev.UNSPECIFIED_GROUP, ("DEL-001",))]
    outcomes = rev.run_queries(
        retriever, queries, top_k=5, oracle_category_filter=True, warmup=False
    )

    assert [o.category_filter for o in outcomes] == [
        "REFUND",
        "PAYMENT",
        "DELIVERY",
        None,  # UNKNOWN never filters
        "DELIVERY",
        None,  # not a triage category
    ]


def test_per_query_scores_are_computed_at_policy_level(outcomes: list[rev.QueryOutcome]) -> None:
    q1, q2, q3, q4, q5 = outcomes

    # Q1: REF-001 at rank 1; the repeated REF-001 chunk does not add a policy
    assert q1.ranked_policy_ids == ["REF-001", "PAY-001"]
    assert q1.metrics[1].precision_at_k == 1.0 and q1.metrics[1].reciprocal_rank == 1.0
    assert q1.metrics[5].recall_at_k == 1.0
    # Q2: PAY-002 at rank 2, REF-001 at rank 3
    assert q2.metrics[1].hit_at_k == 0.0 and q2.metrics[1].recall_at_k == 0.0
    assert q2.metrics[3].recall_at_k == 1.0
    assert q2.metrics[3].reciprocal_rank == 0.5
    expected_dcg = 1 / math.log2(3) + 1 / math.log2(4)
    expected_idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert q2.metrics[3].ndcg_at_k == pytest.approx(expected_dcg / expected_idcg)
    # Q3: nothing relevant retrieved
    assert q3.metrics[5].hit_at_k == 0.0 and q3.metrics[5].ndcg_at_k == 0.0
    # Q4: no expected policies -> not scored, but still executed
    assert q4.metrics == {} and q4.chunk_ids
    # Q5: empty result scores zero everywhere and does not raise
    assert q5.chunk_ids == () and q5.metrics[5].recall_at_k == 0.0


def test_latency_uses_the_injected_clock() -> None:
    ticks = iter([0.0, 0.010, 1.0, 1.030])  # two queries: 10 ms and 30 ms
    result = rev.run_queries(
        FakeRetriever(SCRIPT),
        QUERIES[:2],
        top_k=5,
        clock=lambda: next(ticks),
        warmup=False,
    )
    assert [round(o.latency_ms, 3) for o in result] == [10.0, 30.0]


def test_invalid_input_is_rejected() -> None:
    with pytest.raises(EvaluationError, match="no evaluation queries"):
        rev.run_queries(FakeRetriever({}), [], top_k=5)
    from customer_support.exceptions import RetrievalError

    with pytest.raises(RetrievalError):
        rev.run_queries(FakeRetriever(SCRIPT), QUERIES, top_k=0)
    with pytest.raises(RetrievalError):
        rev.run_queries(FakeRetriever(SCRIPT), QUERIES, top_k=21)


# --- aggregation ------------------------------------------------------------------------------


def test_summary_excludes_unscorable_queries_from_relevance_means_only(
    outcomes: list[rev.QueryOutcome],
) -> None:
    summary = rev.summarize(outcomes, top_k=5)

    assert summary["queries_total"] == 5
    assert summary["queries_scorable"] == 4 and summary["queries_unscorable"] == 1
    at5 = summary["relevance_metrics_by_k"]["5"]
    assert at5["query_count"] == 4  # Q4 excluded
    # Recall@5 per scorable query: Q1 1.0, Q2 1.0, Q3 0.0, Q5 0.0
    assert at5["mean_recall_at_k"] == pytest.approx(0.5)
    assert at5["hit_rate_at_k"] == pytest.approx(0.5)
    assert at5["mrr"] == pytest.approx((1.0 + 0.5 + 0.0 + 0.0) / 4)
    # behaviour statistics cover all executed queries, including the unscorable one
    behaviour = summary["retrieval_behaviour"]
    assert behaviour["executed"] == 5
    assert behaviour["empty_result_count"] == 1
    assert behaviour["empty_result_rate"] == pytest.approx(0.2)
    assert behaviour["mean_chunks_returned"] == pytest.approx((3 + 3 + 3 + 1 + 0) / 5)
    assert behaviour["mean_distinct_policies_returned"] == pytest.approx((2 + 3 + 3 + 1 + 0) / 5)
    assert summary["top_score"]["unscorable_queries"]["mean"] == pytest.approx(0.4)


def test_category_wise_aggregation(outcomes: list[rev.QueryOutcome]) -> None:
    groups = rev.summarize(outcomes, top_k=5)["by_group"]

    assert set(groups) == {"DELIVERY", "PAYMENT", "REFUND", "UNKNOWN"}
    assert groups["REFUND"]["relevance_metrics_by_k"]["5"]["mrr"] == 1.0
    assert groups["PAYMENT"]["relevance_metrics_by_k"]["1"]["hit_rate_at_k"] == 0.0
    delivery = groups["DELIVERY"]
    assert delivery["queries"] == 2 and delivery["scorable"] == 2
    assert delivery["relevance_metrics_by_k"]["5"]["mean_recall_at_k"] == 0.0
    assert delivery["retrieval_behaviour"]["empty_result_rate"] == pytest.approx(0.5)
    # a group with no scorable query reports no relevance metrics instead of inventing zeros
    unknown = groups["UNKNOWN"]
    assert unknown["scorable"] == 0 and unknown["relevance_metrics_by_k"] is None


def test_summary_without_any_scorable_query_has_no_relevance_metrics() -> None:
    only = rev.run_queries(FakeRetriever(SCRIPT), [QUERIES[3]], top_k=5, warmup=False)
    summary = rev.summarize(only, top_k=5)

    assert summary["relevance_metrics_by_k"] is None
    assert summary["queries_scorable"] == 0


def test_latency_statistics() -> None:
    ticks = iter([0, 0.001, 0, 0.002, 0, 0.003, 0, 0.004, 0, 0.100])
    result = rev.run_queries(
        FakeRetriever(SCRIPT), QUERIES, top_k=5, clock=lambda: next(ticks), warmup=False
    )
    latency = rev.summarize(result, top_k=5)["latency_ms"]

    assert latency["count"] == 5
    assert latency["min"] == 1.0 and latency["max"] == 100.0
    assert latency["median"] == 3.0
    assert latency["p95"] == 100.0  # nearest rank: ceil(0.95 * 5) = 5th value
    assert latency["mean"] == pytest.approx(22.0)


def test_summary_requires_outcomes() -> None:
    with pytest.raises(EvaluationError):
        rev.summarize([], top_k=5)


def test_describe_queries_counts_groups_and_statuses() -> None:
    described = rev.describe_queries(QUERIES)

    assert described["queries"] == 5 and described["scorable"] == 4
    assert described["unscorable"] == 1
    assert described["groups"]["DELIVERY"] == {"queries": 2, "scorable": 2}
    assert described["annotation_status_counts"] == {"ai_reviewed": 5}


# --- determinism ------------------------------------------------------------------------------


def test_evaluation_is_deterministic_apart_from_latency() -> None:
    def run() -> tuple[dict[str, Any], list[dict[str, Any]]]:
        result = rev.run_queries(FakeRetriever(SCRIPT), QUERIES, top_k=5)
        summary = rev.summarize(result, top_k=5)
        summary.pop("latency_ms")
        records = [rev.prediction_record(o) for o in result]
        for record in records:
            record.pop("latency_ms")
        for group in summary["by_group"].values():
            group.pop("latency_ms_mean")
        return summary, records

    assert run() == run()


# --- serialization ----------------------------------------------------------------------------


def test_prediction_records_hold_ids_and_hashes_but_never_the_query_text(
    outcomes: list[rev.QueryOutcome],
) -> None:
    records = [rev.prediction_record(o) for o in outcomes]
    encoded = json.dumps(records)

    for q in QUERIES:
        assert q.text not in encoded
    first = records[0]
    assert first["query_id"] == "Q1" and first["query_chars"] == len("refund please")
    assert len(first["query_sha256"]) == 64
    assert first["retrieved_chunk_ids"] == [
        "REF-001::chunk-000",
        "PAY-001::chunk-001",
        "REF-001::chunk-002",
    ]
    assert first["retrieved_chunk_policy_ids"] == ["REF-001", "PAY-001", "REF-001"]
    assert first["ranked_policy_ids"] == ["REF-001", "PAY-001"]
    assert first["metrics_by_k"]["1"]["precision"] == 1.0
    assert records[3]["metrics_by_k"] is None and records[3]["scorable"] is False
    assert json.loads(encoded) == records  # round-trips as plain JSON


# --- storage ----------------------------------------------------------------------------------


@pytest.fixture
def dataset_file(tmp_path: Path) -> Path:
    path = tmp_path / "dataset.jsonl"
    path.write_text('{"x": 1}\n', encoding="utf-8")
    return path


def make_metadata(dataset_file: Path, run_id: str, source: str = "triage-test") -> dict[str, Any]:
    return rev.build_run_metadata(
        run_id=run_id,
        created_at="2026-12-22T10:00:00+00:00",
        source=source,
        dataset_path=dataset_file,
        description=rev.describe_queries(QUERIES),
        human_validated=False,
        corpus={"documents": 1, "files": {"a.md": "0" * 64}, "corpus_sha256": "1" * 64},
        index={"collection": "kb", "chunk_count": 22},
        retrieval_config={"top_k": 5, "category_filter_mode": "unfiltered (as in production)"},
    )


def test_run_metadata_records_provenance_and_limitations(dataset_file: Path) -> None:
    metadata = make_metadata(dataset_file, "RUN1")

    assert metadata["label"] == rev.PRELIMINARY_LABEL and "NOT HUMAN-VALIDATED" in metadata["label"]
    assert metadata["dataset"]["human_validated"] is False
    assert len(metadata["dataset"]["sha256"]) == 64
    assert metadata["dataset"]["annotation_status_counts"] == {"ai_reviewed": 5}
    assert metadata["api_calls"].startswith("none")
    assert any("Test-set rule" in item for item in metadata["limitations"])
    assert not any(
        "Test-set rule" in item
        for item in make_metadata(dataset_file, "RUN2", source="triage-dev")["limitations"]
    )
    json.dumps(metadata)  # serializable


def test_save_run_writes_a_new_directory_and_never_overwrites(
    tmp_path: Path, outcomes: list[rev.QueryOutcome], dataset_file: Path
) -> None:
    summary = rev.summarize(outcomes, top_k=5)
    metadata = make_metadata(dataset_file, "RUN1")

    run_dir = rev.save_run(tmp_path, metadata, summary, outcomes)

    assert run_dir == tmp_path / "results" / "retrieval_eval_RUN1"
    assert sorted(p.name for p in run_dir.iterdir()) == [
        "README.md",
        "metrics.json",
        "predictions.jsonl",
        "run_metadata.json",
    ]
    lines = (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5 and json.loads(lines[0])["query_id"] == "Q1"
    saved = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved["queries_scorable"] == 4 and saved["label"] == rev.PRELIMINARY_LABEL
    readme = (run_dir / "README.md").read_text(encoding="utf-8")
    assert "NOT HUMAN-VALIDATED" in readme and "| 5 |" in readme

    before = {p.name: p.read_bytes() for p in run_dir.iterdir()}
    with pytest.raises(PersistenceError):
        rev.save_run(tmp_path, metadata, summary, outcomes)  # same run id
    assert {p.name: p.read_bytes() for p in run_dir.iterdir()} == before

    other = rev.save_run(tmp_path, make_metadata(dataset_file, "RUN2"), summary, outcomes)
    assert other != run_dir and len(list((tmp_path / "results").iterdir())) == 2


def test_run_ids_are_unique() -> None:
    assert len({rev.new_run_id() for _ in range(50)}) == 50


# --- dataset loading and hashes ---------------------------------------------------------------


def write_lines(path: Path, *rows: dict[str, Any]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_sanity_source_loads_with_unspecified_group_and_hand_written_status(
    tmp_path: Path,
) -> None:
    path = write_lines(
        tmp_path / "s.jsonl",
        {
            "query_id": "S1",
            "query": "a",
            "category": "REFUND",
            "expected_relevant_policy_ids": ["REF-001"],
        },
        {"query_id": "S2", "query": "b", "expected_relevant_policy_ids": ["PAY-001", "REF-001"]},
    )

    loaded = rev.load_queries("sanity", path, {"REF-001", "PAY-001"})

    assert [(q.query_id, q.group) for q in loaded] == [("S1", "REFUND"), ("S2", "UNSPECIFIED")]
    assert {q.annotation_status for q in loaded} == {"hand_written"}
    assert loaded[1].expected_policy_ids == ("PAY-001", "REF-001")


def test_unknown_policy_ids_and_unknown_sources_are_rejected(tmp_path: Path) -> None:
    path = write_lines(
        tmp_path / "s.jsonl",
        {"query_id": "S1", "query": "a", "expected_relevant_policy_ids": ["ZZZ-9"]},
    )
    from customer_support.exceptions import KnowledgeBaseError

    with pytest.raises(KnowledgeBaseError, match="ZZZ-9"):
        rev.load_queries("sanity", path, {"REF-001"})
    with pytest.raises(EvaluationError, match="Unknown source"):
        rev.load_queries("made-up", path, {"REF-001"})
    with pytest.raises(EvaluationError, match="Unknown source"):
        rev.default_dataset_path("made-up", tmp_path)


def triage_row(ticket_id: str, **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "ticket_id": ticket_id,
        "split": "test",
        "message": "I would like my money back for the order I cancelled yesterday.",
        "expected_category": "REFUND",
        "expected_requires_human_review": False,
        "slice": "clear",
        "expected_policy_ids": ["REF-001"],
        "annotation_status": "ai_reviewed",
    }
    row.update(overrides)
    return row


def test_triage_source_uses_policy_ids_not_the_category_as_relevance(tmp_path: Path) -> None:
    path = write_lines(
        tmp_path / "t.jsonl",
        triage_row("EV-T-0001", expected_policy_ids=["CNL-001", "REF-001"]),
        triage_row(
            "EV-T-0002",
            expected_category="UNKNOWN",
            slice="unknown_vague",
            expected_requires_human_review=True,
            review_basis=["unknown"],
            expected_policy_ids=[],
            rationale="The request names no concrete action.",
        ),
    )

    loaded = rev.load_queries("triage-test", path, {"CNL-001", "REF-001"})

    assert loaded[0].group == "REFUND"  # the category only groups results
    assert loaded[0].expected_policy_ids == ("CNL-001", "REF-001")  # relevance is explicit
    assert loaded[1].group == "UNKNOWN" and not loaded[1].scorable
    assert loaded[0].annotation_status == "ai_reviewed"


def test_triage_split_mismatch_is_rejected(tmp_path: Path) -> None:
    path = write_lines(tmp_path / "t.jsonl", triage_row("EV-T-0001"))
    with pytest.raises(EvaluationError, match="split"):
        rev.load_queries("triage-dev", path, {"REF-001"})


def test_corpus_fingerprint_is_stable_and_detects_changes(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_bytes(b"one\r\ntwo\r\n")
    (tmp_path / "b.md").write_bytes(b"three\n")
    (tmp_path / "ignored.txt").write_text("not a policy", encoding="utf-8")

    first = rev.corpus_fingerprint(tmp_path)
    assert first["documents"] == 2 and set(first["files"]) == {"a.md", "b.md"}
    assert rev.corpus_fingerprint(tmp_path) == first
    (tmp_path / "a.md").write_bytes(b"one\ntwo\n")  # CRLF -> LF does not change the hash
    assert rev.corpus_fingerprint(tmp_path) == first
    (tmp_path / "b.md").write_bytes(b"four\n")
    assert rev.corpus_fingerprint(tmp_path)["corpus_sha256"] != first["corpus_sha256"]


def test_manifest_human_validated_defaults_to_false(tmp_path: Path) -> None:
    assert rev.manifest_human_validated("sanity", tmp_path) is False
    assert rev.manifest_human_validated("triage-test", tmp_path) is False  # no manifest
    (tmp_path / rev.TRIAGE_MANIFEST_FILENAME).write_text("not json", encoding="utf-8")
    assert rev.manifest_human_validated("triage-test", tmp_path) is False
    (tmp_path / rev.TRIAGE_MANIFEST_FILENAME).write_text(
        json.dumps({"annotation": {"ai_review": {"human_validated": False}}}), encoding="utf-8"
    )
    assert rev.manifest_human_validated("triage-test", tmp_path) is False
