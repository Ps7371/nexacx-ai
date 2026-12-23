"""Phase 5B.3 agent-level retrieval evaluation: logic with a fake agent and the real tool.

No LLM, no network. The agent is a scripted stand-in that returns a genuine ``AIMessage`` tool
call; the real ``search_knowledge_base`` tool runs around a scripted retriever.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from customer_support.evaluation import retrieval_agent_eval as rae
from customer_support.evaluation.retrieval_eval import RetrievalQuery
from customer_support.evaluation.triage_dataset import TriageEvalRecord
from customer_support.exceptions import EvaluationError, ModelError, PersistenceError
from customer_support.schemas import RetrievedChunk, TriageResult
from customer_support.tools.knowledge_base import create_knowledge_base_tool
from fakes import make_tool_call

# ticket id -> (category, expected policies, triage category)
SPEC = {
    "EV-T-0001": ("REFUND", ("REF-001",), "REFUND"),
    "EV-T-0002": ("PAYMENT", ("PAY-002", "REF-001"), "PAYMENT"),
    "EV-T-0003": ("DELIVERY", ("DEL-001",), "UNKNOWN"),  # triage got this one wrong
    "EV-T-0004": ("ACCOUNT", ("ACC-001",), "ACCOUNT"),
}


def record(ticket_id: str, category: str, policies: tuple[str, ...]) -> TriageEvalRecord:
    return TriageEvalRecord.model_validate(
        {
            "ticket_id": ticket_id,
            "split": "test",
            "message": f"ticket text for {ticket_id} about {category.lower()}",
            "expected_category": category,
            "expected_requires_human_review": False,
            "slice": "clear",
            "expected_policy_ids": list(policies),
            "annotation_status": "ai_reviewed",
        }
    )


def make_ticket(ticket_id: str) -> rae.AgentTicket:
    category, policies, triage_category = SPEC[ticket_id]
    rec = record(ticket_id, category, policies)
    return rae.AgentTicket(
        record=rec,
        query=RetrievalQuery(ticket_id, rec.message, category, policies, "ai_reviewed"),
        triage=TriageResult(
            category=triage_category,
            intent="some_intent",
            confidence=0.9,
            reasoning=rae.NOT_STORED_REASONING,
        ),
        triage_correct=triage_category == category,
    )


TICKETS = [make_ticket(t) for t in SPEC]


def chunk(policy_id: str, rank: int, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{policy_id}::chunk-{rank:03d}",
        text=f"text of {policy_id}",
        source=f"{policy_id}.md",
        relevance_score=score,
        metadata={"policy_id": policy_id, "category": "PAYMENT", "rank": rank},
    )


@dataclass
class ScriptedRetriever:
    """Returns scripted policy ids (best first) for a query text; may raise."""

    script: dict[str, list[str]]
    error: Exception | None = None
    calls: list[tuple[str, Any, int]] = field(default_factory=list)

    def retrieve(self, query: str, category: Any = None, top_k: int = 5) -> list[RetrievedChunk]:
        self.calls.append((query, category, top_k))
        if self.error is not None:
            raise self.error
        policies = self.script.get(query, [])[:top_k]
        return [chunk(p, i, 0.9 - 0.05 * i) for i, p in enumerate(policies, start=1)]


@dataclass
class ScriptedAgent:
    """ticket id -> (query, top_k) or an exception to raise."""

    script: dict[str, Any]
    seen: list[tuple[str, str, str]] = field(default_factory=list)

    def request_search(self, ticket: Any, triage: TriageResult) -> AIMessage:
        self.seen.append((ticket.message, triage.category.value, triage.intent))
        step = self.script[ticket.ticket_id]
        if isinstance(step, BaseException):
            raise step
        query, top_k = step
        return AIMessage(content="", tool_calls=[make_tool_call(query, top_k=top_k)])


GOOD_SCRIPT = {
    "EV-T-0001": ("refund eligibility for a returned item", 5),
    "EV-T-0002": ("duplicate charge refund timeline", 8),
    "EV-T-0003": ("late parcel delivery", None),
    "EV-T-0004": ("password reset link lifetime", 5),
}
RETRIEVER_SCRIPT = {
    "refund eligibility for a returned item": ["REF-001", "PAY-001"],
    # rank 1 wrong, PAY-002 at 2, REF-001 only beyond the 5-chunk headline budget
    "duplicate charge refund timeline": [
        "PAY-001",
        "PAY-002",
        "PAY-001",
        "INV-001",
        "DEL-001",
        "REF-001",
    ],
    "late parcel delivery": ["SHP-001", "INV-001"],
    "password reset link lifetime": ["ACC-001"],
}


def run(
    agent_script: dict[str, Any] | None = None,
    retriever: ScriptedRetriever | None = None,
    tickets: list[rae.AgentTicket] | None = None,
    **kwargs: Any,
) -> tuple[rae.RunResult, ScriptedAgent, ScriptedRetriever]:
    agent = ScriptedAgent(agent_script or GOOD_SCRIPT)
    retriever = retriever or ScriptedRetriever(RETRIEVER_SCRIPT)
    kwargs.setdefault("delay_seconds", 0)
    result = rae.run_agent_evaluation(
        agent,
        create_knowledge_base_tool(retriever),  # type: ignore[arg-type]
        tickets or TICKETS,
        run_id="RUN1",
        **kwargs,
    )
    return result, agent, retriever


# --- execution --------------------------------------------------------------------------------


def test_the_agent_receives_ticket_and_triage_hints_and_the_real_tool_runs_its_call() -> None:
    result, agent, retriever = run()

    assert [s[1:] for s in agent.seen] == [
        ("REFUND", "some_intent"),
        ("PAYMENT", "some_intent"),
        ("UNKNOWN", "some_intent"),  # triage mistakes are part of the input
        ("ACCOUNT", "some_intent"),
    ]
    assert agent.seen[0][0] == TICKETS[0].record.message
    assert retriever.calls[0][0] == "refund eligibility for a returned item"
    assert all(c[1] is None for c in retriever.calls)  # the tool never filters by category
    assert [c[2] for c in retriever.calls] == [5, 8, 5, 5]  # the agent's own top_k (default 5)
    assert result.status == "complete" and all(r.status == "completed" for r in result.results)


def test_scoring_uses_policy_level_metrics_on_the_first_five_chunks() -> None:
    result, _, _ = run()
    r1, r2, r3, r4 = (r.outcome for r in result.results)

    assert r1.ranked_policy_ids == ["REF-001", "PAY-001"]
    assert r1.metrics[1].precision_at_k == 1.0 and r1.metrics[5].recall_at_k == 1.0
    # top_k 8 was requested, six chunks returned; only the first five count for the headline
    assert len(r2.chunk_ids) == 5 and "REF-001" not in r2.ranked_policy_ids
    assert result.results[1].chunks_as_issued == 6 and result.results[1].agent_top_k == 8
    assert r2.metrics[5].recall_at_k == 0.5 and r2.metrics[3].reciprocal_rank == 0.5
    assert r3.metrics[5].hit_at_k == 0.0
    assert r4.metrics[1].recall_at_k == 1.0


def test_generated_queries_are_stored_with_hash_and_length() -> None:
    result, _, _ = run()
    first = result.results[0]

    assert first.agent_query == "refund eligibility for a returned item"
    assert first.query_chars == len(first.agent_query)
    assert len(first.query_sha256 or "") == 64 and first.pii_detected == []


@pytest.mark.parametrize(
    ("query", "kind"),
    [
        ("refund for jane.doe@gmail.com purchase", "email"),
        ("status of order 55221 refund", "long_number"),
        ("card 4111 1111 1111 1111 charge", "card_number"),
        ("call 555-123-4567 about the refund", "phone"),
    ],
)
def test_a_query_with_pii_is_not_stored_but_the_detection_is_recorded(
    query: str, kind: str
) -> None:
    script = {**GOOD_SCRIPT, "EV-T-0001": (query, 5)}
    result, _, _ = run(script, tickets=[TICKETS[0]])
    leaked = result.results[0]

    assert leaked.agent_query is None and kind in leaked.pii_detected
    assert leaked.query_sha256 and leaked.query_chars == len(query)  # still traceable
    line = json.dumps(rae.prediction_record(leaked))
    assert query not in line and "gmail" not in line and "4111" not in line


def test_detect_pii_finds_nothing_in_a_policy_style_query() -> None:
    assert (
        rae.detect_pii("refund eligibility and processing time for a duplicate card charge") == []
    )


def test_a_failed_agent_step_counts_as_an_empty_result_with_zero_relevance() -> None:
    script = {**GOOD_SCRIPT, "EV-T-0003": ModelError("The model did not request the search tool.")}
    result, _, _ = run(script)
    failed = result.results[2]

    assert failed.status == "failed" and failed.error_type == "ModelError"
    assert failed.outcome is not None and failed.outcome.chunk_ids == ()
    assert failed.outcome.metrics[5].recall_at_k == 0.0
    assert result.results[3].status == "completed"  # the run continues
    assert result.status == "complete"


def test_a_tool_failure_is_a_failed_ticket() -> None:
    from customer_support.exceptions import RetrievalError

    retriever = ScriptedRetriever(RETRIEVER_SCRIPT, error=RetrievalError("index unavailable"))
    result, _, _ = run(retriever=retriever, tickets=[TICKETS[0]])

    assert result.results[0].status == "failed" and "index unavailable" in (
        result.results[0].error or ""
    )


def test_http_429_stops_at_once_and_the_rest_are_not_attempted() -> None:
    script = {
        **GOOD_SCRIPT,
        "EV-T-0002": ModelError("The LLM request failed (RateLimitError, HTTP 429)."),
    }
    result, agent, _ = run(script)

    assert [r.status for r in result.results] == [
        "completed",
        "failed",
        "not_attempted",
        "not_attempted",
    ]
    assert result.status == "rate_limited" and "HTTP 429" in (result.stop_reason or "")
    assert result.rate_limit is not None and result.rate_limit.ticket_id == "EV-T-0002"
    assert len(agent.seen) == 2  # no request after the 429


def test_consecutive_failures_abort_the_run() -> None:
    boom = ModelError("The LLM request failed (APIError).")
    script = {t: boom for t in SPEC}
    result, agent, _ = run(script, max_consecutive_failures=2)

    assert result.status == "aborted" and len(agent.seen) == 2
    assert [r.status for r in result.results] == [
        "failed",
        "failed",
        "not_attempted",
        "not_attempted",
    ]


def test_a_success_resets_the_consecutive_failure_count() -> None:
    boom = ModelError("The LLM request failed (APIError).")
    script = {**GOOD_SCRIPT, "EV-T-0001": boom, "EV-T-0003": boom}
    result, _, _ = run(script, max_consecutive_failures=2)

    assert result.status == "complete" and len(result.results) == 4


def test_pacing_pauses_between_requests_only() -> None:
    pauses: list[float] = []
    run(delay_seconds=1.5, sleep=pauses.append)
    assert pauses == [1.5, 1.5, 1.5]


def test_ctrl_c_keeps_what_was_done() -> None:
    script = {**GOOD_SCRIPT, "EV-T-0002": KeyboardInterrupt()}
    result, _, _ = run(script)

    assert result.status == "interrupted"
    assert [r.status for r in result.results] == [
        "completed",
        "not_attempted",
        "not_attempted",
        "not_attempted",
    ]


def test_limited_runs_are_marked_partial() -> None:
    result, _, _ = run(tickets=TICKETS[:2], limited=True)
    assert result.status == "partial_limit"


def test_latency_uses_the_injected_clock() -> None:
    ticks = iter([0.0, 0.2, 0.25])  # agent step ends at 0.2 s, search at 0.25 s
    result, _, _ = run(tickets=[TICKETS[0]], clock=lambda: next(ticks))
    first = result.results[0]

    assert first.agent_latency_ms == pytest.approx(200.0)
    assert first.search_ms == pytest.approx(50.0)
    assert first.outcome is not None and first.outcome.latency_ms == pytest.approx(250.0)


# --- summary and comparison -------------------------------------------------------------------


def baseline(recall_at_5: dict[str, float]) -> rae.BaselineRun:
    def row(recall: float) -> dict[str, dict[str, float]]:
        return {
            str(k): {
                "precision": 0.1,
                "recall": recall,
                "reciprocal_rank": recall,
                "hit": 1.0 if recall > 0 else 0.0,
                "ndcg": recall,
            }
            for k in rae.CUTOFFS
        }

    return rae.BaselineRun("BASE", Path("."), "0" * 64, {t: row(v) for t, v in recall_at_5.items()})


BASE = baseline({"EV-T-0001": 1.0, "EV-T-0002": 1.0, "EV-T-0003": 1.0, "EV-T-0004": 0.0})


def test_paired_comparison_is_agent_minus_baseline() -> None:
    result, _, _ = run()
    summary = rae.summarize_agent(result, BASE)
    recall5 = summary["comparison_with_retriever_baseline"]["by_k"]["5"]["recall"]

    # agent recall@5: 1.0, 0.5, 0.0, 1.0 -> mean 0.625; baseline 1, 1, 1, 0 -> 0.75
    assert recall5["agent_mean"] == 0.625 and recall5["baseline_mean"] == 0.75
    assert recall5["mean_difference"] == -0.125
    assert (recall5["agent_better"], recall5["agent_worse"], recall5["tied"]) == (1, 2, 1)
    low, high = recall5["difference_ci95"]
    assert low <= -0.125 <= high
    assert summary["comparison_with_retriever_baseline"]["paired_tickets"] == 4


def test_summary_counts_failures_as_zero_and_excludes_not_attempted() -> None:
    script = {
        **GOOD_SCRIPT,
        "EV-T-0002": ModelError("The LLM request failed (RateLimitError, HTTP 429)."),
    }
    result, _, _ = run(script)
    summary = rae.summarize_agent(result, BASE)

    assert summary["tickets"] == {
        "selected": 4,
        "attempted": 2,
        "completed": 1,
        "failed": 1,
        "not_attempted": 2,
    }
    assert summary["queries_total"] == 2  # not-attempted tickets are in no metric
    assert summary["comparison_with_retriever_baseline"]["paired_tickets"] == 2
    assert summary["comparison_with_retriever_baseline"]["failed_tickets_counted_as_zero"] == 1
    assert summary["retrieval_behaviour"]["empty_result_count"] == 1
    assert summary["agent_behaviour"]["tool_call_success_rate"] == 0.5
    assert summary["agent_behaviour"]["failures_by_error_type"] == {"ModelError": 1}


def test_agent_behaviour_statistics() -> None:
    result, _, _ = run()
    behaviour = rae.summarize_agent(result, BASE)["agent_behaviour"]

    assert behaviour["requested_top_k"] == {"5": 3, "8": 1}
    assert behaviour["requested_more_than_headline_budget"] == 1
    assert behaviour["queries_with_pii_detected"] == 0 and behaviour["pii_kinds"] == {}
    assert behaviour["query_chars"]["min"] == len("late parcel delivery")
    assert behaviour["tool_call_success_rate"] == 1.0


def test_results_are_split_by_triage_correctness() -> None:
    result, _, _ = run()
    split = rae.summarize_agent(result, BASE)["by_triage_correctness"]

    assert split["triage_correct"]["tickets"] == 3 and split["triage_wrong"]["tickets"] == 1
    assert split["triage_wrong"]["agent_recall_at_5"] == 0.0
    assert split["triage_wrong"]["baseline_recall_at_5"] == 1.0


def test_category_wise_results_come_from_the_shared_summary() -> None:
    result, _, _ = run()
    groups = rae.summarize_agent(result, BASE)["by_group"]
    assert set(groups) == {"REFUND", "PAYMENT", "DELIVERY", "ACCOUNT"}


def test_nothing_attempted_cannot_be_summarized() -> None:
    result = rae.RunResult(
        [rae.TicketResult(ticket=TICKETS[0], status="not_attempted")], "interrupted", "a", "b"
    )
    with pytest.raises(EvaluationError, match="No ticket was attempted"):
        rae.summarize_agent(result, BASE)


def test_evaluation_is_deterministic_apart_from_latency() -> None:
    def once() -> tuple[Any, list[dict[str, Any]]]:
        result, _, _ = run()
        summary = rae.summarize_agent(result, BASE)
        records = [rae.prediction_record(r) for r in result.results]
        summary.pop("latency_ms")
        summary["agent_behaviour"].pop("agent_llm_latency_ms")
        for group in summary["by_group"].values():
            group.pop("latency_ms_mean")
        for rec in records:
            rec.pop("agent_latency_ms")
            rec.pop("search_ms")
        return summary, records

    assert once() == once()


# --- records and storage ----------------------------------------------------------------------


def test_prediction_records_never_contain_ticket_text() -> None:
    result, _, _ = run()
    encoded = json.dumps([rae.prediction_record(r) for r in result.results])

    for ticket in TICKETS:
        assert ticket.record.message not in encoded
    first = json.loads(encoded)[0]
    assert first["agent_query"] == "refund eligibility for a returned item"
    assert first["triage_correct"] is True and first["metrics_by_k"]["5"]["recall"] == 1.0
    assert json.loads(encoded)[2]["triage_correct"] is False


def test_not_attempted_records_have_no_metrics() -> None:
    record_ = rae.prediction_record(rae.TicketResult(ticket=TICKETS[0], status="not_attempted"))
    assert record_["metrics_by_k"] is None and record_["agent_query"] is None


def _plan_stub() -> rae.AgentPlan:
    from customer_support.evaluation.triage_eval import BaselineConfig

    source = SimpleNamespace(run_id="TRIAGE1", metadata={"evaluation_status": "complete"})
    prepared = SimpleNamespace(
        manifest={"dataset_version": "v1"},
        test_path=Path("triage_test_v1.jsonl"),
        test_sha256="a" * 64,
        annotation_status_counts={"ai_reviewed": 4},
    )
    return rae.AgentPlan(
        prepared=prepared,  # type: ignore[arg-type]
        config=BaselineConfig("groq", "openai/gpt-oss-20b", "manifest baseline", True),
        triage_source=source,  # type: ignore[arg-type]
        triage_predictions_sha256="b" * 64,
        baseline=BASE,
        tickets=TICKETS,
        scorable_total=4,
        limited=False,
    )


def test_run_metadata_and_storage_never_overwrite(tmp_path: Path) -> None:
    result, _, _ = run()
    summary = rae.summarize_agent(result, BASE)
    metadata = rae.build_run_metadata(
        run_id="RUN1",
        plan=_plan_stub(),
        run=result,
        api_key_set=True,
        generation={"temperature": 0.0},
        corpus={"documents": 10},
        index={"chunk_count": 22},
        retrieval_config={"tool_category_filter": None},
        delay_seconds=2.0,
        max_consecutive_failures=10,
    )

    assert "NOT HUMAN-VALIDATED" in metadata["label"] and metadata["evaluation_complete"] is True
    assert metadata["triage_run"]["run_id"] == "TRIAGE1"
    assert metadata["retriever_baseline_run"]["run_id"] == "BASE"
    assert metadata["model"]["api_key"] == "set" and "sk-" not in json.dumps(metadata)
    assert len(metadata["retrieval_agent_prompt_sha256"]) == 64
    assert metadata["selection"]["order"].startswith("ascending SHA-256")

    run_dir = rae.save_agent_run(tmp_path, metadata, summary, result)
    assert run_dir.name == "retrieval_agent_eval_RUN1"
    assert sorted(p.name for p in run_dir.iterdir()) == [
        "README.md",
        "metrics.json",
        "predictions.jsonl",
        "run_metadata.json",
    ]
    assert len((run_dir / "predictions.jsonl").read_text("utf-8").splitlines()) == 4
    assert "Retriever baseline" in (run_dir / "README.md").read_text("utf-8")

    before = {p.name: p.read_bytes() for p in run_dir.iterdir()}
    with pytest.raises(PersistenceError):
        rae.save_agent_run(tmp_path, metadata, summary, result)
    assert {p.name: p.read_bytes() for p in run_dir.iterdir()} == before


def test_a_partial_run_is_not_marked_complete() -> None:
    script = {**GOOD_SCRIPT, "EV-T-0002": ModelError("HTTP 429")}
    result, _, _ = run(script)
    metadata = rae.build_run_metadata(
        run_id="R",
        plan=_plan_stub(),
        run=result,
        api_key_set=False,
        generation={},
        corpus={},
        index={},
        retrieval_config={},
        delay_seconds=0,
        max_consecutive_failures=10,
    )
    assert (
        metadata["evaluation_complete"] is False and metadata["evaluation_status"] == "rate_limited"
    )
    assert metadata["rate_limit"]["ticket_id"] == "EV-T-0002"


def test_selection_order_is_a_fixed_hash_order() -> None:
    ids = [f"EV-T-{n:04d}" for n in range(1, 30)]
    first = sorted(ids, key=rae.selection_key)
    assert first == sorted(ids, key=rae.selection_key) and first != ids
