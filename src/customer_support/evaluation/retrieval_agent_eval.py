"""Phase 5B.3 - evaluate the Knowledge Retrieval *Agent*, not just the retriever.

For each scorable test ticket the real ``RetrievalAgent`` writes its search query as a forced
``search_knowledge_base`` tool call (one LLM request per ticket). The call is then executed with the
real tool and ``KnowledgeRetriever`` (local embeddings, local index) and the ranked policies are
scored against the ticket's ``expected_policy_ids`` with the Phase 5B.2 metrics. The result is
compared, ticket by ticket, with the retriever-level baseline of Phase 5B.2, which searched with the
raw ticket text.

What the agent receives
-----------------------
The ticket message and metadata plus the triage ``category`` and ``intent`` - exactly what the
production workflow passes. The triage output is taken from the stored predictions of a completed
Phase 5B.1 run, so no triage request is made; its mistakes are therefore part of the input, as in
the real pipeline. The stored triage ``reasoning`` is not kept and is not part of the agent's input.

Rules
-----
* Headline metrics use the **first 5 chunks** of the tool result, the same chunk budget as the
  baseline. The agent's own ``top_k`` (it may ask for up to 8) is reported separately.
* A ticket whose agent step fails (provider error, no valid tool call, tool error) counts as an
  empty result with zero relevance and is also counted as failed. Tickets never reached are
  ``not_attempted`` and excluded from every metric.
* Tickets are processed in a fixed pseudo-random order (SHA-256 of the ticket id) so an interrupted
  or ``--limit`` run is an unbiased sample of the category-ordered file.
* HTTP 429 stops the run at once; nothing is retried.
* The generated query text is stored in the (git-ignored) predictions file unless PII detection
  finds personal-data-like content in it; then only its hash, length and the detected kinds are
  stored.

Nothing here changes a prompt, an agent, a dataset or an earlier result.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from langchain_core.messages import AIMessage
from langchain_core.tools import ToolException

from customer_support.evaluation.classification_metrics import bootstrap_ci
from customer_support.evaluation.retrieval_eval import (
    METADATA_FILENAME,
    METRICS_FILENAME,
    PREDICTIONS_FILENAME,
    README_FILENAME,
    RESULTS_DIRNAME,
    QueryOutcome,
    RetrievalQuery,
    _atomic_write,
    _latency,
    cutoffs_for,
    new_run_id,
    summarize,
)
from customer_support.evaluation.retrieval_metrics import evaluate_query
from customer_support.evaluation.triage_dataset import TriageEvalRecord, find_pii
from customer_support.evaluation.triage_eval import (
    COMPLETED,
    DEFAULT_DELAY_SECONDS,
    DEFAULT_MAX_CONSECUTIVE_FAILURES,
    FAILED_STATUS,
    MAX_ERROR_CHARS,
    NOT_ATTEMPTED,
    RUN_ABORTED,
    RUN_COMPLETE,
    RUN_INTERRUPTED,
    RUN_PARTIAL_LIMIT,
    RUN_RATE_LIMITED,
    BaselineConfig,
    PreparedRun,
    RateLimitInfo,
    baseline_from_manifest,
    prepare_run,
    rate_limit_info,
    sanitize_error,
    ticket_for,
)
from customer_support.evaluation.triage_resume import (
    SourceRun,
    load_source_run,
    resolve_source_run,
)
from customer_support.exceptions import EvaluationError, PersistenceError
from customer_support.logging_config import get_logger
from customer_support.prompts.retrieval import RETRIEVAL_SYSTEM_PROMPT
from customer_support.schemas import TriageResult
from customer_support.tools.knowledge_base import parse_search_result

logger = get_logger(__name__)

RUN_PREFIX = "retrieval_agent_eval_"
TRIAGE_RUN_PREFIX = "triage_baseline_"
BASELINE_RUN_PREFIX = "retrieval_eval_"
PRELIMINARY_LABEL = (
    "PRELIMINARY AGENT-LEVEL RETRIEVAL EVALUATION - AI-ASSISTED RELEVANCE JUDGMENTS - "
    "NOT HUMAN-VALIDATED"
)
HEADLINE_CHUNKS = 5  # the retriever baseline's chunk budget
CUTOFFS = cutoffs_for(HEADLINE_CHUNKS)
NOT_STORED_REASONING = "reasoning is not stored in a triage run and is not shown to the agent"
COMPARED_METRICS = {
    "precision": "precision_at_k",
    "recall": "recall_at_k",
    "reciprocal_rank": "reciprocal_rank",
    "hit": "hit_at_k",
    "ndcg": "ndcg_at_k",
}
_LONG_NUMBER = re.compile(r"(?<!\d)\d{4,}(?!\d)")


# --- planning (no network, no model) -----------------------------------------------------------


@dataclass(frozen=True)
class AgentTicket:
    record: TriageEvalRecord
    query: RetrievalQuery
    triage: TriageResult
    triage_correct: bool


@dataclass(frozen=True)
class BaselineRun:
    run_id: str
    run_dir: Path
    predictions_sha256: str
    per_query: dict[str, dict[str, dict[str, float]]]  # ticket id -> K -> metric -> value


@dataclass(frozen=True)
class AgentPlan:
    prepared: PreparedRun
    config: BaselineConfig
    triage_source: SourceRun
    triage_predictions_sha256: str
    baseline: BaselineRun
    tickets: list[AgentTicket]
    scorable_total: int
    limited: bool


def selection_key(ticket_id: str) -> str:
    return hashlib.sha256(ticket_id.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EvaluationError(f"Cannot read {path.name} ({type(exc).__name__}).") from exc
    if not isinstance(data, dict):
        raise EvaluationError(f"{path.name} is not a JSON object.")
    return data


def _newest_run(results: Path, prefix: str, accepts: Callable[[Path], bool]) -> Path | None:
    for path in sorted(results.glob(f"{prefix}*"), reverse=True):
        if path.is_dir() and accepts(path):
            return path
    return None


def _triage_run_is_complete(path: Path) -> bool:
    try:
        meta = _read_json(path / METADATA_FILENAME)
    except EvaluationError:
        return False
    return meta.get("evaluation_status") == RUN_COMPLETE and meta.get("baseline_complete") is True


def _is_unfiltered_test_baseline(path: Path) -> bool:
    try:
        meta = _read_json(path / METADATA_FILENAME)
        return (
            meta["dataset"]["source"] == "triage-test"
            and meta["retrieval_config"]["top_k"] == HEADLINE_CHUNKS
            and "unfiltered" in meta["retrieval_config"]["category_filter_mode"]
        )
    except (EvaluationError, KeyError, TypeError):
        return False


def load_triage_run(
    evaluation_dir: Path, ref: str | None, prepared: PreparedRun
) -> tuple[SourceRun, str]:
    """The completed triage run whose stored predictions feed the agent (read-only)."""
    results = evaluation_dir / RESULTS_DIRNAME
    if ref is None:
        run_dir = _newest_run(results, TRIAGE_RUN_PREFIX, _triage_run_is_complete)
        if run_dir is None:
            raise EvaluationError("No complete triage baseline run was found; pass --triage-run.")
    else:
        run_dir = resolve_source_run(evaluation_dir, ref)
    source = load_source_run(run_dir, [r.ticket_id for r in prepared.records])
    meta = source.metadata
    problems: list[str] = []
    if meta.get("evaluation_status") != RUN_COMPLETE or meta.get("baseline_complete") is not True:
        problems.append("the triage run is not complete")
    if (meta.get("dataset") or {}).get("test_sha256") != prepared.test_sha256:
        problems.append("the triage run used a different test dataset")
    if any(p.status != COMPLETED for p in source.predictions.values()):
        problems.append("not every ticket has a completed triage prediction")
    if problems:
        raise EvaluationError(f"Cannot use triage run {source.run_id}: " + "; ".join(problems))
    return source, _file_sha256(run_dir / PREDICTIONS_FILENAME)


def load_baseline_run(evaluation_dir: Path, ref: str | None, prepared: PreparedRun) -> BaselineRun:
    """The Phase 5B.2 retriever-level run on the same test tickets (read-only)."""
    results = evaluation_dir / RESULTS_DIRNAME
    if ref is None:
        run_dir = _newest_run(results, BASELINE_RUN_PREFIX, _is_unfiltered_test_baseline)
        if run_dir is None:
            raise EvaluationError(
                "No unfiltered top-5 retrieval baseline on the test set was found. Run "
                "'eval retrieval --source triage-test' or pass --baseline-run."
            )
    else:
        ref = ref.strip()
        candidates = [results / f"{BASELINE_RUN_PREFIX}{ref}", results / ref]
        run_dir = next((c for c in candidates if c.is_dir()), None)
        if run_dir is None:
            raise EvaluationError(f"No retrieval baseline run was found for {ref!r}.")
    meta = _read_json(run_dir / METADATA_FILENAME)
    if not _is_unfiltered_test_baseline(run_dir):
        raise EvaluationError(
            f"Cannot compare with {run_dir.name}: it must be an unfiltered top-5 test-set run."
        )
    if meta["dataset"].get("sha256") != prepared.test_sha256:
        raise EvaluationError(f"Cannot compare with {run_dir.name}: it used a different dataset.")
    per_query: dict[str, dict[str, dict[str, float]]] = {}
    try:
        for line in (run_dir / PREDICTIONS_FILENAME).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("metrics_by_k"):
                    per_query[row["query_id"]] = row["metrics_by_k"]
    except (OSError, ValueError, KeyError) as exc:
        raise EvaluationError(f"Cannot read the predictions of {run_dir.name}.") from exc
    return BaselineRun(
        run_id=str(meta["run_id"]),
        run_dir=run_dir,
        predictions_sha256=_file_sha256(run_dir / PREDICTIONS_FILENAME),
        per_query=per_query,
    )


def triage_result_from(prediction: Any) -> TriageResult:
    return TriageResult(
        category=prediction.predicted_category,
        intent=prediction.predicted_intent,
        confidence=prediction.predicted_confidence,
        reasoning=NOT_STORED_REASONING,
        requires_human_review=bool(prediction.predicted_requires_human_review),
    )


def plan_agent_evaluation(
    settings: Any,
    *,
    triage_run: str | None = None,
    baseline_run: str | None = None,
    limit: int | None = None,
) -> AgentPlan:
    """Validate everything needed before the first request. No network, no model, read-only."""
    prepared = prepare_run(settings.evaluation_dir, settings.knowledge_base_dir)
    config = baseline_from_manifest(prepared.manifest, None)
    source, triage_sha = load_triage_run(settings.evaluation_dir, triage_run, prepared)
    baseline = load_baseline_run(settings.evaluation_dir, baseline_run, prepared)

    scorable = [r for r in prepared.records if r.expected_policy_ids]
    if limit is not None and not 1 <= limit <= len(scorable):
        raise EvaluationError(f"--limit must be between 1 and {len(scorable)}.")
    missing = [r.ticket_id for r in scorable if r.ticket_id not in baseline.per_query]
    if missing:
        raise EvaluationError(
            f"The retrieval baseline has no scores for {len(missing)} scorable ticket(s), "
            f"for example {missing[0]}."
        )
    ordered = sorted(scorable, key=lambda r: selection_key(r.ticket_id))
    selected = ordered[:limit] if limit else ordered
    tickets = [
        AgentTicket(
            record=r,
            query=RetrievalQuery(
                query_id=r.ticket_id,
                text=r.message,
                group=r.expected_category.value,
                expected_policy_ids=tuple(r.expected_policy_ids),
                annotation_status=r.annotation_status.value,
            ),
            triage=triage_result_from(source.predictions[r.ticket_id]),
            triage_correct=source.predictions[r.ticket_id].predicted_category
            == r.expected_category.value,
        )
        for r in selected
    ]
    return AgentPlan(
        prepared=prepared,
        config=config,
        triage_source=source,
        triage_predictions_sha256=triage_sha,
        baseline=baseline,
        tickets=tickets,
        scorable_total=len(scorable),
        limited=limit is not None,
    )


# --- execution (one LLM request per ticket) -----------------------------------------------------


class SearchAgent(Protocol):
    def request_search(self, ticket: Any, triage: TriageResult) -> AIMessage: ...


class SearchTool(Protocol):
    def invoke(self, input: Any, **kwargs: Any) -> Any: ...


@dataclass
class TicketResult:
    ticket: AgentTicket
    status: str  # completed | failed | not_attempted
    outcome: QueryOutcome | None = None  # None only for not_attempted
    error_type: str | None = None
    error: str | None = None
    agent_query: str | None = None  # None when PII was detected in it
    query_sha256: str | None = None
    query_chars: int | None = None
    pii_detected: list[str] = field(default_factory=list)
    agent_top_k: int | None = None
    chunks_as_issued: int = 0
    agent_latency_ms: float | None = None
    search_ms: float | None = None


@dataclass
class RunResult:
    results: list[TicketResult]
    status: str
    started_at: str
    finished_at: str
    stop_reason: str | None = None
    rate_limit: RateLimitInfo | None = None


def detect_pii(query: str) -> list[str]:
    """Kinds of personal-data-like content in a generated query (heuristic, empty when none)."""
    kinds = find_pii(query)
    if _LONG_NUMBER.search(query):
        kinds.append("long_number")
    return sorted(set(kinds))


def _empty_outcome(ticket: AgentTicket, latency_ms: float) -> QueryOutcome:
    expected = ticket.query.expected_policy_ids
    return QueryOutcome(
        query=ticket.query,
        category_filter=None,
        chunk_ids=(),
        chunk_policy_ids=(),
        scores=(),
        latency_ms=latency_ms,
        metrics={k: evaluate_query((), expected, k) for k in CUTOFFS},
    )


def run_agent_evaluation(
    agent: SearchAgent,
    tool: SearchTool,
    tickets: Sequence[AgentTicket],
    *,
    run_id: str,
    delay_seconds: float = DEFAULT_DELAY_SECONDS,
    max_consecutive_failures: int = DEFAULT_MAX_CONSECUTIVE_FAILURES,
    limited: bool = False,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.perf_counter,
    on_progress: Callable[[int, int, TicketResult], None] | None = None,
) -> RunResult:
    """Run the agent once per ticket, then the real tool. Never raises for a failed ticket."""
    started = datetime.now(UTC)
    results: list[TicketResult] = []
    status = RUN_PARTIAL_LIMIT if limited else RUN_COMPLETE
    stop_reason: str | None = None
    rate_limit: RateLimitInfo | None = None
    consecutive = 0

    for index, item in enumerate(tickets):
        if index and delay_seconds > 0:
            try:
                sleep(delay_seconds)
            except KeyboardInterrupt:
                status, stop_reason = RUN_INTERRUPTED, "interrupted by the user"
                break
        begin = clock()
        try:
            message = agent.request_search(ticket_for(item.record, run_id), item.triage)
            asked = clock()
            args = dict(message.tool_calls[0]["args"])
            query_text = str(args["query"]).strip()
            raw = tool.invoke(args)
            _, chunks = parse_search_result(raw)
            done = clock()
            kept = chunks[:HEADLINE_CHUNKS]
            policy_ids = tuple(str(c.metadata["policy_id"]) for c in kept)
            expected = item.query.expected_policy_ids
            kinds = detect_pii(query_text)
            result = TicketResult(
                ticket=item,
                status=COMPLETED,
                outcome=QueryOutcome(
                    query=item.query,
                    category_filter=None,
                    chunk_ids=tuple(c.chunk_id for c in kept),
                    chunk_policy_ids=policy_ids,
                    scores=tuple(float(c.relevance_score) for c in kept),
                    latency_ms=(done - begin) * 1000.0,
                    metrics={k: evaluate_query(policy_ids, expected, k) for k in CUTOFFS},
                ),
                agent_query=None if kinds else query_text,
                query_sha256=hashlib.sha256(query_text.encode("utf-8")).hexdigest(),
                query_chars=len(query_text),
                pii_detected=kinds,
                agent_top_k=int(args.get("top_k", HEADLINE_CHUNKS)),
                chunks_as_issued=len(chunks),
                agent_latency_ms=(asked - begin) * 1000.0,
                search_ms=(done - asked) * 1000.0,
            )
            consecutive = 0
        except KeyboardInterrupt:
            status, stop_reason = RUN_INTERRUPTED, "interrupted by the user"
            break
        except Exception as exc:  # a failed ticket is recorded, never dropped
            error_type, message_text = sanitize_error(exc)
            if isinstance(exc, ToolException):  # the tool writes its messages to be safe to show
                error_type, message_text = "ToolException", str(exc)[:MAX_ERROR_CHARS]
            result = TicketResult(
                ticket=item,
                status=FAILED_STATUS,
                outcome=_empty_outcome(item, (clock() - begin) * 1000.0),
                error_type=error_type,
                error=message_text,
            )
            consecutive += 1
            rate_limit = rate_limit_info(exc, item.record.ticket_id)
        results.append(result)
        if on_progress is not None:
            on_progress(index + 1, len(tickets), result)
        if rate_limit is not None:
            status = RUN_RATE_LIMITED
            stop_reason = (
                f"provider rate limit (HTTP 429) at {item.record.ticket_id}; stopped without "
                "further requests"
            )
            break
        if consecutive >= max_consecutive_failures:
            status = RUN_ABORTED
            stop_reason = f"{consecutive} consecutive failed tickets"
            break

    results += [TicketResult(ticket=t, status=NOT_ATTEMPTED) for t in tickets[len(results) :]]
    return RunResult(
        results=results,
        status=status,
        started_at=started.isoformat(timespec="seconds"),
        finished_at=datetime.now(UTC).isoformat(timespec="seconds"),
        stop_reason=stop_reason,
        rate_limit=rate_limit,
    )


# --- summary ------------------------------------------------------------------------------------


def _mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def _compare(
    attempted: Sequence[TicketResult], baseline: BaselineRun
) -> dict[str, dict[str, dict[str, Any]]]:
    """Paired comparison per cutoff and metric; the difference is agent minus baseline."""
    table: dict[str, dict[str, dict[str, Any]]] = {}
    for k in CUTOFFS:
        table[str(k)] = {}
        for name, attr in COMPARED_METRICS.items():
            base = [baseline.per_query[r.ticket.record.ticket_id][str(k)][name] for r in attempted]
            agent = [getattr(r.outcome.metrics[k], attr) for r in attempted]  # type: ignore[union-attr]
            low, high = bootstrap_ci(lambda b, a: _mean(a) - _mean(b), base, agent)
            table[str(k)][name] = {
                "baseline_mean": round(_mean(base), 4),
                "agent_mean": round(_mean(agent), 4),
                "mean_difference": round(_mean(agent) - _mean(base), 4),
                "difference_ci95": [round(low, 4), round(high, 4)],
                "agent_better": sum(a > b for a, b in zip(agent, base, strict=True)),
                "agent_worse": sum(a < b for a, b in zip(agent, base, strict=True)),
                "tied": sum(a == b for a, b in zip(agent, base, strict=True)),
            }
    return table


def summarize_agent(run: RunResult, baseline: BaselineRun) -> dict[str, Any]:
    attempted = [r for r in run.results if r.status != NOT_ATTEMPTED]
    if not attempted:
        raise EvaluationError("No ticket was attempted, so there is nothing to summarize.")
    completed = [r for r in attempted if r.status == COMPLETED]
    summary = summarize([r.outcome for r in attempted if r.outcome], top_k=HEADLINE_CHUNKS)
    sizes = [r.query_chars for r in completed if r.query_chars is not None]
    summary["tickets"] = {
        "selected": len(run.results),
        "attempted": len(attempted),
        "completed": len(completed),
        "failed": len(attempted) - len(completed),
        "not_attempted": len(run.results) - len(attempted),
    }
    summary["agent_behaviour"] = {
        "tool_call_success_rate": round(len(completed) / len(attempted), 4),
        "failures_by_error_type": dict(
            Counter(r.error_type for r in attempted if r.status == FAILED_STATUS)
        ),
        "requested_top_k": {
            str(k): n for k, n in sorted(Counter(r.agent_top_k for r in completed).items())
        },
        "requested_more_than_headline_budget": sum(
            (r.agent_top_k or 0) > HEADLINE_CHUNKS for r in completed
        ),
        "queries_with_pii_detected": sum(bool(r.pii_detected) for r in completed),
        "pii_kinds": dict(Counter(k for r in completed for k in r.pii_detected)),
        "query_chars": (
            {
                "mean": round(statistics.fmean(sizes), 1),
                "median": statistics.median(sizes),
                "min": min(sizes),
                "max": max(sizes),
            }
            if sizes
            else None
        ),
        "agent_llm_latency_ms": (
            _latency([r.agent_latency_ms for r in completed if r.agent_latency_ms is not None])
            if completed
            else None
        ),
    }
    summary["headline_note"] = (
        f"metrics use the first {HEADLINE_CHUNKS} chunks of each tool result; latency_ms is the "
        "whole agent step (LLM request plus local search); failed tickets count as empty results"
    )
    summary["comparison_with_retriever_baseline"] = {
        "baseline_run_id": baseline.run_id,
        "paired_tickets": len(attempted),
        "failed_tickets_counted_as_zero": len(attempted) - len(completed),
        "difference": "agent minus retriever baseline (positive = agent higher)",
        "by_k": _compare(attempted, baseline),
    }
    groups: dict[str, list[TicketResult]] = defaultdict(list)
    for r in attempted:
        groups["triage_correct" if r.ticket.triage_correct else "triage_wrong"].append(r)
    summary["by_triage_correctness"] = {
        name: {
            "tickets": len(items),
            f"agent_recall_at_{HEADLINE_CHUNKS}": round(
                _mean([r.outcome.metrics[HEADLINE_CHUNKS].recall_at_k for r in items]),  # type: ignore[union-attr]
                4,
            ),
            f"baseline_recall_at_{HEADLINE_CHUNKS}": round(
                _mean(
                    [
                        baseline.per_query[r.ticket.record.ticket_id][str(HEADLINE_CHUNKS)][
                            "recall"
                        ]
                        for r in items
                    ]
                ),
                4,
            ),
        }
        for name, items in sorted(groups.items())
    }
    return summary


# --- persistence --------------------------------------------------------------------------------


def prediction_record(result: TicketResult) -> dict[str, Any]:
    """One ``predictions.jsonl`` line: never the ticket text, the agent's query only without PII."""
    ticket = result.ticket
    record: dict[str, Any] = {
        "ticket_id": ticket.record.ticket_id,
        "group": ticket.query.group,
        "status": result.status,
        "triage_category": ticket.triage.category.value,
        "triage_intent": ticket.triage.intent,
        "triage_correct": ticket.triage_correct,
        "expected_policy_ids": list(ticket.query.expected_policy_ids),
        "error_type": result.error_type,
        "error": result.error,
        "agent_query": result.agent_query,
        "query_sha256": result.query_sha256,
        "query_chars": result.query_chars,
        "pii_detected": result.pii_detected,
        "agent_top_k": result.agent_top_k,
        "chunks_as_issued": result.chunks_as_issued,
        "agent_latency_ms": None
        if result.agent_latency_ms is None
        else round(result.agent_latency_ms, 3),
        "search_ms": None if result.search_ms is None else round(result.search_ms, 3),
    }
    outcome = result.outcome
    record.update(
        retrieved_chunk_ids=list(outcome.chunk_ids) if outcome else None,
        ranked_policy_ids=outcome.ranked_policy_ids if outcome else None,
        scores=[round(s, 6) for s in outcome.scores] if outcome else None,
        metrics_by_k=(
            {
                str(k): {
                    "precision": m.precision_at_k,
                    "recall": m.recall_at_k,
                    "reciprocal_rank": m.reciprocal_rank,
                    "hit": m.hit_at_k,
                    "ndcg": m.ndcg_at_k,
                }
                for k, m in outcome.metrics.items()
            }
            if outcome
            else None
        ),
    )
    return record


def build_run_metadata(
    *,
    run_id: str,
    plan: AgentPlan,
    run: RunResult,
    api_key_set: bool,
    generation: Mapping[str, Any],
    corpus: Mapping[str, Any],
    index: Mapping[str, Any],
    retrieval_config: Mapping[str, Any],
    delay_seconds: float,
    max_consecutive_failures: int,
) -> dict[str, Any]:
    attempted = sum(r.status != NOT_ATTEMPTED for r in run.results)
    complete = run.status == RUN_COMPLETE and attempted == len(run.results)
    return {
        "label": PRELIMINARY_LABEL,
        "run_id": run_id,
        "started_at_utc": run.started_at,
        "finished_at_utc": run.finished_at,
        "evaluation_status": run.status,
        "stop_reason": run.stop_reason,
        "evaluation_complete": complete,
        "api_calls": (
            "one retrieval-agent LLM request per ticket; query embedding and search are local"
        ),
        "model": {
            "provider": plan.config.provider,
            "model": plan.config.model,
            "origin": plan.config.origin,
            "api_key": "set" if api_key_set else "not set",
        },
        "retrieval_agent_prompt_sha256": hashlib.sha256(
            RETRIEVAL_SYSTEM_PROMPT.encode("utf-8")
        ).hexdigest(),
        "inputs_to_agent": (
            "ticket message and customer_metadata, plus the triage category and intent taken from "
            "the stored predictions of the triage run below; no labels, slices or policy ids"
        ),
        "generation_settings": {
            **dict(generation),
            "pause_between_requests_seconds": delay_seconds,
            "max_consecutive_failures": max_consecutive_failures,
            "requests_per_ticket": 1,
            "own_retries": 0,
        },
        "dataset": {
            "version": plan.prepared.manifest.get("dataset_version"),
            "test_file": plan.prepared.test_path.name,
            "test_sha256": plan.prepared.test_sha256,
            "annotation_status_counts": plan.prepared.annotation_status_counts,
            "human_validated": bool(
                plan.prepared.manifest.get("annotation", {})
                .get("ai_review", {})
                .get("human_validated")
            ),
        },
        "selection": {
            "tickets": "scorable test tickets (>= 1 expected policy)",
            "scorable_total": plan.scorable_total,
            "selected": len(plan.tickets),
            "order": "ascending SHA-256 of the ticket id (fixed pseudo-random order)",
            "limit_used": plan.limited,
        },
        "triage_run": {
            "run_id": plan.triage_source.run_id,
            "predictions_sha256": plan.triage_predictions_sha256,
            "evaluation_status": plan.triage_source.metadata.get("evaluation_status"),
        },
        "retriever_baseline_run": {
            "run_id": plan.baseline.run_id,
            "predictions_sha256": plan.baseline.predictions_sha256,
        },
        "corpus": dict(corpus),
        "index": dict(index),
        "retrieval_config": dict(retrieval_config),
        "rate_limit": None if run.rate_limit is None else run.rate_limit.__dict__,
        "environment": {"python": platform.python_version(), "platform": platform.system()},
        "limitations": [
            "Relevance judgments are AI-assisted and not human-validated; this is not a verified "
            "benchmark.",
            "The agent also receives the triage category and intent; the retriever baseline used "
            "the raw ticket text only, so a difference reflects the whole agent step, not query "
            "rewriting alone. Triage mistakes (from the stored run) are part of the input.",
            "Single run at the configured temperature; run-to-run variation is not measured.",
            "Headline metrics use the first 5 chunks; the agent may request up to 8.",
            "PII detection of generated queries is a heuristic; a flagged query is not stored.",
            "The test set must not be used to tune the retrieval prompt or the agent.",
        ],
    }


def render_readme(metadata: Mapping[str, Any], summary: Mapping[str, Any]) -> str:
    t = summary["tickets"]
    lines = [
        f"# Retrieval agent evaluation - {metadata['run_id']}",
        "",
        f"**{metadata['label']}**",
        "",
        f"- Status: {metadata['evaluation_status']}"
        + (f" ({metadata['stop_reason']})" if metadata["stop_reason"] else ""),
        f"- Tickets: {t['attempted']} attempted of {t['selected']} selected "
        f"({t['completed']} completed, {t['failed']} failed, {t['not_attempted']} not attempted)",
        f"- Model: {metadata['model']['provider']} / {metadata['model']['model']}; "
        f"triage input from run `{metadata['triage_run']['run_id']}`; compared with retriever "
        f"baseline `{metadata['retriever_baseline_run']['run_id']}`",
        f"- API calls: {metadata['api_calls']}",
        "",
        "| K | Metric | Retriever baseline | Agent | Difference (95% CI) | "
        "Agent better / worse / tied |",
        "|---|---|---|---|---|---|",
    ]
    for k, metrics in summary["comparison_with_retriever_baseline"]["by_k"].items():
        for name in ("recall", "reciprocal_rank", "ndcg"):
            m = metrics[name]
            low, high = m["difference_ci95"]
            lines.append(
                f"| {k} | {name} | {m['baseline_mean']:.3f} | {m['agent_mean']:.3f} | "
                f"{m['mean_difference']:+.3f} ({low:+.3f}, {high:+.3f}) | "
                f"{m['agent_better']} / {m['agent_worse']} / {m['tied']} |"
            )
    behaviour = summary["agent_behaviour"]
    lines += [
        "",
        f"- Tool-call success rate: {behaviour['tool_call_success_rate']:.3f}; requested top_k: "
        f"{behaviour['requested_top_k']}; queries with PII detected: "
        f"{behaviour['queries_with_pii_detected']}",
        f"- {summary['headline_note']}",
        "",
        "## Limitations",
        "",
        *[f"- {item}" for item in metadata["limitations"]],
        "",
    ]
    return "\n".join(lines)


def save_agent_run(
    evaluation_dir: Path,
    metadata: Mapping[str, Any],
    summary: Mapping[str, Any],
    run: RunResult,
) -> Path:
    """Write a new run directory; an existing one is never reused or overwritten."""
    run_dir = evaluation_dir / RESULTS_DIRNAME / f"{RUN_PREFIX}{metadata['run_id']}"
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
        lines = "".join(
            json.dumps(prediction_record(r), ensure_ascii=True) + "\n" for r in run.results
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
            f"Could not save the retrieval agent evaluation ({type(exc).__name__})."
        ) from exc
    logger.info("Saved retrieval agent evaluation %s", metadata["run_id"])
    return run_dir


__all__ = [
    "AgentPlan",
    "AgentTicket",
    "RunResult",
    "TicketResult",
    "new_run_id",
    "plan_agent_evaluation",
    "run_agent_evaluation",
    "save_agent_run",
    "summarize_agent",
]
