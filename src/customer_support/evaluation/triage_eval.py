"""Baseline evaluation of the Triage Agent against the labelled test dataset (Phase 5B.1).

Every result produced here is a **PRELIMINARY BASELINE against an AI-annotated dataset that has
NOT been human-validated** (``PRELIMINARY_LABEL``). Nothing here is a verified accuracy.

Design rules:

* Only the production ``TriageAgent`` and the production LLM factory are used. Retrieval, drafting,
  verification, the graph and human review are never imported or run (one request per ticket).
* The model input is exactly what production would send: the ticket message and, where the
  record has any, its ``customer_metadata``. Expected labels, rationales, slices and policy ids
  never reach the model.
* The model is chosen by a process-scoped settings override (``load_settings(...)``). ``.env`` and
  the environment are never modified, and there is no fallback to another model or provider.
* There are **no retries of our own**. The only retries are the provider SDK's bounded
  ``LLM_MAX_RETRIES`` already configured by the factory. A ticket that still fails is recorded as
  a failed prediction and counted as wrong; it is never dropped.
* Reports use the existing ``classification_metrics`` functions; no metric is re-implemented.
* Raw predictions hold no ticket text. Errors are stored as sanitized type/message strings.
* An HTTP 429 stops the run at once (no rapid retries, no further requests). Only a strict
  whitelist of rate-limit hints is kept (see ``RateLimitInfo``); the reset time is never assumed.
* A run can be resumed from a saved partial run (see ``triage_resume``): completed predictions are
  carried over unchanged and never re-requested; the result is a new run directory.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import statistics
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from itertools import pairwise
from pathlib import Path
from typing import Any, Protocol

from customer_support.config import Settings, load_settings
from customer_support.evaluation.classification_metrics import (
    FAILED,
    accuracy_by_group,
    binary_metrics,
    bootstrap_ci,
    brier_score,
    confusion_matrix,
    expected_calibration_error,
    lenient_accuracy,
    macro_f1,
    per_class_metrics,
    selective_accuracy,
    top_confusions,
    wilson_interval,
)
from customer_support.evaluation.triage_dataset import (
    DEV_FILENAME,
    MANIFEST_FILENAME,
    TEST_FILENAME,
    Split,
    TriageEvalRecord,
    dataset_sha256,
    load_triage_dataset,
    policy_ids_from_knowledge_base,
    verify_manifest,
)
from customer_support.exceptions import (
    ConfigurationError,
    CustomerSupportError,
    EvaluationError,
    PersistenceError,
)
from customer_support.llm import factory as llm_factory
from customer_support.logging_config import get_logger
from customer_support.prompts.triage import TRIAGE_SYSTEM_PROMPT
from customer_support.schemas import TicketInput, TriageCategory, TriageResult

logger = get_logger(__name__)

PRELIMINARY_LABEL = "PRELIMINARY BASELINE - AI-ANNOTATED TEST DATASET - NOT HUMAN-VALIDATED"
RESULTS_DIRNAME = "results"
RUN_PREFIX = "triage_baseline_"
PREDICTIONS_FILENAME = "predictions.jsonl"
METADATA_FILENAME = "run_metadata.json"
REPORT_JSON_FILENAME = "metrics_report.json"
REPORT_MD_FILENAME = "report.md"

LABELS: tuple[str, ...] = tuple(c.value for c in TriageCategory)
UNKNOWN = TriageCategory.UNKNOWN.value
DEFAULT_DELAY_SECONDS = 2.0  # pacing between requests (30/min); a pause, never a retry
DEFAULT_MAX_CONSECUTIVE_FAILURES = 10  # abort rather than burn quota on a broken configuration
CONFIDENCE_THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
MAX_ERROR_CHARS = 200

# Prediction statuses
COMPLETED = "completed"
FAILED_STATUS = "failed"
NOT_ATTEMPTED = "not_attempted"

# Run statuses
RUN_COMPLETE = "complete"
RUN_PARTIAL_LIMIT = "partial_limit"  # --limit was used on purpose
RUN_INTERRUPTED = "interrupted"  # Ctrl+C
RUN_ABORTED = "aborted"  # too many consecutive failures
RUN_RATE_LIMITED = "rate_limited"  # the provider answered HTTP 429; stopped on purpose
RUN_IN_PROGRESS = "in_progress"  # only ever seen in a run whose final save never happened

# Version of the per-ticket prediction record (the fields of ``Prediction``); bump if they change.
PREDICTION_SCHEMA_VERSION = 1


class TriageLike(Protocol):
    def triage(self, ticket: TicketInput) -> TriageResult: ...


# --- baseline configuration ------------------------------------------------------------------


@dataclass(frozen=True)
class BaselineConfig:
    provider: str
    model: str
    origin: str  # "manifest baseline" or "explicit --model override"
    is_manifest_baseline: bool


def baseline_from_manifest(
    manifest: Mapping[str, Any], model_override: str | None
) -> BaselineConfig:
    """The model to evaluate: the manifest's baseline, or an explicit, recorded override."""
    try:
        base = manifest["evaluation_plan"]["baseline"]
        provider, model = str(base["provider"]), str(base["model"])
    except (KeyError, TypeError) as exc:
        raise EvaluationError("The manifest has no evaluation_plan.baseline.") from exc
    if model_override is not None and model_override.strip() != model:
        return BaselineConfig(provider, model_override.strip(), "explicit --model override", False)
    return BaselineConfig(provider, model, "manifest baseline", True)


def settings_for(config: BaselineConfig, base: Settings | None = None) -> Settings:
    """Process-scoped settings that select exactly ``config``; ``.env`` is not touched.

    Raises:
        ConfigurationError: the provider is unsupported, its key is missing, or the resulting
            settings do not select the requested provider/model (no silent fallback).
    """
    if config.provider != "groq":
        raise ConfigurationError(f"Unsupported baseline provider: {config.provider!r}.")
    overrides: dict[str, Any] = {"llm_provider": config.provider, "groq_model": config.model}
    settings = base.model_copy(update=overrides) if base is not None else load_settings(**overrides)
    if settings.llm_provider != config.provider or settings.active_model != config.model:
        raise ConfigurationError("The settings do not select the requested provider and model.")
    if settings.active_api_key is None:
        raise ConfigurationError("GROQ_API_KEY is required for the baseline evaluation.")
    return settings


# --- preparation (no network) ------------------------------------------------------------------


@dataclass(frozen=True)
class PreparedRun:
    records: list[TriageEvalRecord]
    manifest: dict[str, Any]
    test_path: Path
    manifest_path: Path
    test_sha256: str
    manifest_sha256: str
    annotation_status_counts: dict[str, int]


def prepare_run(evaluation_dir: Path, knowledge_base_dir: Path) -> PreparedRun:
    """Validate the dataset and manifest; read-only. Raises ``EvaluationError`` on any problem."""
    test_path = evaluation_dir / TEST_FILENAME
    dev_path = evaluation_dir / DEV_FILENAME
    manifest_path = evaluation_dir / MANIFEST_FILENAME
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationError(f"Cannot read {MANIFEST_FILENAME} ({type(exc).__name__}).") from exc

    policy_ids = policy_ids_from_knowledge_base(knowledge_base_dir)
    problems = verify_manifest(manifest, test_path, dev_path, valid_policy_ids=policy_ids)
    if problems:
        raise EvaluationError("The dataset and manifest are inconsistent: " + "; ".join(problems))
    records = load_triage_dataset(test_path, expected_split=Split.TEST, valid_policy_ids=policy_ids)
    if manifest["files"]["test"]["records"] != len(records):
        raise EvaluationError("The manifest record count does not match the test file.")
    return PreparedRun(
        records=records,
        manifest=manifest,
        test_path=test_path,
        manifest_path=manifest_path,
        test_sha256=dataset_sha256(test_path),
        manifest_sha256=dataset_sha256(manifest_path),
        annotation_status_counts=dict(
            sorted(Counter(r.annotation_status.value for r in records).items())
        ),
    )


# --- running ----------------------------------------------------------------------------------


@dataclass
class Prediction:
    """One ticket's outcome. Contains no ticket text."""

    ticket_id: str
    status: str  # completed | failed | not_attempted
    provider: str
    model: str
    predicted_category: str | None = None
    predicted_requires_human_review: bool | None = None
    predicted_intent: str | None = None
    predicted_confidence: float | None = None
    latency_seconds: float | None = None
    error_type: str | None = None
    error: str | None = None

    @property
    def completed(self) -> bool:
        return self.status == COMPLETED


def ticket_for(record: TriageEvalRecord, run_id: str) -> TicketInput:
    """The model input: message and metadata only. No label, slice, rationale or policy id."""
    return TicketInput(
        ticket_id=record.ticket_id,
        thread_id=f"{run_id}-{record.ticket_id}",
        message=record.message,
        customer_metadata=record.customer_metadata,
    )


def sanitize_error(exc: BaseException) -> tuple[str, str]:
    """``(type name, short message)``. Application errors are already sanitized by design;
    anything else contributes its type name only, because provider text can echo the request."""
    if isinstance(exc, CustomerSupportError):
        return type(exc).__name__, str(exc)[:MAX_ERROR_CHARS]
    status = getattr(exc, "status_code", None)
    suffix = f", HTTP {status}" if isinstance(status, int) else ""
    return type(exc).__name__, f"Unexpected error ({type(exc).__name__}{suffix})."


# --- rate limits (HTTP 429) -------------------------------------------------------------------

# Provider rate-limit hints are copied through a strict whitelist: a few named headers whose values
# must look like plain numbers or durations, plus two tokens parsed from the error text. Nothing
# else (other headers, the body, organisation ids, request text) is ever read into a record.
_DURATION = r"(?:\d{1,6}(?:\.\d{1,3})?(?:ms|d|h|m|s))+"
_DURATION_ONLY = re.compile(rf"^{_DURATION}$")
_TRY_AGAIN_IN = re.compile(rf"try again in ({_DURATION})", re.IGNORECASE)
_LIMIT_KIND = re.compile(r"\b(TPD|TPM|RPD|RPM)\b")
_COUNT_ONLY = re.compile(r"^\d{1,12}$")
MAX_RETRY_AFTER_SECONDS = 30 * 24 * 3600
RATE_LIMIT_NOTE = (
    "Values are copied as the provider reported them. The quota reset time is not assumed; "
    "resume only after the quota has recovered."
)


@dataclass
class RateLimitInfo:
    """Sanitized hints from an HTTP 429 response. Contains no keys, headers or request text."""

    ticket_id: str
    observed_at_utc: str
    http_status: int = 429
    retry_after_seconds: float | None = None  # header "retry-after", numeric form only
    reset_requests: str | None = None  # header "x-ratelimit-reset-requests", e.g. "2m59.56s"
    reset_tokens: str | None = None  # header "x-ratelimit-reset-tokens"
    remaining_requests: int | None = None
    remaining_tokens: int | None = None
    limit_kind: str | None = None  # TPD / TPM / RPD / RPM when the error text names one
    retry_hint_in_message: str | None = None  # the duration after "try again in", if present
    note: str = RATE_LIMIT_NOTE


def _causes(exc: BaseException) -> Iterator[BaseException]:
    """``exc`` and its chained causes (bounded, cycle-safe)."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen and len(seen) < 6:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _header_map(exc: BaseException) -> dict[str, str]:
    response = getattr(exc, "response", None)
    raw = getattr(response, "headers", None)
    try:
        return {str(k).lower(): str(v) for k, v in raw.items()} if raw is not None else {}
    except Exception:  # an unusual headers object is simply ignored
        return {}


def _clean_duration(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    return value if len(value) <= 32 and _DURATION_ONLY.match(value) else None


def _clean_count(value: str | None) -> int | None:
    return int(value.strip()) if value is not None and _COUNT_ONLY.match(value.strip()) else None


def _clean_seconds(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:  # e.g. an HTTP date: not used
        return None
    return round(seconds, 3) if 0 <= seconds <= MAX_RETRY_AFTER_SECONDS else None


def rate_limit_info(exc: BaseException, ticket_id: str) -> RateLimitInfo | None:
    """Sanitized rate-limit details if ``exc`` or a chained cause is an HTTP 429, else ``None``."""
    observed = datetime.now(UTC).isoformat(timespec="seconds")
    for candidate in _causes(exc):
        if getattr(candidate, "status_code", None) != 429 and (
            type(candidate).__name__ != "RateLimitError"
        ):
            continue
        headers = _header_map(candidate)
        try:
            text = str(candidate)
        except Exception:
            text = ""
        kind = _LIMIT_KIND.search(text)
        hint = _TRY_AGAIN_IN.search(text)
        return RateLimitInfo(
            ticket_id=ticket_id,
            observed_at_utc=observed,
            retry_after_seconds=_clean_seconds(headers.get("retry-after")),
            reset_requests=_clean_duration(headers.get("x-ratelimit-reset-requests")),
            reset_tokens=_clean_duration(headers.get("x-ratelimit-reset-tokens")),
            remaining_requests=_clean_count(headers.get("x-ratelimit-remaining-requests")),
            remaining_tokens=_clean_count(headers.get("x-ratelimit-remaining-tokens")),
            limit_kind=kind.group(1) if kind else None,
            retry_hint_in_message=_clean_duration(hint.group(1)) if hint else None,
        )
    if isinstance(exc, CustomerSupportError) and "HTTP 429" in str(exc):
        return RateLimitInfo(ticket_id=ticket_id, observed_at_utc=observed)  # already sanitized
    return None


@dataclass
class RunOutcome:
    predictions: list[Prediction]
    status: str
    started_at: str
    finished_at: str | None
    stop_reason: str | None = None
    rate_limit: RateLimitInfo | None = None


def run_triage_evaluation(
    records: Sequence[TriageEvalRecord],
    agent: TriageLike,
    *,
    run_id: str,
    provider: str,
    model: str,
    delay_seconds: float = DEFAULT_DELAY_SECONDS,
    max_consecutive_failures: int = DEFAULT_MAX_CONSECUTIVE_FAILURES,
    limited: bool = False,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.perf_counter,
    on_progress: Callable[[int, int, Prediction], None] | None = None,
    on_prediction: Callable[[Prediction], None] | None = None,
) -> RunOutcome:
    """Triage each record once, in order. One request per ticket; no retries of our own.

    Never raises for a model failure: the ticket becomes a ``failed`` prediction. Ctrl+C stops
    the run cleanly and the untouched tickets are recorded as ``not_attempted``. An HTTP 429
    records the failed ticket and stops at once: no further request is sent.
    """
    started = datetime.now(UTC)
    predictions: list[Prediction] = []
    status = RUN_PARTIAL_LIMIT if limited else RUN_COMPLETE
    stop_reason: str | None = None
    rate_limit: RateLimitInfo | None = None
    consecutive_failures = 0
    total = len(records)

    for index, record in enumerate(records):
        if index and delay_seconds > 0:
            try:
                sleep(delay_seconds)
            except KeyboardInterrupt:
                status, stop_reason = RUN_INTERRUPTED, "interrupted by the user"
                break
        begin = clock()
        try:
            result = agent.triage(ticket_for(record, run_id))
            prediction = Prediction(
                ticket_id=record.ticket_id,
                status=COMPLETED,
                provider=provider,
                model=model,
                predicted_category=result.category.value,
                predicted_requires_human_review=result.requires_human_review,
                predicted_intent=result.intent,
                predicted_confidence=result.confidence,
                latency_seconds=round(clock() - begin, 4),
            )
            consecutive_failures = 0
        except KeyboardInterrupt:
            status, stop_reason = RUN_INTERRUPTED, "interrupted by the user"
            break
        except Exception as exc:  # a failed ticket is recorded, never dropped
            error_type, message = sanitize_error(exc)
            prediction = Prediction(
                ticket_id=record.ticket_id,
                status=FAILED_STATUS,
                provider=provider,
                model=model,
                latency_seconds=round(clock() - begin, 4),
                error_type=error_type,
                error=message,
            )
            consecutive_failures += 1
            rate_limit = rate_limit_info(exc, record.ticket_id)
        predictions.append(prediction)
        if on_prediction is not None:
            on_prediction(prediction)
        if on_progress is not None:
            on_progress(index + 1, total, prediction)
        if rate_limit is not None:
            status = RUN_RATE_LIMITED
            stop_reason = (
                f"provider rate limit (HTTP 429) at {record.ticket_id}; stopped without "
                "further requests"
            )
            break
        if consecutive_failures >= max_consecutive_failures:
            status = RUN_ABORTED
            stop_reason = f"{consecutive_failures} consecutive failed tickets"
            break

    for record in records[len(predictions) :]:
        skipped = Prediction(
            ticket_id=record.ticket_id, status=NOT_ATTEMPTED, provider=provider, model=model
        )
        predictions.append(skipped)
        if on_prediction is not None:
            on_prediction(skipped)

    return RunOutcome(
        predictions=predictions,
        status=status,
        started_at=started.isoformat(timespec="seconds"),
        finished_at=datetime.now(UTC).isoformat(timespec="seconds"),
        stop_reason=stop_reason,
        rate_limit=rate_limit,
    )


# --- metrics ----------------------------------------------------------------------------------


def _round(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(value, digits)


def _interval(successes: int, n: int) -> dict[str, Any]:
    if n < 1:
        return {"n": n, "correct": successes, "accuracy": None, "ci95": None}
    low, high = wilson_interval(successes, n)
    return {
        "n": n,
        "correct": successes,
        "accuracy": _round(successes / n),
        "ci95": [_round(low), _round(high)],
    }


def _macro(metrics: Mapping[Any, Any], attr: str) -> float | None:
    values = [getattr(m, attr) for m in metrics.values() if m.support > 0]
    return sum(values) / len(values) if values else None


def _class_block(
    y_true: Sequence[str], y_pred: Sequence[str | None]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Per-class table plus macro scores for one view (all tickets or completed only)."""
    metrics = per_class_metrics(LABELS, y_true, y_pred)
    per_class = {
        label: {
            "precision": _round(m.precision),
            "recall": _round(m.recall),
            "f1": _round(m.f1),
            "support": m.support,
            "predicted": m.predicted,
            "true_positives": m.true_positives,
        }
        for label, m in metrics.items()
    }
    macros = {
        "macro_precision": _round(_macro(metrics, "precision")),
        "macro_recall": _round(_macro(metrics, "recall")),
        "macro_f1": _round(macro_f1(metrics)) if any(m.support for m in metrics.values()) else None,
        "labels_with_support": sum(m.support > 0 for m in metrics.values()),
    }
    return per_class, macros


def _distribution(values: Sequence[float]) -> dict[str, Any] | None:
    if not values:
        return None
    ordered = sorted(values)
    p95 = ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]
    return {
        "n": len(values),
        "min": _round(ordered[0]),
        "median": _round(statistics.median(ordered)),
        "mean": _round(statistics.fmean(ordered)),
        "p95": _round(p95),
        "max": _round(ordered[-1]),
    }


def compute_report(
    records: Sequence[TriageEvalRecord], predictions: Sequence[Prediction]
) -> dict[str, Any]:
    """All metrics, from ``classification_metrics``. Failed/not-attempted tickets count as wrong
    in the headline (end-to-end) view; a completed-only view is reported beside it."""
    if len(records) != len(predictions):
        raise EvaluationError("There must be exactly one prediction per record.")
    by_id = {p.ticket_id: p for p in predictions}
    if [r.ticket_id for r in records] != [p.ticket_id for p in predictions] or len(by_id) != len(
        predictions
    ):
        raise EvaluationError("Predictions must match the records one to one and in order.")

    n = len(records)
    gold = [r.expected_category.value for r in records]
    gold_flag = [r.expected_requires_human_review for r in records]
    alternates = [[c.value for c in r.acceptable_alternates] for r in records]
    slices = [r.slice.value for r in records]
    pred: list[str | None] = [p.predicted_category if p.completed else None for p in predictions]
    pred_flag: list[bool | None] = [
        p.predicted_requires_human_review if p.completed else None for p in predictions
    ]
    done = [i for i, p in enumerate(predictions) if p.completed]
    completed_n = len(done)
    failed_n = sum(p.status == FAILED_STATUS for p in predictions)
    skipped_n = sum(p.status == NOT_ATTEMPTED for p in predictions)

    correct = [t == p for t, p in zip(gold, pred, strict=True)]
    e2e_correct = sum(correct)
    done_gold = [gold[i] for i in done]
    done_pred = [pred[i] for i in done]
    done_correct = sum(g == p for g, p in zip(done_gold, done_pred, strict=True))

    e2e_classes, e2e_macros = _class_block(gold, pred)
    matrix = confusion_matrix(LABELS, gold, pred)
    report: dict[str, Any] = {
        "label": PRELIMINARY_LABEL,
        "tickets": {
            "total": n,
            "attempted": completed_n + failed_n,
            "completed": completed_n,
            "failed": failed_n,
            "not_attempted": skipped_n,
        },
        "headline_end_to_end": {
            "definition": (
                "strict accuracy over ALL tickets; failed and not-attempted count as wrong"
            ),
            **_interval(e2e_correct, n),
            **e2e_macros,
            "lenient_accuracy": _round(lenient_accuracy(gold, pred, alternates)),
            "lenient_note": "secondary: also accepts a record's acceptable_alternates",
            "macro_f1_bootstrap_ci95": (
                [
                    _round(v)
                    for v in bootstrap_ci(
                        lambda t, p: macro_f1(per_class_metrics(LABELS, t, p)),
                        gold,
                        pred,
                        resamples=1000,
                        seed=0,
                    )
                ]
            ),
        },
        "per_class_end_to_end": e2e_classes,
        "confusion_matrix_end_to_end": {
            "rows": "gold category",
            "columns": [*LABELS, FAILED],
            "note": f"{FAILED} = no usable prediction (failed or not attempted)",
            "matrix": matrix,
            "top_confusions": [
                {"gold": g, "predicted": p, "count": c} for g, p, c in top_confusions(matrix, 12)
            ],
        },
    }

    # Completed-only view (reported beside, never instead of, the headline).
    if completed_n:
        done_classes, done_macros = _class_block(done_gold, done_pred)
        report["completed_only"] = {
            "definition": "metrics over tickets that produced a prediction; excludes failures",
            **_interval(done_correct, completed_n),
            **done_macros,
            "per_class": done_classes,
        }
    else:
        report["completed_only"] = None

    # Review flag (secondary). A missing prediction is the wrong answer.
    flag_metrics = binary_metrics(gold_flag, pred_flag)
    missing_flag = n - completed_n
    report["review_flag"] = {
        "definition": (
            "positive = requires human review; scored against expected_requires_human_review, "
            "which covers only the documented annotation rules; no-prediction counts as wrong"
        ),
        "precision": _round(flag_metrics.precision),
        "recall": _round(flag_metrics.recall),
        "f1": _round(flag_metrics.f1),
        "accuracy": _round(flag_metrics.accuracy),
        "confusion": {
            "true_positive": flag_metrics.tp,
            "false_positive": flag_metrics.fp,
            "false_negative_including_missing": flag_metrics.fn,
            "true_negative": flag_metrics.tn,
            "no_prediction": missing_flag,
        },
        "gold_positive": sum(gold_flag),
        "predicted_positive": sum(f is True for f in pred_flag),
    }
    if completed_n:
        sub = binary_metrics([gold_flag[i] for i in done], [pred_flag[i] for i in done])
        report["review_flag"]["completed_only"] = {
            "precision": _round(sub.precision),
            "recall": _round(sub.recall),
            "f1": _round(sub.f1),
            "accuracy": _round(sub.accuracy),
        }

    # UNKNOWN handling
    unknown = e2e_classes[UNKNOWN]
    non_unknown_done = [i for i in done if gold[i] != UNKNOWN]
    false_unknown = sum(pred[i] == UNKNOWN for i in non_unknown_done)
    report["unknown_handling"] = {
        "unknown_recall": unknown["recall"],
        "unknown_precision": unknown["precision"],
        "unknown_support": unknown["support"],
        "unknown_predicted": unknown["predicted"],
        "false_unknown_rate": (
            _round(false_unknown / len(non_unknown_done)) if non_unknown_done else None
        ),
        "false_unknown_count": false_unknown,
        "false_unknown_denominator": len(non_unknown_done),
        "false_unknown_definition": (
            "share of completed tickets whose gold category is not UNKNOWN that were predicted "
            "UNKNOWN"
        ),
    }

    # Slices
    groups = accuracy_by_group(slices, gold, pred)
    report["by_slice"] = {
        str(name): {
            "n": g.n,
            "correct": g.correct,
            "accuracy": _round(g.accuracy),
            "ci95": [_round(g.ci_low), _round(g.ci_high)],
        }
        for name, g in groups.items()
    }

    # Confidence (a rough heuristic reported by the model, not a probability)
    conf_done = [predictions[i].predicted_confidence for i in done]
    conf_values = [c for c in conf_done if c is not None]
    ok_done = [correct[i] for i in done]
    confidence: dict[str, Any] = {
        "note": "model-reported heuristic; described, not assumed to be calibrated",
        "distribution": _distribution(conf_values),
    }
    if conf_values:
        edges = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]
        confidence["histogram"] = {
            f"{lo:.1f}-{min(hi, 1.0):.1f}": sum(lo <= c < hi for c in conf_values)
            for lo, hi in pairwise(edges)
        }
        right = [c for c, ok in zip(conf_values, ok_done, strict=True) if ok]
        wrong = [c for c, ok in zip(conf_values, ok_done, strict=True) if not ok]
        confidence["mean_when_correct"] = _round(statistics.fmean(right)) if right else None
        confidence["mean_when_wrong"] = _round(statistics.fmean(wrong)) if wrong else None
        confidence["expected_calibration_error"] = _round(
            expected_calibration_error(conf_values, ok_done)
        )
        confidence["brier_score"] = _round(brier_score(conf_values, ok_done))
    report["confidence"] = confidence

    # Accuracy versus coverage (end-to-end denominators so failures cannot hide)
    coverage_rows = []
    for threshold in CONFIDENCE_THRESHOLDS:
        kept = [i for i in done if (predictions[i].predicted_confidence or 0.0) >= threshold]
        coverage_rows.append(
            {
                "min_confidence": threshold,
                "answered": len(kept),
                "coverage_of_all_tickets": _round(len(kept) / n),
                "accuracy_of_answered": _round(sum(correct[i] for i in kept) / len(kept))
                if kept
                else None,
            }
        )
    handled_cov, handled_acc = (
        selective_accuracy([correct[i] for i in done], [bool(pred_flag[i]) for i in done])
        if completed_n
        else (None, None)
    )
    report["accuracy_vs_coverage"] = {
        "by_confidence_threshold": coverage_rows,
        "not_flagged_for_review": {
            "coverage_of_completed": _round(handled_cov),
            "accuracy": _round(handled_acc),
            "note": "tickets the model did NOT flag for human review (completed tickets only)",
        },
    }

    # Latency
    report["latency_seconds"] = {
        "completed": _distribution(
            [
                p.latency_seconds
                for p in predictions
                if p.completed and p.latency_seconds is not None
            ]
        ),
        "all_attempted": _distribution(
            [p.latency_seconds for p in predictions if p.latency_seconds is not None]
        ),
    }

    # Failures
    errors = Counter(p.error_type or "unknown" for p in predictions if p.status == FAILED_STATUS)
    report["failures"] = {
        "by_error_type": dict(sorted(errors.items())),
        "failed_ticket_ids": [p.ticket_id for p in predictions if p.status == FAILED_STATUS],
        "not_attempted_ticket_ids": [p.ticket_id for p in predictions if p.status == NOT_ATTEMPTED],
    }
    return report


# --- persistence ------------------------------------------------------------------------------


def new_run_id(now: datetime | None = None) -> str:
    stamp = now or datetime.now(UTC)
    return f"{stamp:%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"


def create_run_dir(evaluation_dir: Path, run_id: str) -> Path:
    """A new, empty run directory. Fails rather than reuse or overwrite an existing one."""
    path = evaluation_dir / RESULTS_DIRNAME / f"{RUN_PREFIX}{run_id}"
    try:
        path.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        raise PersistenceError(
            f"Could not create the run directory ({type(exc).__name__})."
        ) from exc
    return path


def _package_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


INPUTS_TO_MODEL = "ticket message and customer_metadata only; no labels, slices or ids"
# Settings that can change what the model returns. A resume must match all of them exactly.
# (Pacing and the abort threshold only change how fast we go, so they may differ.)
OUTCOME_RELEVANT_SETTINGS = (
    "temperature",
    "request_timeout_seconds",
    "provider_sdk_max_retries",
    "own_retries",
    "structured_output",
    "requests_per_ticket",
    "agents_run",
)


def triage_prompt_sha256() -> str:
    return hashlib.sha256(TRIAGE_SYSTEM_PROMPT.encode("utf-8")).hexdigest()


def generation_settings(delay_seconds: float, max_consecutive_failures: int) -> dict[str, Any]:
    return {
        "temperature": llm_factory.LLM_TEMPERATURE,
        "request_timeout_seconds": llm_factory.LLM_TIMEOUT_SECONDS,
        "provider_sdk_max_retries": llm_factory.LLM_MAX_RETRIES,
        "own_retries": 0,
        "structured_output": "TriageResult, include_raw=True",
        "requests_per_ticket": 1,
        "pause_between_requests_seconds": delay_seconds,
        "max_consecutive_failures": max_consecutive_failures,
        "agents_run": ["triage"],
    }


def build_run_metadata(
    *,
    run_id: str,
    prepared: PreparedRun,
    config: BaselineConfig,
    settings: Settings,
    outcome: RunOutcome,
    delay_seconds: float,
    max_consecutive_failures: int,
    report: Mapping[str, Any],
    lineage: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    tickets = report["tickets"]
    metadata: dict[str, Any] = {
        "label": PRELIMINARY_LABEL,
        "run_id": run_id,
        "started_at_utc": outcome.started_at,
        "finished_at_utc": outcome.finished_at,
        "evaluation_status": outcome.status,
        "stop_reason": outcome.stop_reason,
        "baseline_complete": (
            tickets.get("completed") == tickets["total"] and outcome.status != RUN_PARTIAL_LIMIT
        ),
        "prediction_schema_version": PREDICTION_SCHEMA_VERSION,
        "tickets": tickets,
        "dataset": {
            "version": prepared.manifest.get("dataset_version"),
            "test_file": prepared.test_path.name,
            "test_sha256": prepared.test_sha256,
            "records": len(prepared.records),
            "annotation_status_counts": prepared.annotation_status_counts,
            "manifest_file": prepared.manifest_path.name,
            "manifest_sha256": prepared.manifest_sha256,
            "manifest_frozen": prepared.manifest.get("frozen"),
            "human_validated": bool(
                prepared.manifest.get("annotation", {}).get("ai_review", {}).get("human_validated")
            ),
        },
        "model": {
            "provider": config.provider,
            "model": config.model,
            "origin": config.origin,
            "is_manifest_baseline": config.is_manifest_baseline,
            "api_key": "set" if settings.active_api_key else "not set",
        },
        "generation_settings": generation_settings(delay_seconds, max_consecutive_failures),
        "inputs_to_model": INPUTS_TO_MODEL,
        "triage_prompt_sha256": triage_prompt_sha256(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.system(),
            "langchain_groq": _package_version("langchain-groq"),
            "langchain_core": _package_version("langchain-core"),
            "pydantic": _package_version("pydantic"),
        },
        "rate_limit": asdict(outcome.rate_limit) if outcome.rate_limit else None,
        "limitations": [
            "The labels are AI-reviewed, not human-validated; this is not a verified benchmark.",
            "Single run at temperature 0; run-to-run variation has not been measured.",
            "The test set must not be used to tune prompts or models (contamination rule).",
        ],
    }
    if lineage is not None:
        metadata["lineage"] = dict(lineage)
        sessions = len(lineage["sessions"]) + (outcome.status == RUN_IN_PROGRESS)
        metadata["limitations"].append(
            f"The predictions come from {sessions} execution sessions with an "
            "identical, checked configuration; model-side variation between sessions has not "
            "been measured."
        )
    return metadata


def prediction_line(prediction: Prediction) -> str:
    return json.dumps(asdict(prediction), ensure_ascii=True, sort_keys=False)


def _atomic_write(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` so a crash leaves either the old file or the complete new one."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def write_metadata(run_dir: Path, metadata: Mapping[str, Any]) -> None:
    try:
        _atomic_write(
            run_dir / METADATA_FILENAME, json.dumps(metadata, indent=2, ensure_ascii=True) + "\n"
        )
    except OSError as exc:
        raise PersistenceError(f"Could not save the metadata ({type(exc).__name__}).") from exc


def save_run(
    run_dir: Path,
    predictions: Sequence[Prediction],
    metadata: Mapping[str, Any],
    report: Mapping[str, Any],
) -> None:
    """Write the final artefacts. Each file is replaced atomically, so the incremental journal
    (``predictions.jsonl``) is never left half-written."""
    try:
        _atomic_write(
            run_dir / PREDICTIONS_FILENAME,
            "".join(prediction_line(p) + "\n" for p in predictions),
        )
        _atomic_write(
            run_dir / REPORT_JSON_FILENAME, json.dumps(report, indent=2, ensure_ascii=True) + "\n"
        )
        _atomic_write(run_dir / REPORT_MD_FILENAME, render_markdown(metadata, report))
        write_metadata(run_dir, metadata)  # last: its final status marks the run as finished
    except OSError as exc:
        raise PersistenceError(f"Could not save the results ({type(exc).__name__}).") from exc


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _lineage_markdown(lineage: Mapping[str, Any] | None) -> list[str]:
    if not lineage:
        return []
    final = lineage["final"]
    return [
        f"> **MULTI-SESSION RESULT.** {lineage['disclosure']}",
        "",
        f"- Original run: `{lineage['original_run_id']}` "
        f"({lineage['original_completed_predictions']} completed predictions)",
        f"- Resume runs: {', '.join(f'`{r}`' for r in lineage['resume_run_ids'])}",
        f"- This session retried {lineage['retried_tickets']} previously failed and ran "
        f"{lineage['previously_unattempted_tickets']} previously unattempted tickets; "
        f"{lineage['preserved_completed_predictions']} earlier predictions were preserved "
        "unchanged",
        f"- Final: {final['completed']} completed, {final['failed']} failed, "
        f"{final['not_attempted']} not attempted",
        "",
    ]


def _rate_limit_markdown(info: Mapping[str, Any] | None) -> list[str]:
    if not info:
        return []
    shown = {
        k: v
        for k, v in info.items()
        if v is not None and k not in {"note", "ticket_id", "observed_at_utc"}
    }
    return [
        f"> **Stopped by a provider rate limit (HTTP 429)** at {info['ticket_id']} "
        f"({info['observed_at_utc']}). Provider hints: {shown}. {info['note']}",
        "",
    ]


def render_markdown(metadata: Mapping[str, Any], report: Mapping[str, Any]) -> str:
    """Human-readable summary of the same numbers as the JSON report."""
    t = report["tickets"]
    h = report["headline_end_to_end"]
    lines = [
        f"# Triage baseline - {metadata['run_id']}",
        "",
        f"**{PRELIMINARY_LABEL}**",
        "",
        *(
            [
                "> **INCOMPLETE RUN.** Not every ticket has a completed prediction; the "
                "figures below must not be quoted as a baseline.",
                "",
            ]
            if metadata.get("baseline_complete") is False
            else []
        ),
        *_lineage_markdown(metadata.get("lineage")),
        *_rate_limit_markdown(metadata.get("rate_limit")),
        f"- Model: `{metadata['model']['provider']}` / `{metadata['model']['model']}` "
        f"({metadata['model']['origin']})",
        f"- Dataset: {metadata['dataset']['test_file']} "
        f"(sha256 `{metadata['dataset']['test_sha256']}`)",
        f"- Annotation: {metadata['dataset']['annotation_status_counts']}; "
        f"human-validated: {metadata['dataset']['human_validated']}; "
        f"frozen: {metadata['dataset']['manifest_frozen']}",
        f"- Status: {metadata['evaluation_status']}; tickets {t['total']}, "
        f"completed {t['completed']}, failed {t['failed']}, not attempted {t['not_attempted']}",
        "",
        "## Headline (failures count as wrong)",
        "",
        f"- Strict accuracy: {_pct(h['accuracy'])} ({h['correct']}/{h['n']}), "
        f"Wilson 95% CI {_pct(h['ci95'][0] if h['ci95'] else None)} - "
        f"{_pct(h['ci95'][1] if h['ci95'] else None)}",
        f"- Macro precision {_pct(h['macro_precision'])}, macro recall {_pct(h['macro_recall'])}, "
        f"macro-F1 {_pct(h['macro_f1'])}",
        f"- Lenient accuracy (secondary): {_pct(h['lenient_accuracy'])}",
    ]
    done = report["completed_only"]
    if done:
        lines.append(
            f"- Completed-only accuracy: {_pct(done['accuracy'])} ({done['correct']}/{done['n']})"
        )
    lines += [
        "",
        "## Per class (end-to-end)",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---|---|---|---|",
    ]
    for label, m in report["per_class_end_to_end"].items():
        lines.append(
            f"| {label} | {_pct(m['precision'])} | {_pct(m['recall'])} | {_pct(m['f1'])} "
            f"| {m['support']} |"
        )
    cm = report["confusion_matrix_end_to_end"]
    lines += [
        "",
        "## Confusion matrix (rows gold, columns predicted)",
        "",
        "| gold \\ pred | " + " | ".join(cm["columns"]) + " |",
        "|---" * (len(cm["columns"]) + 1) + "|",
    ]
    for gold_label, row in cm["matrix"].items():
        lines.append(f"| {gold_label} | " + " | ".join(str(row[c]) for c in cm["columns"]) + " |")
    f = report["review_flag"]
    u = report["unknown_handling"]
    lines += [
        "",
        "## Review flag",
        "",
        f"- Precision {_pct(f['precision'])}, recall {_pct(f['recall'])}, F1 {_pct(f['f1'])}, "
        f"accuracy {_pct(f['accuracy'])}; confusion {f['confusion']}",
        "",
        "## UNKNOWN handling",
        "",
        f"- UNKNOWN recall {_pct(u['unknown_recall'])}, precision {_pct(u['unknown_precision'])}, "
        f"false-UNKNOWN rate {_pct(u['false_unknown_rate'])} "
        f"({u['false_unknown_count']}/{u['false_unknown_denominator']})",
        "",
        "## Slices",
        "",
        "| Slice | n | Accuracy | 95% CI |",
        "|---|---|---|---|",
    ]
    for name, s in report["by_slice"].items():
        lines.append(
            f"| {name} | {s['n']} | {_pct(s['accuracy'])} "
            f"| {_pct(s['ci95'][0])} - {_pct(s['ci95'][1])} |"
        )
    lat = report["latency_seconds"]["completed"]
    if lat:
        lines += [
            "",
            f"Latency (completed): mean {lat['mean']} s, median {lat['median']} s, "
            f"p95 {lat['p95']} s",
        ]
    lines += ["", "Limitations: " + " ".join(metadata["limitations"]), ""]
    return "\n".join(lines)


# --- orchestration used by the CLI ------------------------------------------------------------


@dataclass
class EvaluationPlan:
    prepared: PreparedRun
    config: BaselineConfig
    settings: Settings
    selected: list[TriageEvalRecord] = field(default_factory=list)
    limited: bool = False


def plan_evaluation(
    settings_base: Settings,
    *,
    model_override: str | None = None,
    limit: int | None = None,
    require_key: bool = True,
) -> EvaluationPlan:
    """Everything needed before the first request, without any network call."""
    prepared = prepare_run(settings_base.evaluation_dir, settings_base.knowledge_base_dir)
    config = baseline_from_manifest(prepared.manifest, model_override)
    if require_key:
        settings = settings_for(config, settings_base)
    else:
        settings = settings_base.model_copy(
            update={"llm_provider": config.provider, "groq_model": config.model}
        )
    if limit is not None and not 1 <= limit <= len(prepared.records):
        raise EvaluationError(f"--limit must be between 1 and {len(prepared.records)}.")
    selected = prepared.records[:limit] if limit else list(prepared.records)
    return EvaluationPlan(prepared, config, settings, selected, limited=limit is not None)


@dataclass(frozen=True)
class ResumeContext:
    """What a resumed run inherits from the (already validated) source run.

    ``source_predictions`` holds exactly one prediction per ticket of the dataset. ``lineage`` is
    the static, already-checked part of the lineage record (see ``triage_resume``).
    """

    source_run_id: str
    source_predictions: Mapping[str, Prediction]
    lineage: Mapping[str, Any]


def merge_predictions(
    records: Sequence[TriageEvalRecord],
    source: Mapping[str, Prediction],
    attempted: Sequence[Prediction],
) -> list[Prediction]:
    """Combine the source run with this session's attempts, in dataset order.

    A completed source prediction is carried over untouched and can never be replaced. A ticket
    that was attempted in this session replaces its failed / not-attempted source entry; a ticket
    that was not reached keeps its source entry. One entry per ticket, no duplicates.
    """
    new: dict[str, Prediction] = {}
    for prediction in attempted:
        if prediction.status == NOT_ATTEMPTED:
            continue
        if prediction.ticket_id in new:
            raise EvaluationError(
                f"Duplicate prediction for {prediction.ticket_id} in this session."
            )
        new[prediction.ticket_id] = prediction
    known = {r.ticket_id for r in records}
    if not new.keys() <= known or not source.keys() == known:
        raise EvaluationError("Predictions refer to tickets that are not in the dataset.")
    merged: list[Prediction] = []
    for record in records:
        before = source[record.ticket_id]
        if before.completed and record.ticket_id in new:
            raise EvaluationError(f"A completed prediction would be replaced: {record.ticket_id}.")
        merged.append(new.get(record.ticket_id, before))
    if len({p.ticket_id for p in merged}) != len(records):
        raise EvaluationError("The merged predictions contain duplicate ticket ids.")
    return merged


def _session_entry(
    run_id: str, outcome: RunOutcome, attempted: Sequence[Prediction]
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "started_at_utc": outcome.started_at,
        "finished_at_utc": outcome.finished_at,
        "evaluation_status": outcome.status,
        "stop_reason": outcome.stop_reason,
        "requests_sent_in_session": len(attempted),
        "completed_in_session": sum(p.completed for p in attempted),
        "failed_in_session": sum(p.status == FAILED_STATUS for p in attempted),
        "rate_limit": asdict(outcome.rate_limit) if outcome.rate_limit else None,
    }


def build_lineage(
    context: ResumeContext,
    run_id: str,
    outcome: RunOutcome,
    attempted: Sequence[Prediction],
    merged: Sequence[Prediction],
) -> dict[str, Any]:
    """The lineage record of a resumed run: which sessions produced the final predictions."""
    base = context.lineage
    source = context.source_predictions
    sessions = [*base["sessions"], _session_entry(run_id, outcome, attempted)]
    retried = [p.ticket_id for p in attempted if source[p.ticket_id].status == FAILED_STATUS]
    fresh = [p.ticket_id for p in attempted if source[p.ticket_id].status == NOT_ATTEMPTED]
    resume_ids = [*base["resume_run_ids"], run_id]
    return {
        "resumed": True,
        "disclosure": (
            f"These predictions were produced across {len(sessions)} execution sessions "
            f"(original run {base['original_run_id']}, then resume run(s) "
            f"{', '.join(resume_ids)}) with the same checked configuration. Completed "
            "predictions were carried over unchanged and not re-requested."
        ),
        "original_run_id": base["original_run_id"],
        "source_run_id": context.source_run_id,
        "resume_run_ids": resume_ids,
        "original_completed_predictions": base["original_completed_predictions"],
        "preserved_completed_predictions": base["preserved_completed_predictions"],
        "queued_for_retry": base["queued_for_retry"],
        "queued_previously_unattempted": base["queued_previously_unattempted"],
        "retried_tickets": len(retried),
        "retried_ticket_ids": retried,
        "previously_unattempted_tickets": len(fresh),
        "previous_failures": [
            f for f in base["previous_failures"] if f["ticket_id"] in set(retried)
        ],
        "final": {
            "completed": sum(p.completed for p in merged),
            "failed": sum(p.status == FAILED_STATUS for p in merged),
            "not_attempted": sum(p.status == NOT_ATTEMPTED for p in merged),
        },
        "configuration_consistency": base["configuration_consistency"],
        "sessions": sessions,
    }


def execute_evaluation(
    plan: EvaluationPlan,
    agent: TriageLike,
    *,
    delay_seconds: float = DEFAULT_DELAY_SECONDS,
    max_consecutive_failures: int = DEFAULT_MAX_CONSECUTIVE_FAILURES,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.perf_counter,
    on_progress: Callable[[int, int, Prediction], None] | None = None,
    run_id: str | None = None,
    resume: ResumeContext | None = None,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """Run, score and save one evaluation. Returns ``(run_dir, metadata, report)``.

    The run directory is new. ``run_metadata.json`` is written first (status ``in_progress``) and
    predictions are appended to ``predictions.jsonl`` as they arrive, so an interruption of any
    kind keeps everything done so far; the final save replaces both files atomically.

    With ``resume``, completed source predictions are written to the new run unchanged and are
    never sent to the model again; only failed and not-attempted tickets are requested.
    """
    run_id = run_id or new_run_id()
    records = plan.selected
    source = resume.source_predictions if resume is not None else None
    to_process = (
        [r for r in records if not source[r.ticket_id].completed] if source is not None else records
    )
    carried = (
        [source[r.ticket_id] for r in records if source[r.ticket_id].completed]
        if source is not None
        else []
    )

    run_dir = create_run_dir(plan.settings.evaluation_dir, run_id)
    begun = RunOutcome([], RUN_IN_PROGRESS, datetime.now(UTC).isoformat(timespec="seconds"), None)
    started_metadata = build_run_metadata(
        run_id=run_id,
        prepared=plan.prepared,
        config=plan.config,
        settings=plan.settings,
        outcome=begun,
        delay_seconds=delay_seconds,
        max_consecutive_failures=max_consecutive_failures,
        report={"tickets": {"total": len(records)}},
        lineage=(
            {**resume.lineage, "resumed": True, "sessions": list(resume.lineage["sessions"])}
            if resume is not None
            else None
        ),
    )
    write_metadata(run_dir, started_metadata)
    journal = (run_dir / PREDICTIONS_FILENAME).open("a", encoding="utf-8", newline="\n")

    def record(prediction: Prediction) -> None:
        if prediction.status == NOT_ATTEMPTED and resume is not None:
            return  # a resumed journal holds only real outcomes; the source entry stands
        journal.write(prediction_line(prediction) + "\n")
        journal.flush()

    try:
        for prediction in carried:
            record(prediction)
        outcome = run_triage_evaluation(
            to_process,
            agent,
            run_id=run_id,
            provider=plan.config.provider,
            model=plan.config.model,
            delay_seconds=delay_seconds,
            max_consecutive_failures=max_consecutive_failures,
            limited=plan.limited,
            sleep=sleep,
            clock=clock,
            on_progress=on_progress,
            on_prediction=record,
        )
    finally:
        journal.close()

    attempted = [p for p in outcome.predictions if p.status != NOT_ATTEMPTED]
    if source is not None and resume is not None:
        merged = merge_predictions(records, source, outcome.predictions)
        if outcome.status == RUN_COMPLETE and any(not p.completed for p in merged):
            outcome.stop_reason = "all queued tickets were attempted; some still have no result"
        lineage: dict[str, Any] | None = build_lineage(resume, run_id, outcome, attempted, merged)
    else:
        merged, lineage = outcome.predictions, None

    report = compute_report(records, merged)
    metadata = build_run_metadata(
        run_id=run_id,
        prepared=plan.prepared,
        config=plan.config,
        settings=plan.settings,
        outcome=outcome,
        delay_seconds=delay_seconds,
        max_consecutive_failures=max_consecutive_failures,
        report=report,
        lineage=lineage,
    )
    save_run(run_dir, merged, metadata, report)
    logger.info("Saved triage evaluation %s (%s)", run_id, outcome.status)
    return run_dir, metadata, report
