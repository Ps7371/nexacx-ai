"""Resume an incomplete baseline triage evaluation (Phase 5B.1).

A run can end early: a provider rate limit (HTTP 429), too many consecutive failures, Ctrl+C or a
crash. Resuming continues it without repeating any ticket that already has a completed prediction.

Rules enforced here, before a single request is sent:

* The source run is read from its **raw** ``predictions.jsonl`` (its report is never trusted) and
  must match the dataset one to one, with the exact prediction schema, no duplicate ticket ids and
  metadata whose ticket counts agree with the raw file.
* The configuration must match the source run exactly: dataset and manifest SHA-256, provider,
  model, prompt hash, every setting that can change what the model returns, the model-input rule
  and the prediction schema version. Any difference refuses the resume with the list of
  mismatches. Nothing falls back to another model or provider.
* The source run directory is only ever read. The result is written to a **new** run directory,
  whose metadata discloses that the final predictions come from several execution sessions.

Only failed and not-attempted tickets are requested; a completed prediction is carried over
byte-for-byte equal and can never be replaced (see ``merge_predictions``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from customer_support.config import Settings
from customer_support.evaluation.triage_eval import (
    COMPLETED,
    FAILED_STATUS,
    INPUTS_TO_MODEL,
    LABELS,
    MAX_ERROR_CHARS,
    NOT_ATTEMPTED,
    OUTCOME_RELEVANT_SETTINGS,
    PREDICTION_SCHEMA_VERSION,
    PREDICTIONS_FILENAME,
    RESULTS_DIRNAME,
    RUN_IN_PROGRESS,
    RUN_PREFIX,
    EvaluationPlan,
    Prediction,
    ResumeContext,
    generation_settings,
    plan_evaluation,
    triage_prompt_sha256,
)
from customer_support.exceptions import EvaluationError

METADATA_FILENAME = "run_metadata.json"
PREDICTION_FIELDS = tuple(f.name for f in fields(Prediction))
STATUSES = (COMPLETED, FAILED_STATUS, NOT_ATTEMPTED)
# Only informational: they cannot change a prediction, so a difference is recorded, not refused.
INFORMATIONAL_SETTINGS = ("pause_between_requests_seconds", "max_consecutive_failures")
INFORMATIONAL_ENVIRONMENT = ("python", "langchain_groq", "langchain_core", "pydantic")


@dataclass(frozen=True)
class ConsistencyCheck:
    name: str
    original: Any
    current: Any
    matches: bool
    blocking: bool = True


@dataclass
class SourceRun:
    run_dir: Path
    run_id: str
    metadata: dict[str, Any]
    predictions: dict[str, Prediction]  # exactly one per dataset ticket, in dataset order
    missing_from_file: int  # dataset tickets absent from a journal that was never finalised


@dataclass
class ResumePlan:
    plan: EvaluationPlan
    source: SourceRun
    context: ResumeContext
    checks: list[ConsistencyCheck]
    preserved: list[str]
    retry: list[str]
    fresh: list[str]

    @property
    def requests(self) -> int:
        return len(self.retry) + len(self.fresh)

    @property
    def last_rate_limit(self) -> dict[str, Any] | None:
        info = self.source.metadata.get("rate_limit")
        return info if isinstance(info, dict) else None


def resume_command(run_id: str) -> str:
    return f"uv run customer-support eval triage --resume {run_id} --confirm-api-call"


# --- locating and reading the source run -------------------------------------------------------


def resolve_source_run(evaluation_dir: Path, ref: str) -> Path:
    """A run directory from a run id, a directory name under ``results/`` or an explicit path."""
    ref = ref.strip()
    if not ref or ref in {".", ".."}:
        raise EvaluationError("--resume needs a run id or a run directory.")
    results = evaluation_dir / RESULTS_DIRNAME
    if ref == Path(ref).name:
        options = [results / f"{RUN_PREFIX}{ref}", results / ref]
    else:
        options = [Path(ref)]
    for option in options:
        if option.is_dir():
            return option
    raise EvaluationError(f"No evaluation run was found for {ref!r} under {results}.")


def _fail(row: int, problem: str) -> EvaluationError:
    return EvaluationError(f"Cannot resume: predictions.jsonl line {row} {problem}.")


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _parse_row(row_number: int, line: str) -> Prediction:
    """One validated prediction. Messages carry the line number and field names, never values."""
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        raise _fail(row_number, "is not valid JSON") from None
    if not isinstance(row, dict):
        raise _fail(row_number, "is not a JSON object")
    names = set(row)
    if names != set(PREDICTION_FIELDS):
        gap = ", ".join(sorted(names ^ set(PREDICTION_FIELDS)))
        raise _fail(
            row_number, f"does not match prediction schema v{PREDICTION_SCHEMA_VERSION} ({gap})"
        )
    status = row["status"]
    if status not in STATUSES:
        raise _fail(row_number, "has an unknown status")
    if not isinstance(row["ticket_id"], str) or not row["ticket_id"]:
        raise _fail(row_number, "has no ticket id")
    has_prediction = row["predicted_category"] is not None
    if status == COMPLETED:
        ok = (
            row["predicted_category"] in LABELS
            and isinstance(row["predicted_requires_human_review"], bool)
            and _number(row["predicted_confidence"])
            and row["error_type"] is None
            and row["error"] is None
        )
    elif status == FAILED_STATUS:
        ok = (
            not has_prediction
            and row["predicted_requires_human_review"] is None
            and isinstance(row["error_type"], str)
        )
    else:
        ok = not has_prediction and row["error_type"] is None and row["latency_seconds"] is None
    if not ok:
        raise _fail(row_number, f"is inconsistent with its status {status!r}")
    if isinstance(row["error"], str):
        row["error"] = row["error"][:MAX_ERROR_CHARS]
    return Prediction(**row)


def load_source_run(run_dir: Path, dataset_ids: Sequence[str]) -> SourceRun:
    """Read and validate a saved run. Read-only: nothing in ``run_dir`` is touched."""
    metadata_path = run_dir / METADATA_FILENAME
    predictions_path = run_dir / PREDICTIONS_FILENAME
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        text = predictions_path.read_text(encoding="utf-8")
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise EvaluationError(
            f"Cannot resume: the run files are unreadable ({type(exc).__name__})."
        ) from exc
    if not isinstance(metadata, dict) or not isinstance(metadata.get("run_id"), str):
        raise EvaluationError("Cannot resume: run_metadata.json has no run id.")

    model = metadata.get("model") or {}
    known = set(dataset_ids)
    parsed: dict[str, Prediction] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        prediction = _parse_row(number, line)
        if prediction.ticket_id in parsed:
            raise EvaluationError(
                f"Cannot resume: duplicate ticket id {prediction.ticket_id} in predictions.jsonl."
            )
        if prediction.ticket_id not in known:
            raise EvaluationError(
                f"Cannot resume: {prediction.ticket_id} is not a ticket of the dataset."
            )
        if (prediction.provider, prediction.model) != (model.get("provider"), model.get("model")):
            raise EvaluationError(
                f"Cannot resume: {prediction.ticket_id} was predicted by a different provider "
                "or model than the run metadata records."
            )
        parsed[prediction.ticket_id] = prediction

    finalised = metadata.get("evaluation_status") != RUN_IN_PROGRESS
    missing = [t for t in dataset_ids if t not in parsed]
    if finalised and missing:
        raise EvaluationError(
            f"Cannot resume: predictions.jsonl lacks {len(missing)} of {len(known)} tickets "
            "although the run is marked finished."
        )
    ordered = {
        t: parsed.get(t)
        or Prediction(
            ticket_id=t,
            status=NOT_ATTEMPTED,
            provider=str(model.get("provider")),
            model=str(model.get("model")),
        )
        for t in dataset_ids
    }

    counts = {
        "completed": sum(p.status == COMPLETED for p in ordered.values()),
        "failed": sum(p.status == FAILED_STATUS for p in ordered.values()),
        "not_attempted": sum(p.status == NOT_ATTEMPTED for p in ordered.values()),
    }
    recorded = metadata.get("tickets")
    if finalised and isinstance(recorded, dict):
        for key, value in counts.items():
            if recorded.get(key) != value:
                raise EvaluationError(
                    f"Cannot resume: run_metadata.json says {recorded.get(key)} {key} tickets "
                    f"but predictions.jsonl has {value}. The raw predictions are authoritative; "
                    "the run is not trusted."
                )
    return SourceRun(run_dir, metadata["run_id"], metadata, ordered, len(missing))


# --- configuration consistency -------------------------------------------------------------------


def _get(mapping: Mapping[str, Any] | None, *keys: str) -> Any:
    current: Any = mapping
    for key in keys:
        if not isinstance(current, Mapping) or key not in current:
            return None
        current = current[key]
    return current


def check_configuration(
    metadata: Mapping[str, Any],
    plan: EvaluationPlan,
    *,
    delay_seconds: float,
    max_consecutive_failures: int,
) -> list[ConsistencyCheck]:
    """Compare the source run's recorded configuration with what would run now."""
    prepared = plan.prepared
    current_settings = generation_settings(delay_seconds, max_consecutive_failures)
    rows: list[tuple[str, Any, Any, bool]] = [
        (
            "dataset_test_sha256",
            _get(metadata, "dataset", "test_sha256"),
            prepared.test_sha256,
            True,
        ),
        (
            "manifest_sha256",
            _get(metadata, "dataset", "manifest_sha256"),
            prepared.manifest_sha256,
            True,
        ),
        ("dataset_records", _get(metadata, "dataset", "records"), len(prepared.records), True),
        ("provider", _get(metadata, "model", "provider"), plan.config.provider, True),
        ("model", _get(metadata, "model", "model"), plan.config.model, True),
        (
            "triage_prompt_sha256",
            metadata.get("triage_prompt_sha256"),
            triage_prompt_sha256(),
            True,
        ),
        ("inputs_to_model", metadata.get("inputs_to_model"), INPUTS_TO_MODEL, True),
    ]
    rows += [
        (
            f"generation_settings.{name}",
            _get(metadata, "generation_settings", name),
            current_settings[name],
            True,
        )
        for name in OUTCOME_RELEVANT_SETTINGS
    ]
    # Runs saved before the schema version was recorded are version 1 when their rows parse as v1
    # (``load_source_run`` already proved that), so an absent value is read as 1.
    recorded_version = metadata.get("prediction_schema_version", PREDICTION_SCHEMA_VERSION)
    rows.append(("prediction_schema_version", recorded_version, PREDICTION_SCHEMA_VERSION, True))
    rows += [
        (
            f"generation_settings.{name}",
            _get(metadata, "generation_settings", name),
            current_settings[name],
            False,
        )
        for name in INFORMATIONAL_SETTINGS
    ]
    return [
        ConsistencyCheck(name, original, current, original == current, blocking)
        for name, original, current, blocking in rows
    ]


def refuse_on_mismatch(checks: Sequence[ConsistencyCheck]) -> None:
    mismatches = [c for c in checks if c.blocking and not c.matches]
    if mismatches:
        details = "; ".join(
            f"{c.name}: original {c.original!r}, now {c.current!r}" for c in mismatches
        )
        raise EvaluationError(
            "Refusing to resume: the configuration differs from the original run "
            f"({details}). Nothing was changed and no request was sent."
        )


# --- planning ------------------------------------------------------------------------------------


def _source_session(source: SourceRun) -> dict[str, Any]:
    meta = source.metadata
    predictions = list(source.predictions.values())
    return {
        "run_id": source.run_id,
        "started_at_utc": meta.get("started_at_utc"),
        "finished_at_utc": meta.get("finished_at_utc"),
        "evaluation_status": meta.get("evaluation_status"),
        "stop_reason": meta.get("stop_reason"),
        "requests_sent_in_session": sum(p.status != NOT_ATTEMPTED for p in predictions),
        "completed_in_session": sum(p.completed for p in predictions),
        "failed_in_session": sum(p.status == FAILED_STATUS for p in predictions),
        "rate_limit": meta.get("rate_limit"),
    }


def _lineage_base(source: SourceRun, checks: Sequence[ConsistencyCheck]) -> dict[str, Any]:
    """The part of the lineage that is fixed before the first request."""
    chain = source.metadata.get("lineage")
    chain = chain if isinstance(chain, dict) else {}
    predictions = list(source.predictions.values())
    completed = sum(p.completed for p in predictions)
    if chain:
        sessions = [dict(s) for s in chain.get("sessions", [])]
        resume_ids = list(chain.get("resume_run_ids", []))
        original = chain["original_run_id"]
        original_completed = chain["original_completed_predictions"]
    else:
        sessions, resume_ids = [], []
        original, original_completed = source.run_id, completed
    if source.run_id not in {s.get("run_id") for s in sessions}:
        sessions.append(_source_session(source))  # the original run, or an unfinalised resume
    if chain and source.run_id not in resume_ids:
        resume_ids.append(source.run_id)
    return {
        "original_run_id": original,
        "resume_run_ids": resume_ids,
        "original_completed_predictions": original_completed,
        "preserved_completed_predictions": completed,
        "queued_for_retry": sum(p.status == FAILED_STATUS for p in predictions),
        "queued_previously_unattempted": sum(p.status == NOT_ATTEMPTED for p in predictions),
        "previous_failures": [
            {"ticket_id": p.ticket_id, "error_type": p.error_type, "error": p.error}
            for p in predictions
            if p.status == FAILED_STATUS
        ],
        "configuration_consistency": {
            "all_blocking_checks_passed": all(c.matches for c in checks if c.blocking),
            "checks": [asdict(c) for c in checks],
        },
        "sessions": sessions,
    }


def plan_resume(
    settings_base: Settings,
    source_ref: str,
    *,
    model_override: str | None = None,
    delay_seconds: float,
    max_consecutive_failures: int,
    require_key: bool = True,
) -> ResumePlan:
    """Validate everything needed to resume, without any network call.

    Raises:
        EvaluationError: the dataset, source run or configuration does not allow a safe resume.
    """
    plan = plan_evaluation(settings_base, model_override=model_override, require_key=require_key)
    source_dir = resolve_source_run(plan.settings.evaluation_dir, source_ref)
    source = load_source_run(source_dir, [r.ticket_id for r in plan.prepared.records])
    checks = check_configuration(
        source.metadata,
        plan,
        delay_seconds=delay_seconds,
        max_consecutive_failures=max_consecutive_failures,
    )
    refuse_on_mismatch(checks)

    status = {t: p.status for t, p in source.predictions.items()}
    preserved = [t for t, s in status.items() if s == COMPLETED]
    retry = [t for t, s in status.items() if s == FAILED_STATUS]
    fresh = [t for t, s in status.items() if s == NOT_ATTEMPTED]
    if not retry and not fresh:
        raise EvaluationError(
            "Nothing to resume: every ticket in this run already has a completed prediction."
        )
    context = ResumeContext(
        source_run_id=source.run_id,
        source_predictions=source.predictions,
        lineage=_lineage_base(source, checks),
    )
    return ResumePlan(plan, source, context, checks, preserved, retry, fresh)
