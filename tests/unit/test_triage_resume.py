"""Phase 5B.1 resume support (offline: scripted fake agents only, no provider calls)."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from test_triage_eval import (
    REAL_EVAL,
    REAL_KB,
    SECRET,
    ScriptedAgent,
    cli_env,
    forbid_live_agent,
    make_eval_dir,
    mini_records,
    no_sleep,
    result,
    runner,
    settings_for_dir,
)

from customer_support import cli
from customer_support.config import DEFAULT_PROJECT_ROOT, Settings
from customer_support.evaluation import triage_eval
from customer_support.evaluation.triage_eval import (
    COMPLETED,
    FAILED_STATUS,
    NOT_ATTEMPTED,
    PRELIMINARY_LABEL,
    Prediction,
    compute_report,
    execute_evaluation,
    merge_predictions,
    plan_evaluation,
    prepare_run,
    rate_limit_info,
)
from customer_support.evaluation.triage_resume import (
    load_source_run,
    plan_resume,
    resolve_source_run,
    resume_command,
)
from customer_support.exceptions import EvaluationError, ModelError
from customer_support.schemas import TicketInput

ORIGINAL = "20261220T000000Z-orig0001"
IDS = [f"EV-T-{i:04d}" for i in range(1, 7)]
REMAINING = {
    "EV-T-0004": result("UNKNOWN", flag=True),
    "EV-T-0005": result("PAYMENT"),
    "EV-T-0006": result("ORDER"),
}
ORG_ID = "org_01abcSECRETORG"


# --- helpers ----------------------------------------------------------------------------------


class FakeResponse:
    def __init__(self, headers: dict[str, str]) -> None:
        self.headers = headers


class RateLimitError(Exception):  # same name and shape as the provider SDK's exception
    status_code = 429

    def __init__(self, message: str, headers: dict[str, str]) -> None:
        super().__init__(message)
        self.response = FakeResponse(headers)


def provider_429(headers: dict[str, str] | None = None, text: str | None = None) -> ModelError:
    """What the production agent raises for a provider 429: a sanitized, chained error."""
    cause = RateLimitError(
        text
        or (
            f"Rate limit reached for model `m` in organization `{ORG_ID}` on tokens per day "
            f"(TPD): Limit 200000, Used 199990. Please try again in 7m12.5s. key {SECRET}"
        ),
        headers
        if headers is not None
        else {
            "retry-after": "432",
            "x-ratelimit-reset-tokens": "7m12.5s",
            "x-ratelimit-reset-requests": "2m59.56s",
            "x-ratelimit-remaining-tokens": "10",
            "x-ratelimit-remaining-requests": "14399",
            "authorization": f"Bearer {SECRET}",
            "set-cookie": "session=abc123secret",
        },
    )
    error = ModelError("The LLM request failed (RateLimitError, HTTP 429).")
    error.__cause__ = cause
    return error


def make_partial(
    tmp_path: Path, *, error: BaseException | None = None, run_id: str = ORIGINAL
) -> tuple[Path, Settings, Path, dict[str, Any]]:
    """Three completed tickets, then ticket 4 fails with a 429 and the run stops."""
    directory = make_eval_dir(tmp_path)
    settings = settings_for_dir(directory)
    script = {
        "EV-T-0001": result("NEWSLETTER"),
        "EV-T-0002": result("ACCOUNT"),
        "EV-T-0003": result("REFUND"),
        "EV-T-0004": error or provider_429(),
    }
    run_dir, metadata, _ = execute_evaluation(
        plan_evaluation(settings),
        ScriptedAgent(script),
        delay_seconds=0,
        sleep=no_sleep,
        run_id=run_id,
    )
    return directory, settings, run_dir, metadata


def do_resume(
    settings: Settings, ref: str, agent: Any, run_id: str
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    resume = plan_resume(settings, ref, delay_seconds=0, max_consecutive_failures=10)
    return execute_evaluation(
        resume.plan,
        agent,
        delay_seconds=0,
        sleep=no_sleep,
        run_id=run_id,
        resume=resume.context,
    )


def file_hashes(directory: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.iterdir())}


def rows_of(run_dir: Path) -> list[dict[str, Any]]:
    text = (run_dir / "predictions.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def run_dirs(directory: Path) -> list[str]:
    return sorted(p.name for p in (directory / "results").iterdir())


def edit_json(path: Path, mutate: Any) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    mutate(data)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


# --- HTTP 429 handling ------------------------------------------------------------------------


def test_a_429_stops_the_run_at_once_and_keeps_the_failed_ticket(tmp_path: Path) -> None:
    _, _, run_dir, metadata = make_partial(tmp_path)

    rows = rows_of(run_dir)
    assert [r["status"] for r in rows] == [COMPLETED] * 3 + [FAILED_STATUS] + [NOT_ATTEMPTED] * 2
    assert rows[3]["ticket_id"] == "EV-T-0004" and "HTTP 429" in rows[3]["error"]
    assert metadata["evaluation_status"] == "rate_limited"
    assert "HTTP 429" in metadata["stop_reason"]
    assert metadata["baseline_complete"] is False
    assert metadata["tickets"]["failed"] == 1 and metadata["tickets"]["not_attempted"] == 2


def test_no_further_request_is_sent_after_a_429(tmp_path: Path) -> None:
    directory = make_eval_dir(tmp_path)
    agent = ScriptedAgent({"EV-T-0002": provider_429()}, default=result("ACCOUNT"))

    execute_evaluation(
        plan_evaluation(settings_for_dir(directory)), agent, delay_seconds=0, sleep=no_sleep
    )

    assert [t.ticket_id for t in agent.seen] == ["EV-T-0001", "EV-T-0002"]


def test_retry_after_and_reset_hints_are_captured_in_sanitized_form(tmp_path: Path) -> None:
    _, _, run_dir, metadata = make_partial(tmp_path)

    info = metadata["rate_limit"]
    assert info["ticket_id"] == "EV-T-0004" and info["http_status"] == 429
    assert info["retry_after_seconds"] == 432.0
    assert info["reset_tokens"] == "7m12.5s" and info["reset_requests"] == "2m59.56s"
    assert info["remaining_tokens"] == 10 and info["remaining_requests"] == 14399
    assert info["limit_kind"] == "TPD" and info["retry_hint_in_message"] == "7m12.5s"
    assert "not assumed" in info["note"]
    assert "reset_at" not in info and "resets_at_utc" not in info  # no reset time is invented
    on_disk = " ".join(p.read_text(encoding="utf-8") for p in run_dir.iterdir())
    for secret in (SECRET, ORG_ID, "Bearer", "abc123secret", "set-cookie", "authorization"):
        assert secret not in on_disk


def test_hints_pass_a_whitelist_and_malformed_values_are_dropped() -> None:
    hostile = provider_429(
        {
            "retry-after": "Wed, 21 Oct 2026 07:28:00 GMT",
            "x-ratelimit-reset-tokens": f"{SECRET}",
            "x-ratelimit-reset-requests": "5m; DROP",
            "x-ratelimit-remaining-tokens": "12abc",
            "x-ratelimit-remaining-requests": "-5",
        },
        text=f"nothing structured here {SECRET}",
    )

    info = rate_limit_info(hostile, "EV-T-0004")

    assert info is not None
    assert (info.retry_after_seconds, info.reset_tokens, info.reset_requests) == (None, None, None)
    assert (info.remaining_tokens, info.remaining_requests) == (None, None)
    assert (info.limit_kind, info.retry_hint_in_message) == (None, None)
    assert SECRET not in json.dumps(info.__dict__)


def test_an_absurd_retry_after_is_ignored() -> None:
    info = rate_limit_info(provider_429({"retry-after": "99999999999"}), "EV-T-0004")

    assert info is not None and info.retry_after_seconds is None


def test_a_sanitized_error_that_only_says_http_429_is_still_a_rate_limit() -> None:
    info = rate_limit_info(ModelError("The LLM request failed (RateLimitError, HTTP 429)."), "t")

    assert info is not None and info.retry_after_seconds is None


def test_other_failures_are_not_rate_limits() -> None:
    assert rate_limit_info(ModelError("The LLM request failed (APIError, HTTP 500)."), "t") is None
    assert rate_limit_info(RuntimeError("boom"), "t") is None


def test_the_429_hint_never_reaches_the_prediction_record(tmp_path: Path) -> None:
    _, _, run_dir, _ = make_partial(tmp_path)

    failed = rows_of(run_dir)[3]

    assert set(failed) == set(triage_eval.Prediction.__dataclass_fields__)  # schema unchanged
    assert failed["error"] == "The LLM request failed (RateLimitError, HTTP 429)."


# --- saving progress safely -------------------------------------------------------------------


def test_metadata_is_written_before_the_first_request_and_the_journal_grows(
    tmp_path: Path,
) -> None:
    directory = make_eval_dir(tmp_path)
    seen: list[tuple[str, int]] = []

    class Probe(ScriptedAgent):
        def triage(self, ticket: TicketInput) -> Any:
            (run_dir,) = (directory / "results").iterdir()
            meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
            journal = run_dir / "predictions.jsonl"
            lines = len(journal.read_text(encoding="utf-8").splitlines()) if journal.exists() else 0
            seen.append((meta["evaluation_status"], lines))
            return super().triage(ticket)

    execute_evaluation(
        plan_evaluation(settings_for_dir(directory)),
        Probe({}, default=result("UNKNOWN", flag=True)),
        delay_seconds=0,
        sleep=no_sleep,
    )

    assert [s for s, _ in seen] == ["in_progress"] * 6
    assert [n for _, n in seen] == [0, 1, 2, 3, 4, 5]  # each prediction is saved as it arrives


def test_the_final_save_replaces_the_journal_and_metadata_atomically(tmp_path: Path) -> None:
    _, _, run_dir, metadata = make_partial(tmp_path)

    assert sorted(p.name for p in run_dir.iterdir()) == [
        "metrics_report.json",
        "predictions.jsonl",
        "report.md",
        "run_metadata.json",
    ]  # no leftover temporaries
    assert metadata["evaluation_status"] != "in_progress"


# --- inspecting the source run ----------------------------------------------------------------


def test_the_source_run_is_read_from_its_raw_predictions(tmp_path: Path) -> None:
    directory, _, run_dir, _ = make_partial(tmp_path)
    ids = [r.ticket_id for r in prepare_run(directory, REAL_KB).records]

    source = load_source_run(run_dir, ids)

    assert [p.status for p in source.predictions.values()] == (
        [COMPLETED] * 3 + [FAILED_STATUS] + [NOT_ATTEMPTED] * 2
    )
    assert source.run_id == ORIGINAL and list(source.predictions) == ids


def test_a_run_can_be_named_by_id_directory_name_or_path(tmp_path: Path) -> None:
    directory, _, run_dir, _ = make_partial(tmp_path)

    assert resolve_source_run(directory, ORIGINAL) == run_dir
    assert resolve_source_run(directory, run_dir.name) == run_dir
    assert resolve_source_run(directory, str(run_dir)) == run_dir
    for bad in ("nope", "..", ""):
        with pytest.raises(EvaluationError):
            resolve_source_run(directory, bad)


def corrupt(run_dir: Path, how: str) -> None:
    path = run_dir / "predictions.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    if how == "duplicate":
        lines.append(lines[0])
    elif how == "unknown_ticket":
        lines[0] = lines[0].replace("EV-T-0001", "EV-T-9999")
    elif how == "missing_field":
        row = json.loads(lines[0])
        del row["predicted_intent"]
        lines[0] = json.dumps(row)
    elif how == "extra_field":
        row = json.loads(lines[0])
        row["debug"] = 1
        lines[0] = json.dumps(row)
    elif how == "not_json":
        lines[0] = "{truncated"
    elif how == "other_model":
        lines[0] = lines[0].replace("openai/gpt-oss-20b", "some-other-model")
    elif how == "bad_status":
        lines[0] = lines[0].replace('"completed"', '"done"')
    elif how == "completed_without_category":
        row = json.loads(lines[0])
        row["predicted_category"] = None
        lines[0] = json.dumps(row)
    elif how == "dropped_row":
        lines = lines[:-1]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.parametrize(
    "how",
    [
        "duplicate",
        "unknown_ticket",
        "missing_field",
        "extra_field",
        "not_json",
        "other_model",
        "bad_status",
        "completed_without_category",
        "dropped_row",
    ],
)
def test_a_damaged_source_run_is_refused_before_any_request(tmp_path: Path, how: str) -> None:
    directory, settings, run_dir, _ = make_partial(tmp_path)
    corrupt(run_dir, how)
    before = run_dirs(directory)

    with pytest.raises(EvaluationError, match="Cannot resume"):
        plan_resume(settings, ORIGINAL, delay_seconds=0, max_consecutive_failures=10)

    assert run_dirs(directory) == before


def test_metadata_that_disagrees_with_the_raw_predictions_is_not_trusted(tmp_path: Path) -> None:
    _, settings, run_dir, _ = make_partial(tmp_path)
    edit_json(run_dir / "run_metadata.json", lambda m: m["tickets"].update(completed=99))

    with pytest.raises(EvaluationError, match="raw predictions are authoritative"):
        plan_resume(settings, ORIGINAL, delay_seconds=0, max_consecutive_failures=10)


def test_a_run_with_nothing_left_to_do_is_not_resumed(tmp_path: Path) -> None:
    directory = make_eval_dir(tmp_path)
    settings = settings_for_dir(directory)
    execute_evaluation(
        plan_evaluation(settings),
        ScriptedAgent({}, default=result("UNKNOWN", flag=True)),
        delay_seconds=0,
        sleep=no_sleep,
        run_id=ORIGINAL,
    )

    with pytest.raises(EvaluationError, match="Nothing to resume"):
        plan_resume(settings, ORIGINAL, delay_seconds=0, max_consecutive_failures=10)


# --- strict configuration validation ----------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "label"),
    [
        (("dataset", "test_sha256"), "dataset_test_sha256"),
        (("dataset", "manifest_sha256"), "manifest_sha256"),
        (("dataset", "records"), "dataset_records"),
        (("triage_prompt_sha256",), "triage_prompt_sha256"),
        (("inputs_to_model",), "inputs_to_model"),
        (("generation_settings", "temperature"), "generation_settings.temperature"),
        (("generation_settings", "request_timeout_seconds"), "request_timeout_seconds"),
        (("generation_settings", "provider_sdk_max_retries"), "provider_sdk_max_retries"),
        (("generation_settings", "own_retries"), "own_retries"),
        (("generation_settings", "structured_output"), "structured_output"),
        (("generation_settings", "agents_run"), "agents_run"),
        (("prediction_schema_version",), "prediction_schema_version"),
    ],
)
def test_any_configuration_difference_refuses_the_resume(
    tmp_path: Path, path: tuple[str, ...], label: str
) -> None:
    directory, settings, run_dir, _ = make_partial(tmp_path)

    def change(meta: dict[str, Any]) -> None:
        node = meta
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = "something-else"

    edit_json(run_dir / "run_metadata.json", change)
    before = (run_dirs(directory), file_hashes(run_dir))

    with pytest.raises(EvaluationError, match="Refusing to resume") as raised:
        plan_resume(settings, ORIGINAL, delay_seconds=0, max_consecutive_failures=10)

    assert label in str(raised.value)
    assert "no request was sent" in str(raised.value)
    assert (run_dirs(directory), file_hashes(run_dir)) == before


@pytest.mark.parametrize(
    ("field", "value"), [("provider", "gemini"), ("model", "openai/gpt-oss-120b")]
)
def test_a_run_made_with_another_provider_or_model_is_refused(
    tmp_path: Path, field: str, value: str
) -> None:
    directory, settings, run_dir, _ = make_partial(tmp_path)
    edit_json(run_dir / "run_metadata.json", lambda m: m["model"].update({field: value}))
    path = run_dir / "predictions.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    path.write_text("".join(json.dumps({**r, field: value}) + "\n" for r in rows), encoding="utf-8")
    before = run_dirs(directory)

    with pytest.raises(EvaluationError, match="Refusing to resume") as raised:
        plan_resume(settings, ORIGINAL, delay_seconds=0, max_consecutive_failures=10)

    assert f"{field}: original {value!r}" in str(raised.value)
    assert run_dirs(directory) == before


def test_a_changed_dataset_file_is_refused(tmp_path: Path) -> None:
    directory, settings, _, _ = make_partial(tmp_path)
    test_file = directory / "triage_test_v1.jsonl"
    test_file.write_text(test_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(EvaluationError):  # the manifest no longer matches the dataset
        plan_resume(settings, ORIGINAL, delay_seconds=0, max_consecutive_failures=10)


def test_a_changed_prompt_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, settings, _, _ = make_partial(tmp_path)
    monkeypatch.setattr(triage_eval, "TRIAGE_SYSTEM_PROMPT", "A different system prompt.")

    with pytest.raises(EvaluationError, match="triage_prompt_sha256"):
        plan_resume(settings, ORIGINAL, delay_seconds=0, max_consecutive_failures=10)


def test_a_different_model_is_refused_and_never_used_silently(tmp_path: Path) -> None:
    directory, settings, _, _ = make_partial(tmp_path)
    before = run_dirs(directory)

    with pytest.raises(EvaluationError, match="model: original 'openai/gpt-oss-20b'"):
        plan_resume(
            settings,
            ORIGINAL,
            model_override="openai/gpt-oss-120b",
            delay_seconds=0,
            max_consecutive_failures=10,
        )

    assert run_dirs(directory) == before


def test_pacing_may_differ_but_is_recorded_as_informational(tmp_path: Path) -> None:
    _, settings, _, _ = make_partial(tmp_path)

    resume = plan_resume(settings, ORIGINAL, delay_seconds=5, max_consecutive_failures=3)

    informational = [c for c in resume.checks if not c.blocking]
    assert {c.name for c in informational} == {
        "generation_settings.pause_between_requests_seconds",
        "generation_settings.max_consecutive_failures",
    }
    assert all(not c.matches for c in informational)  # recorded, not refused


# --- resuming ---------------------------------------------------------------------------------


def test_resume_keeps_successes_retries_failures_and_runs_the_rest(tmp_path: Path) -> None:
    directory, settings, source_dir, _ = make_partial(tmp_path)
    original_lines = (source_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    source_hashes = file_hashes(source_dir)
    agent = ScriptedAgent(REMAINING)

    run_dir, metadata, report = do_resume(settings, ORIGINAL, agent, "20261220T010000Z-res00001")

    assert [t.ticket_id for t in agent.seen] == ["EV-T-0004", "EV-T-0005", "EV-T-0006"]
    rows = rows_of(run_dir)
    assert [r["ticket_id"] for r in rows] == IDS  # original ordering, no duplicates
    assert all(r["status"] == COMPLETED for r in rows)
    assert (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()[:3] == (
        original_lines[:3]
    )  # the 3 successes are carried over unchanged
    assert run_dir != source_dir and run_dir.name == "triage_baseline_20261220T010000Z-res00001"
    assert file_hashes(source_dir) == source_hashes  # the original run is untouched
    assert run_dirs(directory) == [source_dir.name, run_dir.name]
    assert metadata["evaluation_status"] == "complete" and metadata["baseline_complete"] is True
    assert report["tickets"] == {
        "total": 6,
        "attempted": 6,
        "completed": 6,
        "failed": 0,
        "not_attempted": 0,
    }


def test_a_completed_ticket_is_never_requested_again(tmp_path: Path) -> None:
    _, settings, _, _ = make_partial(tmp_path)
    agent = ScriptedAgent(
        {**REMAINING, "EV-T-0001": AssertionError("a completed ticket was requested again")}
    )

    do_resume(settings, ORIGINAL, agent, "20261220T010000Z-res00001")

    assert {"EV-T-0001", "EV-T-0002", "EV-T-0003"}.isdisjoint(t.ticket_id for t in agent.seen)


def test_the_resumed_metadata_discloses_the_sessions_and_records_the_checks(
    tmp_path: Path,
) -> None:
    _, settings, _, original = make_partial(tmp_path)

    run_dir, metadata, _ = do_resume(
        settings, ORIGINAL, ScriptedAgent(REMAINING), "20261220T010000Z-res00001"
    )

    lineage = metadata["lineage"]
    assert lineage["original_run_id"] == ORIGINAL and lineage["source_run_id"] == ORIGINAL
    assert lineage["resume_run_ids"] == ["20261220T010000Z-res00001"]
    assert lineage["original_completed_predictions"] == 3
    assert lineage["preserved_completed_predictions"] == 3
    assert (lineage["queued_for_retry"], lineage["queued_previously_unattempted"]) == (1, 2)
    assert lineage["retried_tickets"] == 1 and lineage["retried_ticket_ids"] == ["EV-T-0004"]
    assert lineage["previously_unattempted_tickets"] == 2
    assert lineage["previous_failures"] == [
        {
            "ticket_id": "EV-T-0004",
            "error_type": "ModelError",
            "error": "The LLM request failed (RateLimitError, HTTP 429).",
        }
    ]
    assert lineage["final"] == {"completed": 6, "failed": 0, "not_attempted": 0}
    assert "2 execution sessions" in lineage["disclosure"]
    assert [s["run_id"] for s in lineage["sessions"]] == [ORIGINAL, "20261220T010000Z-res00001"]
    assert lineage["sessions"][0]["evaluation_status"] == "rate_limited"
    assert lineage["sessions"][0]["rate_limit"] == original["rate_limit"]
    consistency = lineage["configuration_consistency"]
    assert consistency["all_blocking_checks_passed"] is True
    names = {c["name"] for c in consistency["checks"]}
    assert {"dataset_test_sha256", "manifest_sha256", "provider", "model"} <= names
    assert {"triage_prompt_sha256", "prediction_schema_version"} <= names
    assert metadata["dataset"]["test_sha256"] == original["dataset"]["test_sha256"]
    assert metadata["dataset"]["manifest_sha256"] == original["dataset"]["manifest_sha256"]
    assert metadata["triage_prompt_sha256"] == original["triage_prompt_sha256"]
    assert any("2 execution sessions" in text for text in metadata["limitations"])
    markdown = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "MULTI-SESSION RESULT" in markdown and PRELIMINARY_LABEL in markdown
    assert ORIGINAL in markdown and "INCOMPLETE" not in markdown


def test_the_final_report_matches_a_direct_computation(tmp_path: Path) -> None:
    directory, settings, _, _ = make_partial(tmp_path)

    run_dir, _, report = do_resume(
        settings, ORIGINAL, ScriptedAgent(REMAINING), "20261220T010000Z-res00001"
    )

    records = prepare_run(directory, REAL_KB).records
    predictions = [Prediction(**row) for row in rows_of(run_dir)]
    saved = json.loads((run_dir / "metrics_report.json").read_text(encoding="utf-8"))
    assert saved == json.loads(json.dumps(compute_report(records, predictions)))
    assert saved == json.loads(json.dumps(report))
    assert report["headline_end_to_end"]["accuracy"] == 1.0  # all six match their gold labels


def test_a_ticket_that_fails_again_is_recorded_and_can_be_resumed_again(tmp_path: Path) -> None:
    _, settings, _, _ = make_partial(tmp_path)
    first = ScriptedAgent({**REMAINING, "EV-T-0004": ModelError("The LLM request failed (X).")})

    run1, meta1, _ = do_resume(settings, ORIGINAL, first, "20261220T010000Z-res00001")

    assert [r["status"] for r in rows_of(run1)] == [COMPLETED] * 3 + [FAILED_STATUS] + [
        COMPLETED
    ] * 2
    assert meta1["tickets"]["failed"] == 1 and meta1["baseline_complete"] is False
    assert meta1["evaluation_status"] == "complete" and "no result" in meta1["stop_reason"]
    assert "INCOMPLETE RUN" in (run1 / "report.md").read_text(encoding="utf-8")

    second = ScriptedAgent({"EV-T-0004": result("UNKNOWN", flag=True)})
    run2, meta2, _ = do_resume(settings, run1.name, second, "20261220T020000Z-res00002")

    assert [t.ticket_id for t in second.seen] == ["EV-T-0004"]  # only the failed ticket
    assert meta2["baseline_complete"] is True
    assert meta2["lineage"]["original_run_id"] == ORIGINAL
    assert meta2["lineage"]["resume_run_ids"] == [
        "20261220T010000Z-res00001",
        "20261220T020000Z-res00002",
    ]
    assert meta2["lineage"]["original_completed_predictions"] == 3
    assert meta2["lineage"]["preserved_completed_predictions"] == 5
    assert len(meta2["lineage"]["sessions"]) == 3
    assert "3 execution sessions" in meta2["lineage"]["disclosure"]
    assert [r["ticket_id"] for r in rows_of(run2)] == IDS


def test_an_interrupted_resume_keeps_its_work_and_can_be_resumed_again(tmp_path: Path) -> None:
    _, settings, source_dir, _ = make_partial(tmp_path)
    source_hashes = file_hashes(source_dir)
    interrupted = ScriptedAgent(
        {"EV-T-0004": result("UNKNOWN", flag=True), "EV-T-0005": "interrupt"}
    )

    run1, meta1, _ = do_resume(settings, ORIGINAL, interrupted, "20261220T010000Z-res00001")

    assert meta1["evaluation_status"] == "interrupted" and meta1["baseline_complete"] is False
    assert [r["status"] for r in rows_of(run1)] == [COMPLETED] * 4 + [NOT_ATTEMPTED] * 2
    assert file_hashes(source_dir) == source_hashes

    rest = ScriptedAgent({k: v for k, v in REMAINING.items() if k != "EV-T-0004"})
    _, meta2, _ = do_resume(settings, run1.name, rest, "20261220T020000Z-res00002")

    assert [t.ticket_id for t in rest.seen] == ["EV-T-0005", "EV-T-0006"]
    assert meta2["baseline_complete"] is True
    assert meta2["lineage"]["resume_run_ids"] == [
        "20261220T010000Z-res00001",
        "20261220T020000Z-res00002",
    ]
    assert meta2["lineage"]["preserved_completed_predictions"] == 4
    assert meta2["lineage"]["original_completed_predictions"] == 3


def test_a_resume_stopped_by_another_429_keeps_the_failed_ticket_and_the_hints(
    tmp_path: Path,
) -> None:
    _, settings, _, _ = make_partial(tmp_path)
    again = provider_429({"retry-after": "3600", "x-ratelimit-reset-tokens": "59m59s"})
    agent = ScriptedAgent({"EV-T-0004": again})

    run1, meta1, _ = do_resume(settings, ORIGINAL, agent, "20261220T010000Z-res00001")

    assert [t.ticket_id for t in agent.seen] == ["EV-T-0004"]  # stopped at once
    assert meta1["evaluation_status"] == "rate_limited"
    assert meta1["rate_limit"]["retry_after_seconds"] == 3600.0
    assert [r["status"] for r in rows_of(run1)] == [COMPLETED] * 3 + [FAILED_STATUS] + [
        NOT_ATTEMPTED
    ] * 2
    sessions = meta1["lineage"]["sessions"]
    assert sessions[0]["rate_limit"]["retry_after_seconds"] == 432.0  # history is kept
    assert sessions[1]["rate_limit"]["retry_after_seconds"] == 3600.0
    # and a later manual resume still works once the quota has recovered
    run2, meta2, _ = do_resume(settings, run1.name, ScriptedAgent(REMAINING), "20261220T020000Z-r2")
    assert meta2["baseline_complete"] is True and len(rows_of(run2)) == 6


class Crash(BaseException):
    """Stands in for a hard stop (power loss, killed process): nothing can catch it."""


def test_a_crashed_run_can_be_resumed_from_its_journal(tmp_path: Path) -> None:
    directory = make_eval_dir(tmp_path)
    settings = settings_for_dir(directory)
    script = {
        "EV-T-0001": result("NEWSLETTER"),
        "EV-T-0002": result("ACCOUNT"),
        "EV-T-0003": Crash(),
    }
    with pytest.raises(Crash):
        execute_evaluation(
            plan_evaluation(settings),
            ScriptedAgent(script),
            delay_seconds=0,
            sleep=no_sleep,
            run_id=ORIGINAL,
        )
    crashed = directory / "results" / f"triage_baseline_{ORIGINAL}"
    assert json.loads((crashed / "run_metadata.json").read_text("utf-8"))["evaluation_status"] == (
        "in_progress"
    )
    assert len(rows_of(crashed)) == 2  # both completed tickets survived

    agent = ScriptedAgent({"EV-T-0003": result("REFUND"), **REMAINING})
    _, metadata, _ = do_resume(settings, ORIGINAL, agent, "20261220T010000Z-res00001")

    assert [t.ticket_id for t in agent.seen] == IDS[2:]
    assert metadata["baseline_complete"] is True
    assert metadata["lineage"]["original_completed_predictions"] == 2
    assert metadata["lineage"]["sessions"][0]["evaluation_status"] == "in_progress"


def test_a_crash_during_a_resume_does_not_lose_completed_predictions(tmp_path: Path) -> None:
    _, settings, _, _ = make_partial(tmp_path)
    agent = ScriptedAgent({"EV-T-0004": result("UNKNOWN", flag=True), "EV-T-0005": Crash()})
    with pytest.raises(Crash):
        do_resume(settings, ORIGINAL, agent, "20261220T010000Z-res00001")
    crashed = settings.evaluation_dir / "results" / "triage_baseline_20261220T010000Z-res00001"
    assert [r["status"] for r in rows_of(crashed)] == [COMPLETED] * 4

    rest = ScriptedAgent({k: v for k, v in REMAINING.items() if k != "EV-T-0004"})
    _, metadata, _ = do_resume(settings, "20261220T010000Z-res00001", rest, "20261220T020000Z-r2")

    assert [t.ticket_id for t in rest.seen] == ["EV-T-0005", "EV-T-0006"]
    assert metadata["lineage"]["resume_run_ids"] == [
        "20261220T010000Z-res00001",
        "20261220T020000Z-r2",
    ]
    assert metadata["lineage"]["original_run_id"] == ORIGINAL
    assert metadata["baseline_complete"] is True


# --- duplicate prevention ---------------------------------------------------------------------


def make_prediction(ticket_id: str, status: str = COMPLETED) -> Prediction:
    done = status == COMPLETED
    return Prediction(
        ticket_id=ticket_id,
        status=status,
        provider="groq",
        model="m",
        predicted_category="ORDER" if done else None,
        predicted_requires_human_review=False if done else None,
        predicted_confidence=0.9 if done else None,
    )


def merge_fixture(tmp_path: Path) -> tuple[list[Any], dict[str, Prediction]]:
    records = prepare_run(make_eval_dir(tmp_path), REAL_KB).records
    source = {
        r.ticket_id: make_prediction(r.ticket_id, COMPLETED if i < 3 else NOT_ATTEMPTED)
        for i, r in enumerate(records)
    }
    return records, source


def test_merging_never_replaces_a_completed_prediction(tmp_path: Path) -> None:
    records, source = merge_fixture(tmp_path)

    with pytest.raises(EvaluationError, match="would be replaced"):
        merge_predictions(records, source, [make_prediction("EV-T-0001")])


def test_merging_rejects_duplicate_attempts_and_unknown_tickets(tmp_path: Path) -> None:
    records, source = merge_fixture(tmp_path)

    with pytest.raises(EvaluationError, match="Duplicate prediction"):
        merge_predictions(
            records, source, [make_prediction("EV-T-0004"), make_prediction("EV-T-0004")]
        )
    with pytest.raises(EvaluationError, match="not in the dataset"):
        merge_predictions(records, source, [make_prediction("EV-T-9999")])


def test_merging_yields_one_prediction_per_ticket_in_dataset_order(tmp_path: Path) -> None:
    records, source = merge_fixture(tmp_path)
    attempted = [make_prediction("EV-T-0005"), make_prediction("EV-T-0004", FAILED_STATUS)]
    attempted[1].error_type = "ModelError"

    merged = merge_predictions(records, source, attempted)

    assert [p.ticket_id for p in merged] == IDS
    assert [p.status for p in merged] == [COMPLETED] * 3 + [FAILED_STATUS, COMPLETED, NOT_ATTEMPTED]
    assert merged[0] is source["EV-T-0001"]  # carried over as the very same record


# --- the real original run (read-only rehearsal) -----------------------------------------------

REAL_RUN = REAL_EVAL / "results" / "triage_baseline_20261220T152853Z-08d27cbe"
real_run_present = pytest.mark.skipif(not REAL_RUN.is_dir(), reason="the original run is not here")


@real_run_present
def test_the_real_original_run_validates_for_resume_without_touching_anything() -> None:
    before = file_hashes(REAL_RUN)
    names_before = run_dirs(REAL_EVAL)
    settings = Settings(
        evaluation_dir=REAL_EVAL,
        knowledge_base_dir=DEFAULT_PROJECT_ROOT / "data" / "knowledge_base",
        llm_provider="groq",
        groq_api_key=SECRET,
        groq_model="not-the-baseline",
    )

    resume = plan_resume(
        settings, REAL_RUN.name, delay_seconds=2.0, max_consecutive_failures=10, require_key=True
    )

    assert (len(resume.preserved), len(resume.retry), len(resume.fresh)) == (100, 10, 90)
    assert resume.requests == 100
    assert resume.preserved == [f"EV-T-{i:04d}" for i in range(1, 101)]
    assert resume.retry == [f"EV-T-{i:04d}" for i in range(101, 111)]
    assert resume.fresh == [f"EV-T-{i:04d}" for i in range(111, 201)]
    assert all(c.matches for c in resume.checks if c.blocking)
    assert resume.plan.config.model == "openai/gpt-oss-20b"
    assert resume.last_rate_limit is None  # the original run predates retry-after capture
    assert file_hashes(REAL_RUN) == before and run_dirs(REAL_EVAL) == names_before


@real_run_present
def test_resuming_the_real_run_on_a_copy_requests_exactly_the_missing_100(
    tmp_path: Path,
) -> None:
    copy = tmp_path / "evaluation"
    copy.mkdir()
    for name in ("triage_test_v1.jsonl", "triage_dev_v1.jsonl", "triage_manifest_v1.json"):
        shutil.copy2(REAL_EVAL / name, copy / name)
    (copy / "results").mkdir()
    shutil.copytree(REAL_RUN, copy / "results" / REAL_RUN.name)
    original_rows = rows_of(copy / "results" / REAL_RUN.name)
    settings = settings_for_dir(copy, groq_model="not-the-baseline")

    class AnyTicket(ScriptedAgent):
        def triage(self, ticket: TicketInput) -> Any:
            self.seen.append(ticket)
            return result("UNKNOWN", flag=True)

    agent = AnyTicket({})
    run_dir, metadata, report = do_resume(
        settings, REAL_RUN.name, agent, "20261220T030000Z-rehearse"
    )

    assert [t.ticket_id for t in agent.seen] == [f"EV-T-{i:04d}" for i in range(101, 201)]
    rows = rows_of(run_dir)
    assert len(rows) == 200 and len({r["ticket_id"] for r in rows}) == 200
    assert rows[:100] == original_rows[:100]  # the 100 successes are identical
    assert report["tickets"]["completed"] == 200 and metadata["baseline_complete"] is True
    lineage = metadata["lineage"]
    assert lineage["original_completed_predictions"] == 100
    assert (lineage["retried_tickets"], lineage["previously_unattempted_tickets"]) == (10, 90)
    assert lineage["final"] == {"completed": 200, "failed": 0, "not_attempted": 0}


# --- version control --------------------------------------------------------------------------


def test_raw_predictions_are_git_ignored_but_the_published_reports_are_not() -> None:
    """Ask Git itself, so negation (``!``) rules in ``.gitignore`` are honoured.

    Policy: everything under ``data/evaluation/`` is private unless whitelisted; only the aggregate
    reports of the published runs (no ticket text) are allowed.
    """
    git = shutil.which("git")
    if git is None or not (DEFAULT_PROJECT_ROOT / ".git").exists():
        pytest.skip("not a Git checkout, so .gitignore cannot be evaluated")

    def ignored(path: str) -> bool:
        result = subprocess.run(
            [git, "check-ignore", "--quiet", "--", path],
            cwd=DEFAULT_PROJECT_ROOT,
            capture_output=True,
            check=False,
        )
        assert result.returncode in (0, 1), result.stderr  # 128 would mean Git itself failed
        return result.returncode == 0

    run = "data/evaluation/results/triage_baseline_20261222T133612Z-ebf846ea"
    assert ignored(f"{run}/predictions.jsonl")  # raw per-ticket output stays local
    assert ignored(f"{run}/predictions.jsonl.tmp")
    for kept in ("report.md", "metrics_report.json", "run_metadata.json"):
        assert not ignored(f"{run}/{kept}")  # the aggregate files are published
    # private by default: the datasets and any run that is not whitelisted
    assert ignored("data/evaluation/triage_test_v1.jsonl")
    assert ignored("data/evaluation/results/triage_baseline_20261220T152853Z-08d27cbe/report.md")
    assert ignored(".env")


# --- command line -----------------------------------------------------------------------------


def invoke(*args: str) -> Any:
    return runner.invoke(cli.app, ["eval", "triage", *args], env={"COLUMNS": "240"})


def flat(output: str) -> str:
    """Output without panel borders and with line wraps collapsed, so asserts ignore layout."""
    return " ".join(re.sub(r"[│╭╮╰╯─┃━]", " ", output).split())


def test_cli_resume_dry_run_shows_the_plan_and_sends_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    directory, _, source_dir, _ = make_partial(tmp_path)
    cli_env(monkeypatch, directory)
    created = forbid_live_agent(monkeypatch)
    before = (run_dirs(directory), file_hashes(source_dir))

    outcome = invoke("--resume", ORIGINAL, "--dry-run")

    assert outcome.exit_code == 0, outcome.output
    assert created == [] and "No request was sent" in outcome.output
    text = flat(outcome.output)
    assert "Resuming run" in text and ORIGINAL in text
    assert "3 completed predictions" in text and "1 previously failed" in text
    assert "2 previously unattempted" in text and "Requests 3" in text
    assert "retry_after_seconds" in text and "reset time not assumed" in text
    assert SECRET not in outcome.output and "Bearer" not in outcome.output
    assert (run_dirs(directory), file_hashes(source_dir)) == before


def test_cli_resume_without_confirmation_sends_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    directory, *_ = make_partial(tmp_path)
    cli_env(monkeypatch, directory)
    created = forbid_live_agent(monkeypatch)
    before = run_dirs(directory)

    outcome = invoke("--resume", ORIGINAL)

    assert outcome.exit_code == 1 and created == []
    assert "No request was sent" in outcome.output and "--confirm-api-call" in outcome.output
    assert run_dirs(directory) == before


def test_cli_confirmed_resume_requests_only_missing_tickets_and_discloses_sessions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    directory, _, source_dir, _ = make_partial(tmp_path)
    cli_env(monkeypatch, directory)
    source_hashes = file_hashes(source_dir)
    requested: list[str] = []
    built: list[Settings] = []

    class FakeAgent:
        def __init__(self, model: Any = None, settings: Settings | None = None) -> None:
            assert settings is not None
            built.append(settings)

        def triage(self, ticket: TicketInput) -> Any:
            requested.append(ticket.ticket_id)
            return REMAINING[ticket.ticket_id]

    monkeypatch.setattr("customer_support.agents.triage.TriageAgent", FakeAgent)

    outcome = invoke("--resume", ORIGINAL, "--confirm-api-call", "--delay-seconds", "0")

    assert outcome.exit_code == 0, outcome.output
    assert requested == ["EV-T-0004", "EV-T-0005", "EV-T-0006"]
    assert built[0].active_model == "openai/gpt-oss-20b"
    text = flat(outcome.output)
    assert "2 execution sessions" in text and "Results saved to" in text
    assert SECRET not in outcome.output
    assert file_hashes(source_dir) == source_hashes
    assert len(run_dirs(directory)) == 2


def test_cli_resume_with_a_mismatch_is_refused_and_explains_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    directory, _, source_dir, _ = make_partial(tmp_path)
    edit_json(source_dir / "run_metadata.json", lambda m: m.update(triage_prompt_sha256="0" * 64))
    cli_env(monkeypatch, directory)
    created = forbid_live_agent(monkeypatch)

    outcome = invoke("--resume", ORIGINAL, "--confirm-api-call")

    assert outcome.exit_code == 1 and created == []
    text = flat(outcome.output)
    assert "Refusing to resume" in text and "triage_prompt_sha256" in text
    assert len(run_dirs(directory)) == 1


def test_cli_resume_cannot_be_combined_with_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    directory, *_ = make_partial(tmp_path)
    cli_env(monkeypatch, directory)
    forbid_live_agent(monkeypatch)

    outcome = invoke("--resume", ORIGINAL, "--limit", "2")

    assert outcome.exit_code == 1 and "--limit" in outcome.output


def test_cli_a_429_prints_the_hints_and_the_exact_resume_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    directory = make_eval_dir(tmp_path)
    cli_env(monkeypatch, directory)

    class FakeAgent:
        def __init__(self, model: Any = None, settings: Settings | None = None) -> None: ...

        def triage(self, ticket: TicketInput) -> Any:
            if ticket.ticket_id == "EV-T-0002":
                raise provider_429()
            return result("NEWSLETTER")

    monkeypatch.setattr("customer_support.agents.triage.TriageAgent", FakeAgent)

    outcome = invoke("--confirm-api-call", "--delay-seconds", "0")

    assert outcome.exit_code == 1
    text = flat(outcome.output)
    assert "Stopped by a provider rate limit (HTTP 429)" in text and "EV-T-0002" in text
    assert "retry_after_seconds" in text and "reset time is not assumed" in text
    (run_dir,) = (directory / "results").iterdir()
    assert resume_command(run_dir.name.removeprefix("triage_baseline_")) in text
    for secret in (SECRET, ORG_ID, "Bearer"):
        assert secret not in outcome.output


def test_the_resume_command_is_exact() -> None:
    assert resume_command("abc") == (
        "uv run customer-support eval triage --resume abc --confirm-api-call"
    )


def test_mini_dataset_fixture_is_the_six_ticket_set() -> None:
    assert [r["ticket_id"] for r in mini_records()] == IDS
