"""Phase 5B.1 baseline-evaluation runner (offline: fake models only, no provider calls)."""

from __future__ import annotations

import ast
import json
import os
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from test_triage_dataset import rec, unknown, write
from typer.testing import CliRunner

from customer_support import cli
from customer_support.agents.triage import TriageAgent
from customer_support.config import DEFAULT_PROJECT_ROOT, Settings
from customer_support.evaluation import triage_eval
from customer_support.evaluation.classification_metrics import (
    macro_f1,
    per_class_metrics,
    wilson_interval,
)
from customer_support.evaluation.triage_dataset import (
    DEV_FILENAME,
    MANIFEST_FILENAME,
    TEST_FILENAME,
    Split,
    build_manifest,
    dataset_sha256,
    load_triage_dataset,
    policy_ids_from_knowledge_base,
)
from customer_support.evaluation.triage_eval import (
    COMPLETED,
    FAILED_STATUS,
    NOT_ATTEMPTED,
    PRELIMINARY_LABEL,
    BaselineConfig,
    Prediction,
    baseline_from_manifest,
    compute_report,
    create_run_dir,
    execute_evaluation,
    plan_evaluation,
    prepare_run,
    run_triage_evaluation,
    settings_for,
    ticket_for,
)
from customer_support.exceptions import (
    ConfigurationError,
    EvaluationError,
    ModelError,
    PersistenceError,
)
from customer_support.prompts.triage import TRIAGE_SYSTEM_PROMPT, format_ticket
from customer_support.schemas import TicketInput, TriageCategory, TriageResult
from fakes import FakeTriageModel, triage_payload

REAL_KB = DEFAULT_PROJECT_ROOT / "data" / "knowledge_base"
REAL_EVAL = DEFAULT_PROJECT_ROOT / "data" / "evaluation"
SECRET = "sk-test-secret-0123456789"
RATIONALE_TOKEN = "UNIQUE-RATIONALE-TOKEN-XYZ"

# gold labels of the six synthetic tickets, in order
GOLD = ["NEWSLETTER", "ACCOUNT", "REFUND", "UNKNOWN", "PAYMENT", "ORDER"]


def mini_records() -> list[dict[str, Any]]:
    return [
        rec(ticket_id="EV-T-0001", message="Please stop the weekly newsletter emails."),
        rec(
            ticket_id="EV-T-0002",
            message="I cannot sign in to my account.",
            expected_category="ACCOUNT",
            expected_policy_ids=["ACC-001"],
            slice="confusable",
            confusable_with="NEWSLETTER",
            rationale=RATIONALE_TOKEN,
            customer_metadata={"customer_tier": "plus"},
        ),
        rec(
            ticket_id="EV-T-0003",
            message="I returned the jacket and want the money back.",
            expected_category="REFUND",
            expected_policy_ids=["REF-001"],
        ),
        unknown(ticket_id="EV-T-0004", message="Something is off."),
        rec(
            ticket_id="EV-T-0005",
            message="My card was declined at checkout.",
            expected_category="PAYMENT",
            expected_policy_ids=["PAY-001"],
        ),
        rec(
            ticket_id="EV-T-0006",
            message="Can I change the colour on the order I just placed?",
            expected_category="ORDER",
            expected_policy_ids=["CNL-001"],
        ),
    ]


def make_eval_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "evaluation"
    directory.mkdir()
    test = write(directory / TEST_FILENAME, mini_records())
    dev = write(
        directory / DEV_FILENAME,
        [rec(ticket_id="EV-D-0001", split="dev", message="Unsubscribe me from marketing email.")],
    )
    ids = policy_ids_from_knowledge_base(REAL_KB)
    manifest = build_manifest(test, dev, valid_policy_ids=ids, created=date(2026, 12, 20))
    (directory / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return directory


def settings_for_dir(directory: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "evaluation_dir": directory,
        "knowledge_base_dir": REAL_KB,
        "llm_provider": "groq",
        "groq_api_key": SECRET,
        "groq_model": "some-other-model",
    }
    values.update(overrides)
    return Settings(**values)


class ScriptedAgent:
    """A stand-in for ``TriageAgent``: per-ticket scripted answers (result, Exception or 'stop')."""

    def __init__(self, script: dict[str, Any], default: Any = None) -> None:
        self.script = script
        self.default = default
        self.seen: list[TicketInput] = []

    def triage(self, ticket: TicketInput) -> TriageResult:
        self.seen.append(ticket)
        outcome = self.script.get(ticket.ticket_id, self.default)
        if outcome == "interrupt":
            raise KeyboardInterrupt
        if isinstance(outcome, BaseException):
            raise outcome
        if outcome is None:
            raise AssertionError(f"no script for {ticket.ticket_id}")
        return outcome


def result(category: str, *, flag: bool = False, confidence: float = 0.9) -> TriageResult:
    return TriageResult.model_validate(
        triage_payload(category, requires_human_review=flag, confidence=confidence)
    )


def no_sleep(_: float) -> None:
    return None


# --- preparation ------------------------------------------------------------------------------


def test_the_run_loads_every_record_and_records_the_dataset_and_manifest_hashes(
    tmp_path: Path,
) -> None:
    directory = make_eval_dir(tmp_path)

    prepared = prepare_run(directory, REAL_KB)

    assert [r.ticket_id for r in prepared.records] == [f"EV-T-{i:04d}" for i in range(1, 7)]
    assert prepared.test_sha256 == dataset_sha256(directory / TEST_FILENAME)
    assert prepared.manifest_sha256 == dataset_sha256(directory / MANIFEST_FILENAME)
    assert prepared.annotation_status_counts == {"drafted": 6}


def test_a_changed_dataset_file_is_refused_before_any_request(tmp_path: Path) -> None:
    directory = make_eval_dir(tmp_path)
    write(directory / TEST_FILENAME, [rec(message="A different ticket.")])

    with pytest.raises(EvaluationError, match="inconsistent"):
        prepare_run(directory, REAL_KB)


def test_a_missing_manifest_is_refused(tmp_path: Path) -> None:
    directory = make_eval_dir(tmp_path)
    (directory / MANIFEST_FILENAME).unlink()

    with pytest.raises(EvaluationError, match="Cannot read"):
        prepare_run(directory, REAL_KB)


def test_the_real_dataset_and_manifest_validate_and_hold_200_unlabelled_for_the_model() -> None:
    prepared = prepare_run(REAL_EVAL, REAL_KB)

    assert len(prepared.records) == 200
    assert prepared.manifest["frozen"] is False
    assert prepared.annotation_status_counts == {"ai_reviewed": 200}


# --- model selection --------------------------------------------------------------------------


def test_the_baseline_model_comes_from_the_manifest() -> None:
    manifest = json.loads((REAL_EVAL / MANIFEST_FILENAME).read_text(encoding="utf-8"))

    config = baseline_from_manifest(manifest, None)

    assert (config.provider, config.model) == ("groq", "openai/gpt-oss-20b")
    assert config.is_manifest_baseline and config.origin == "manifest baseline"
    assert baseline_from_manifest(manifest, "openai/gpt-oss-20b").is_manifest_baseline


def test_an_explicit_model_override_is_recorded_as_not_the_baseline() -> None:
    manifest = json.loads((REAL_EVAL / MANIFEST_FILENAME).read_text(encoding="utf-8"))

    config = baseline_from_manifest(manifest, "openai/gpt-oss-120b")

    assert config.model == "openai/gpt-oss-120b"
    assert not config.is_manifest_baseline and "override" in config.origin


def test_the_model_override_is_process_scoped_and_never_touches_the_environment(
    tmp_path: Path,
) -> None:
    base = settings_for_dir(tmp_path)
    config = BaselineConfig("groq", "openai/gpt-oss-20b", "manifest baseline", True)

    chosen = settings_for(config, base)

    assert chosen.active_model == "openai/gpt-oss-20b" and chosen.llm_provider == "groq"
    assert base.groq_model == "some-other-model"  # the caller's settings are not mutated
    assert "GROQ_MODEL" not in os.environ and "LLM_PROVIDER" not in os.environ


def test_a_missing_key_fails_clearly_and_never_falls_back_to_another_provider(
    tmp_path: Path,
) -> None:
    base = settings_for_dir(tmp_path, groq_api_key=None, google_api_key="other-key")
    config = BaselineConfig("groq", "openai/gpt-oss-20b", "manifest baseline", True)

    with pytest.raises(ConfigurationError, match="GROQ_API_KEY"):
        settings_for(config, base)


def test_only_the_manifest_provider_is_supported(tmp_path: Path) -> None:
    base = settings_for_dir(tmp_path)

    with pytest.raises(ConfigurationError, match="Unsupported"):
        settings_for(BaselineConfig("gemini", "x", "manifest baseline", True), base)


# --- model input ------------------------------------------------------------------------------


def test_the_model_sees_only_the_message_and_metadata_never_a_label(tmp_path: Path) -> None:
    prepared = prepare_run(make_eval_dir(tmp_path), REAL_KB)
    model = FakeTriageModel(payload=triage_payload("ACCOUNT"))
    agent = TriageAgent(model=model)

    for record in prepared.records:
        agent.triage(ticket_for(record, "run-1"))

    assert len(model.calls) == len(prepared.records)  # exactly one request per ticket
    for record, messages in zip(prepared.records, model.calls, strict=True):
        assert isinstance(messages[0], SystemMessage)
        assert messages[0].content == TRIAGE_SYSTEM_PROMPT  # the unchanged production prompt
        assert isinstance(messages[1], HumanMessage)
        assert messages[1].content == format_ticket(ticket_for(record, "run-1"))
        sent = " ".join(str(m.content) for m in messages[1:])
        assert record.message in sent
        for secret in (RATIONALE_TOKEN, record.slice.value, *record.expected_policy_ids):
            assert secret not in sent
        assert record.ticket_id not in sent


def test_real_ticket_inputs_carry_only_message_and_metadata() -> None:
    prepared = prepare_run(REAL_EVAL, REAL_KB)

    for record in prepared.records:
        ticket = ticket_for(record, "run-1")
        assert ticket.message == record.message
        assert ticket.customer_metadata == record.customer_metadata
        assert set(ticket.model_dump()) == {
            "ticket_id",
            "thread_id",
            "message",
            "customer_metadata",
            "created_at",
        }
        text = format_ticket(ticket)
        assert record.expected_category.value not in text or record.expected_category.value in (
            record.message + json.dumps(record.customer_metadata or {})
        )


# --- extraction and failure handling ----------------------------------------------------------


def run_mini(
    tmp_path: Path, agent: Any, **kwargs: Any
) -> tuple[list[Prediction], triage_eval.RunOutcome]:
    prepared = prepare_run(make_eval_dir(tmp_path), REAL_KB)
    outcome = run_triage_evaluation(
        prepared.records,
        agent,
        run_id="run-1",
        provider="groq",
        model="openai/gpt-oss-20b",
        delay_seconds=0,
        sleep=no_sleep,
        **kwargs,
    )
    return outcome.predictions, outcome


def test_category_flag_intent_confidence_and_latency_are_extracted(tmp_path: Path) -> None:
    script = {
        "EV-T-0001": result("NEWSLETTER", confidence=0.95),
        "EV-T-0002": result("ACCOUNT", flag=True, confidence=0.7),
        "EV-T-0003": result("REFUND"),
        "EV-T-0004": result("UNKNOWN", flag=True, confidence=0.3),
        "EV-T-0005": result("PAYMENT"),
        "EV-T-0006": result("ORDER"),
    }
    ticks = iter(range(0, 1000))

    predictions, outcome = run_mini(
        tmp_path, ScriptedAgent(script), clock=lambda: next(ticks) * 0.5
    )

    first, second = predictions[0], predictions[1]
    assert outcome.status == "complete" and all(p.status == COMPLETED for p in predictions)
    assert (first.predicted_category, first.predicted_requires_human_review) == (
        "NEWSLETTER",
        False,
    )
    assert (second.predicted_category, second.predicted_requires_human_review) == ("ACCOUNT", True)
    assert second.predicted_confidence == 0.7 and second.predicted_intent == "resolve_issue"
    assert first.latency_seconds == 0.5 and first.provider == "groq"
    assert first.model == "openai/gpt-oss-20b"


def test_unknown_is_always_flagged_for_review_by_the_production_agent(tmp_path: Path) -> None:
    model = FakeTriageModel(payload=triage_payload("UNKNOWN", requires_human_review=False))
    agent = TriageAgent(model=model)

    predictions, _ = run_mini(tmp_path, agent)

    assert all(p.predicted_category == "UNKNOWN" for p in predictions)
    assert all(p.predicted_requires_human_review is True for p in predictions)


def test_a_failed_ticket_is_recorded_not_dropped_and_the_secret_never_leaks(
    tmp_path: Path,
) -> None:
    class LeakyError(Exception):
        status_code = 503

    script = {
        "EV-T-0001": result("NEWSLETTER"),
        "EV-T-0002": ModelError("The LLM request failed (APIConnectionError)."),
        "EV-T-0003": LeakyError(f"boom {SECRET} the customer wrote: I returned the jacket"),
    }
    agent = ScriptedAgent(script, default=result("UNKNOWN", flag=True))

    predictions, outcome = run_mini(tmp_path, agent)

    assert len(predictions) == 6  # no ticket omitted
    failed = [p for p in predictions if p.status == FAILED_STATUS]
    assert [p.ticket_id for p in failed] == ["EV-T-0002", "EV-T-0003"]
    assert failed[0].error_type == "ModelError" and "APIConnectionError" in (failed[0].error or "")
    assert failed[1].error_type == "LeakyError" and "HTTP 503" in (failed[1].error or "")
    blob = json.dumps([p.__dict__ for p in predictions])
    assert SECRET not in blob and "jacket" not in blob
    assert all(p.predicted_category is None for p in failed)
    assert outcome.status == "complete"


def test_an_invalid_model_response_becomes_a_failed_prediction(tmp_path: Path) -> None:
    agent = TriageAgent(model=FakeTriageModel(payload={"category": "NOT_A_CATEGORY"}))

    predictions, outcome = run_mini(tmp_path, agent, max_consecutive_failures=100)

    assert all(p.status == FAILED_STATUS and p.error_type == "ModelError" for p in predictions)
    assert outcome.status == "complete"


def test_the_run_aborts_after_too_many_consecutive_failures_and_keeps_the_rest(
    tmp_path: Path,
) -> None:
    agent = ScriptedAgent({}, default=ModelError("The LLM request failed (APIError)."))

    predictions, outcome = run_mini(tmp_path, agent, max_consecutive_failures=3)

    assert outcome.status == "aborted" and "3 consecutive" in (outcome.stop_reason or "")
    assert [p.status for p in predictions] == [FAILED_STATUS] * 3 + [NOT_ATTEMPTED] * 3
    assert len(agent.seen) == 3  # no further requests after the abort


def test_an_interrupted_run_keeps_completed_work_and_marks_the_rest_not_attempted(
    tmp_path: Path,
) -> None:
    script = {
        "EV-T-0001": result("NEWSLETTER"),
        "EV-T-0002": result("ACCOUNT"),
        "EV-T-0003": "interrupt",
    }

    predictions, outcome = run_mini(tmp_path, ScriptedAgent(script))

    assert outcome.status == "interrupted"
    assert [p.status for p in predictions] == [COMPLETED, COMPLETED] + [NOT_ATTEMPTED] * 4
    assert [p.ticket_id for p in predictions] == [f"EV-T-{i:04d}" for i in range(1, 7)]


def test_a_success_resets_the_consecutive_failure_count(tmp_path: Path) -> None:
    fail = ModelError("The LLM request failed (APIError).")
    script = {
        "EV-T-0001": fail,
        "EV-T-0002": fail,
        "EV-T-0003": result("REFUND"),
        "EV-T-0004": fail,
        "EV-T-0005": fail,
        "EV-T-0006": result("ORDER"),
    }

    _, outcome = run_mini(tmp_path, ScriptedAgent(script), max_consecutive_failures=3)

    assert outcome.status == "complete"


def test_the_pause_between_requests_is_a_pause_not_a_retry(tmp_path: Path) -> None:
    prepared = prepare_run(make_eval_dir(tmp_path), REAL_KB)
    pauses: list[float] = []
    agent = ScriptedAgent({}, default=result("UNKNOWN", flag=True))

    run_triage_evaluation(
        prepared.records,
        agent,
        run_id="r",
        provider="groq",
        model="m",
        delay_seconds=1.5,
        sleep=pauses.append,
    )

    assert pauses == [1.5] * 5  # between tickets only
    assert len(agent.seen) == 6  # one call per ticket


# --- metrics ----------------------------------------------------------------------------------


def scored_predictions() -> tuple[list[Any], list[Prediction]]:
    records = load_triage_dataset_records()
    answers: list[tuple[str | None, bool | None]] = [
        ("NEWSLETTER", False),  # right
        ("ORDER", False),  # wrong (gold ACCOUNT)
        ("REFUND", False),  # right
        ("UNKNOWN", True),  # right (gold UNKNOWN)
        (None, None),  # failed
        ("UNKNOWN", True),  # wrong (gold ORDER) and a false UNKNOWN
    ]
    predictions = []
    for record, (category, flag) in zip(records, answers, strict=True):
        if category is None:
            predictions.append(
                Prediction(record.ticket_id, FAILED_STATUS, "groq", "m", error_type="ModelError")
            )
        else:
            predictions.append(
                Prediction(
                    record.ticket_id,
                    COMPLETED,
                    "groq",
                    "m",
                    predicted_category=category,
                    predicted_requires_human_review=flag,
                    predicted_intent="x",
                    predicted_confidence=0.8,
                    latency_seconds=1.0,
                )
            )
    return records, predictions


def load_triage_dataset_records() -> list[Any]:
    directory = Path(os.environ["MINI_EVAL_DIR"])
    return load_triage_dataset(
        directory / TEST_FILENAME,
        expected_split=Split.TEST,
        valid_policy_ids=policy_ids_from_knowledge_base(REAL_KB),
    )


@pytest.fixture
def mini_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = make_eval_dir(tmp_path)
    monkeypatch.setenv("MINI_EVAL_DIR", str(directory))
    return directory


def test_headline_accuracy_counts_failures_as_wrong_and_uses_the_wilson_interval(
    mini_dir: Path,
) -> None:
    records, predictions = scored_predictions()

    report = compute_report(records, predictions)

    head = report["headline_end_to_end"]
    low, high = wilson_interval(3, 6)
    assert (head["correct"], head["n"]) == (3, 6)
    assert head["accuracy"] == 0.5 and head["ci95"] == [round(low, 4), round(high, 4)]
    assert report["tickets"] == {
        "total": 6,
        "attempted": 6,
        "completed": 5,
        "failed": 1,
        "not_attempted": 0,
    }
    completed = report["completed_only"]
    assert (completed["correct"], completed["n"]) == (3, 5) and completed["accuracy"] == 0.6


def test_macro_and_per_class_scores_match_the_existing_metric_functions(mini_dir: Path) -> None:
    records, predictions = scored_predictions()
    gold = [r.expected_category.value for r in records]
    pred = [p.predicted_category for p in predictions]

    report = compute_report(records, predictions)

    expected = per_class_metrics(triage_eval.LABELS, gold, pred)
    assert report["headline_end_to_end"]["macro_f1"] == round(macro_f1(expected), 4)
    labels_with_support = [m for m in expected.values() if m.support]
    assert report["headline_end_to_end"]["macro_recall"] == round(
        sum(m.recall for m in labels_with_support) / len(labels_with_support), 4
    )
    assert report["per_class_end_to_end"]["NEWSLETTER"]["recall"] == 1.0
    assert report["per_class_end_to_end"]["ACCOUNT"]["recall"] == 0.0
    assert report["per_class_end_to_end"]["UNKNOWN"]["support"] == 1
    # classes without gold support are reported honestly with a support of 0
    assert report["per_class_end_to_end"]["DELIVERY"]["support"] == 0
    assert report["headline_end_to_end"]["labels_with_support"] == 6


def test_the_confusion_matrix_has_a_failed_column_and_every_row_sums_to_its_support(
    mini_dir: Path,
) -> None:
    records, predictions = scored_predictions()

    matrix = compute_report(records, predictions)["confusion_matrix_end_to_end"]

    assert matrix["matrix"]["ACCOUNT"]["ORDER"] == 1
    assert matrix["matrix"]["PAYMENT"]["__FAILED__"] == 1
    assert matrix["matrix"]["ORDER"]["UNKNOWN"] == 1
    assert sum(sum(row.values()) for row in matrix["matrix"].values()) == 6
    assert {"gold": "ORDER", "predicted": "UNKNOWN", "count": 1} in matrix["top_confusions"]


def test_review_flag_unknown_slice_and_confidence_reports(mini_dir: Path) -> None:
    records, predictions = scored_predictions()

    report = compute_report(records, predictions)

    flag = report["review_flag"]  # gold flags: only EV-T-0004 (UNKNOWN) is true
    assert report["review_flag"]["gold_positive"] == 1
    assert flag["confusion"]["true_positive"] == 1
    assert flag["confusion"]["false_positive"] == 1  # the ORDER ticket predicted UNKNOWN + flagged
    assert flag["confusion"]["no_prediction"] == 1
    assert flag["precision"] == 0.5 and flag["recall"] == 1.0
    unknown_report = report["unknown_handling"]
    assert unknown_report["unknown_recall"] == 1.0 and unknown_report["unknown_precision"] == 0.5
    assert unknown_report["false_unknown_count"] == 1
    assert unknown_report["false_unknown_denominator"] == 4  # completed non-UNKNOWN tickets
    assert unknown_report["false_unknown_rate"] == 0.25
    assert report["by_slice"]["confusable"] == {
        "n": 1,
        "correct": 0,
        "accuracy": 0.0,
        "ci95": report["by_slice"]["confusable"]["ci95"],
    }
    assert report["confidence"]["distribution"]["median"] == 0.8
    assert report["latency_seconds"]["completed"]["median"] == 1.0
    assert report["failures"]["failed_ticket_ids"] == ["EV-T-0005"]
    assert report["accuracy_vs_coverage"]["by_confidence_threshold"][0]["answered"] == 5


def test_no_completed_prediction_leaves_metrics_honestly_undefined(mini_dir: Path) -> None:
    records = load_triage_dataset_records()
    predictions = [Prediction(r.ticket_id, NOT_ATTEMPTED, "groq", "m") for r in records]

    report = compute_report(records, predictions)

    assert report["headline_end_to_end"]["accuracy"] == 0.0
    assert report["completed_only"] is None
    assert report["unknown_handling"]["false_unknown_rate"] is None
    assert report["confidence"]["distribution"] is None
    assert report["latency_seconds"]["completed"] is None


def test_predictions_must_match_the_records_one_to_one(mini_dir: Path) -> None:
    records, predictions = scored_predictions()

    with pytest.raises(EvaluationError):
        compute_report(records, predictions[:-1])
    with pytest.raises(EvaluationError):
        compute_report(records, [*predictions[1:], predictions[0]])


# --- execution, persistence, safety -----------------------------------------------------------


def test_a_full_offline_run_saves_metadata_predictions_and_reports(tmp_path: Path) -> None:
    directory = make_eval_dir(tmp_path)
    plan = plan_evaluation(settings_for_dir(directory), model_override=None)
    script = {
        "EV-T-0001": result("NEWSLETTER"),
        "EV-T-0002": result("ACCOUNT"),
        "EV-T-0003": ModelError("The LLM request failed (APIError)."),
    }
    agent = ScriptedAgent(script, default=result("UNKNOWN", flag=True))

    run_dir, metadata, report = execute_evaluation(
        plan, agent, delay_seconds=0, sleep=no_sleep, run_id="20261220T000000Z-test0001"
    )

    assert run_dir.name == "triage_baseline_20261220T000000Z-test0001"
    assert run_dir.parent == directory / "results"
    lines = (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    assert [r["ticket_id"] for r in rows] == [f"EV-T-{i:04d}" for i in range(1, 7)]
    assert set(rows[0]) == {
        "ticket_id",
        "status",
        "provider",
        "model",
        "predicted_category",
        "predicted_requires_human_review",
        "predicted_intent",
        "predicted_confidence",
        "latency_seconds",
        "error_type",
        "error",
    }
    saved_meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert saved_meta == json.loads(json.dumps(metadata))
    assert saved_meta["label"] == PRELIMINARY_LABEL
    assert saved_meta["dataset"]["test_sha256"] == dataset_sha256(directory / TEST_FILENAME)
    assert saved_meta["dataset"]["manifest_sha256"] == dataset_sha256(directory / MANIFEST_FILENAME)
    assert saved_meta["dataset"]["human_validated"] is False
    assert saved_meta["dataset"]["manifest_frozen"] is False
    assert saved_meta["model"]["provider"] == "groq"
    assert saved_meta["model"]["model"] == "openai/gpt-oss-20b"  # not the settings' other model
    assert saved_meta["model"]["is_manifest_baseline"] is True
    assert saved_meta["generation_settings"]["temperature"] == 0.0
    assert saved_meta["generation_settings"]["own_retries"] == 0
    assert saved_meta["generation_settings"]["agents_run"] == ["triage"]
    assert saved_meta["tickets"] == {
        "total": 6,
        "attempted": 6,
        "completed": 5,
        "failed": 1,
        "not_attempted": 0,
    }
    assert saved_meta["evaluation_status"] == "complete"
    assert json.loads((run_dir / "metrics_report.json").read_text(encoding="utf-8")) == json.loads(
        json.dumps(report)
    )
    markdown = (run_dir / "report.md").read_text(encoding="utf-8")
    assert PRELIMINARY_LABEL in markdown and "NOT HUMAN-VALIDATED" in markdown


def test_saved_files_hold_no_ticket_text_and_no_secret(tmp_path: Path) -> None:
    directory = make_eval_dir(tmp_path)
    plan = plan_evaluation(settings_for_dir(directory))
    agent = ScriptedAgent(
        {"EV-T-0002": RuntimeError(f"leak {SECRET}")}, default=result("UNKNOWN", flag=True)
    )

    run_dir, _, _ = execute_evaluation(plan, agent, delay_seconds=0, sleep=no_sleep)

    combined = " ".join(p.read_text(encoding="utf-8") for p in run_dir.iterdir())
    for record in mini_records():
        assert record["message"] not in combined
    assert SECRET not in combined and "GROQ_API_KEY" not in combined


def test_source_datasets_and_manifest_are_never_modified(tmp_path: Path) -> None:
    directory = make_eval_dir(tmp_path)
    names = (TEST_FILENAME, DEV_FILENAME, MANIFEST_FILENAME)
    before = {n: (directory / n).read_bytes() for n in names}
    plan = plan_evaluation(settings_for_dir(directory))

    execute_evaluation(
        plan,
        ScriptedAgent({}, default=result("UNKNOWN", flag=True)),
        delay_seconds=0,
        sleep=no_sleep,
    )

    assert {n: (directory / n).read_bytes() for n in names} == before


def test_a_run_directory_is_never_reused(tmp_path: Path) -> None:
    create_run_dir(tmp_path, "same-id")

    with pytest.raises(PersistenceError):
        create_run_dir(tmp_path, "same-id")


def test_an_interrupted_run_is_saved_with_its_status_and_partial_results(tmp_path: Path) -> None:
    directory = make_eval_dir(tmp_path)
    plan = plan_evaluation(settings_for_dir(directory))
    agent = ScriptedAgent({"EV-T-0003": "interrupt"}, default=result("UNKNOWN", flag=True))

    run_dir, metadata, report = execute_evaluation(plan, agent, delay_seconds=0, sleep=no_sleep)

    assert metadata["evaluation_status"] == "interrupted"
    assert report["tickets"]["completed"] == 2 and report["tickets"]["not_attempted"] == 4
    assert report["headline_end_to_end"]["n"] == 6  # not-attempted tickets still count as wrong
    statuses = [
        json.loads(line)["status"]
        for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert statuses.count(NOT_ATTEMPTED) == 4


def test_a_limited_run_is_marked_partial(tmp_path: Path) -> None:
    directory = make_eval_dir(tmp_path)
    plan = plan_evaluation(settings_for_dir(directory), limit=2)

    _, metadata, report = execute_evaluation(
        plan,
        ScriptedAgent({}, default=result("UNKNOWN", flag=True)),
        delay_seconds=0,
        sleep=no_sleep,
    )

    assert metadata["evaluation_status"] == "partial_limit"
    assert report["tickets"]["total"] == 2


def test_an_out_of_range_limit_is_refused(tmp_path: Path) -> None:
    directory = make_eval_dir(tmp_path)

    with pytest.raises(EvaluationError, match="--limit"):
        plan_evaluation(settings_for_dir(directory), limit=7)


def test_the_runner_imports_no_other_agent_graph_or_retrieval_code() -> None:
    source = Path(triage_eval.__file__).read_text(encoding="utf-8")
    imported = {
        node.module
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.ImportFrom) and node.module
    }
    forbidden = (
        "customer_support.agents.retrieval",
        "customer_support.agents.drafting",
        "customer_support.agents.verification",
        "customer_support.graph",
        "customer_support.knowledge",
        "customer_support.tools",
    )

    assert not [m for m in imported if m.startswith(forbidden)]
    assert "customer_support.agents.triage" not in imported  # the agent is injected, not built here


def test_only_the_triage_prompt_is_sent_and_no_drafting_or_verification_runs(
    tmp_path: Path,
) -> None:
    model = FakeTriageModel(payload=triage_payload("NEWSLETTER"))
    predictions, _ = run_mini(tmp_path, TriageAgent(model=model))

    assert len(model.calls) == 6 and model.draft_calls == [] and model.verify_calls == []
    assert [p.status for p in predictions] == [COMPLETED] * 6


def test_the_real_200_ticket_dataset_flows_through_the_runner_and_scorer() -> None:
    prepared = prepare_run(REAL_EVAL, REAL_KB)
    agent = ScriptedAgent({}, default=result("UNKNOWN", flag=True))

    outcome = run_triage_evaluation(
        prepared.records, agent, run_id="r", provider="groq", model="m", delay_seconds=0
    )
    report = compute_report(prepared.records, outcome.predictions)

    assert len(agent.seen) == 200 and outcome.status == "complete"
    assert report["tickets"]["completed"] == 200
    assert report["unknown_handling"]["unknown_recall"] == 1.0
    assert report["review_flag"]["recall"] == 1.0
    assert report["headline_end_to_end"]["correct"] == 29  # only the 29 gold UNKNOWN tickets


# --- command line -----------------------------------------------------------------------------

runner = CliRunner()


def cli_env(monkeypatch: pytest.MonkeyPatch, directory: Path | None, key: bool = True) -> None:
    if directory is not None:
        monkeypatch.setenv("EVALUATION_DIR", str(directory))
    if key:
        monkeypatch.setenv("GROQ_API_KEY", SECRET)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_MODEL", "some-other-model")


def forbid_live_agent(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    created: list[str] = []

    class Boom:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            created.append("created")
            raise AssertionError("a live agent must not be created")

    monkeypatch.setattr("customer_support.agents.triage.TriageAgent", Boom)
    return created


def test_without_confirmation_no_request_is_sent_and_the_plan_is_shown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli_env(monkeypatch, None)
    created = forbid_live_agent(monkeypatch)
    before = sorted(p.name for p in (REAL_EVAL / "results").iterdir())

    outcome = runner.invoke(cli.app, ["eval", "triage"])

    assert outcome.exit_code == 1 and created == []
    assert "No request was sent" in outcome.output and "--confirm-api-call" in outcome.output
    assert "openai/gpt-oss-20b" in outcome.output and "200 of 200" in outcome.output
    assert "HUMAN-VALIDATED" in outcome.output
    assert SECRET not in outcome.output
    assert sorted(p.name for p in (REAL_EVAL / "results").iterdir()) == before


def test_dry_run_validates_and_sends_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    cli_env(monkeypatch, None)
    created = forbid_live_agent(monkeypatch)
    before = sorted(p.name for p in (REAL_EVAL / "results").iterdir())

    outcome = runner.invoke(cli.app, ["eval", "triage", "--dry-run"])

    assert outcome.exit_code == 0 and created == []
    assert "Dry run" in outcome.output and "No request was sent" in outcome.output
    assert sorted(p.name for p in (REAL_EVAL / "results").iterdir()) == before


def test_dry_run_reports_a_missing_key_without_failing_the_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli_env(monkeypatch, None, key=False)
    forbid_live_agent(monkeypatch)

    outcome = runner.invoke(cli.app, ["eval", "triage", "--dry-run"])

    assert outcome.exit_code == 1 and "NOT SET" in outcome.output


def test_a_confirmed_run_uses_the_baseline_model_and_saves_results(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    directory = make_eval_dir(tmp_path)
    cli_env(monkeypatch, directory)
    built: list[Settings] = []

    class FakeAgent:
        def __init__(self, model: Any = None, settings: Settings | None = None) -> None:
            assert settings is not None
            built.append(settings)

        def triage(self, ticket: TicketInput) -> TriageResult:
            return result("UNKNOWN", flag=True)

    monkeypatch.setattr("customer_support.agents.triage.TriageAgent", FakeAgent)

    outcome = runner.invoke(
        cli.app, ["eval", "triage", "--confirm-api-call", "--delay-seconds", "0"]
    )

    assert outcome.exit_code == 0, outcome.output
    assert built[0].active_model == "openai/gpt-oss-20b"  # the manifest baseline, not the env
    assert "[6/6]" in outcome.output and "Results saved to" in outcome.output
    assert SECRET not in outcome.output
    assert len(list((directory / "results").glob("triage_baseline_*"))) == 1


def test_a_confirmed_run_without_a_key_fails_before_any_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    directory = make_eval_dir(tmp_path)
    cli_env(monkeypatch, directory, key=False)
    created = forbid_live_agent(monkeypatch)

    outcome = runner.invoke(cli.app, ["eval", "triage", "--confirm-api-call"])

    assert outcome.exit_code == 1 and created == []
    assert "GROQ_API_KEY" in outcome.output
    assert not (directory / "results").exists()


def test_triage_category_labels_match_the_enum() -> None:
    assert tuple(c.value for c in TriageCategory) == triage_eval.LABELS
