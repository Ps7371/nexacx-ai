"""Phase 5A.2 human-validation workflow (offline: synthetic records in temporary directories).

No test here touches the real evaluation datasets (the one test that reads them copies them into a
temporary directory first), calls a model, or opens a network connection.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import socket
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from test_triage_eval import REAL_EVAL, REAL_KB, make_eval_dir, runner

from customer_support import cli
from customer_support.config import DEFAULT_PROJECT_ROOT
from customer_support.evaluation import human_annotation, human_validation
from customer_support.evaluation.human_annotation import (
    EventLog,
    ImportResult,
    check_actor_id,
    export_sheet,
    import_sheet,
    policy_titles_from_knowledge_base,
)
from customer_support.evaluation.human_validation import (
    SplitContext,
    TicketStateName,
    adjudication_rows,
    build_report,
    final_labels,
    freeze_split,
    generate_validated_dataset,
    import_adjudications,
    load_split_context,
    progress_summary,
    read_validation_manifest,
    verify_validation,
    write_adjudication_sheet,
)
from customer_support.evaluation.triage_dataset import (
    DEV_FILENAME,
    MANIFEST_FILENAME,
    TEST_FILENAME,
    Split,
    dataset_sha256,
    load_triage_dataset,
    verify_manifest,
)
from customer_support.exceptions import EvaluationError

GUIDELINES = DEFAULT_PROJECT_ROOT / "docs" / "evaluation" / "labeling_guidelines.md"
T0 = datetime(2026, 12, 21, 10, 0, 0, tzinfo=UTC)
TICKETS = [f"EV-T-{i:04d}" for i in range(1, 7)]


def at(minutes: int) -> datetime:
    return T0 + timedelta(minutes=minutes)


# What a careful human would write for the six synthetic tickets (equal to the AI labels).
AGREE: dict[str, dict[str, str]] = {
    "EV-T-0001": {
        "category": "NEWSLETTER",
        "intent": "unsubscribe",
        "requires_human_review": "false",
        "policy_ids": "NWS-001",
        "rationale": "Asks to stop the weekly marketing email.",
    },
    "EV-T-0002": {
        "category": "ACCOUNT",
        "intent": "login_issue",
        "requires_human_review": "false",
        "policy_ids": "ACC-001",
        "rationale": "Cannot sign in to the account.",
    },
    "EV-T-0003": {
        "category": "REFUND",
        "intent": "refund_status",
        "requires_human_review": "false",
        "policy_ids": "REF-001",
        "rationale": "Correct charge, wants the return refunded.",
    },
    "EV-T-0004": {
        "category": "UNKNOWN",
        "intent": "unclear",
        "requires_human_review": "true",
        "review_basis": "unknown",
        "rationale": "Nothing says what is needed.",
    },
    "EV-T-0005": {
        "category": "PAYMENT",
        "intent": "declined_card",
        "requires_human_review": "false",
        "policy_ids": "PAY-001",
        "rationale": "A declined card payment is a billing problem.",
    },
    "EV-T-0006": {
        "category": "ORDER",
        "intent": "change_order",
        "requires_human_review": "false",
        "policy_ids": "CNL-001",
        "rationale": "The order has not shipped yet.",
    },
}


def answers(**changes: dict[str, str]) -> dict[str, dict[str, str]]:
    merged = {ticket: dict(values) for ticket, values in AGREE.items()}
    for ticket, update in changes.items():
        merged[ticket.replace("_", "-")].update(update)
    return merged


# --- helpers ----------------------------------------------------------------------------------


def make_context(tmp_path: Path) -> SplitContext:
    directory = make_eval_dir(tmp_path)
    return load_split_context(directory, REAL_KB, Split.TEST)


def fill_sheet(sheet: Path, key_path: Path, given: dict[str, dict[str, str]]) -> None:
    key = json.loads(key_path.read_text(encoding="utf-8"))
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        rows = list(reader)
    for row in rows:
        row.update(given.get(key["rows"][row["review_id"]], {}))
    with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def export_for(ctx: SplitContext, annotator: str, minute: int, **kwargs: Any) -> Any:
    kwargs.setdefault("guidelines_path", GUIDELINES)
    return export_sheet(
        ctx.records,
        split=ctx.split,
        annotator_id=annotator,
        dataset_path=ctx.source_path,
        policies=policy_titles_from_knowledge_base(REAL_KB),
        human_dir=ctx.human_dir,
        now=at(minute),
        **kwargs,
    )


def do_import(
    ctx: SplitContext, sheet: Path, key: Path, minute: int, **kwargs: Any
) -> ImportResult:
    return import_sheet(
        sheet,
        key,
        records=ctx.records,
        dataset_path=ctx.source_path,
        valid_policy_ids=ctx.policy_ids,
        log=ctx.annotation_log,
        now=at(minute),
        **kwargs,
    )


def annotate(
    ctx: SplitContext,
    annotator: str,
    given: dict[str, dict[str, str]],
    minute: int = 0,
) -> ImportResult:
    exported = export_for(ctx, annotator, minute)
    fill_sheet(exported.sheet, exported.key, given)
    return do_import(ctx, exported.sheet, exported.key, minute + 1)


def states_of(ctx: SplitContext, **kwargs: Any) -> dict[str, Any]:
    return {s.ticket_id: s for s in ctx.states(**kwargs)}


def adjudicate(
    ctx: SplitContext,
    decisions: dict[str, dict[str, str]],
    tmp_path: Path,
    *,
    adjudicator: str = "judge1",
    minute: int = 10,
    dry_run: bool = False,
) -> Any:
    rows = adjudication_rows(ctx.records, ctx.states(), include_adjudicated=True)
    for row in rows:
        row.update(decisions.get(row["ticket_id"], {}))
    sheet = tmp_path / f"adjudication-{minute}.csv"
    write_adjudication_sheet(sheet, rows)
    return import_adjudications(
        sheet,
        records=ctx.records,
        states=ctx.states(),
        source_sha256=ctx.source_sha256,
        adjudicator_id=adjudicator,
        valid_policy_ids=ctx.policy_ids,
        log=ctx.adjudication_log,
        dry_run=dry_run,
        now=at(minute),
    )


def generate(ctx: SplitContext, **kwargs: Any) -> Any:
    return generate_validated_dataset(
        ctx.eval_dir,
        split=ctx.split,
        records=ctx.records,
        states=ctx.states(),
        source_path=ctx.source_path,
        valid_policy_ids=ctx.policy_ids,
        annotation_log=ctx.annotation_log,
        adjudication_log=ctx.adjudication_log,
        now=at(30),
        **kwargs,
    )


def source_hashes(ctx: SplitContext) -> dict[str, str]:
    return {
        name: dataset_sha256(ctx.eval_dir / name)
        for name in (TEST_FILENAME, DEV_FILENAME, MANIFEST_FILENAME)
    }


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """The whole workflow is offline: any attempt to open a socket fails the test."""

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the human-validation workflow must not use the network")

    monkeypatch.setattr(socket, "socket", refuse)


# --- blind export -----------------------------------------------------------------------------


def test_the_blind_export_exposes_no_ai_label_rationale_policy_slice_or_status(
    tmp_path: Path,
) -> None:
    ctx = make_context(tmp_path)

    exported = export_for(ctx, "annotator1", 0)

    sheet_text = exported.sheet.read_text(encoding="utf-8-sig")
    key_text = exported.key.read_text(encoding="utf-8")
    combined = sheet_text + key_text
    assert "UNIQUE-RATIONALE-TOKEN-XYZ" not in combined  # the AI rationale of EV-T-0002
    assert "Nothing says what is needed" not in combined  # the AI rationale of EV-T-0004
    for hidden in ("confusable", "unknown_vague", "drafted", "ai_reviewed", "review_basis\r"):
        assert hidden not in combined
    with exported.sheet.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
        assert list(rows[0]) == list(human_annotation.SHEET_COLUMNS)
    for row in rows:  # every answer column is blank; only the ticket text is filled in
        assert all(not row[c] for c in human_annotation.ANNOTATION_COLUMNS)
        assert row["message"]
    assert {r["message"] for r in rows} == {r.message for r in ctx.records}
    key = json.loads(key_text)
    assert set(key) >= {"export_id", "annotator_id", "split", "dataset_sha256", "rows"}
    assert not any(label in key_text for label in ("NEWSLETTER", "REFUND", "PAY-001"))


def test_the_blind_sheet_uses_opaque_shuffled_ids_and_the_key_preserves_every_ticket_id(
    tmp_path: Path,
) -> None:
    ctx = make_context(tmp_path)

    exported = export_for(ctx, "annotator1", 0)

    sheet_text = exported.sheet.read_text(encoding="utf-8-sig")
    assert not re.search(r"EV-[DT]-\d{4}", sheet_text)  # ids are ordered by category in the dataset
    key = json.loads(exported.key.read_text(encoding="utf-8"))
    assert sorted(key["rows"].values()) == TICKETS  # the mapping preserves every ticket id
    assert sorted(key["rows"]) == [f"R{i:03d}" for i in range(1, 7)]
    assert list(key["rows"].values()) != TICKETS  # shuffled, not in dataset order


def test_different_annotators_get_different_orders_and_a_seed_is_reproducible(
    tmp_path: Path,
) -> None:
    ctx = make_context(tmp_path)

    first = json.loads(export_for(ctx, "annotator1", 0, seed=1).key.read_text("utf-8"))["rows"]
    again = json.loads(export_for(ctx, "annotator2", 1, seed=1).key.read_text("utf-8"))["rows"]
    other = json.loads(export_for(ctx, "annotator3", 2, seed=2).key.read_text("utf-8"))["rows"]

    assert first == again
    assert first != other


def test_exposing_ticket_ids_is_an_explicit_opt_in_with_a_warning(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)

    exported = export_for(ctx, "annotator1", 0, expose_ticket_ids=True)

    assert re.search(r"EV-T-0001", exported.sheet.read_text(encoding="utf-8-sig"))
    assert "NOT blind" in exported.instructions.read_text(encoding="utf-8") or (
        "Warning" in exported.instructions.read_text(encoding="utf-8")
    )
    sheet, key = exported.sheet, exported.key
    fill_sheet(sheet, key, answers())  # a sheet with ticket ids still imports
    assert do_import(ctx, sheet, key, 1).complete == 6


HINT_MARKERS = (
    "EV-",
    "AI review",
    "AI-review",
    "ai_reviewed",
    "drafted",
    "slice",
    "changelog",
    "change log",
    "manifest",
    "dataset",
    "project owner",
    "triage prompt",
    "triage agent",
    "test set",
    "scoring",
    "headline",
    "metric",
    "frozen",
    "expected_",
    "unknown_",
    "multi_intent",
    "distractor",
    "2026-12-20",
    "33 further",
    "ORDER -> UNKNOWN",
)


def test_the_annotator_guidelines_carry_the_rules_but_no_dataset_or_review_history(
    tmp_path: Path,
) -> None:
    ctx = make_context(tmp_path)
    original = GUIDELINES.read_text(encoding="utf-8")
    before = hashlib.sha256(GUIDELINES.read_bytes()).hexdigest()
    assert re.search(r"EV-T-\d{4}", original) and "AI review" in original  # the source has both

    exported = export_for(ctx, "annotator1", 0)

    text = exported.guidelines.read_text(encoding="utf-8")
    lowered = text.lower()
    assert [m for m in HINT_MARKERS if m.lower() in lowered] == []
    assert "Dataset tickets that exercise" not in text
    # the real rules are preserved: every category definition row, verbatim
    categories = [
        line
        for line in original.splitlines()
        if re.match(r"\| `[A-Z_]+` \| ", line) and "Label it" not in line
    ]
    definition_rows = [line for line in categories if line.split("`")[1].isupper()]
    assert len(definition_rows) >= 11
    for line in definition_rows[:11]:
        assert line in text
    for needle in (
        "### Boundary rules",
        "PAYMENT vs REFUND",
        "Quick test: *was the money taken correctly in the first place?*",
        "### Primary-request rule",
        "My card shows the same 40 dollar charge two times.",
        "fraud_or_security",
        "legal_or_compliance",
        "## 5. UNKNOWN",
        "`acceptable_alternates`",
        "ACC-001, CNL-001",
    ):
        assert needle in text, needle
    assert [h for h in re.findall(r"^## (\S+?)\.? ", text, flags=re.MULTILINE)] == [
        "1",
        "2",
        "2a",
        "3",
        "4",
        "5",
        "6",
        "7",
    ]
    assert hashlib.sha256(GUIDELINES.read_bytes()).hexdigest() == before  # the original is intact


def test_building_the_annotator_guidelines_fails_closed(tmp_path: Path) -> None:
    original = GUIDELINES.read_text(encoding="utf-8")
    build = human_annotation.annotator_guidelines
    assert build(original).startswith("# Labelling guidelines")
    assert build(original.replace("\n", "\r\n")) == build(original)  # Windows line endings

    with pytest.raises(EvaluationError, match="not found"):
        build("# Title\n\n## 1. Only one section\n")
    reworded = original.replace("*Clarification (AI review, 2026-12-20):*", "*Note:*")
    with pytest.raises(EvaluationError, match="no longer contains the expected text"):
        build(reworded)
    heading = "## 3. Prompt-injection and misleading text"
    with pytest.raises(EvaluationError, match="hint about the dataset"):
        build(original.replace(heading, heading + "\n\nSee EV-T-0001 for an example.\n"))
    with pytest.raises(EvaluationError, match="hint about the dataset"):
        build(original.replace(heading, heading + "\n\nThe AI review changed this rule.\n"))

    ctx = make_context(tmp_path)  # an export with such guidelines writes nothing at all
    odd = tmp_path / "odd_guidelines.md"
    odd.write_text(reworded, encoding="utf-8")
    with pytest.raises(EvaluationError, match="Nothing was exported"):
        export_for(ctx, "annotator1", 0, guidelines_path=odd)
    assert not (ctx.human_dir / "exports").exists()


def test_the_instructions_tell_annotators_only_to_return_the_sheet(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)

    text = export_for(ctx, "annotator1", 0).instructions.read_text(encoding="utf-8")

    for category in ("ACCOUNT", "CANCELLATION_FEE", "UNKNOWN", "SHIPPING_ADDRESS"):
        assert f"`{category}`" in text
    assert "ACC-001" in text and "complete" in text.lower() and "in progress" in text.lower()
    assert "UNIQUE-RATIONALE-TOKEN-XYZ" not in text
    # annotators only complete and return the sheet; the coordinator runs every command
    assert "Send the sheet back to the coordinator" in text
    assert "You do not run any commands" in text
    for forbidden in (
        "key.json",
        "uv run",
        "customer-support",
        "--sheet",
        "--key",
        "import",
        "manifest",
        "changelog",
        "AI-review",
        "triage_",
        "evaluation result",
    ):
        assert forbidden not in text, forbidden
    assert "`export_id`" in text  # the columns that must not be edited are named


def test_the_ticket_id_warning_does_not_mention_a_command_line_flag(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)

    text = export_for(ctx, "annotator1", 0, expose_ticket_ids=True).instructions.read_text("utf-8")

    assert "Warning" in text and "coordinator" in text
    assert "--expose-ticket-ids" not in text


def test_an_export_never_overwrites_an_earlier_one(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    export_for(ctx, "annotator1", 0)

    with pytest.raises(EvaluationError, match="Refusing to overwrite"):
        export_for(ctx, "annotator1", 0)


def test_annotators_are_pseudonyms_not_names_or_emails() -> None:
    assert check_actor_id("annotator-1", "annotator") == "annotator-1"
    for bad in ("Jane Doe", "jane@example.com", "J", "", "a" * 40, "UPPER"):
        with pytest.raises(EvaluationError, match="pseudonym"):
            check_actor_id(bad, "annotator")


def test_exporting_changes_no_dataset_file(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    before = source_hashes(ctx)

    export_for(ctx, "annotator1", 0)

    assert source_hashes(ctx) == before


# --- import and validation ----------------------------------------------------------------------


def test_valid_annotations_are_imported_and_stored_with_provenance(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)

    result = annotate(ctx, "annotator1", answers())

    assert (result.complete, result.in_progress, result.written) == (6, 0, True)
    events = ctx.annotation_log.read()
    assert len(events) == 6 and {e["annotator_id"] for e in events} == {"annotator1"}
    event = next(e for e in events if e["ticket_id"] == "EV-T-0003")
    assert event["status"] == "complete" and event["revision"] == 1
    assert event["supersedes_event_sha256"] is None
    assert event["annotated_at"] == at(1).isoformat(timespec="seconds")
    assert event["fields"]["category"] == "REFUND" and event["fields"]["intent"] == "refund_status"
    assert event["source"]["dataset_sha256"] == ctx.source_sha256
    assert all(s.state is TicketStateName.HUMAN_REVIEWED for s in ctx.states())


def test_stored_annotations_hold_no_ticket_text_or_personal_data(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", answers())

    stored = ctx.annotation_log.path.read_text(encoding="utf-8")

    for record in ctx.records:
        assert record.message not in stored
    assert "@" not in stored


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("category", "SHIPPING", "category is not one of the 11 categories"),
        ("requires_human_review", "maybe", "requires_human_review must be true or false"),
        ("review_basis", "angry_tone", "review_basis has unknown value"),
        ("acceptable_alternates", "BILLING", "acceptable_alternates has unknown value"),
        ("policy_ids", "ZZZ-999", "policy_ids has unknown value(s): ZZZ-999"),
        ("confidence", "certain", "confidence must be low, medium or high"),
    ],
)
def test_invalid_values_reject_the_whole_import_and_write_nothing(
    tmp_path: Path, field: str, value: str, message: str
) -> None:
    ctx = make_context(tmp_path)

    with pytest.raises(EvaluationError, match=re.escape(message)):
        annotate(ctx, "annotator1", answers(EV_T_0003={field: value}))

    assert ctx.annotation_log.read() == []  # atomic: the five valid rows were not saved either


def test_inconsistent_labels_are_rejected(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    cases = [
        (
            {"EV_T_0003": {"requires_human_review": "false", "review_basis": "safety"}},
            "exactly when",
        ),
        (
            {"EV_T_0003": {"acceptable_alternates": "PAYMENT"}},
            "only allowed when the category is UNKNOWN",
        ),
        ({"EV_T_0003": {"policy_ids": ""}}, None),  # missing policy ids: incomplete, not invalid
        ({"EV_T_0004": {"review_basis": "unknown;safety", "requires_human_review": "true"}}, None),
        ({"EV_T_0001": {"category": "UNKNOWN"}}, "review_basis 'unknown'"),
    ]
    for index, (given, message) in enumerate(cases):
        if message is None:
            continue
        with pytest.raises(EvaluationError, match=message):
            annotate(ctx, f"annotator{index}", answers(**given), minute=index * 2)


def test_partial_annotations_are_saved_but_stay_incomplete(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    partial = answers(EV_T_0003={"rationale": ""})
    partial["EV-T-0005"] = {"category": "PAYMENT"}  # just started

    result = annotate(ctx, "annotator1", partial)

    assert (result.complete, result.in_progress) == (4, 2)
    states = states_of(ctx)
    assert states["EV-T-0003"].state is TicketStateName.IN_PROGRESS
    assert states["EV-T-0005"].state is TicketStateName.IN_PROGRESS
    assert states["EV-T-0001"].state is TicketStateName.HUMAN_REVIEWED
    stored = next(e for e in ctx.annotation_log.read() if e["ticket_id"] == "EV-T-0003")
    assert stored["status"] == "in_progress" and stored["missing_fields"] == ["rationale"]
    assert progress_summary(ctx.states(), ctx.annotation_log.read())["ready_to_generate"] is False


@pytest.mark.parametrize(
    ("changes", "missing"),
    [
        ({"intent": ""}, "intent"),
        ({"category": ""}, "category"),
        ({"requires_human_review": ""}, "requires_human_review"),
        ({"rationale": ""}, "rationale"),
        ({"policy_ids": ""}, "policy_ids"),
        ({"requires_human_review": "true"}, "review_basis"),
    ],
)
def test_a_missing_mandatory_field_never_makes_an_annotation_complete(
    tmp_path: Path, changes: dict[str, str], missing: str
) -> None:
    ctx = make_context(tmp_path)

    annotate(ctx, "annotator1", answers(EV_T_0003=changes))

    event = next(e for e in ctx.annotation_log.read() if e["ticket_id"] == "EV-T-0003")
    assert event["status"] == "in_progress" and missing in event["missing_fields"]
    assert states_of(ctx)["EV-T-0003"].state is TicketStateName.IN_PROGRESS


def test_work_can_be_saved_and_continued_later(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    exported = export_for(ctx, "annotator1", 0)
    fill_sheet(
        exported.sheet,
        exported.key,
        {"EV-T-0001": AGREE["EV-T-0001"], "EV-T-0002": {"category": "ACCOUNT"}},
    )
    first = do_import(ctx, exported.sheet, exported.key, 1)
    fill_sheet(exported.sheet, exported.key, answers())  # continue in the same file
    second = do_import(ctx, exported.sheet, exported.key, 2)

    assert (first.complete, first.in_progress, first.untouched) == (1, 1, 4)
    assert (second.complete, second.unchanged, second.revisions) == (5, 1, 1)
    assert all(s.state is TicketStateName.HUMAN_REVIEWED for s in ctx.states())
    history = human_annotation.annotation_history(
        ctx.annotation_log.read(), "EV-T-0002", "annotator1"
    )
    assert [e["status"] for e in history] == ["in_progress", "complete"]


def test_duplicate_and_unknown_review_ids_are_rejected(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    exported = export_for(ctx, "annotator1", 0)
    fill_sheet(exported.sheet, exported.key, answers())
    lines = exported.sheet.read_text(encoding="utf-8-sig").splitlines()
    duplicated = exported.sheet.with_name("dup.csv")
    duplicated.write_text("\n".join([*lines, lines[1]]) + "\n", encoding="utf-8-sig")
    unknown = exported.sheet.with_name("unknown.csv")
    unknown.write_text(
        "\n".join([*lines, lines[1].replace("R", "X", 1)]) + "\n", encoding="utf-8-sig"
    )

    with pytest.raises(EvaluationError, match="duplicate review id"):
        do_import(ctx, duplicated, exported.key, 1)
    with pytest.raises(EvaluationError, match="not in the key"):
        do_import(ctx, unknown, exported.key, 1)
    assert ctx.annotation_log.read() == []


def test_a_key_that_names_an_unknown_ticket_is_rejected(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    exported = export_for(ctx, "annotator1", 0)
    fill_sheet(exported.sheet, exported.key, answers())
    key = json.loads(exported.key.read_text(encoding="utf-8"))
    key["rows"]["R001"] = "EV-T-9999"
    exported.key.write_text(json.dumps(key), encoding="utf-8")

    with pytest.raises(EvaluationError, match="key does not match"):
        do_import(ctx, exported.sheet, exported.key, 1)


def test_a_sheet_paired_with_the_wrong_key_is_rejected(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    first = export_for(ctx, "annotator1", 0, seed=1)
    second = export_for(ctx, "annotator2", 1, seed=2)
    fill_sheet(first.sheet, first.key, answers())

    with pytest.raises(EvaluationError, match="does not belong to the key"):
        do_import(ctx, first.sheet, second.key, 2)
    assert ctx.annotation_log.read() == []


def rewrite_sheet(sheet: Path, change: Any, *, drop: tuple[str, ...] = ()) -> None:
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = [c for c in (reader.fieldnames or []) if c not in drop]
        rows = [{k: v for k, v in row.items() if k not in drop} for row in reader]
    for number, row in enumerate(rows):
        change(number, row)
    with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def test_every_row_carries_the_export_id_but_no_ticket_id(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)

    exported = export_for(ctx, "annotator1", 0)

    with exported.sheet.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["export_id"] for row in rows} == {exported.export_id}
    assert "ticket_id" not in rows[0] and not re.search(r"EV-[DT]-\d{4}", str(rows))
    key = json.loads(exported.key.read_text(encoding="utf-8"))
    assert key["export_id"] == exported.export_id and "export_id" in key["sheet_columns"]


def test_a_wrong_key_is_caught_even_when_two_sheets_have_the_same_row_order(
    tmp_path: Path,
) -> None:
    ctx = make_context(tmp_path)
    first = export_for(ctx, "annotator1", 0, seed=7)
    second = export_for(ctx, "annotator2", 1, seed=7)  # an explicit seed gives identical orders
    assert (
        json.loads(first.key.read_text("utf-8"))["rows"]
        == json.loads(second.key.read_text("utf-8"))["rows"]
    )
    fill_sheet(first.sheet, first.key, answers())

    with pytest.raises(EvaluationError, match="does not belong to the key") as raised:
        do_import(ctx, first.sheet, second.key, 2)  # the message check alone could not see this

    assert first.export_id in str(raised.value)
    assert ctx.annotation_log.read() == []
    assert do_import(ctx, first.sheet, first.key, 3).complete == 6  # the right pairing works
    assert {e["annotator_id"] for e in ctx.annotation_log.read()} == {"annotator1"}


def test_a_sheet_that_lost_or_changed_its_export_id_is_rejected(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    exported = export_for(ctx, "annotator1", 0)
    fill_sheet(exported.sheet, exported.key, answers())
    original = exported.sheet.read_text(encoding="utf-8-sig")

    rewrite_sheet(exported.sheet, lambda n, row: None, drop=("export_id",))  # column deleted
    with pytest.raises(EvaluationError, match="must have the columns"):
        do_import(ctx, exported.sheet, exported.key, 1)

    exported.sheet.write_text(original, encoding="utf-8-sig")
    rewrite_sheet(exported.sheet, lambda n, row: row.update(export_id="") if n == 2 else None)
    with pytest.raises(EvaluationError, match="rows have no export_id"):
        do_import(ctx, exported.sheet, exported.key, 1)

    exported.sheet.write_text(original, encoding="utf-8-sig")
    rewrite_sheet(exported.sheet, lambda n, row: row.update(export_id="test-annotator9-x"))
    with pytest.raises(EvaluationError, match="belongs to export test-annotator9-x"):
        do_import(ctx, exported.sheet, exported.key, 1)
    assert ctx.annotation_log.read() == []


def test_an_export_made_before_the_export_id_column_still_imports(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    exported = export_for(ctx, "annotator1", 0)
    fill_sheet(exported.sheet, exported.key, answers())
    rewrite_sheet(exported.sheet, lambda n, row: None, drop=("export_id",))
    key = json.loads(exported.key.read_text(encoding="utf-8"))
    key["sheet_columns"].remove("export_id")
    exported.key.write_text(json.dumps(key), encoding="utf-8")

    assert do_import(ctx, exported.sheet, exported.key, 1).complete == 6


def test_rows_missing_from_the_sheet_are_reported(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    exported = export_for(ctx, "annotator1", 0)
    fill_sheet(exported.sheet, exported.key, answers())
    lines = exported.sheet.read_text(encoding="utf-8-sig").splitlines()
    exported.sheet.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8-sig")

    with pytest.raises(EvaluationError, match="missing from the sheet"):
        do_import(ctx, exported.sheet, exported.key, 1)


def test_a_sheet_exported_for_a_changed_dataset_is_rejected(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    exported = export_for(ctx, "annotator1", 0)
    fill_sheet(exported.sheet, exported.key, answers())
    ctx.source_path.write_text(ctx.source_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(EvaluationError, match="dataset changed since this sheet was exported"):
        do_import(ctx, exported.sheet, exported.key, 1)


def test_a_dry_run_validates_and_writes_nothing(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    exported = export_for(ctx, "annotator1", 0)
    fill_sheet(exported.sheet, exported.key, answers())

    result = do_import(ctx, exported.sheet, exported.key, 1, dry_run=True)

    assert result.complete == 6 and result.written is False
    assert not ctx.annotation_log.path.exists()


def test_a_corrected_annotation_is_a_new_revision_and_the_old_one_is_kept(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    exported = export_for(ctx, "annotator1", 0)
    fill_sheet(exported.sheet, exported.key, answers())
    do_import(ctx, exported.sheet, exported.key, 1)
    fill_sheet(
        exported.sheet,
        exported.key,
        {"EV-T-0003": {"category": "PAYMENT", "policy_ids": "PAY-002"}},
    )
    do_import(ctx, exported.sheet, exported.key, 2)

    history = human_annotation.annotation_history(
        ctx.annotation_log.read(), "EV-T-0003", "annotator1"
    )

    assert [e["revision"] for e in history] == [1, 2]
    assert history[0]["fields"]["category"] == "REFUND"  # the earlier value is preserved
    assert history[1]["fields"]["category"] == "PAYMENT"
    assert history[1]["supersedes_event_sha256"] == history[0]["event_sha256"]
    current = human_annotation.latest_annotations(ctx.annotation_log.read())
    assert current[("EV-T-0003", "annotator1")]["revision"] == 2


def test_a_complete_annotation_cannot_silently_become_incomplete(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    exported = export_for(ctx, "annotator1", 0)
    fill_sheet(exported.sheet, exported.key, answers())
    do_import(ctx, exported.sheet, exported.key, 1)
    fill_sheet(exported.sheet, exported.key, {"EV-T-0003": {"rationale": ""}})

    with pytest.raises(EvaluationError, match="already complete"):
        do_import(ctx, exported.sheet, exported.key, 2)


# --- the audit log ------------------------------------------------------------------------------


def test_the_log_is_hash_chained_and_tampering_is_detected(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", answers())
    path = ctx.annotation_log.path
    original = path.read_text(encoding="utf-8")
    lines = original.splitlines()
    assert len(ctx.annotation_log.read()) == 6

    path.write_text(original.replace("REFUND", "PAYMENT", 1), encoding="utf-8")
    with pytest.raises(EvaluationError, match="was edited"):
        EventLog(path).read()
    path.write_text("\n".join(lines[:2] + lines[3:]) + "\n", encoding="utf-8")
    with pytest.raises(EvaluationError, match="out of sequence"):
        EventLog(path).read()
    path.write_text("\n".join([lines[1], lines[0], *lines[2:]]) + "\n", encoding="utf-8")
    with pytest.raises(EvaluationError, match="altered"):
        EventLog(path).read()
    path.write_text(original, encoding="utf-8")
    assert len(EventLog(path).read()) == 6  # restored


def test_a_log_that_was_edited_blocks_further_changes(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", answers())
    path = ctx.annotation_log.path
    path.write_text(
        path.read_text(encoding="utf-8").replace("REFUND", "PAYMENT", 1), encoding="utf-8"
    )

    with pytest.raises(EvaluationError, match="altered"):
        annotate(ctx, "annotator2", answers(), minute=5)


# --- comparison with the AI labels --------------------------------------------------------------


def disagreeing_answers() -> dict[str, dict[str, str]]:
    return answers(
        EV_T_0003={"category": "PAYMENT", "policy_ids": "PAY-002"},  # category + policy
        EV_T_0005={"requires_human_review": "true", "review_basis": "fraud_or_security"},  # flag
        EV_T_0006={"policy_ids": "CNL-001;DEL-001"},  # policy only
        EV_T_0004={"review_basis": "unknown;ambiguous", "acceptable_alternates": "PAYMENT;REFUND"},
    )


def test_agreement_and_disagreements_are_identified_per_field(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", disagreeing_answers())

    states = states_of(ctx)

    assert states["EV-T-0001"].state is TicketStateName.HUMAN_REVIEWED
    assert states["EV-T-0002"].state is TicketStateName.HUMAN_REVIEWED
    assert states["EV-T-0003"].disagreeing_fields == ["category", "policy_ids"]
    assert states["EV-T-0005"].disagreeing_fields == ["requires_human_review"]
    assert states["EV-T-0006"].disagreeing_fields == ["policy_ids"]
    assert states["EV-T-0004"].disagreeing_fields == ["acceptable_alternates"]
    assert all(
        states[t].state is TicketStateName.NEEDS_ADJUDICATION
        for t in ("EV-T-0003", "EV-T-0004", "EV-T-0005", "EV-T-0006")
    )
    assert states["EV-T-0003"].ai_disagreements == {"annotator1": ["category", "policy_ids"]}


def test_the_report_counts_agreement_disagreement_missing_and_unresolved(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    partial = disagreeing_answers()
    del partial["EV-T-0002"]  # never reviewed
    partial["EV-T-0001"] = {"category": "NEWSLETTER"}  # started only
    annotate(ctx, "annotator1", partial)

    report = build_report(
        ctx.records, ctx.states(), split=Split.TEST, source_sha256=ctx.source_sha256, now=at(5)
    )

    assert report["classification"] == {
        "agreement": 0,
        "disagreement": 4,
        "disagreement_resolved_by_adjudication": 0,
        "unresolved_adjudication": 4,
        "missing_human_annotation": 2,
        "note": report["classification"]["note"],
    }
    assert report["totals"] == {
        "tickets_with_a_complete_human_annotation": 4,
        "tickets_with_any_disagreement": 4,
        "category_disagreements": 1,
        "review_flag_disagreements": 1,
        "policy_reference_disagreements": 2,
        "alternates_disagreements": 1,
    }
    assert report["missing_human_annotation"] == ["EV-T-0001", "EV-T-0002"]
    assert report["unresolved_adjudication"] == ["EV-T-0003", "EV-T-0004", "EV-T-0005", "EV-T-0006"]
    assert report["agreement_percentage_of_annotated_tickets"] == 0.0
    assert "not ground truth" in report["label"]
    block = report["annotators"]["annotator1"]
    assert block["complete_annotations"] == 4
    assert block["agreement"]["category"] == {"agree": 3, "of": 4, "rate": 0.75}
    assert block["per_category_agreement"]["REFUND"] == {"n": 1, "agree": 0, "rate": 0.0}
    assert block["category_confusions_ai_to_human"] == [
        {"ai": "REFUND", "human": "PAYMENT", "count": 1}
    ]


def test_the_report_distinguishes_the_four_outcomes(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    annotate(
        ctx,
        "annotator1",
        answers(EV_T_0003={"category": "PAYMENT", "policy_ids": "PAY-002"}) | {"EV-T-0006": {}},
    )
    adjudicate(
        ctx,
        {
            "EV-T-0003": {
                "decision": "human",
                "adjudication_rationale": "The charge itself was wrong here.",
            }
        },
        tmp_path,
    )

    report = build_report(
        ctx.records, ctx.states(), split=Split.TEST, source_sha256=ctx.source_sha256
    )

    c = report["classification"]
    assert (c["agreement"], c["disagreement"], c["disagreement_resolved_by_adjudication"]) == (
        4,
        1,
        1,
    )
    assert (c["unresolved_adjudication"], c["missing_human_annotation"]) == (0, 1)
    assert report["tickets_requiring_adjudication"][0]["status"] == "adjudicated"


def test_without_human_annotations_nothing_counts_as_human_reviewed(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)

    states = ctx.states()

    assert {s.state for s in states} == {TicketStateName.UNREVIEWED}
    assert {r.annotation_status.value for r in ctx.records} == {"drafted"}
    with pytest.raises(EvaluationError, match="not resolved"):
        final_labels(states[0])


def test_inter_annotator_agreement_is_not_claimed_for_a_single_annotator(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", answers())

    report = build_report(
        ctx.records, ctx.states(), split=Split.TEST, source_sha256=ctx.source_sha256
    )

    inter = report["inter_annotator_agreement"]
    assert (
        inter["available"] is False and "no inter-annotator agreement is claimed" in inter["reason"]
    )


def test_inter_annotator_agreement_needs_two_annotators_and_a_human_disagreement_is_flagged(
    tmp_path: Path,
) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", answers(), minute=0)
    annotate(
        ctx,
        "annotator2",
        answers(EV_T_0003={"category": "PAYMENT", "policy_ids": "PAY-002"}),
        minute=5,
    )

    report = build_report(
        ctx.records, ctx.states(), split=Split.TEST, source_sha256=ctx.source_sha256
    )

    pair = report["inter_annotator_agreement"]["pairs"][0]
    assert report["inter_annotator_agreement"]["available"] is True
    assert (
        pair["annotators"] == ["annotator1", "annotator2"] and pair["tickets_labelled_by_both"] == 6
    )
    assert (
        pair["category_agreement"] == round(5 / 6, 4) and pair["cohens_kappa_category"] is not None
    )
    assert "not verifiable" in report["inter_annotator_agreement"]["independence"]
    state = states_of(ctx)["EV-T-0003"]
    assert (
        state.state is TicketStateName.NEEDS_ADJUDICATION
    )  # annotator1 equals the AI, annotator2 differs
    assert state.human_disagreements == ["category", "policy_ids"]


def test_a_required_number_of_annotators_keeps_a_ticket_open(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", answers())

    assert {s.state for s in ctx.states(min_annotators=2)} == {TicketStateName.AWAITING_ANNOTATORS}
    assert all(s.state is TicketStateName.HUMAN_REVIEWED for s in ctx.states(min_annotators=1))


# --- adjudication -----------------------------------------------------------------------------


def test_the_adjudication_sheet_lists_only_disagreements_with_both_sides(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", disagreeing_answers())

    rows = adjudication_rows(ctx.records, ctx.states())

    assert [r["ticket_id"] for r in rows] == ["EV-T-0003", "EV-T-0004", "EV-T-0005", "EV-T-0006"]
    row = rows[0]
    assert row["ai_category"] == "REFUND" and row["disagreeing_fields"] == "category, policy_ids"
    assert "annotator1 [r1]: category=PAYMENT" in row["human_annotations"]
    assert row["fingerprint"] and not row["decision"]


def test_an_adjudication_keeps_the_ai_the_human_and_the_final_annotation(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", answers(EV_T_0003={"category": "PAYMENT", "policy_ids": "PAY-002"}))

    result = adjudicate(
        ctx,
        {
            "EV-T-0003": {
                "decision": "custom",
                "final_category": "REFUND",
                "final_requires_human_review": "false",
                "final_policy_ids": "REF-001;PAY-001",
                "adjudication_rationale": "The charge was correct; only the refund is missing.",
            }
        },
        tmp_path,
        adjudicator="judge1",
    )

    assert (result.recorded, result.written) == (1, True)
    event = ctx.adjudication_log.read()[0]
    assert event["adjudicator_id"] == "judge1"
    assert event["adjudicated_at"] == at(10).isoformat(timespec="seconds")
    assert event["decision"] == "custom" and event["revision"] == 1
    assert event["rationale"].startswith("The charge was correct")
    assert event["ai_annotation"]["category"] == "REFUND"  # the original AI annotation
    assert event["human_annotations"][0]["fields"]["category"] == "PAYMENT"  # the initial human one
    assert event["final"]["policy_ids"] == ["REF-001", "PAY-001"]  # the final one
    assert event["adjudicator_is_annotator"] is False
    state = states_of(ctx)["EV-T-0003"]
    assert state.state is TicketStateName.ADJUDICATED
    assert final_labels(state)["policy_ids"] == ["REF-001", "PAY-001"]
    # the annotation log still holds the human's own labels unchanged
    stored = next(e for e in ctx.annotation_log.read() if e["ticket_id"] == "EV-T-0003")
    assert stored["fields"]["category"] == "PAYMENT"


def test_a_decision_can_choose_the_ai_or_the_human_label_explicitly(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", disagreeing_answers())
    why = "Decided against the guidelines after re-reading the ticket."

    adjudicate(
        ctx,
        {
            "EV-T-0003": {"decision": "ai", "adjudication_rationale": why},
            "EV-T-0005": {"decision": "human:annotator1", "adjudication_rationale": why},
            "EV-T-0006": {"decision": "human", "adjudication_rationale": why},
        },
        tmp_path,
    )

    states = states_of(ctx)
    assert final_labels(states["EV-T-0003"])["category"] == "REFUND"  # explicit choice of the AI
    assert final_labels(states["EV-T-0005"])["requires_human_review"] is True
    assert final_labels(states["EV-T-0006"])["policy_ids"] == ["CNL-001", "DEL-001"]
    assert states["EV-T-0004"].state is TicketStateName.NEEDS_ADJUDICATION  # still undecided


def test_disagreements_are_never_resolved_automatically(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", disagreeing_answers())

    states = states_of(ctx)

    for ticket in ("EV-T-0003", "EV-T-0004", "EV-T-0005", "EV-T-0006"):
        assert states[ticket].state is TicketStateName.NEEDS_ADJUDICATION
        with pytest.raises(EvaluationError, match="not resolved"):
            final_labels(states[ticket])


@pytest.mark.parametrize(
    ("decision", "message"),
    [
        ({"decision": "ai"}, "adjudication_rationale needs at least"),
        ({"decision": "ai", "adjudication_rationale": "too short"}, "needs at least"),
        ({"decision": "maybe", "adjudication_rationale": "x" * 30}, "decision must be"),
        (
            {"decision": "human", "final_category": "REFUND", "adjudication_rationale": "x" * 30},
            "cannot be combined",
        ),
        (
            {"decision": "human:nobody", "adjudication_rationale": "x" * 30},
            "no complete annotation",
        ),
        ({"decision": "custom", "adjudication_rationale": "x" * 30}, "custom decisions need"),
        (
            {
                "decision": "custom",
                "final_category": "PAYMENT",
                "final_requires_human_review": "false",
                "adjudication_rationale": "x" * 30,
            },
            "at least one policy id",
        ),
        (
            {"decision": "custom", "final_category": "NOPE", "adjudication_rationale": "x" * 30},
            "not one of the 11",
        ),
    ],
)
def test_invalid_adjudications_are_rejected_and_nothing_is_recorded(
    tmp_path: Path, decision: dict[str, str], message: str
) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", answers(EV_T_0003={"category": "PAYMENT", "policy_ids": "PAY-002"}))

    with pytest.raises(EvaluationError, match=message):
        adjudicate(ctx, {"EV-T-0003": decision}, tmp_path)

    assert ctx.adjudication_log.read() == []


def test_a_ticket_without_a_disagreement_cannot_be_adjudicated(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", answers(EV_T_0003={"category": "PAYMENT", "policy_ids": "PAY-002"}))
    rows = adjudication_rows(ctx.records, ctx.states())
    rows.append(
        {**rows[0], "ticket_id": "EV-T-0001", "decision": "ai", "adjudication_rationale": "x" * 30}
    )
    sheet = tmp_path / "sheet.csv"
    write_adjudication_sheet(sheet, rows)

    with pytest.raises(EvaluationError, match="no disagreement to adjudicate"):
        import_adjudications(
            sheet,
            records=ctx.records,
            states=ctx.states(),
            source_sha256=ctx.source_sha256,
            adjudicator_id="judge1",
            valid_policy_ids=ctx.policy_ids,
            log=ctx.adjudication_log,
        )


def test_undecided_rows_stay_unresolved_and_do_not_enter_the_dataset(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", disagreeing_answers())

    result = adjudicate(ctx, {}, tmp_path)

    assert (result.recorded, result.undecided) == (0, 4)
    assert ctx.adjudication_log.read() == []
    with pytest.raises(EvaluationError, match="not resolved"):
        generate(ctx)


def test_an_adjudication_goes_stale_when_an_annotation_is_revised(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    exported = export_for(ctx, "annotator1", 0)
    fill_sheet(
        exported.sheet,
        exported.key,
        answers(EV_T_0003={"category": "PAYMENT", "policy_ids": "PAY-002"}),
    )
    do_import(ctx, exported.sheet, exported.key, 1)
    adjudicate(
        ctx,
        {
            "EV-T-0003": {
                "decision": "human",
                "adjudication_rationale": "The charge itself was wrong.",
            }
        },
        tmp_path,
    )
    assert states_of(ctx)["EV-T-0003"].state is TicketStateName.ADJUDICATED

    fill_sheet(exported.sheet, exported.key, {"EV-T-0003": {"policy_ids": "PAY-001"}})
    do_import(ctx, exported.sheet, exported.key, 3)

    state = states_of(ctx)["EV-T-0003"]
    assert state.state is TicketStateName.NEEDS_ADJUDICATION and state.stale_adjudication is True
    report = build_report(
        ctx.records, ctx.states(), split=Split.TEST, source_sha256=ctx.source_sha256
    )
    assert report["tickets_requiring_adjudication"][0]["status"] == "stale_adjudication"


def test_a_stale_adjudication_sheet_is_rejected(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    exported = export_for(ctx, "annotator1", 0)
    fill_sheet(
        exported.sheet,
        exported.key,
        answers(EV_T_0003={"category": "PAYMENT", "policy_ids": "PAY-002"}),
    )
    do_import(ctx, exported.sheet, exported.key, 1)
    rows = adjudication_rows(ctx.records, ctx.states())
    rows[0].update(decision="human", adjudication_rationale="The charge itself was wrong here.")
    sheet = tmp_path / "old.csv"
    write_adjudication_sheet(sheet, rows)
    fill_sheet(exported.sheet, exported.key, {"EV-T-0003": {"policy_ids": "PAY-001"}})
    do_import(
        ctx, exported.sheet, exported.key, 2
    )  # the annotation changes after the sheet was made

    with pytest.raises(EvaluationError, match="out of date"):
        import_adjudications(
            sheet,
            records=ctx.records,
            states=ctx.states(),
            source_sha256=ctx.source_sha256,
            adjudicator_id="judge1",
            valid_policy_ids=ctx.policy_ids,
            log=ctx.adjudication_log,
        )


def test_a_decision_that_cannot_form_a_valid_record_is_rejected_until_the_slice_is_set(
    tmp_path: Path,
) -> None:
    ctx = make_context(tmp_path)
    annotate(
        ctx,
        "annotator1",
        answers(
            EV_T_0003={
                "category": "UNKNOWN",
                "requires_human_review": "true",
                "review_basis": "unknown",
                "policy_ids": "",
            }
        ),
    )
    decision = {
        "decision": "human",
        "adjudication_rationale": "The ticket is too vague to classify.",
    }

    with pytest.raises(EvaluationError, match="final_slice"):  # the ticket's slice is 'clear'
        adjudicate(ctx, {"EV-T-0003": decision}, tmp_path)
    result = adjudicate(
        ctx, {"EV-T-0003": {**decision, "final_slice": "unknown_vague"}}, tmp_path, minute=11
    )

    assert result.recorded == 1
    assert ctx.adjudication_log.read()[0]["final"]["slice"] == "unknown_vague"


def test_the_adjudicator_may_be_the_annotator_and_that_is_recorded(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", answers(EV_T_0003={"category": "PAYMENT", "policy_ids": "PAY-002"}))

    adjudicate(
        ctx,
        {"EV-T-0003": {"decision": "human", "adjudication_rationale": "I re-read the guidelines."}},
        tmp_path,
        adjudicator="annotator1",
    )

    assert ctx.adjudication_log.read()[0]["adjudicator_is_annotator"] is True


def test_a_revised_adjudication_supersedes_and_keeps_the_earlier_decision(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", answers(EV_T_0003={"category": "PAYMENT", "policy_ids": "PAY-002"}))
    adjudicate(
        ctx,
        {
            "EV-T-0003": {
                "decision": "human",
                "adjudication_rationale": "First decision: the human.",
            }
        },
        tmp_path,
        minute=10,
    )
    adjudicate(
        ctx,
        {"EV-T-0003": {"decision": "ai", "adjudication_rationale": "Second decision: the AI."}},
        tmp_path,
        minute=11,
    )

    events = ctx.adjudication_log.read()

    assert [e["revision"] for e in events] == [1, 2]
    assert events[1]["supersedes_event_sha256"] == events[0]["event_sha256"]
    assert final_labels(states_of(ctx)["EV-T-0003"])["category"] == "REFUND"


# --- validated dataset generation ---------------------------------------------------------------


def test_unresolved_disagreements_block_validated_dataset_generation(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", disagreeing_answers())
    before = source_hashes(ctx)

    with pytest.raises(EvaluationError, match="4 of 6 tickets are not resolved") as raised:
        generate(ctx)

    assert "never resolved automatically" in str(raised.value)
    assert not (ctx.eval_dir / "triage_test_human_validated_v1.jsonl").exists()
    assert not (ctx.eval_dir / "triage_human_validation_manifest_v1.json").exists()
    assert source_hashes(ctx) == before


def test_unreviewed_and_in_progress_tickets_block_generation(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    partial = answers(EV_T_0003={"rationale": ""})
    del partial["EV-T-0002"]
    annotate(ctx, "annotator1", partial)

    with pytest.raises(EvaluationError, match=r"unreviewed.*in_progress|in_progress.*unreviewed"):
        generate(ctx)


def test_complete_annotations_generate_the_validated_dataset_in_source_order(
    tmp_path: Path,
) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", answers())
    before = source_hashes(ctx)

    result = generate(ctx)

    assert (result.written, result.records, result.human_reviewed, result.adjudicated) == (
        True,
        6,
        6,
        0,
    )
    validated = load_triage_dataset(
        result.validated_path, expected_split=Split.TEST, valid_policy_ids=ctx.policy_ids
    )
    assert [r.ticket_id for r in validated] == TICKETS  # source order, no duplicates
    assert [r.message for r in validated] == [r.message for r in ctx.records]  # text preserved
    assert {r.annotation_status.value for r in validated} == {"human_reviewed"}
    assert [r.expected_category.value for r in validated] == [AGREE[t]["category"] for t in TICKETS]
    assert [r.customer_metadata for r in validated] == [r.customer_metadata for r in ctx.records]
    assert (
        validated[1].slice.value == "confusable"
        and validated[1].confusable_with.value == "NEWSLETTER"
    )
    assert source_hashes(ctx) == before  # the AI-reviewed dataset and its manifest are untouched
    assert {r.annotation_status.value for r in ctx.records} == {"drafted"}


def test_adjudicated_labels_not_ai_labels_enter_the_validated_dataset(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", answers(EV_T_0003={"category": "PAYMENT", "policy_ids": "PAY-002"}))
    adjudicate(
        ctx,
        {
            "EV-T-0003": {
                "decision": "custom",
                "final_category": "PAYMENT",
                "final_requires_human_review": "false",
                "final_policy_ids": "PAY-002;REF-001",
                "adjudication_rationale": "A duplicate charge is PAYMENT under rule 3.",
            }
        },
        tmp_path,
    )

    result = generate(ctx)

    validated = load_triage_dataset(
        result.validated_path, expected_split=Split.TEST, valid_policy_ids=ctx.policy_ids
    )
    third = validated[2]
    assert third.expected_category.value == "PAYMENT"
    assert third.expected_policy_ids == ["PAY-002", "REF-001"]
    assert third.rationale == "A duplicate charge is PAYMENT under rule 3."
    assert (result.human_reviewed, result.adjudicated) == (5, 1)
    lines = [
        json.loads(x)
        for x in (ctx.eval_dir / "triage_test_human_validated_v1.provenance.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    provenance = lines[2]
    assert provenance["resolution"] == "adjudicated"
    assert provenance["ai_annotation"]["category"] == "REFUND"
    assert provenance["human_annotations"][0]["fields"]["category"] == "PAYMENT"
    assert provenance["adjudication"]["adjudicator_id"] == "judge1"
    assert provenance["adjudication"]["rationale"] and provenance["adjudication"]["adjudicated_at"]
    assert lines[0]["resolution"] == "human_reviewed" and lines[0]["adjudication"] is None
    assert all(line["source_dataset_sha256"] == ctx.source_sha256 for line in lines)


def test_a_dry_run_generation_writes_nothing(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", answers())

    result = generate(ctx, dry_run=True)

    assert result.written is False and result.records == 6
    assert not result.validated_path.exists() and not result.provenance_path.exists()
    assert read_validation_manifest(ctx.eval_dir) is None


def test_regeneration_needs_overwrite_and_never_replaces_the_source(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", answers())
    first = generate(ctx)

    with pytest.raises(EvaluationError, match="already exists"):
        generate(ctx)
    again = generate(ctx, overwrite=True)

    assert again.validated_sha256 == first.validated_sha256  # deterministic
    assert ctx.source_path.name == "triage_test_v1.jsonl" and ctx.source_path.exists()


def test_duplicate_records_or_a_reordered_dataset_are_refused(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", answers())
    states = ctx.states()

    for records in ([*ctx.records, ctx.records[0]], list(reversed(ctx.records))):
        with pytest.raises(EvaluationError, match="order or duplicates"):
            generate_validated_dataset(
                ctx.eval_dir,
                split=ctx.split,
                records=records,
                states=states,
                source_path=ctx.source_path,
                valid_policy_ids=ctx.policy_ids,
                annotation_log=ctx.annotation_log,
                adjudication_log=ctx.adjudication_log,
            )


def test_an_unknown_policy_id_in_a_complete_annotation_blocks_generation(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", answers())
    events = ctx.annotation_log.read()
    bad = dict(events[0])
    for key in ("seq", "prev_event_sha256", "event_sha256"):
        bad.pop(key)
    bad["revision"], bad["supersedes_event_sha256"] = 2, events[0]["event_sha256"]
    bad["fields"] = {**bad["fields"], "policy_ids": ["ZZZ-999"]}
    ctx.annotation_log.append([bad])  # bypasses import validation on purpose

    with pytest.raises(EvaluationError, match="not resolved"):
        generate(ctx)  # the edited annotation now differs from the AI labels: adjudication is due
    assert not (ctx.eval_dir / "triage_test_human_validated_v1.jsonl").exists()


def test_a_valid_ticket_cannot_carry_an_invalid_category_into_the_dataset(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", answers())
    events = ctx.annotation_log.read()
    bad = {
        k: v for k, v in events[0].items() if k not in ("seq", "prev_event_sha256", "event_sha256")
    }
    bad["revision"], bad["supersedes_event_sha256"] = 2, events[0]["event_sha256"]
    bad["fields"] = {**bad["fields"], "category": "SHIPPING"}
    ctx.annotation_log.append([bad])

    with pytest.raises(EvaluationError):
        generate(ctx)  # the stored category is not one of the 11, so the record cannot be built
    assert not (ctx.eval_dir / "triage_test_human_validated_v1.jsonl").exists()


# --- manifest and freeze ------------------------------------------------------------------------


def test_the_manifest_separates_ai_reviewed_human_reviewed_adjudicated_and_unreviewed(
    tmp_path: Path,
) -> None:
    ctx = make_context(tmp_path)
    original_manifest = (ctx.eval_dir / MANIFEST_FILENAME).read_bytes()
    annotate(
        ctx,
        "annotator1",
        answers(EV_T_0003={"category": "PAYMENT", "policy_ids": "PAY-002"}) | {"EV-T-0006": {}},
    )
    ctx.refresh_manifest(now=at(20))

    block = read_validation_manifest(ctx.eval_dir)["splits"]["test"]

    assert block["records_by_state"] == {
        "ai_reviewed_source_records": 0,  # the synthetic fixture records are 'drafted'
        "unreviewed": 1,
        "in_progress": 0,
        "awaiting_annotators": 0,
        "human_reviewed": 4,
        "needs_adjudication": 1,
        "adjudicated": 0,
    }
    assert (
        block["human_validated"] is False
        and block["validated"] is None
        and block["frozen"] is False
    )
    assert block["annotators"] == ["annotator1"] and block["annotation_log"]["events"] == 5
    assert (ctx.eval_dir / MANIFEST_FILENAME).read_bytes() == original_manifest  # untouched


def test_the_workflow_files_alone_do_not_make_a_dataset_human_validated(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)

    export_for(ctx, "annotator1", 0)
    annotate(ctx, "annotator2", answers(), minute=5)
    ctx.refresh_manifest()
    manifest = read_validation_manifest(ctx.eval_dir)

    assert manifest["human_validated_splits"] == []  # states exist, but no validated dataset yet
    assert manifest["splits"]["test"]["human_validated"] is False


def test_human_validated_becomes_true_after_generation_and_false_when_the_logs_move_on(
    tmp_path: Path,
) -> None:
    ctx = make_context(tmp_path)
    exported = export_for(ctx, "annotator1", 0)
    fill_sheet(exported.sheet, exported.key, answers())
    do_import(ctx, exported.sheet, exported.key, 1)
    generate(ctx)
    block = read_validation_manifest(ctx.eval_dir)["splits"]["test"]
    assert block["human_validated"] is True and block["validated"]["records"] == 6
    assert block["validated"]["file"] == "triage_test_human_validated_v1.jsonl"
    assert block["validated"]["source_sha256"] == ctx.source_sha256

    fill_sheet(exported.sheet, exported.key, {"EV-T-0001": {"intent": "stop_marketing_email"}})
    do_import(ctx, exported.sheet, exported.key, 2)
    ctx.refresh_manifest()

    after = read_validation_manifest(ctx.eval_dir)
    assert (
        after["splits"]["test"]["human_validated"] is False
    )  # the dataset no longer matches the logs
    assert after["human_validated_splits"] == []


def test_verify_accepts_a_consistent_validation_and_detects_changes(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", answers())
    generate(ctx)

    def check() -> list[str]:
        return verify_validation(
            ctx.eval_dir, ctx.human_dir, split=Split.TEST, valid_policy_ids=ctx.policy_ids
        )

    assert check() == []
    validated = ctx.eval_dir / "triage_test_human_validated_v1.jsonl"
    original = validated.read_text(encoding="utf-8")
    validated.write_text(original.replace("REFUND", "PAYMENT", 1), encoding="utf-8")
    assert any("does not match its recorded sha256" in p for p in check())
    validated.write_text(original, encoding="utf-8")
    assert check() == []
    ctx.source_path.write_text(ctx.source_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert any("source dataset" in p for p in check())


def test_verify_reports_a_missing_manifest_and_an_ungenerated_split(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)

    assert (
        "does not exist"
        in verify_validation(
            ctx.eval_dir, ctx.human_dir, split=Split.TEST, valid_policy_ids=ctx.policy_ids
        )[0]
    )
    annotate(ctx, "annotator1", answers())
    ctx.refresh_manifest()
    assert (
        "no validated test dataset"
        in verify_validation(
            ctx.eval_dir, ctx.human_dir, split=Split.TEST, valid_policy_ids=ctx.policy_ids
        )[0]
    )


def test_freezing_is_explicit_and_fails_unless_every_check_passes(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)

    def freeze(confirm: bool = True) -> Any:
        return freeze_split(
            ctx.eval_dir,
            ctx.human_dir,
            split=Split.TEST,
            valid_policy_ids=ctx.policy_ids,
            confirm=confirm,
        )

    with pytest.raises(EvaluationError, match="confirm"):
        freeze(confirm=False)
    with pytest.raises(EvaluationError, match=r"Cannot freeze.*does not exist"):
        freeze()  # nothing generated
    annotate(ctx, "annotator1", disagreeing_answers())
    ctx.refresh_manifest()
    with pytest.raises(EvaluationError, match="Cannot freeze"):
        freeze()  # unresolved disagreements, no validated dataset

    (tmp_path / "second").mkdir()
    ctx2 = make_context(tmp_path / "second")
    annotate(ctx2, "annotator1", answers())
    generate(ctx2)
    annotate(ctx2, "annotator2", answers(), minute=40)  # the logs move on after generation
    with pytest.raises(EvaluationError, match="log changed after the validated dataset"):
        freeze_split(
            ctx2.eval_dir,
            ctx2.human_dir,
            split=Split.TEST,
            valid_policy_ids=ctx2.policy_ids,
            confirm=True,
        )
    assert read_validation_manifest(ctx2.eval_dir)["splits"]["test"]["frozen"] is False


def test_a_sound_validation_can_be_frozen_and_a_frozen_split_cannot_change(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    exported = export_for(ctx, "annotator1", 0)
    fill_sheet(exported.sheet, exported.key, answers())
    do_import(ctx, exported.sheet, exported.key, 1)
    generate(ctx)

    block = freeze_split(
        ctx.eval_dir,
        ctx.human_dir,
        split=Split.TEST,
        valid_policy_ids=ctx.policy_ids,
        confirm=True,
        now=at(50),
    )

    assert block["frozen"] is True and block["frozen_at"] == at(50).isoformat(timespec="seconds")
    assert read_validation_manifest(ctx.eval_dir)["splits"]["test"]["frozen"] is True
    with pytest.raises(EvaluationError, match="frozen"):
        generate(ctx, overwrite=True)
    with pytest.raises(EvaluationError, match="frozen"):
        ctx.refresh_manifest()
    with pytest.raises(EvaluationError, match="already frozen"):
        freeze_split(
            ctx.eval_dir,
            ctx.human_dir,
            split=Split.TEST,
            valid_policy_ids=ctx.policy_ids,
            confirm=True,
        )
    assert (
        verify_validation(
            ctx.eval_dir, ctx.human_dir, split=Split.TEST, valid_policy_ids=ctx.policy_ids
        )
        == []
    )


def test_the_original_freeze_safeguards_still_work(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", answers())
    generate(ctx)
    manifest = json.loads((ctx.eval_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))

    clean = verify_manifest(
        manifest, ctx.source_path, ctx.eval_dir / DEV_FILENAME, valid_policy_ids=ctx.policy_ids
    )
    manifest["frozen"] = True
    frozen = verify_manifest(
        manifest, ctx.source_path, ctx.eval_dir / DEV_FILENAME, valid_policy_ids=ctx.policy_ids
    )

    assert clean == []  # the original manifest still matches the untouched source files
    assert any("frozen requires human_review.status == complete" in p for p in frozen)
    assert any("frozen requires every record to be human_reviewed" in p for p in frozen)


# --- progress -----------------------------------------------------------------------------------


def test_progress_reports_per_annotator_counts_and_readiness(tmp_path: Path) -> None:
    ctx = make_context(tmp_path)
    annotate(ctx, "annotator1", answers(EV_T_0003={"rationale": ""}) | {"EV-T-0006": {}})

    summary = progress_summary(ctx.states(), ctx.annotation_log.read())

    assert summary["annotators"]["annotator1"] == {
        "complete": 4,
        "in_progress": 1,
        "not_started": 1,
    }
    assert summary["states"]["human_reviewed"] == 4 and summary["ready_to_generate"] is False
    assert summary["adjudication"] == {"needed_and_unresolved": 0, "stale": 0, "done": 0}


# --- module hygiene -----------------------------------------------------------------------------


def test_the_modules_import_no_model_provider_or_network_code() -> None:
    forbidden = ("langchain", "groq", "openai", "google", "httpx", "requests", "urllib", "socket")
    for module in (human_annotation, human_validation):
        source = Path(module.__file__).read_text(encoding="utf-8")
        imported = set(re.findall(r"^(?:from|import)\s+([\w.]+)", source, flags=re.MULTILINE))
        assert not [name for name in imported if name.split(".")[0] in forbidden]
        assert "agents" not in " ".join(imported) and "customer_support.llm" not in imported


# --- command line -----------------------------------------------------------------------------


def invoke(*args: str) -> Any:
    return runner.invoke(cli.app, ["eval", "human", *args], env={"COLUMNS": "200"})


def flat(output: str) -> str:
    return " ".join(re.sub(r"[│╭╮╰╯─┃━]", " ", output).split())


@pytest.fixture
def cli_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = make_eval_dir(tmp_path)
    monkeypatch.setenv("EVALUATION_DIR", str(directory))
    monkeypatch.setenv("KNOWLEDGE_BASE_DIR", str(REAL_KB))
    return directory


def only_export(directory: Path) -> Path:
    (path,) = (directory / "human_validation" / "exports").iterdir()
    return path


def test_cli_export_dry_run_writes_nothing(cli_dir: Path) -> None:
    outcome = invoke("export", "--annotator", "annotator1", "--dry-run")

    assert outcome.exit_code == 0, outcome.output
    assert "nothing was written" in outcome.output.lower() and "6 test tickets" in flat(
        outcome.output
    )
    assert not (cli_dir / "human_validation").exists()


def test_cli_export_rejects_a_personal_identifier(cli_dir: Path) -> None:
    outcome = invoke("export", "--annotator", "jane@example.com")

    assert outcome.exit_code == 1 and "pseudonym" in flat(outcome.output)
    assert not (cli_dir / "human_validation").exists()


def test_cli_full_workflow_from_export_to_freeze(cli_dir: Path, tmp_path: Path) -> None:
    exported = invoke("export", "--annotator", "annotator1")
    assert exported.exit_code == 0, exported.output
    export_dir = only_export(cli_dir)
    sheet, key = export_dir / "sheet.csv", export_dir / "key.json"
    fill_sheet(sheet, key, disagreeing_answers())

    checked = invoke("validate", "--sheet", str(sheet), "--key", str(key))
    assert checked.exit_code == 0 and "dry run" in checked.output.lower()
    assert not (cli_dir / "human_validation" / "annotations_test_v1.jsonl").exists()
    imported = invoke("import", "--sheet", str(sheet), "--key", str(key))
    assert imported.exit_code == 0, imported.output
    assert "Complete 6" in flat(imported.output)

    status = invoke("status", "--split", "test")
    text = flat(status.output)
    assert status.exit_code == 0 and "annotator1: 6 complete" in text and "4 unresolved" in text

    blocked = invoke("generate", "--split", "test")
    assert blocked.exit_code == 1 and "not resolved" in flat(blocked.output)

    report = invoke("report", "--split", "test")
    assert report.exit_code == 0 and "disagreement 4" in flat(report.output)
    assert "not available" in flat(report.output)
    assert list((cli_dir / "human_validation" / "reports").glob("comparison_test_*.json"))

    adjudication_sheet = tmp_path / "adj.csv"
    made = invoke("adjudication-sheet", "--split", "test", "--out", str(adjudication_sheet))
    assert made.exit_code == 0 and "4 disagreement" in flat(made.output)
    with adjudication_sheet.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
        columns = list(rows[0])
    for row in rows:
        row.update(
            decision="human", adjudication_rationale="Decided after re-reading the guidelines."
        )
    with adjudication_sheet.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    decided = invoke(
        "adjudicate", "--sheet", str(adjudication_sheet), "--adjudicator", "judge1", "--dry-run"
    )
    assert decided.exit_code == 0 and "nothing written" in decided.output
    assert not (cli_dir / "human_validation" / "adjudications_test_v1.jsonl").exists()
    recorded = invoke("adjudicate", "--sheet", str(adjudication_sheet), "--adjudicator", "judge1")
    assert recorded.exit_code == 0 and "4 decision(s)" in flat(recorded.output)

    preview = invoke("generate", "--split", "test", "--dry-run")
    assert preview.exit_code == 0 and "Nothing was written" in flat(preview.output)
    assert not (cli_dir / "triage_test_human_validated_v1.jsonl").exists()
    generated = invoke("generate", "--split", "test")
    assert generated.exit_code == 0 and "4 adjudicated" in flat(generated.output)
    assert (cli_dir / "triage_test_human_validated_v1.jsonl").exists()
    assert invoke("verify", "--split", "test").exit_code == 0

    unconfirmed = invoke("freeze", "--split", "test")
    assert unconfirmed.exit_code == 1 and "Nothing was frozen" in flat(unconfirmed.output)
    assert read_validation_manifest(cli_dir)["splits"]["test"]["frozen"] is False
    frozen = invoke("freeze", "--split", "test", "--confirm-freeze")
    assert frozen.exit_code == 0 and "Frozen" in flat(frozen.output)
    after = invoke("import", "--sheet", str(sheet), "--key", str(key))
    assert after.exit_code == 1 and "frozen" in flat(after.output)


def test_cli_import_reports_bad_sheets_without_writing(cli_dir: Path) -> None:
    invoke("export", "--annotator", "annotator1")
    export_dir = only_export(cli_dir)
    fill_sheet(
        export_dir / "sheet.csv", export_dir / "key.json", answers(EV_T_0003={"category": "NOPE"})
    )

    outcome = invoke(
        "import", "--sheet", str(export_dir / "sheet.csv"), "--key", str(export_dir / "key.json")
    )

    assert outcome.exit_code == 1 and "nothing was imported" in flat(outcome.output)
    assert not (cli_dir / "human_validation" / "annotations_test_v1.jsonl").exists()


def test_cli_rejects_a_sheet_paired_with_another_annotators_key(cli_dir: Path) -> None:
    assert invoke("export", "--annotator", "annotator1", "--seed", "5").exit_code == 0
    assert invoke("export", "--annotator", "annotator2", "--seed", "5").exit_code == 0
    first, second = sorted((cli_dir / "human_validation" / "exports").iterdir())
    fill_sheet(first / "sheet.csv", first / "key.json", answers())

    checked = invoke(
        "validate", "--sheet", str(first / "sheet.csv"), "--key", str(second / "key.json")
    )
    imported = invoke(
        "import", "--sheet", str(first / "sheet.csv"), "--key", str(second / "key.json")
    )

    for outcome in (checked, imported):
        assert outcome.exit_code == 1 and "does not belong to the key" in flat(outcome.output)
    assert not (cli_dir / "human_validation" / "annotations_test_v1.jsonl").exists()
    right = invoke("import", "--sheet", str(first / "sheet.csv"), "--key", str(first / "key.json"))
    assert right.exit_code == 0 and "annotator annotator1" in flat(right.output)


def test_cli_status_on_a_clean_dataset_is_read_only(cli_dir: Path) -> None:
    before = sorted(p.name for p in cli_dir.iterdir())

    outcome = invoke("status")

    assert outcome.exit_code == 0 and "unreviewed" in outcome.output
    assert sorted(p.name for p in cli_dir.iterdir()) == before


def test_cli_has_no_live_call_option() -> None:
    outcome = runner.invoke(cli.app, ["eval", "human", "--help"])

    assert outcome.exit_code == 0
    assert "confirm-api-call" not in outcome.output and "never call a model" in flat(outcome.output)


# --- the real dataset (a temporary copy only) ---------------------------------------------------


def test_the_real_200_ticket_dataset_flows_through_the_whole_workflow_on_a_copy(
    tmp_path: Path,
) -> None:
    copy = tmp_path / "evaluation"
    copy.mkdir()
    for name in (TEST_FILENAME, DEV_FILENAME, MANIFEST_FILENAME):
        shutil.copy2(REAL_EVAL / name, copy / name)
    real_before = {
        n: dataset_sha256(REAL_EVAL / n) for n in (TEST_FILENAME, DEV_FILENAME, MANIFEST_FILENAME)
    }
    ctx = load_split_context(copy, REAL_KB, Split.TEST)
    assert len(ctx.records) == 200

    exported = export_for(ctx, "annotator1", 0)
    sheet_text = exported.sheet.read_text(encoding="utf-8-sig")
    assert not re.search(r"EV-[DT]-\d{4}", sheet_text)
    key = json.loads(exported.key.read_text(encoding="utf-8"))
    assert sorted(key["rows"].values()) == [r.ticket_id for r in ctx.records]

    # A synthetic annotator who writes exactly the AI labels, except one category.
    by_id = {r.ticket_id: r for r in ctx.records}
    given: dict[str, dict[str, str]] = {}
    for ticket_id, record in by_id.items():
        given[ticket_id] = {
            "category": record.expected_category.value,
            "intent": "synthetic_test_annotator",
            "requires_human_review": str(record.expected_requires_human_review).lower(),
            "review_basis": ";".join(b.value for b in record.review_basis),
            "acceptable_alternates": ";".join(c.value for c in record.acceptable_alternates),
            "policy_ids": ";".join(record.expected_policy_ids),
            "rationale": "Synthetic annotator copying the labels for a pipeline rehearsal.",
        }
    fill_sheet(exported.sheet, exported.key, given)
    result = do_import(ctx, exported.sheet, exported.key, 1)
    assert result.complete == 200
    assert {s.state for s in ctx.states()} == {TicketStateName.HUMAN_REVIEWED}

    generated = generate(ctx)
    validated = load_triage_dataset(
        generated.validated_path, expected_split=Split.TEST, valid_policy_ids=ctx.policy_ids
    )
    assert [r.ticket_id for r in validated] == [r.ticket_id for r in ctx.records]
    assert [r.message for r in validated] == [r.message for r in ctx.records]
    for new, old in zip(validated, ctx.records, strict=True):
        assert new.model_dump(exclude={"annotation_status", "rationale"}) == old.model_dump(
            exclude={"annotation_status", "rationale"}
        )
    assert {r.annotation_status.value for r in validated} == {"human_reviewed"}
    assert (
        verify_validation(copy, ctx.human_dir, split=Split.TEST, valid_policy_ids=ctx.policy_ids)
        == []
    )
    assert {n: dataset_sha256(REAL_EVAL / n) for n in real_before} == real_before  # the real files


def test_nothing_in_the_real_evaluation_directory_was_written_by_these_tests() -> None:
    names = {p.name for p in REAL_EVAL.iterdir()}

    assert "triage_human_validation_manifest_v1.json" not in names
    assert "human_validation" not in names
    assert not any("human_validated" in name for name in names)
    assert (
        dataset_sha256(REAL_EVAL / TEST_FILENAME)
        == json.loads((REAL_EVAL / MANIFEST_FILENAME).read_text(encoding="utf-8"))["files"]["test"][
            "sha256"
        ]
    )
