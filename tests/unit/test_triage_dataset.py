"""Schema, loader, leakage checks and manifest of the triage evaluation dataset (synthetic data)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from customer_support.evaluation.triage_dataset import (
    AnnotationStatus,
    TriageEvalRecord,
    build_manifest,
    dataset_sha256,
    distribution,
    find_near_duplicates,
    find_pii,
    find_policy_text_overlap,
    jaccard_similarity,
    load_triage_dataset,
    policy_ids_from_knowledge_base,
    verify_manifest,
)
from customer_support.exceptions import EvaluationError

POLICIES = {"NWS-001", "REF-001", "ACC-001"}


def rec(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "ticket_id": "EV-T-0001",
        "split": "test",
        "message": "How do I unsubscribe from the weekly newsletter?",
        "expected_category": "NEWSLETTER",
        "expected_requires_human_review": False,
        "slice": "clear",
        "expected_policy_ids": ["NWS-001"],
    }
    base.update(overrides)
    return base


def unknown(**overrides: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "expected_category": "UNKNOWN",
        "expected_requires_human_review": True,
        "review_basis": ["unknown"],
        "slice": "unknown_vague",
        "expected_policy_ids": [],
        "rationale": "Nothing says what is needed.",
    }
    fields.update(overrides)
    return rec(**fields)


def write(path: Path, records: list[dict[str, Any]], newline: str = "\n") -> Path:
    path.write_bytes((newline.join(json.dumps(r) for r in records) + newline).encode())
    return path


# --- record schema ----------------------------------------------------------------------------


def test_a_valid_record_defaults_to_drafted_status() -> None:
    record = TriageEvalRecord.model_validate(rec())

    assert record.annotation_status is AnnotationStatus.DRAFTED
    assert record.expected_category.value == "NEWSLETTER"


def test_an_invented_field_is_rejected() -> None:
    with pytest.raises(ValidationError, match=r"extra_forbidden|Extra inputs"):
        TriageEvalRecord.model_validate(rec(intent="unsubscribe"))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"ticket_id": "EV-D-0001"}, "must start with EV-T-"),
        ({"ticket_id": "T-1"}, "pattern"),
        ({"expected_category": "SHIPPING"}, "Input should be"),
        ({"slice": "unknown_vague"}, "unknown_\\* slice"),
        ({"expected_policy_ids": []}, "at least one expected_policy_id"),
        ({"expected_policy_ids": ["NWS-001", "NWS-001"]}, "unique"),
        ({"expected_requires_human_review": True}, "exactly when review_basis"),
        ({"review_basis": ["safety"]}, "exactly when review_basis"),
        ({"confusable_with": "ACCOUNT"}, "only allowed on the confusable slice"),
        ({"slice": "confusable"}, "needs confusable_with"),
        ({"slice": "multi_intent"}, "needs a written rationale"),
        ({"message": ""}, "at least 1 character"),
        ({"message": "x" * 2001}, "at most 2000"),
    ],
)
def test_inconsistent_records_are_rejected(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        TriageEvalRecord.model_validate(rec(**overrides))


def test_unknown_requires_the_unknown_basis_and_slice() -> None:
    TriageEvalRecord.model_validate(unknown())

    with pytest.raises(ValidationError, match="'unknown' must be present"):
        TriageEvalRecord.model_validate(
            rec(expected_requires_human_review=True, review_basis=["safety"])
            | {"expected_category": "UNKNOWN", "slice": "unknown_vague", "rationale": "No topic."}
            | {"expected_policy_ids": []}
        )


def test_confusable_must_differ_from_the_label() -> None:
    with pytest.raises(ValidationError, match="different from its label"):
        TriageEvalRecord.model_validate(
            rec(slice="confusable", confusable_with="NEWSLETTER", rationale="A real rationale.")
        )


def test_acceptable_alternates_rules() -> None:
    ok = unknown(acceptable_alternates=["REFUND", "ACCOUNT"], review_basis=["unknown", "ambiguous"])
    assert TriageEvalRecord.model_validate(ok).acceptable_alternates

    bad_cases = [
        # alternates without the 'ambiguous' basis
        (unknown(acceptable_alternates=["REFUND"]), "'ambiguous' must be present"),
        # alternates on a classifiable ticket
        (
            rec(acceptable_alternates=["REFUND"], review_basis=["ambiguous"])
            | {"expected_requires_human_review": True},
            "only allowed on unknown_vague/unknown_balanced",
        ),
        # alternates containing UNKNOWN
        (
            unknown(acceptable_alternates=["UNKNOWN"], review_basis=["unknown", "ambiguous"]),
            "must not contain the label or UNKNOWN",
        ),
        # too many
        (
            unknown(
                acceptable_alternates=["REFUND", "ACCOUNT", "ORDER", "PAYMENT"],
                review_basis=["unknown", "ambiguous"],
            ),
            "at most 3",
        ),
        # duplicates
        (
            unknown(
                acceptable_alternates=["REFUND", "REFUND"], review_basis=["unknown", "ambiguous"]
            ),
            "duplicates",
        ),
    ]
    for payload, message in bad_cases:
        with pytest.raises(ValidationError, match=message):
            TriageEvalRecord.model_validate(payload)


# --- PII screening ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "kinds"),
    [
        ("write to jane.doe@gmail.com", ["email"]),
        ("call me on 415-555-0199 please", ["phone"]),
        ("my card is 4111 1111 1111 1111", ["card_number"]),
        ("ssn 123-45-6789", ["ssn"]),
        ("see https://shop.example.net/order", ["url"]),
        ("see www.shop.test", ["url"]),
    ],
)
def test_real_looking_personal_data_is_detected(text: str, kinds: list[str]) -> None:
    assert find_pii(text) == kinds


@pytest.mark.parametrize(
    "text",
    [
        "Order 4410 for 64 dollars, card ending in 4821.",
        "Reach me at someone@example.com",  # RFC 2606 reserved domain
        "I was charged $1,250.00 on 12 May.",
        "It has been 12 days since dispatch.",
    ],
)
def test_ordinary_ticket_text_is_not_flagged(text: str) -> None:
    assert find_pii(text) == []


def test_a_record_with_personal_data_cannot_be_loaded(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="personal data"):
        TriageEvalRecord.model_validate(rec(message="Email me at real.person@gmail.com"))
    with pytest.raises(ValidationError, match="personal data"):
        TriageEvalRecord.model_validate(rec(customer_metadata={"phone": "415-555-0199"}))


# --- loading ----------------------------------------------------------------------------------


def test_loader_reports_every_problem_without_echoing_ticket_text(tmp_path: Path) -> None:
    secret = "A VERY DISTINCTIVE TICKET SENTENCE"
    path = tmp_path / "d.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps(rec(message=secret)),
                json.dumps(rec(message=secret)),  # duplicate id
                "not json",
                json.dumps(rec(ticket_id="EV-T-0002", expected_policy_ids=["XXX-999"])),
                json.dumps(rec(ticket_id="EV-T-0003", split="dev")),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(EvaluationError) as error:
        load_triage_dataset(path, expected_split=None, valid_policy_ids=POLICIES)
    text = str(error.value)
    assert "duplicate ticket_id EV-T-0001" in text
    assert "line 3: not valid JSON" in text
    assert "unknown policy id" in text
    assert "EV-T-0003" in text or "must start with EV-D-" in text
    assert secret not in text


def test_loader_checks_the_expected_split(tmp_path: Path) -> None:
    from customer_support.evaluation.triage_dataset import Split

    path = write(tmp_path / "d.jsonl", [rec()])

    with pytest.raises(EvaluationError, match="split is not dev"):
        load_triage_dataset(path, expected_split=Split.DEV)
    assert len(load_triage_dataset(path, expected_split=Split.TEST)) == 1


def test_an_empty_or_missing_file_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "e.jsonl").write_text("\n", encoding="utf-8")

    with pytest.raises(EvaluationError, match="no records"):
        load_triage_dataset(tmp_path / "e.jsonl")
    with pytest.raises(EvaluationError, match="Cannot read"):
        load_triage_dataset(tmp_path / "missing.jsonl")


def test_hash_ignores_line_ending_style(tmp_path: Path) -> None:
    lf = write(tmp_path / "lf.jsonl", [rec(), rec(ticket_id="EV-T-0002")], "\n")
    crlf = write(tmp_path / "crlf.jsonl", [rec(), rec(ticket_id="EV-T-0002")], "\r\n")
    other = write(tmp_path / "other.jsonl", [rec()], "\n")

    assert dataset_sha256(lf) == dataset_sha256(crlf) != dataset_sha256(other)


def test_policy_ids_are_read_from_front_matter(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text(
        "---\npolicy_id: AAA-001\ntitle: A\n---\n# A\n", encoding="utf-8"
    )
    (tmp_path / "b.md").write_text("no front matter here\n", encoding="utf-8")

    assert policy_ids_from_knowledge_base(tmp_path) == {"AAA-001"}


def test_distribution_counts() -> None:
    records = [
        TriageEvalRecord.model_validate(rec()),
        TriageEvalRecord.model_validate(unknown()),
    ]

    d = distribution(records)

    assert d["records"] == 2 and d["by_category"] == {"NEWSLETTER": 1, "UNKNOWN": 1}
    assert d["requires_human_review_true"] == 1 and d["by_review_basis"] == {"unknown": 1}
    assert d["by_annotation_status"] == {"drafted": 2}


# --- leakage checks ---------------------------------------------------------------------------


def test_similarity_and_near_duplicate_detection() -> None:
    a = TriageEvalRecord.model_validate(rec(message="I was charged twice for order 7788 last week"))
    b = TriageEvalRecord.model_validate(
        rec(ticket_id="EV-T-0002", message="Please refund the duplicate payment to my card")
    )

    assert jaccard_similarity("a b c d e", "a b c d e") == 1.0
    assert jaccard_similarity("a b c d e", "v w x y z") == 0.0
    found = find_near_duplicates(
        [a, b], {"sanity:S07": "I was charged twice for order 7788 last week!"}, threshold=0.5
    )
    assert found == [("EV-T-0001", "sanity:S07", 1.0)]
    assert find_near_duplicates([a, b], {}, threshold=0.5) == []
    twin = TriageEvalRecord.model_validate(rec(ticket_id="EV-T-0003", message=a.message))
    assert find_near_duplicates([a, twin], {}, threshold=0.5) == [("EV-T-0001", "EV-T-0003", 1.0)]


def test_copied_policy_wording_is_detected() -> None:
    policy = {"p.md": "Refunds go to the original payment method within 5 to 7 business days."}
    copied = TriageEvalRecord.model_validate(
        rec(message="Tell me if refunds go to the original payment method within 5 to 7 days")
    )
    own_words = TriageEvalRecord.model_validate(rec(message="Where will my money be sent back to?"))

    assert find_policy_text_overlap([copied], policy, run_length=6) == [("EV-T-0001", "p.md")]
    assert find_policy_text_overlap([own_words], policy, run_length=6) == []


# --- manifest ---------------------------------------------------------------------------------


def _make_files(tmp_path: Path) -> tuple[Path, Path]:
    test = write(tmp_path / "t.jsonl", [rec(), unknown(ticket_id="EV-T-0002")])
    dev = write(
        tmp_path / "d.jsonl",
        [rec(ticket_id="EV-D-0001", split="dev"), unknown(ticket_id="EV-D-0002", split="dev")],
    )
    return test, dev


def test_manifest_describes_the_files_and_verifies(tmp_path: Path) -> None:
    test, dev = _make_files(tmp_path)

    manifest = build_manifest(test, dev, valid_policy_ids=POLICIES, created=date(2026, 12, 20))

    assert manifest["frozen"] is False
    assert manifest["annotation"]["human_review"]["status"] == "pending"
    assert manifest["files"]["test"]["records"] == 2
    assert manifest["files"]["test"]["sha256"] == dataset_sha256(test)
    assert manifest["evaluation_plan"]["baseline"]["model"] == "openai/gpt-oss-20b"
    assert manifest["evaluation_plan"]["comparison"]["reported_separately"] is True
    assert "none verified" in manifest["evaluation_plan"]["accuracy_claims"]
    assert manifest["contamination_log"] == []
    assert verify_manifest(manifest, test, dev, valid_policy_ids=POLICIES) == []


def test_manifest_detects_any_change_to_a_file(tmp_path: Path) -> None:
    test, dev = _make_files(tmp_path)
    manifest = build_manifest(test, dev, valid_policy_ids=POLICIES, created=date(2026, 12, 20))

    write(test, [rec(message="A different ticket entirely."), unknown(ticket_id="EV-T-0002")])

    problems = verify_manifest(manifest, test, dev, valid_policy_ids=POLICIES)
    assert any("sha256 does not match" in p for p in problems)


def test_a_frozen_manifest_requires_a_completed_human_review(tmp_path: Path) -> None:
    test, dev = _make_files(tmp_path)
    manifest = build_manifest(test, dev, valid_policy_ids=POLICIES, created=date(2026, 12, 20))
    manifest["frozen"] = True

    problems = verify_manifest(manifest, test, dev, valid_policy_ids=POLICIES)

    assert "frozen requires human_review.status == complete" in problems
    assert "frozen requires every record to be human_reviewed" in problems


def test_a_complete_review_with_human_reviewed_records_may_be_frozen(tmp_path: Path) -> None:
    reviewed = {"annotation_status": "human_reviewed"}
    test = write(tmp_path / "t.jsonl", [rec(**reviewed)])
    dev = write(tmp_path / "d.jsonl", [rec(ticket_id="EV-D-0001", split="dev", **reviewed)])
    manifest = build_manifest(test, dev, valid_policy_ids=POLICIES, created=date(2026, 12, 20))
    manifest["frozen"] = True
    manifest["annotation"]["human_review"]["status"] = "complete"

    assert verify_manifest(manifest, test, dev, valid_policy_ids=POLICIES) == []


def _ai_reviewed_files(tmp_path: Path) -> tuple[Path, Path]:
    ai = {"annotation_status": "ai_reviewed"}
    test = write(tmp_path / "t.jsonl", [rec(**ai)])
    dev = write(tmp_path / "d.jsonl", [rec(ticket_id="EV-D-0001", split="dev", **ai)])
    return test, dev


def test_ai_reviewed_is_a_valid_status_distinct_from_human_reviewed() -> None:
    record = TriageEvalRecord.model_validate(rec(annotation_status="ai_reviewed"))

    assert record.annotation_status is AnnotationStatus.AI_REVIEWED
    assert AnnotationStatus.AI_REVIEWED is not AnnotationStatus.HUMAN_REVIEWED


def test_ai_reviewed_records_need_an_honest_ai_review_block_in_the_manifest(
    tmp_path: Path,
) -> None:
    test, dev = _ai_reviewed_files(tmp_path)
    manifest = build_manifest(test, dev, valid_policy_ids=POLICIES, created=date(2026, 12, 20))

    assert any(
        "need an annotation.ai_review block" in p
        for p in verify_manifest(manifest, test, dev, valid_policy_ids=POLICIES)
    )

    manifest["annotation"]["ai_review"] = {"human_validated": True, "records_reviewed": 2}
    problems = verify_manifest(manifest, test, dev, valid_policy_ids=POLICIES)
    assert "annotation.ai_review.human_validated must be false" in problems

    manifest["annotation"]["ai_review"] = {"human_validated": False, "records_reviewed": 1}
    problems = verify_manifest(manifest, test, dev, valid_policy_ids=POLICIES)
    assert "annotation.ai_review.records_reviewed does not match the files" in problems

    manifest["annotation"]["ai_review"] = {"human_validated": False, "records_reviewed": 2}
    assert verify_manifest(manifest, test, dev, valid_policy_ids=POLICIES) == []


def test_an_ai_review_never_allows_the_dataset_to_be_frozen(tmp_path: Path) -> None:
    test, dev = _ai_reviewed_files(tmp_path)
    manifest = build_manifest(test, dev, valid_policy_ids=POLICIES, created=date(2026, 12, 20))
    manifest["annotation"]["ai_review"] = {"human_validated": False, "records_reviewed": 2}
    manifest["annotation"]["human_review"]["status"] = "complete"
    manifest["frozen"] = True

    problems = verify_manifest(manifest, test, dev, valid_policy_ids=POLICIES)

    assert "frozen requires every record to be human_reviewed" in problems


def test_rebuilding_the_manifest_keeps_review_and_contamination_records(tmp_path: Path) -> None:
    test, dev = _make_files(tmp_path)
    first = build_manifest(test, dev, valid_policy_ids=POLICIES, created=date(2026, 12, 20))
    first["annotation"]["human_review"]["status"] = "in_progress"
    first["contamination_log"].append({"date": "2027-01-01", "what": "example", "why": "example"})

    again = build_manifest(
        test, dev, valid_policy_ids=POLICIES, created=date(2030, 1, 1), previous=first
    )

    assert again["created"] == "2026-12-20"
    assert again["annotation"]["human_review"]["status"] == "in_progress"
    assert again["contamination_log"] == first["contamination_log"]


def test_test_and_dev_must_not_share_ticket_ids(tmp_path: Path) -> None:
    test, dev = _make_files(tmp_path)
    manifest = build_manifest(test, dev, valid_policy_ids=POLICIES, created=date(2026, 12, 20))
    # a dev file whose ids collide with the test file cannot even be loaded as dev
    write(dev, [rec()])

    with pytest.raises(EvaluationError):
        verify_manifest(manifest, test, dev, valid_policy_ids=POLICIES)
