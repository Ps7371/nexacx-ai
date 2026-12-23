"""Blind human-review sheet and comparison (synthetic records; no model involved)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from customer_support.evaluation import triage_review
from customer_support.evaluation.triage_dataset import TriageEvalRecord
from customer_support.evaluation.triage_review import (
    build_review_sheet,
    compare_reviews,
    read_review_sheet,
    write_review_sheet,
)
from customer_support.exceptions import EvaluationError

CASES = [
    ("EV-T-0001", "How do I unsubscribe?", "NEWSLETTER", "NWS-001", "clear"),
    ("EV-T-0002", "Where is my parcel?", "DELIVERY", "DEL-001", "clear"),
    ("EV-T-0003", "Please reset my password.", "ACCOUNT", "ACC-001", "paraphrase"),
    ("EV-T-0004", "I need an invoice.", "INVOICE", "INV-001", "missing_info"),
]


def records() -> list[TriageEvalRecord]:
    out = []
    for ticket_id, message, category, policy, slice_ in CASES:
        payload: dict[str, Any] = {
            "ticket_id": ticket_id,
            "split": "test",
            "message": message,
            "expected_category": category,
            "expected_requires_human_review": False,
            "slice": slice_,
            "expected_policy_ids": [policy],
            "rationale": "A rationale that must never reach the reviewer.",
        }
        if ticket_id == "EV-T-0001":
            payload["customer_metadata"] = {"country": "US"}
        out.append(TriageEvalRecord.model_validate(payload))
    return out


def fill(
    rows: list[dict[str, str]], key: dict[str, str], answers: dict[str, tuple[str, str]]
) -> None:
    for row in rows:
        category, flag = answers[key[row["review_id"]]]
        row["category"], row["requires_human_review"] = category, flag


def test_the_sheet_contains_no_labels_and_opaque_ids() -> None:
    rows, key = build_review_sheet(records())

    blob = json.dumps(rows)
    for forbidden in (
        "NEWSLETTER",
        "DELIVERY",
        "clear",
        "paraphrase",
        "EV-T-",
        "NWS-001",
        "rationale",
    ):
        assert forbidden not in blob
    assert sorted(key) == ["R001", "R002", "R003", "R004"]
    assert sorted(key.values()) == ["EV-T-0001", "EV-T-0002", "EV-T-0003", "EV-T-0004"]
    assert all(row["category"] == "" and row["requires_human_review"] == "" for row in rows)
    assert {r["customer_metadata"] for r in rows} >= {'{"country": "US"}', ""}


def test_order_and_sample_are_deterministic_per_seed() -> None:
    first = build_review_sheet(records(), seed=1)
    assert first == build_review_sheet(records(), seed=1)
    orders = {tuple(build_review_sheet(records(), seed=s)[1].values()) for s in range(20)}
    assert len(orders) > 1  # the seed really shuffles
    rows, key = build_review_sheet(records(), seed=1, sample=2)
    assert len(rows) == len(key) == 2
    with pytest.raises(EvaluationError, match="sample must be between"):
        build_review_sheet(records(), sample=9)


def test_sheet_round_trip_and_no_overwrite(tmp_path: Path) -> None:
    rows, _ = build_review_sheet(records())
    path = tmp_path / "sheet.csv"
    write_review_sheet(path, rows)

    assert read_review_sheet(path) == rows
    with pytest.raises(FileExistsError):
        write_review_sheet(path, rows)


def test_a_sheet_with_the_wrong_columns_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")

    with pytest.raises(EvaluationError, match="columns"):
        read_review_sheet(path)


def test_perfect_agreement() -> None:
    recs = records()
    rows, key = build_review_sheet(recs)
    fill(rows, key, {c[0]: (c[2], "false") for c in CASES})

    result = compare_reviews(recs, rows, key)

    assert result.records_reviewed == 4 and result.unreviewed == []
    assert result.category_agreement == 1.0 and result.category_kappa == 1.0
    assert result.flag_agreement == 1.0
    assert result.disagreements == []


def test_disagreements_are_listed_for_a_person_to_resolve() -> None:
    recs = records()
    rows, key = build_review_sheet(recs)
    answers = {c[0]: (c[2], "false") for c in CASES}
    answers["EV-T-0002"] = ("ORDER", "false")  # category disagrees
    answers["EV-T-0003"] = ("account", "yes")  # same category (any case); flag disagrees
    fill(rows, key, answers)

    result = compare_reviews(recs, rows, key)

    assert result.category_agreement == pytest.approx(0.75)
    assert result.flag_agreement == pytest.approx(0.75)
    assert [d.ticket_id for d in result.disagreements] == ["EV-T-0002", "EV-T-0003"]
    assert result.disagreements[0].reviewer_category == "ORDER"
    assert result.agreement_by_slice["clear"] == pytest.approx(0.5)
    summary = result.summary()
    assert "message" not in json.dumps(summary).lower()  # aggregate only, no ticket text
    assert summary["category_agreement"] == pytest.approx(0.75)


def test_unreviewed_and_invalid_rows_are_reported() -> None:
    recs = records()
    rows, key = build_review_sheet(recs)
    fill(rows, key, {c[0]: (c[2], "false") for c in CASES})
    rows[0]["category"] = ""  # left blank
    rows[1]["category"] = "NOT_A_CATEGORY"
    rows.append({**rows[2], "review_id": "R999"})  # not in the key

    result = compare_reviews(recs, rows, key)

    assert result.records_reviewed == 2
    assert len(result.unreviewed) == 2
    assert any("unknown category" in p for p in result.invalid_rows)
    assert any("R999" in p for p in result.invalid_rows)


def test_an_empty_sheet_cannot_be_compared() -> None:
    recs = records()
    rows, key = build_review_sheet(recs)

    with pytest.raises(EvaluationError, match="no reviewed rows"):
        compare_reviews(recs, rows, key)


# --- command line, run against a copy of the dataset in a temp folder ----------------------------


def test_cli_sheet_then_compare(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    repo = Path(__file__).resolve().parents[2]  # the real dataset is only read, then copied
    source = (repo / "data" / "evaluation" / "triage_dev_v1.jsonl").read_bytes()
    (eval_dir / "triage_dev_v1.jsonl").write_bytes(source)
    sheet, key = tmp_path / "sheet.csv", tmp_path / "key.json"
    base = ["--split", "dev", "--eval-dir", str(eval_dir), "--key", str(key)]

    assert triage_review.main(["sheet", *base, "--out", str(sheet), "--sample", "5"]) == 0
    assert "WITHOUT opening the dataset files" in capsys.readouterr().out
    assert triage_review.main(["sheet", *base, "--out", str(sheet)]) == 1  # never overwrites
    assert "Refusing to overwrite" in capsys.readouterr().out

    # a reviewer who simply agrees with the drafted labels
    from customer_support.evaluation.triage_dataset import Split, load_triage_dataset

    recs = {
        r.ticket_id: r
        for r in load_triage_dataset(eval_dir / "triage_dev_v1.jsonl", expected_split=Split.DEV)
    }
    rows = read_review_sheet(sheet)
    mapping = json.loads(key.read_text(encoding="utf-8"))
    for row in rows:
        record = recs[mapping[row["review_id"]]]
        row["category"] = record.expected_category.value
        row["requires_human_review"] = str(record.expected_requires_human_review).lower()
    with sheet.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = tmp_path / "summary.json"
    code = triage_review.main(
        ["compare", *base, "--sheet", str(sheet), "--summary-out", str(summary)]
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "Reviewed 5/5 tickets" in out and "agreement 100.0%" in out
    assert json.loads(summary.read_text(encoding="utf-8"))["records_reviewed"] == 5
