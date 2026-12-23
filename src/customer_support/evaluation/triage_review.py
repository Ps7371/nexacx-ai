"""Blind human review of the triage evaluation labels (offline; no LLM calls).

The drafted labels are *proposals*. This module supports the step that turns them into ground
truth: it writes a review sheet that contains only the ticket text (no labels, slices or
rationales, in shuffled order under opaque ids), reads the reviewer's own labels back, and
reports how often they agree with the draft (including Cohen's kappa) and every disagreement.
A disagreement is resolved by a person, using the labelling guidelines - never by a model.

    python -m customer_support.evaluation.triage_review sheet --out sheet.csv --key key.json
    python -m customer_support.evaluation.triage_review compare --sheet sheet.csv --key key.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from customer_support.evaluation.classification_metrics import cohen_kappa
from customer_support.evaluation.triage_dataset import (
    DEV_FILENAME,
    TEST_FILENAME,
    Split,
    TriageEvalRecord,
    load_triage_dataset,
    policy_ids_from_knowledge_base,
)
from customer_support.exceptions import EvaluationError
from customer_support.schemas import TriageCategory

DEFAULT_SEED = 20261220
SHEET_COLUMNS = (
    "review_id",
    "message",
    "customer_metadata",
    "category",
    "requires_human_review",
    "notes",
)
_TRUE = {"true", "yes", "y", "1"}
_FALSE = {"false", "no", "n", "0"}


def build_review_sheet(
    records: Sequence[TriageEvalRecord], *, seed: int = DEFAULT_SEED, sample: int | None = None
) -> tuple[list[dict[str, str]], dict[str, str]]:
    """Return ``(rows, key)``: label-free rows in shuffled order and ``review_id -> ticket_id``.

    The same seed always gives the same order and sample. ``sample`` picks a random subset.
    """
    if sample is not None and not 1 <= sample <= len(records):
        raise EvaluationError(f"sample must be between 1 and {len(records)}.")
    rng = random.Random(seed)
    chosen = list(records)
    rng.shuffle(chosen)
    if sample is not None:
        chosen = chosen[:sample]
    rows: list[dict[str, str]] = []
    key: dict[str, str] = {}
    for number, record in enumerate(chosen, start=1):
        review_id = f"R{number:03d}"
        key[review_id] = record.ticket_id
        rows.append(
            {
                "review_id": review_id,
                "message": record.message,
                "customer_metadata": (
                    json.dumps(record.customer_metadata, sort_keys=True)
                    if record.customer_metadata
                    else ""
                ),
                "category": "",
                "requires_human_review": "",
                "notes": "",
            }
        )
    return rows, key


def write_review_sheet(path: Path, rows: Sequence[Mapping[str, str]]) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:  # "x": never overwrite
        writer = csv.DictWriter(handle, fieldnames=SHEET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def read_review_sheet(path: Path) -> list[dict[str, str]]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or set(SHEET_COLUMNS) - set(reader.fieldnames):
                raise EvaluationError(
                    f"{path.name} must have the columns {', '.join(SHEET_COLUMNS)}."
                )
            return list(reader)
    except OSError as exc:
        raise EvaluationError(f"Cannot read {path.name} ({type(exc).__name__}).") from exc


def _parse_flag(value: str) -> bool | None:
    text = value.strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    return None


@dataclass(frozen=True)
class Disagreement:
    ticket_id: str
    slice: str
    drafted_category: str
    reviewer_category: str
    drafted_flag: bool
    reviewer_flag: bool | None


@dataclass(frozen=True)
class ReviewComparison:
    records_in_scope: int
    records_reviewed: int
    unreviewed: list[str]
    invalid_rows: list[str]
    category_agreement: float
    category_kappa: float | None
    flag_agreement: float
    flag_kappa: float | None
    agreement_by_slice: dict[str, float]
    disagreements: list[Disagreement]

    def summary(self) -> dict[str, Any]:
        """Aggregate result (no ticket text), suitable for committing as review metadata."""
        return {
            "records_in_scope": self.records_in_scope,
            "records_reviewed": self.records_reviewed,
            "unreviewed_ticket_ids": self.unreviewed,
            "invalid_rows": self.invalid_rows,
            "category_agreement": self.category_agreement,
            "cohens_kappa_category": self.category_kappa,
            "requires_human_review_agreement": self.flag_agreement,
            "cohens_kappa_requires_human_review": self.flag_kappa,
            "category_agreement_by_slice": self.agreement_by_slice,
            "disagreements": [d.__dict__ for d in self.disagreements],
        }


def compare_reviews(
    records: Sequence[TriageEvalRecord],
    rows: Sequence[Mapping[str, str]],
    key: Mapping[str, str],
) -> ReviewComparison:
    """Compare a reviewer's filled sheet with the drafted labels, ticket by ticket."""
    by_id = {r.ticket_id: r for r in records}
    categories = {c.value for c in TriageCategory}
    reviewed: list[tuple[TriageEvalRecord, str, bool | None]] = []
    invalid: list[str] = []
    seen: set[str] = set()
    for row in rows:
        review_id = (row.get("review_id") or "").strip()
        ticket_id = key.get(review_id)
        if ticket_id is None or ticket_id not in by_id:
            invalid.append(f"{review_id or '?'}: not in the key")
            continue
        category = (row.get("category") or "").strip().upper()
        if not category:
            continue  # left blank = not reviewed (listed below)
        if category not in categories:
            invalid.append(f"{review_id}: unknown category")
            continue
        if ticket_id in seen:
            invalid.append(f"{review_id}: duplicate row")
            continue
        seen.add(ticket_id)
        reviewed.append(
            (by_id[ticket_id], category, _parse_flag(row.get("requires_human_review") or ""))
        )

    in_scope = [by_id[t] for t in key.values() if t in by_id]
    if not reviewed:
        raise EvaluationError("The sheet contains no reviewed rows.")

    drafted_cat = [r.expected_category.value for r, _, _ in reviewed]
    review_cat = [c for _, c, _ in reviewed]
    flag_rows = [(r.expected_requires_human_review, f) for r, _, f in reviewed if f is not None]
    by_slice_hits: dict[str, list[bool]] = defaultdict(list)
    disagreements: list[Disagreement] = []
    for (record, category, flag), drafted in zip(reviewed, drafted_cat, strict=True):
        by_slice_hits[record.slice.value].append(drafted == category)
        if drafted != category or (
            flag is not None and flag != record.expected_requires_human_review
        ):
            disagreements.append(
                Disagreement(
                    record.ticket_id,
                    record.slice.value,
                    drafted,
                    category,
                    record.expected_requires_human_review,
                    flag,
                )
            )
    return ReviewComparison(
        records_in_scope=len(in_scope),
        records_reviewed=len(reviewed),
        unreviewed=sorted(r.ticket_id for r in in_scope if r.ticket_id not in seen),
        invalid_rows=invalid,
        category_agreement=sum(a == b for a, b in zip(drafted_cat, review_cat, strict=True))
        / len(reviewed),
        category_kappa=cohen_kappa(drafted_cat, review_cat) if len(reviewed) > 1 else None,
        flag_agreement=(sum(a == b for a, b in flag_rows) / len(flag_rows)) if flag_rows else 0.0,
        flag_kappa=(
            cohen_kappa([a for a, _ in flag_rows], [b for _, b in flag_rows])
            if len(flag_rows) > 1
            else None
        ),
        agreement_by_slice={k: sum(v) / len(v) for k, v in sorted(by_slice_hits.items())},
        disagreements=sorted(disagreements, key=lambda d: d.ticket_id),
    )


# --- command line -----------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m customer_support.evaluation.triage_review",
        description="Blind human review of the triage evaluation labels (no LLM calls).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sheet = sub.add_parser("sheet", help="write a label-free review sheet and its key")
    compare = sub.add_parser("compare", help="compare a filled sheet with the drafted labels")
    for p in (sheet, compare):
        p.add_argument("--split", choices=[s.value for s in Split], default="test")
        p.add_argument("--key", type=Path, required=True)
        p.add_argument("--eval-dir", type=Path, default=None)
    sheet.add_argument("--out", type=Path, required=True)
    sheet.add_argument("--sample", type=int, default=None)
    sheet.add_argument("--seed", type=int, default=DEFAULT_SEED)
    compare.add_argument("--sheet", type=Path, required=True)
    compare.add_argument("--summary-out", type=Path, default=None)
    args = parser.parse_args(argv)

    from customer_support.config import DEFAULT_PROJECT_ROOT

    eval_dir = args.eval_dir or DEFAULT_PROJECT_ROOT / "data" / "evaluation"
    split = Split(args.split)
    path = eval_dir / (TEST_FILENAME if split is Split.TEST else DEV_FILENAME)
    try:
        policy_ids = policy_ids_from_knowledge_base(
            DEFAULT_PROJECT_ROOT / "data" / "knowledge_base"
        )
        records = load_triage_dataset(path, expected_split=split, valid_policy_ids=policy_ids)
        if args.command == "sheet":
            rows, key = build_review_sheet(records, seed=args.seed, sample=args.sample)
            write_review_sheet(args.out, rows)
            with args.key.open("x", encoding="utf-8", newline="\n") as handle:
                json.dump(key, handle, indent=2)
                handle.write("\n")
            print(f"Wrote {len(rows)} rows to {args.out} and the key to {args.key}.")
            print("Label the sheet WITHOUT opening the dataset files; fill 'category' and")
            print("'requires_human_review' (true/false). Do not share the key with the labeller.")
            return 0
        key = json.loads(args.key.read_text(encoding="utf-8"))
        result = compare_reviews(records, read_review_sheet(args.sheet), key)
    except FileExistsError as exc:
        print(f"Refusing to overwrite an existing file: {exc.filename}")
        return 1
    except (EvaluationError, OSError, json.JSONDecodeError) as exc:
        print(f"Problem: {exc}")
        return 1

    kappa = "n/a" if result.category_kappa is None else f"{result.category_kappa:.3f}"
    print(f"Reviewed {result.records_reviewed}/{result.records_in_scope} tickets.")
    print(f"Category agreement {result.category_agreement:.1%} (Cohen's kappa {kappa}).")
    print(f"Requires-human-review agreement {result.flag_agreement:.1%}.")
    for d in result.disagreements:
        print(
            f"  {d.ticket_id} [{d.slice}] drafted={d.drafted_category}/{d.drafted_flag} "
            f"reviewer={d.reviewer_category}/{d.reviewer_flag}"
        )
    if args.summary_out is not None:
        with args.summary_out.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(result.summary(), handle, indent=2)
            handle.write("\n")
        print(f"Wrote the aggregate summary to {args.summary_out}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
