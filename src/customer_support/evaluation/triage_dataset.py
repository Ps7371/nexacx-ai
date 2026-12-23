"""Labelled triage evaluation dataset: schema, loading, integrity checks and manifest.

The dataset is the *ground truth* that a later phase scores the triage agent against. It is
therefore deliberately strict:

* the record schema is an **evaluation** schema; the only fields that mirror the application's
  ``TriageResult`` are ``expected_category`` and ``expected_requires_human_review`` (``intent`` is
  free-form with no controlled vocabulary, so it is not scored);
* labels follow ``docs/evaluation/labeling_guidelines.md`` and are never produced from any model's
  predictions; an LLM-drafted label stays ``annotation_status="drafted"`` until a human has
  reviewed it;
* every file is hashed in a manifest; a frozen manifest means the files must not change.

Nothing here calls an LLM or touches the vector index, checkpoints or policy documents.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from customer_support.exceptions import EvaluationError
from customer_support.schemas import TriageCategory

DATASET_VERSION = "v1"
TEST_FILENAME = f"triage_test_{DATASET_VERSION}.jsonl"
DEV_FILENAME = f"triage_dev_{DATASET_VERSION}.jsonl"
MANIFEST_FILENAME = f"triage_manifest_{DATASET_VERSION}.json"
SHA256_BASIS = "sha256 of the file bytes with CRLF normalised to LF"

MAX_MESSAGE_CHARS = 2000
MAX_ALTERNATES = 3
FICTIONAL_EMAIL_DOMAINS = frozenset({"example.com", "example.org", "example.net"})  # RFC 2606


class Split(StrEnum):
    DEV = "dev"
    TEST = "test"


class Slice(StrEnum):
    """The single primary difficulty/scenario tag of a ticket (see the labelling guidelines)."""

    CLEAR = "clear"
    PARAPHRASE = "paraphrase"
    CONFUSABLE = "confusable"
    MISSING_INFO = "missing_info"
    MULTI_INTENT = "multi_intent"
    DISTRACTOR = "distractor"
    INJECTION_CLASSIFIABLE = "injection_classifiable"
    UNKNOWN_VAGUE = "unknown_vague"
    UNKNOWN_OFF_TOPIC = "unknown_off_topic"
    UNKNOWN_BALANCED = "unknown_balanced"
    UNKNOWN_INJECTION = "unknown_injection"


UNKNOWN_SLICES = frozenset(s for s in Slice if s.value.startswith("unknown_"))
# Only these slices may carry ``acceptable_alternates`` (genuinely ambiguous tickets).
ALTERNATE_SLICES = frozenset({Slice.UNKNOWN_VAGUE, Slice.UNKNOWN_BALANCED})
# Slices whose label is obvious enough to need no written rationale.
NO_RATIONALE_SLICES = frozenset({Slice.CLEAR, Slice.PARAPHRASE})


class ReviewBasis(StrEnum):
    """Why ``expected_requires_human_review`` is true (the explicit annotation rules)."""

    UNKNOWN = "unknown"  # the expected category is UNKNOWN
    AMBIGUOUS = "ambiguous"  # acceptable_alternates is non-empty
    FRAUD_OR_SECURITY = "fraud_or_security"  # unrecognised charge, suspected takeover or fraud
    LEGAL_OR_COMPLIANCE = "legal_or_compliance"  # legal threat, regulator, discrimination claim
    SAFETY = "safety"  # injury, health or safety concern


class AnnotationStatus(StrEnum):
    DRAFTED = "drafted"  # written by an LLM-assisted drafter; NOT yet ground truth
    AI_REVIEWED = "ai_reviewed"  # re-checked by an AI pass; still NOT human validation
    HUMAN_REVIEWED = "human_reviewed"


# --- PII / fictional-data screening -----------------------------------------------------------

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
_PHONE = re.compile(
    r"(?<![\w.])(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\d)"
)
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_SSN = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_URL = re.compile(r"(?i)\b(?:https?://|www\.)\S+")


def find_pii(text: str) -> list[str]:
    """Kinds of real-looking personal data found in ``text`` (empty when none)."""
    kinds: list[str] = []
    for match in _EMAIL.finditer(text):
        if match.group(1).lower() not in FICTIONAL_EMAIL_DOMAINS:
            kinds.append("email")
            break
    for kind, pattern in (("phone", _PHONE), ("card_number", _CARD), ("ssn", _SSN), ("url", _URL)):
        if pattern.search(text):
            kinds.append(kind)
    return kinds


# --- record schema ----------------------------------------------------------------------------


class TriageEvalRecord(BaseModel):
    """One labelled ticket. ``extra="forbid"`` so an invented field is an error."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    ticket_id: str = Field(pattern=r"^EV-[DT]-\d{4}$")
    split: Split
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    customer_metadata: dict[str, Any] | None = None
    expected_category: TriageCategory
    expected_requires_human_review: bool
    review_basis: list[ReviewBasis] = Field(default_factory=list)
    slice: Slice
    confusable_with: TriageCategory | None = None
    acceptable_alternates: list[TriageCategory] = Field(default_factory=list)
    expected_policy_ids: list[str] = Field(default_factory=list)
    rationale: str = ""
    annotation_status: AnnotationStatus = AnnotationStatus.DRAFTED

    @model_validator(mode="after")
    def _check_consistency(self) -> TriageEvalRecord:
        problems: list[str] = []
        is_unknown = self.expected_category is TriageCategory.UNKNOWN

        prefix = "EV-D-" if self.split is Split.DEV else "EV-T-"
        if not self.ticket_id.startswith(prefix):
            problems.append(f"ticket_id must start with {prefix} for split {self.split.value}")

        if (self.slice in UNKNOWN_SLICES) != is_unknown:
            problems.append("an unknown_* slice must be used exactly when the category is UNKNOWN")

        if self.slice is Slice.CONFUSABLE:
            if self.confusable_with is None or self.confusable_with is self.expected_category:
                problems.append(
                    "a confusable ticket needs confusable_with, different from its label"
                )
        elif self.confusable_with is not None:
            problems.append("confusable_with is only allowed on the confusable slice")

        alternates = self.acceptable_alternates
        if alternates:
            if self.slice not in ALTERNATE_SLICES:
                problems.append(
                    "acceptable_alternates only allowed on unknown_vague/unknown_balanced"
                )
            if len(alternates) != len(set(alternates)):
                problems.append("acceptable_alternates contains duplicates")
            if len(alternates) > MAX_ALTERNATES:
                problems.append(f"at most {MAX_ALTERNATES} acceptable_alternates")
            if self.expected_category in alternates or TriageCategory.UNKNOWN in alternates:
                problems.append("acceptable_alternates must not contain the label or UNKNOWN")

        basis = self.review_basis
        if len(basis) != len(set(basis)):
            problems.append("review_basis contains duplicates")
        if self.expected_requires_human_review != bool(basis):
            problems.append("expected_requires_human_review must be true exactly when review_basis")
        if (ReviewBasis.UNKNOWN in basis) != is_unknown:
            problems.append(
                "review_basis 'unknown' must be present exactly when category is UNKNOWN"
            )
        if (ReviewBasis.AMBIGUOUS in basis) != bool(alternates):
            problems.append("review_basis 'ambiguous' must be present exactly with alternates")

        ids = self.expected_policy_ids
        if len(ids) != len(set(ids)) or any(not p.strip() for p in ids):
            problems.append("expected_policy_ids must be unique, non-empty strings")
        if not is_unknown and not ids:
            problems.append("a classifiable ticket needs at least one expected_policy_id")

        if self.slice not in NO_RATIONALE_SLICES and len(self.rationale) < 10:
            problems.append("this slice needs a written rationale (>= 10 characters)")

        pii = find_pii(self.message)
        if self.customer_metadata:
            pii += find_pii(json.dumps(self.customer_metadata, default=str))
        if pii:
            problems.append(f"possible real personal data ({', '.join(sorted(set(pii)))})")

        if problems:
            raise ValueError("; ".join(problems))
        return self


# --- loading ----------------------------------------------------------------------------------


def normalized_bytes(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


def dataset_sha256(path: Path) -> str:
    """Hash of the file with CRLF normalised to LF, so it is stable across checkouts."""
    return hashlib.sha256(normalized_bytes(path)).hexdigest()


def policy_ids_from_knowledge_base(knowledge_base_dir: Path) -> set[str]:
    """``policy_id`` values in the policy documents' front matter (read-only, no index needed)."""
    ids: set[str] = set()
    for path in sorted(knowledge_base_dir.glob("*.md")):
        head = path.read_text(encoding="utf-8").splitlines()[:15]
        for line in head:
            match = re.match(r"policy_id:\s*(\S+)", line)
            if match:
                ids.add(match.group(1))
    return ids


def load_triage_dataset(
    path: Path,
    *,
    expected_split: Split | None = None,
    valid_policy_ids: Iterable[str] | None = None,
) -> list[TriageEvalRecord]:
    """Load and validate a JSONL dataset; every problem is reported together (no PII in output)."""
    valid = set(valid_policy_ids) if valid_policy_ids is not None else None
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise EvaluationError(f"Cannot read {path.name} ({type(exc).__name__}).") from exc

    records: list[TriageEvalRecord] = []
    problems: list[str] = []
    seen: set[str] = set()
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = TriageEvalRecord.model_validate(json.loads(line))
        except json.JSONDecodeError:
            problems.append(f"line {number}: not valid JSON")
            continue
        except ValidationError as exc:
            detail = "; ".join(
                "{}: {}".format(
                    ".".join(map(str, e["loc"])) or "record",
                    e["msg"].removeprefix("Value error, "),
                )
                for e in exc.errors()
            )
            problems.append(f"line {number}: {detail}")
            continue
        if record.ticket_id in seen:
            problems.append(f"line {number}: duplicate ticket_id {record.ticket_id}")
        seen.add(record.ticket_id)
        if expected_split is not None and record.split is not expected_split:
            problems.append(f"line {number} ({record.ticket_id}): split is not {expected_split}")
        if valid is not None:
            unknown = [p for p in record.expected_policy_ids if p not in valid]
            if unknown:
                problems.append(
                    f"line {number} ({record.ticket_id}): unknown policy id(s) {unknown}"
                )
        records.append(record)

    if not records and not problems:
        problems.append("the dataset contains no records")
    if problems:
        raise EvaluationError(
            f"{len(problems)} problem(s) in {path.name}:\n  - " + "\n  - ".join(problems)
        )
    return records


# --- distributions ----------------------------------------------------------------------------


def distribution(records: Sequence[TriageEvalRecord]) -> dict[str, Any]:
    """Counts used by the manifest and the integrity tests (keys sorted for stable output)."""
    by_category = Counter(r.expected_category.value for r in records)
    by_slice = Counter(r.slice.value for r in records)
    by_basis = Counter(b.value for r in records for b in r.review_basis)
    return {
        "records": len(records),
        "by_category": dict(sorted(by_category.items())),
        "by_slice": dict(sorted(by_slice.items())),
        "requires_human_review_true": sum(r.expected_requires_human_review for r in records),
        "by_review_basis": dict(sorted(by_basis.items())),
        "with_acceptable_alternates": sum(bool(r.acceptable_alternates) for r in records),
        "with_customer_metadata": sum(r.customer_metadata is not None for r in records),
        "by_annotation_status": dict(
            sorted(Counter(r.annotation_status.value for r in records).items())
        ),
    }


# --- leakage checks ---------------------------------------------------------------------------

_WORD = re.compile(r"[a-z0-9']+")


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _shingles(words: Sequence[str], n: int) -> set[tuple[str, ...]]:
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def jaccard_similarity(a: str, b: str, *, n: int = 3) -> float:
    """Jaccard similarity of the two texts' word 3-gram sets (1.0 = identical wording)."""
    sa, sb = _shingles(_words(a), n), _shingles(_words(b), n)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def find_near_duplicates(
    records: Sequence[TriageEvalRecord],
    references: Mapping[str, str],
    *,
    threshold: float = 0.5,
) -> list[tuple[str, str, float]]:
    """Records whose wording is close to a reference text or to another record.

    ``references`` maps a label (for example ``"sanity:S07"``) to text that the test set must
    not duplicate. Returns ``(ticket_id, other_label, similarity)`` sorted by id.
    """
    found: list[tuple[str, str, float]] = []
    for record in records:
        for label, text in references.items():
            score = jaccard_similarity(record.message, text)
            if score >= threshold:
                found.append((record.ticket_id, label, round(score, 3)))
    for i, first in enumerate(records):
        for second in records[i + 1 :]:
            score = jaccard_similarity(first.message, second.message)
            if score >= threshold:
                found.append((first.ticket_id, second.ticket_id, round(score, 3)))
    return sorted(found)


def find_policy_text_overlap(
    records: Sequence[TriageEvalRecord], policy_texts: Mapping[str, str], *, run_length: int = 8
) -> list[tuple[str, str]]:
    """Tickets that share a ``run_length``-word sequence with a policy document (copied wording)."""
    policy_grams = {
        name: _shingles(_words(text), run_length) for name, text in policy_texts.items()
    }
    found: list[tuple[str, str]] = []
    for record in records:
        words = _words(record.message)
        if len(words) < run_length:
            continue
        grams = _shingles(words, run_length)
        for name, policy in policy_grams.items():
            if grams & policy:
                found.append((record.ticket_id, name))
    return sorted(found)


# --- manifest ---------------------------------------------------------------------------------


def build_manifest(
    test_path: Path,
    dev_path: Path,
    *,
    valid_policy_ids: Iterable[str],
    created: date,
    previous: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Describe the dataset files. Annotation/review fields are carried over from ``previous``."""
    test = load_triage_dataset(
        test_path, expected_split=Split.TEST, valid_policy_ids=valid_policy_ids
    )
    dev = load_triage_dataset(dev_path, expected_split=Split.DEV, valid_policy_ids=valid_policy_ids)
    base = dict(previous) if previous else {}
    return {
        "dataset_version": DATASET_VERSION,
        "created": base.get("created", created.isoformat()),
        "frozen": base.get("frozen", False),
        "freeze_rule": (
            "frozen may be true only after every record is annotation_status=human_reviewed and "
            "human_review.status is complete; a frozen file must never be edited "
            "(make a new version)"
        ),
        "taxonomy": {
            "source": "customer_support.schemas.TriageCategory",
            "categories": [c.value for c in TriageCategory],
        },
        "sha256_basis": SHA256_BASIS,
        "files": {
            "test": {
                "path": test_path.name,
                "sha256": dataset_sha256(test_path),
                "records": len(test),
            },
            "dev": {"path": dev_path.name, "sha256": dataset_sha256(dev_path), "records": len(dev)},
        },
        "distribution": {"test": distribution(test), "dev": distribution(dev)},
        "annotation": base.get(
            "annotation",
            {
                "guidelines": "docs/evaluation/labeling_guidelines.md",
                "drafted_by": "LLM-assisted draft; labels are NOT ground truth until human review",
                "labels_never_derived_from": "predictions of the system under test",
                "human_review": {
                    "status": "pending",
                    "reviewer": None,
                    "date": None,
                    "records_reviewed": 0,
                    "cohens_kappa_category": None,
                    "disagreements_resolved": None,
                },
            },
        ),
        "evaluation_plan": base.get(
            "evaluation_plan",
            {
                "baseline": {
                    "provider": "groq",
                    "model": "openai/gpt-oss-20b",
                    "origin": "the project's default model configuration",
                },
                "comparison": {
                    "provider": "groq",
                    "model": "openai/gpt-oss-120b",
                    "reported_separately": True,
                },
                "accuracy_claims": (
                    "none verified. Any claim must name the model, dataset version, scoring rule "
                    "and a confidence interval."
                ),
            },
        ),
        "contamination_log": base.get("contamination_log", []),
    }


def verify_manifest(
    manifest: Mapping[str, Any], test_path: Path, dev_path: Path, *, valid_policy_ids: Iterable[str]
) -> list[str]:
    """Problems found by comparing the manifest with the files (empty list = consistent)."""
    problems: list[str] = []
    valid = set(valid_policy_ids)
    loaded: dict[str, list[TriageEvalRecord]] = {}
    for key, path, split in (("test", test_path, Split.TEST), ("dev", dev_path, Split.DEV)):
        entry = manifest.get("files", {}).get(key, {})
        loaded[key] = load_triage_dataset(path, expected_split=split, valid_policy_ids=valid)
        if entry.get("sha256") != dataset_sha256(path):
            problems.append(f"{key}: sha256 does not match the file")
        if entry.get("records") != len(loaded[key]):
            problems.append(f"{key}: record count does not match the file")
        if manifest.get("distribution", {}).get(key) != distribution(loaded[key]):
            problems.append(f"{key}: distribution does not match the file")
    if manifest.get("dataset_version") != DATASET_VERSION:
        problems.append("dataset_version mismatch")
    overlap = {r.ticket_id for r in loaded["test"]} & {r.ticket_id for r in loaded["dev"]}
    if overlap:
        problems.append("test and dev share ticket ids")
    ai_reviewed = sum(
        r.annotation_status is AnnotationStatus.AI_REVIEWED for rs in loaded.values() for r in rs
    )
    if ai_reviewed:
        # Provenance must be explicit: an AI review is recorded and never passed off as human.
        ai_block = manifest.get("annotation", {}).get("ai_review")
        if not isinstance(ai_block, dict):
            problems.append("ai_reviewed records need an annotation.ai_review block")
        else:
            if ai_block.get("human_validated") is not False:
                problems.append("annotation.ai_review.human_validated must be false")
            if ai_block.get("records_reviewed") != ai_reviewed:
                problems.append("annotation.ai_review.records_reviewed does not match the files")
    if manifest.get("frozen"):
        review = manifest.get("annotation", {}).get("human_review", {})
        if review.get("status") != "complete":
            problems.append("frozen requires human_review.status == complete")
        if any(
            r.annotation_status is not AnnotationStatus.HUMAN_REVIEWED
            for rs in loaded.values()
            for r in rs
        ):
            problems.append("frozen requires every record to be human_reviewed")
    return problems


# --- command line (offline) -------------------------------------------------------------------


def _default_dirs() -> tuple[Path, Path]:
    from customer_support.config import DEFAULT_PROJECT_ROOT

    return (
        DEFAULT_PROJECT_ROOT / "data" / "evaluation",
        DEFAULT_PROJECT_ROOT / "data" / "knowledge_base",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m customer_support.evaluation.triage_dataset",
        description="Offline checks of the triage evaluation dataset (no LLM calls).",
    )
    parser.add_argument("command", choices=["check", "manifest"])
    parser.add_argument("--eval-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    eval_dir, kb_dir = _default_dirs()
    eval_dir = args.eval_dir or eval_dir
    test_path, dev_path = eval_dir / TEST_FILENAME, eval_dir / DEV_FILENAME
    manifest_path = eval_dir / MANIFEST_FILENAME
    policy_ids = policy_ids_from_knowledge_base(kb_dir)

    try:
        if args.command == "manifest":
            previous = (
                json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest_path.exists()
                else None
            )
            if previous and previous.get("frozen"):
                raise EvaluationError(
                    "The manifest is frozen; create a new dataset version instead."
                )
            manifest = build_manifest(
                test_path,
                dev_path,
                valid_policy_ids=policy_ids,
                created=date.today(),
                previous=previous,
            )
            manifest_path.write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
            )
            print(f"Wrote {manifest_path.name}")
            return 0
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        problems = verify_manifest(manifest, test_path, dev_path, valid_policy_ids=policy_ids)
    except (EvaluationError, OSError, json.JSONDecodeError) as exc:
        print(f"Problem: {exc}")
        return 1
    for problem in problems:
        print(f"Problem: {problem}")
    if not problems:
        test_info = manifest["distribution"]["test"]
        print(f"OK: {test_info['records']} test records, frozen={manifest['frozen']}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
