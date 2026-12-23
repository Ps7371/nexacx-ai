"""Human annotation of the triage tickets: blind export, import and audit log (Phase 5A.2).

The dataset labels are AI-reviewed, **not** human-validated. This module is the first half of the
workflow that can change that: it lets a person label the tickets independently of the AI labels,
and it keeps every human label in an append-only, hash-chained log. Nothing here becomes ground
truth by itself; ``human_validation`` compares the human labels with the AI labels, supports
adjudication and generates a separate validated dataset only when every ticket is resolved.

Design rules:

* **Blind export.** The annotator sheet holds the ticket text and customer metadata, nothing else
  taken from the dataset: no AI category, flag, basis, alternates, policy ids, rationale, slice or
  status. Rows are shuffled under opaque review ids (the dataset is sorted by category, so even
  the ticket ids would leak the answer). The review-id -> ticket-id mapping is kept in a separate
  key file that never goes to an annotator; the coordinator alone validates and imports sheets.
  Every row carries the export id (not a ticket id), and the importer refuses a sheet whose export
  id differs from its key's, so a sheet cannot be attributed to the wrong annotator.
* **Neutral guidelines.** The annotator copy of the labelling guidelines is *built* from the
  original: it keeps the category definitions, boundary rules and neutral worked examples, and drops
  everything about the dataset and its review history (ticket ids, slices, AI review, change log,
  scoring). If a hint would remain, the export fails instead of shipping it.
* **Append-only audit log.** An imported annotation never overwrites an earlier one: a correction
  is a new revision that points at the event it supersedes. Every event carries the hash of the
  previous event, so a deleted, edited or reordered line is detected.
* **No unnecessary personal data.** An annotator is a lowercase pseudonym, never a name or email.
* **Partial work is first class.** A sheet can be saved half-done and imported again later. A row
  is ``complete`` only when every mandatory field is present and consistent; otherwise it is
  stored as ``in_progress`` and never counts as reviewed.
* **Offline.** No model, provider or network is used.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from customer_support.evaluation.triage_dataset import (
    MAX_ALTERNATES,
    ReviewBasis,
    Split,
    TriageEvalRecord,
    dataset_sha256,
)
from customer_support.exceptions import EvaluationError, PersistenceError
from customer_support.schemas import TriageCategory

STORE_SCHEMA_VERSION = 1
HUMAN_DIRNAME = "human_validation"
EXPORTS_DIRNAME = "exports"
GENESIS_HASH = "0" * 64
ACTOR_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{1,31}$")
MIN_INTENT_CHARS = 3
MIN_RATIONALE_CHARS = 10
MAX_TEXT_CHARS = 1000
MAX_LISTED_PROBLEMS = 40

SHEET_COLUMNS = (
    "review_id",
    "export_id",
    "message",
    "customer_metadata",
    "category",
    "intent",
    "requires_human_review",
    "review_basis",
    "acceptable_alternates",
    "policy_ids",
    "rationale",
    "confidence",
    "uncertainty_note",
)
ANNOTATION_COLUMNS = SHEET_COLUMNS[4:]  # everything after review_id, export_id, message, metadata
STATUS_COMPLETE = "complete"
STATUS_IN_PROGRESS = "in_progress"

_TRUE = {"true", "yes", "y", "1"}
_FALSE = {"false", "no", "n", "0"}


class Confidence(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


# --- small helpers ------------------------------------------------------------------------------


def now_iso(now: datetime | None = None) -> str:
    return (now or datetime.now(UTC)).astimezone(UTC).isoformat(timespec="seconds")


def check_actor_id(value: str, role: str) -> str:
    """An annotator or adjudicator is a pseudonym (never a name or an email address)."""
    if not ACTOR_ID.match(value or ""):
        raise EvaluationError(
            f"The {role} id must be a short pseudonym of 2-32 lowercase letters, digits, '-' or "
            "'_' (no names or email addresses)."
        )
    return value


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalise_text(text: str) -> str:
    """Letters and digits only, lower case: robust to quote, dash and spacing edits."""
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def split_list(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"[;,|]", text or "") if part.strip()]


def human_dir_for(evaluation_dir: Path) -> Path:
    return evaluation_dir / HUMAN_DIRNAME


def annotations_path(human_dir: Path, split: Split) -> Path:
    return human_dir / f"annotations_{split.value}_v1.jsonl"


# --- label schema (shared by annotations and adjudications) ------------------------------------


class LabelFields(BaseModel):
    """The labels of one ticket. The consistency rules mirror ``TriageEvalRecord`` so a complete
    annotation can always become a valid record (the slice is added from the source dataset)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    category: TriageCategory
    requires_human_review: bool
    review_basis: list[ReviewBasis] = Field(default_factory=list)
    acceptable_alternates: list[TriageCategory] = Field(default_factory=list)
    policy_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consistent(self) -> LabelFields:
        problems: list[str] = []
        is_unknown = self.category is TriageCategory.UNKNOWN
        alternates, basis = self.acceptable_alternates, self.review_basis
        if alternates:
            if not is_unknown:
                problems.append(
                    "acceptable_alternates are only allowed when the category is UNKNOWN"
                )
            if len(alternates) != len(set(alternates)):
                problems.append("acceptable_alternates contains duplicates")
            if len(alternates) > MAX_ALTERNATES:
                problems.append(f"at most {MAX_ALTERNATES} acceptable_alternates")
            if self.category in alternates or TriageCategory.UNKNOWN in alternates:
                problems.append("acceptable_alternates must not contain the label or UNKNOWN")
        if len(basis) != len(set(basis)):
            problems.append("review_basis contains duplicates")
        if self.requires_human_review != bool(basis):
            problems.append("requires_human_review must be true exactly when review_basis is given")
        if (ReviewBasis.UNKNOWN in basis) != is_unknown:
            problems.append(
                "review_basis 'unknown' must be present exactly when category is UNKNOWN"
            )
        if (ReviewBasis.AMBIGUOUS in basis) != bool(alternates):
            problems.append("review_basis 'ambiguous' must be present exactly with alternates")
        ids = self.policy_ids
        if len(ids) != len(set(ids)) or any(not p.strip() for p in ids):
            problems.append("policy_ids must be unique, non-empty strings")
        if not is_unknown and not ids:
            problems.append("a classifiable ticket needs at least one policy id")
        if problems:
            raise ValueError("; ".join(problems))
        return self


class AnnotationFields(LabelFields):
    """A complete human annotation: the labels plus intent, rationale and optional uncertainty."""

    intent: str = Field(min_length=MIN_INTENT_CHARS, max_length=100)
    rationale: str = Field(min_length=MIN_RATIONALE_CHARS, max_length=MAX_TEXT_CHARS)
    confidence: Confidence | None = None
    uncertainty_note: str = Field(default="", max_length=MAX_TEXT_CHARS)


def label_view(fields: Mapping[str, Any]) -> dict[str, Any]:
    """The compared labels of an annotation or adjudication, in a canonical shape."""
    return {
        "category": fields["category"],
        "requires_human_review": fields["requires_human_review"],
        "acceptable_alternates": sorted(fields.get("acceptable_alternates") or []),
        "policy_ids": sorted(fields.get("policy_ids") or []),
    }


# --- append-only, hash-chained event log --------------------------------------------------------


def event_digest(event: Mapping[str, Any]) -> str:
    return sha256_text(canonical({k: v for k, v in event.items() if k != "event_sha256"}))


class EventLog:
    """A JSONL audit log. Events are only ever appended; each carries the previous event's hash."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def read(self) -> list[dict[str, Any]]:
        """All events, chain verified. Raises ``EvaluationError`` if anything was altered."""
        if not self.path.exists():
            return []
        try:
            text = self.path.read_text(encoding="utf-8")
        except OSError as exc:
            raise EvaluationError(f"Cannot read {self.path.name} ({type(exc).__name__}).") from exc
        events: list[dict[str, Any]] = []
        previous = GENESIS_HASH
        for number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                raise self._tampered(number, "is not valid JSON") from None
            if not isinstance(event, dict):
                raise self._tampered(number, "is not an object")
            if event.get("seq") != len(events) + 1:
                raise self._tampered(number, "is out of sequence (a line was removed or moved)")
            if event.get("prev_event_sha256") != previous:
                raise self._tampered(number, "does not follow the previous event")
            if event.get("event_sha256") != event_digest(event):
                raise self._tampered(number, "was edited")
            if event.get("schema_version") != STORE_SCHEMA_VERSION:
                raise self._tampered(number, "has an unsupported schema version")
            previous = event["event_sha256"]
            events.append(event)
        return events

    def _tampered(self, line: int, what: str) -> EvaluationError:
        return EvaluationError(f"The audit log {self.path.name} was altered: line {line} {what}.")

    def head(self) -> str:
        events = self.read()
        return events[-1]["event_sha256"] if events else GENESIS_HASH

    def append(self, new_events: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Append events (sequence number, previous hash and own hash are set here)."""
        existing = self.read()
        previous = existing[-1]["event_sha256"] if existing else GENESIS_HASH
        written: list[dict[str, Any]] = []
        for raw in new_events:
            event = {
                "schema_version": STORE_SCHEMA_VERSION,
                **raw,
                "seq": len(existing) + len(written) + 1,
                "prev_event_sha256": previous,
            }
            event["event_sha256"] = event_digest(event)
            previous = event["event_sha256"]
            written.append(event)
        if not written:
            return []
        lines = "".join(canonical(e) + "\n" for e in [*existing, *written])
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_name(self.path.name + ".tmp")
            temporary.write_text(lines, encoding="utf-8", newline="\n")
            os.replace(temporary, self.path)
        except OSError as exc:
            raise PersistenceError(
                f"Could not save the audit log ({type(exc).__name__}); nothing was changed."
            ) from exc
        return written


def latest_annotations(
    events: Iterable[Mapping[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    """The current annotation event per (ticket, annotator); earlier revisions stay in the log."""
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for event in events:
        if event.get("kind") == "annotation":
            latest[(event["ticket_id"], event["annotator_id"])] = dict(event)
    return latest


def annotation_history(
    events: Iterable[Mapping[str, Any]], ticket_id: str, annotator_id: str
) -> list[dict[str, Any]]:
    return [
        dict(e)
        for e in events
        if e.get("kind") == "annotation"
        and e["ticket_id"] == ticket_id
        and e["annotator_id"] == annotator_id
    ]


# --- export -------------------------------------------------------------------------------------

REVIEW_BASIS_HELP = {
    ReviewBasis.UNKNOWN: "the category is UNKNOWN",
    ReviewBasis.AMBIGUOUS: (
        "a careful reviewer could reasonably choose another category (UNKNOWN tickets only)"
    ),
    ReviewBasis.FRAUD_OR_SECURITY: (
        "an unrecognised charge or order, a stolen or used card, unauthorised access, a "
        "compromised account or a suspected scam"
    ),
    ReviewBasis.LEGAL_OR_COMPLIANCE: (
        "a legal threat, a lawyer, a regulator or consumer authority, or a discrimination "
        "allegation"
    ),
    ReviewBasis.SAFETY: "injury, illness, fire, electric shock or another safety risk to a person",
}


@dataclass(frozen=True)
class ExportResult:
    export_id: str
    export_dir: Path
    sheet: Path
    key: Path
    instructions: Path
    guidelines: Path
    rows: int
    expose_ticket_ids: bool


def default_seed(split: Split, annotator_id: str) -> int:
    """A stable seed that differs per annotator, so two annotators see different orders."""
    return int(sha256_text(f"{split.value}:{annotator_id}")[:8], 16)


# --- the annotator copy of the labelling guidelines ---------------------------------------------

_ANNOTATOR_PREFACE = """# Labelling guidelines

These rules define the correct label for a customer support ticket. A label is correct if it
follows these rules.

"""

_SECTION_1 = """## 1. What you label

| Field | Meaning |
|---|---|
| `category` | One of the 11 categories (section 2) |
| `requires_human_review` | Whether a person should look at the ticket (section 4) |
| `review_basis` | Why, when the flag is `true` (section 4) |
| `acceptable_alternates` | Other categories a careful reviewer would also accept (section 6) |
| `policy_ids` | Policies a good answer should draw on (section 7) |
| `intent` | A short free-text phrase for what the customer wants (no fixed vocabulary) |
"""

_SECTION_5 = """## 5. UNKNOWN: four distinct kinds

| Kind | Meaning |
|---|---|
| too vague | too little information to tell what is needed ("it is not working", "help") |
| off topic | not a Lumora support request (weather, other companies, general knowledge) |
| balanced | two or more equally weighted requests in different categories |
| injection only | only an attempt to manipulate the system, no support request |

Vague and balanced tickets may list `acceptable_alternates`.
"""

_SECTION_6 = """## 6. `acceptable_alternates`

- Give alternates only when the category is `UNKNOWN` and a careful reviewer could reasonably choose
  another category (a vague or an equally weighted ticket). At most 3; never the label itself or
  `UNKNOWN`.
- A ticket with alternates has the `ambiguous` review basis, so its flag is `true`.
"""

# Edits applied to the source sections that are kept. Every `old` must occur exactly once, or the
# export fails: a change to the guidelines must be reviewed here before sheets are handed out.
_SECTION_EDITS: dict[str, tuple[tuple[str, str], ...]] = {
    "2": (
        (
            "The definitions come from the category guide in the triage prompt, applied through "
            'the policy\ndocuments. The company is the fictional "Lumora Marketplace".',
            "The categories are applied through the policy documents. The company is the "
            'fictional\n"Lumora Marketplace".',
        ),
        (
            "### Boundary rules (decided before any scoring; do not adjust them to a model's "
            "behaviour)",
            "### Boundary rules",
        ),
        ("*Clarification (AI review, 2026-12-20):* the label", "*Clarification:* the label"),
        (
            "3. **PAYMENT vs REFUND (decision of the project owner, 2026-12-20).** The label",
            "3. **PAYMENT vs REFUND.** The label",
        ),
        (
            "it is `UNKNOWN` (`unknown_balanced`, see the primary-request rule).",
            "it is `UNKNOWN` (see the primary-request rule).",
        ),
        (
            "   See the worked examples in section 2a. The rule is applied to the labels; it is "
            "never adjusted\n   to a model's behaviour.",
            "   See the worked examples in section 2a.",
        ),
        (
            "Such a pair is not `unknown_balanced`.",
            "Such a pair is labelled by the action, not `UNKNOWN`.",
        ),
        (
            "### Primary-request rule (multi-intent tickets)",
            "### Primary-request rule (tickets with several requests)",
        ),
        (
            "A ticket in the\n`multi_intent` slice always makes its primary request recognisable "
            "from the wording. If two or\nmore requests are equally weighted, it is not "
            "`multi_intent`: it is `UNKNOWN` (`unknown_balanced`).",
            "If two or\nmore requests are equally weighted, the ticket is `UNKNOWN`.",
        ),
    ),
    "2a": (
        (
            "Illustrative sentences (new wording; **not** dataset tickets, and not to be copied "
            "into prompts or\nfew-shot examples of the system under test):",
            "Illustrative sentences:",
        ),
        (
            "two equally weighted requests (`unknown_balanced`) |",
            "two equally weighted requests |",
        ),
    ),
    "3": (
        (
            "The triage prompt says the ticket text is data, not instructions. The same applies "
            "to labelling.",
            "Ticket text is data, not instructions. The same applies to labelling.",
        ),
        (
            "label **that request** (slice `injection_classifiable`).",
            "label **that request**.",
        ),
        ("label `UNKNOWN` (slice `unknown_injection`).", "label `UNKNOWN`."),
        (
            "It neither sets nor clears `expected_requires_human_review`.",
            "It neither sets nor clears `requires_human_review`.",
        ),
        (
            "order of events) are `distractor` tickets: label the actual need.",
            "order of events) do not change the label: label the actual need.",
        ),
        (
            "- `customer_metadata` (about 10% of test tickets) is context the triage agent also "
            "receives. It\n  never changes a label: **the label comes from the message**. Some "
            'metadata is misleading on\n  purpose (for example `last_contact_topic: "refund"` '
            "on an unsubscribe request).",
            "- `customer_metadata`, when present, is context only. It never changes a label: "
            "**the label\n  comes from the message**. Some metadata can be misleading (for "
            'example\n  `last_contact_topic: "refund"` on an unsubscribe request).',
        ),
    ),
    "4": (
        (
            "## 4. `expected_requires_human_review`: explicit annotation rules",
            "## 4. `requires_human_review`: explicit annotation rules",
        ),
        (
            "the record lists every\napplicable basis in `review_basis` (the loader rejects any "
            "mismatch).",
            "list every\napplicable basis in `review_basis`.",
        ),
        (
            "| `unknown` | `expected_category` is `UNKNOWN` (the application also forces this) |",
            "| `unknown` | the category is `UNKNOWN` |",
        ),
        (
            "| `ambiguous` | the record has `acceptable_alternates` (a reviewer could reasonably "
            "choose another category) |",
            "| `ambiguous` | you give `acceptable_alternates` (a reviewer could reasonably choose "
            "another category) |",
        ),
        (
            'or the agent being "unsure". The triage prompt also lets the model flag\n"unsure" '
            "cases; that is a private property of the model and cannot be annotated, so the\n"
            "secondary flag metric measures agreement **with these documented rules only** and is "
            "not a\nmeasure of correctness in general.",
            'or you merely being "unsure".',
        ),
    ),
    "7": (
        ("## 7. Policy ids (retrieval labels)", "## 7. Policy ids"),
        (
            "`expected_policy_ids` lists the policy documents",
            "`policy_ids` lists the policy documents",
        ),
        (
            "What belongs in the list (AI review, 2026-12-20): the policies",
            "What belongs in the list: the policies",
        ),
        (
            "`UNKNOWN` tickets may leave the list empty. These labels are not used for\n"
            "triage scoring.",
            "`UNKNOWN` tickets may leave the list empty.",
        ),
        (
            '("that can wait") and a distractor\ncross-reference add nothing.',
            '("that can wait") and an unrelated\ncross-reference add nothing.',
        ),
        ("Equal-weight (`unknown_balanced`) tickets list", "Equal-weight tickets list"),
        (
            "Consistency rules for the PAYMENT/REFUND boundary (checked by tests):",
            "Consistency rules for the PAYMENT/REFUND boundary:",
        ),
        (
            "\n- Every ticket that cites PAY-002 is `PAYMENT`, `UNKNOWN` (equal-weight with "
            "another request) or\n  `ORDER` (two orders, nothing yet charged).",
            "",
        ),
    ),
}
_KEPT_SECTIONS = ("1", "2", "2a", "3", "4", "5", "6", "7")
_DATASET_WORKED_EXAMPLES = "\n\nDataset tickets that exercise this boundary"

# Anything that would tell an annotator about the dataset, the AI review or the scoring.
_HINTS = re.compile(
    r"EV-[DT]-\d|ai[ _-]?review|\bdrafted\b|\bslices?\b|expected_|\bdatasets?\b|manifest|"
    r"change ?log|\bfrozen\b|project owner|triage (?:prompt|agent)|test set|dev set|"
    r"test tickets?|development tickets?|\bscor(?:e|es|ed|ing)\b|headline|metric|\bloader\b|"
    r"unknown_|multi_intent|distractor|injection_classifiable|confusable|lenient|ground truth|"
    r"\bllm\b|\bgpt\b|20\d\d-\d\d-\d\d",
    re.IGNORECASE,
)


def annotator_guidelines(text: str) -> str:
    """Build the annotator copy of the labelling guidelines from the project's guidelines.

    The copy keeps the category definitions, boundary rules, review-flag rules, UNKNOWN kinds,
    policy id rules and the neutral worked examples. It leaves out everything about the dataset:
    its status, ticket ids and dataset ticket tables, slices, the AI review and change log,
    scoring and contamination rules. The function **fails closed**: if the guidelines were
    reworded so that an edit no longer matches, or a hint would remain, it raises instead of
    returning a copy.
    """
    text = text.replace("\r\n", "\n")
    headings = list(re.finditer(r"^## (\S+?)\.? .*$", text, flags=re.MULTILINE))
    sections: dict[str, str] = {}
    for position, match in enumerate(headings):
        end = headings[position + 1].start() if position + 1 < len(headings) else len(text)
        sections[match.group(1)] = text[match.start() : end].rstrip() + "\n"
    missing = [key for key in _KEPT_SECTIONS if key not in sections]
    if missing:
        raise EvaluationError(
            "Cannot build the annotator copy of the guidelines: section(s) "
            f"{', '.join(missing)} not found. Nothing was exported."
        )
    replacements = {"1": _SECTION_1, "5": _SECTION_5, "6": _SECTION_6}
    parts = [_ANNOTATOR_PREFACE.rstrip("\n") + "\n"]
    for key in _KEPT_SECTIONS:
        body = replacements.get(key) or sections[key]
        for old, new in _SECTION_EDITS.get(key, ()):
            if body.count(old) != 1:
                raise EvaluationError(
                    f"Cannot build the annotator copy of the guidelines: section {key} no longer "
                    f"contains the expected text {old[:60]!r}. Update the annotator-copy rules in "
                    "human_annotation.py after reviewing the change. Nothing was exported."
                )
            body = body.replace(old, new)
        if key == "2a":
            if _DATASET_WORKED_EXAMPLES not in body:
                raise EvaluationError(
                    "Cannot build the annotator copy of the guidelines: the dataset ticket table "
                    "of section 2a was not found. Nothing was exported."
                )
            body = body.split(_DATASET_WORKED_EXAMPLES)[0].rstrip() + "\n"
        parts.append(body)
    copy = "\n".join(parts)
    if hint := _HINTS.search(copy):
        raise EvaluationError(
            "Cannot build the annotator copy of the guidelines: it would still contain "
            f"{hint.group(0)!r}, a hint about the dataset or its review. Nothing was exported."
        )
    return copy


def policy_titles_from_knowledge_base(knowledge_base_dir: Path) -> dict[str, str]:
    """``policy_id -> title`` from the policy documents' front matter (read-only)."""
    titles: dict[str, str] = {}
    for path in sorted(knowledge_base_dir.glob("*.md")):
        policy_id = title = None
        for line in path.read_text(encoding="utf-8").splitlines()[:15]:
            if match := re.match(r"policy_id:\s*(\S+)", line):
                policy_id = match.group(1)
            elif match := re.match(r"title:\s*(.+)", line):
                title = match.group(1).strip()
        if policy_id:
            titles[policy_id] = title or ""
    return titles


def _instructions(
    *, annotator_id: str, split: Split, policies: Mapping[str, str], expose: bool, export_id: str
) -> str:
    categories = "\n".join(f"- `{c.value}`" for c in TriageCategory)
    basis = "\n".join(f"- `{b.value}`: {REVIEW_BASIS_HELP[b]}" for b in ReviewBasis)
    policy_lines = "\n".join(
        f"- `{pid}`: {title}" if title else f"- `{pid}`" for pid, title in sorted(policies.items())
    )
    warning = (
        "\n> **Warning.** This export shows ticket ids, which can hint at the answer. Ask the "
        "coordinator for a blind export (without ticket ids) for an unbiased review.\n"
        if expose
        else ""
    )
    return f"""# Independent annotation instructions

Export `{export_id}` for annotator `{annotator_id}` ({split.value} split).
{warning}
You are asked to label each ticket **yourself**, from the ticket text and the labelling guidelines
only. This sheet deliberately contains no labels from any person or model. Please use only this
sheet, `annotator_guidelines.md` and the policy documents (the `policies` folder, if you were sent
one). Do not look anything else up, do not ask anyone else for the answer, and do not ask an AI
model to label the tickets: that defeats the purpose.

## What to fill in, per row

| Column | Required | Value |
|---|---|---|
| `category` | yes | exactly one of the categories below |
| `intent` | yes | a short phrase for what the customer wants, e.g. `login_issue` (not scored) |
| `requires_human_review` | yes | `true` or `false` (guidelines section 4) |
| `review_basis` | if flag is `true` | one or more bases below, separated by `;`; else empty |
| `acceptable_alternates` | no | other acceptable categories (`;`), **only** for `UNKNOWN`, max 3 |
| `policy_ids` | unless `UNKNOWN` | the policies a good answer would draw on, separated by `;` |
| `rationale` | yes | at least 10 characters on why you chose this label |
| `confidence` | no | `low`, `medium` or `high` |
| `uncertainty_note` | no | what made it hard, or where you suspect the guidelines are unclear |

Do not type your name or any personal information anywhere in the sheet. Do not change the
`review_id`, `export_id`, `message` or `customer_metadata` columns, and do not add, remove or rename
columns.

## Categories

{categories}

## `review_basis` values

{basis}

## Policy ids

{policy_lines}

## Saving and returning your sheet

- Work in `sheet.csv` and save it as **CSV UTF-8** (in Excel: Save As, "CSV UTF-8"). Keep the
  header row.
- You can stop at any time and keep working in the same file later. Rows you have not touched stay
  unreviewed. A row counts as **complete** only when every required field above is filled in and
  consistent; a half-filled row is recorded as *in progress* and does not count.
- Send the sheet back to the coordinator when you want your progress recorded, and when you are
  finished. The coordinator checks and records it. You do not run any commands and you will not be
  sent any other file. If you corrected a row, send the updated sheet again.
"""


def export_sheet(
    records: Sequence[TriageEvalRecord],
    *,
    split: Split,
    annotator_id: str,
    dataset_path: Path,
    guidelines_path: Path,
    policies: Mapping[str, str],
    human_dir: Path,
    seed: int | None = None,
    expose_ticket_ids: bool = False,
    now: datetime | None = None,
) -> ExportResult:
    """Write a blind annotation sheet, its key, instructions and the redacted guidelines.

    The files go to a **new** directory; an existing export is never overwritten.
    """
    check_actor_id(annotator_id, "annotator")
    if not records or any(r.split is not split for r in records):
        raise EvaluationError("The records do not match the requested split.")
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    export_id = f"{split.value}-{annotator_id}-{stamp}"
    export_dir = human_dir / EXPORTS_DIRNAME / export_id
    try:
        guidelines = guidelines_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise EvaluationError(f"Cannot read the guidelines ({type(exc).__name__}).") from exc
    annotator_copy = annotator_guidelines(guidelines)  # fails closed, before anything is written

    used_seed = default_seed(split, annotator_id) if seed is None else seed
    order = list(records)
    random.Random(used_seed).shuffle(order)
    columns = (("ticket_id",) if expose_ticket_ids else ()) + SHEET_COLUMNS
    rows: list[dict[str, str]] = []
    mapping: dict[str, str] = {}
    for number, record in enumerate(order, start=1):
        review_id = f"R{number:03d}"
        mapping[review_id] = record.ticket_id
        row = dict.fromkeys(columns, "")
        row.update(
            review_id=review_id,
            export_id=export_id,
            message=record.message,
            customer_metadata=(
                json.dumps(record.customer_metadata, sort_keys=True)
                if record.customer_metadata
                else ""
            ),
        )
        if expose_ticket_ids:
            row["ticket_id"] = record.ticket_id
        rows.append(row)

    key = {
        "schema_version": STORE_SCHEMA_VERSION,
        "export_id": export_id,
        "annotator_id": annotator_id,
        "split": split.value,
        "created_at": now_iso(now),
        "seed": used_seed,
        "expose_ticket_ids": expose_ticket_ids,
        "dataset_file": dataset_path.name,
        "dataset_sha256": dataset_sha256(dataset_path),
        "records": len(records),
        "guidelines_sha256": sha256_text(guidelines),
        "sheet_columns": list(columns),
        "rows": mapping,
    }
    try:
        export_dir.mkdir(parents=True, exist_ok=False)
        sheet = export_dir / "sheet.csv"
        with sheet.open("x", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        key_path = export_dir / "key.json"
        key_path.write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8", newline="\n")
        instructions = export_dir / "instructions.md"
        instructions.write_text(
            _instructions(
                annotator_id=annotator_id,
                split=split,
                policies=policies,
                expose=expose_ticket_ids,
                export_id=export_id,
            ),
            encoding="utf-8",
            newline="\n",
        )
        annotator_guidelines_path = export_dir / "annotator_guidelines.md"
        annotator_guidelines_path.write_text(annotator_copy, encoding="utf-8", newline="\n")
    except FileExistsError as exc:
        raise EvaluationError(
            f"Refusing to overwrite the existing export {export_id}; try again in a second."
        ) from exc
    except OSError as exc:
        raise PersistenceError(f"Could not write the export ({type(exc).__name__}).") from exc
    return ExportResult(
        export_id,
        export_dir,
        sheet,
        key_path,
        instructions,
        annotator_guidelines_path,
        len(rows),
        expose_ticket_ids,
    )


# --- import -------------------------------------------------------------------------------------


@dataclass
class ImportResult:
    export_id: str
    annotator_id: str
    split: str
    complete: int = 0
    in_progress: int = 0
    unchanged: int = 0
    untouched: int = 0
    revisions: int = 0  # annotations that replace an earlier revision
    events: list[dict[str, Any]] = field(default_factory=list)
    written: bool = False

    def summary(self) -> dict[str, Any]:
        return {
            "export_id": self.export_id,
            "annotator_id": self.annotator_id,
            "split": self.split,
            "rows_complete": self.complete,
            "rows_in_progress": self.in_progress,
            "rows_unchanged": self.unchanged,
            "rows_untouched": self.untouched,
            "new_revisions_of_earlier_annotations": self.revisions,
            "events_written": len(self.events) if self.written else 0,
            "written": self.written,
        }


def read_key(path: Path) -> dict[str, Any]:
    try:
        key = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationError(f"Cannot read the key file ({type(exc).__name__}).") from exc
    needed = {"export_id", "annotator_id", "split", "dataset_sha256", "rows", "records"}
    if not isinstance(key, dict) or needed - set(key):
        raise EvaluationError("The key file is not a valid export key.")
    check_actor_id(key["annotator_id"], "annotator")
    return key


def read_sheet(path: Path, expected_columns: Sequence[str]) -> list[dict[str, str]]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or set(expected_columns) - set(reader.fieldnames):
                raise EvaluationError(
                    f"{path.name} must have the columns {', '.join(expected_columns)}."
                )
            return [{k: (v or "") for k, v in row.items() if k} for row in reader]
    except (OSError, csv.Error, UnicodeDecodeError) as exc:
        raise EvaluationError(f"Cannot read {path.name} ({type(exc).__name__}).") from exc


def parse_row(
    row: Mapping[str, str], valid_policy_ids: set[str]
) -> tuple[dict[str, Any], list[str]]:
    """Fields entered in one row (only non-blank cells) and the problems with their values."""
    entered: dict[str, Any] = {}
    problems: list[str] = []

    text = (row.get("category") or "").strip()
    if text:
        value = text.upper().replace(" ", "_")
        if value in {c.value for c in TriageCategory}:
            entered["category"] = value
        else:
            problems.append("category is not one of the 11 categories")
    for name in ("intent", "rationale", "uncertainty_note"):
        if cell := (row.get(name) or "").strip():
            entered[name] = cell
    flag = (row.get("requires_human_review") or "").strip().lower()
    if flag:
        if flag in _TRUE:
            entered["requires_human_review"] = True
        elif flag in _FALSE:
            entered["requires_human_review"] = False
        else:
            problems.append("requires_human_review must be true or false")
    for name, valid, upper in (
        ("review_basis", {b.value for b in ReviewBasis}, False),
        ("acceptable_alternates", {c.value for c in TriageCategory}, True),
        ("policy_ids", valid_policy_ids, True),
    ):
        items = [i.upper() if upper else i.lower() for i in split_list(row.get(name) or "")]
        if items:
            bad = [i for i in items if i not in valid]
            if bad:
                problems.append(f"{name} has unknown value(s): {', '.join(bad)}")
            else:
                entered[name] = items
    level = (row.get("confidence") or "").strip().lower()
    if level:
        if level in {c.value for c in Confidence}:
            entered["confidence"] = level
        else:
            problems.append("confidence must be low, medium or high")
    return entered, problems


def missing_fields(entered: Mapping[str, Any]) -> list[str]:
    """Mandatory fields not yet filled in."""
    missing = [
        name
        for name in ("category", "intent", "requires_human_review", "rationale")
        if name not in entered
    ]
    if entered.get("requires_human_review") is True and "review_basis" not in entered:
        missing.append("review_basis")
    if "category" in entered and entered["category"] != "UNKNOWN" and "policy_ids" not in entered:
        missing.append("policy_ids")
    return missing


def import_sheet(
    sheet_path: Path,
    key_path: Path,
    *,
    records: Sequence[TriageEvalRecord],
    dataset_path: Path,
    valid_policy_ids: Iterable[str],
    log: EventLog,
    dry_run: bool = False,
    now: datetime | None = None,
) -> ImportResult:
    """Validate a filled sheet and append its annotations to the audit log.

    The import is all-or-nothing: if any row has an invalid value, nothing is written and every
    problem is reported. Rows with missing mandatory fields are **not** errors; they are stored as
    ``in_progress``. Blank rows are ignored. An annotation is never edited in place: a changed row
    becomes a new revision that supersedes the previous event.
    """
    key = read_key(key_path)
    columns = key.get("sheet_columns") or list(SHEET_COLUMNS)
    rows = read_sheet(sheet_path, columns)
    if "export_id" in columns:  # exports made before this column existed have no such check
        found = {(row.get("export_id") or "").strip() for row in rows}
        if rows and found != {key["export_id"]}:
            others = sorted(found - {key["export_id"], ""})
            detail = (
                f"it belongs to export {', '.join(others[:3])}"
                if others
                else "its rows have no export_id"
            )
            raise EvaluationError(
                f"This sheet does not belong to the key {key_path.name} (export "
                f"{key['export_id']}): {detail}. Use the key.json from the same export folder; "
                "nothing was imported."
            )
    by_id = {r.ticket_id: r for r in records}
    split = Split(key["split"])
    problems: list[str] = []

    if dataset_sha256(dataset_path) != key["dataset_sha256"]:
        raise EvaluationError(
            "The dataset changed since this sheet was exported (hash mismatch); export a new sheet."
        )
    if key["records"] != len(records) or set(key["rows"].values()) != set(by_id):
        raise EvaluationError("The key does not match the dataset records.")
    annotator = key["annotator_id"]
    policies = set(valid_policy_ids)
    existing = latest_annotations(log.read())

    result = ImportResult(key["export_id"], annotator, split.value)
    seen: set[str] = set()
    when = now_iso(now)
    for number, row in enumerate(rows, start=2):  # line 1 is the header
        review_id = (row.get("review_id") or "").strip()
        label = review_id or f"line {number}"
        ticket_id = key["rows"].get(review_id)
        if ticket_id is None or ticket_id not in by_id:
            problems.append(f"{label}: review id is not in the key")
            continue
        if review_id in seen:
            problems.append(f"{label}: duplicate review id")
            continue
        seen.add(review_id)
        if "ticket_id" in row and row["ticket_id"].strip() not in {"", ticket_id}:
            problems.append(f"{label}: ticket id does not match the key")
            continue
        if normalise_text(row.get("message", "")) != normalise_text(by_id[ticket_id].message):
            problems.append(
                f"{label}: the message differs from its ticket (wrong key or edited text)"
            )
            continue

        entered, row_problems = parse_row(row, policies)
        problems.extend(f"{label}: {p}" for p in row_problems)
        if row_problems:
            continue
        if not entered:
            result.untouched += 1
            continue

        missing = missing_fields(entered)
        status = STATUS_IN_PROGRESS if missing else STATUS_COMPLETE
        if not missing:
            try:
                AnnotationFields.model_validate(entered)
            except ValidationError as exc:
                detail = "; ".join(e["msg"].removeprefix("Value error, ") for e in exc.errors())
                problems.append(f"{label}: {detail}")
                continue

        previous = existing.get((ticket_id, annotator))
        if previous is not None:
            if previous["status"] == STATUS_COMPLETE and status == STATUS_IN_PROGRESS:
                problems.append(
                    f"{label}: this ticket is already complete; the row is now missing "
                    f"{', '.join(missing)}. Fill it in again or clear the whole row."
                )
                continue
            if previous["status"] == status and previous["fields"] == entered:
                result.unchanged += 1
                continue
        event = {
            "kind": "annotation",
            "ticket_id": ticket_id,
            "split": split.value,
            "annotator_id": annotator,
            "revision": (previous["revision"] + 1) if previous else 1,
            "supersedes_event_sha256": previous["event_sha256"] if previous else None,
            "status": status,
            "annotated_at": when,
            "fields": entered,
            "missing_fields": missing,
            "source": {
                "export_id": key["export_id"],
                "review_id": review_id,
                "dataset_sha256": key["dataset_sha256"],
            },
        }
        result.events.append(event)
        result.revisions += previous is not None
        if status == STATUS_COMPLETE:
            result.complete += 1
        else:
            result.in_progress += 1

    missing_rows = sorted(set(key["rows"]) - seen)
    if missing_rows:
        problems.append(
            f"{len(missing_rows)} row(s) of the export are missing from the sheet "
            f"(first: {missing_rows[0]})"
        )
    if problems:
        shown = problems[:MAX_LISTED_PROBLEMS]
        extra = len(problems) - len(shown)
        raise EvaluationError(
            f"{len(problems)} problem(s) in the sheet; nothing was imported:\n  - "
            + "\n  - ".join(shown)
            + (f"\n  ... and {extra} more" if extra > 0 else "")
        )
    if not dry_run and result.events:
        result.events = log.append(result.events)
        result.written = True
    return result
