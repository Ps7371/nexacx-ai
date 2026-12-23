"""Human validation of the triage labels: states, comparison, adjudication, output (Phase 5A.2).

``human_annotation`` records what people label. This module decides what that means:

* **Ticket states** are computed from the append-only logs, never stored: ``unreviewed``,
  ``in_progress``, ``awaiting_annotators``, ``human_reviewed`` (every completed human annotation
  equals the AI labels), ``needs_adjudication`` (any human differs from the AI or from another
  human) and ``adjudicated`` (a person decided explicitly, with a rationale).
* **A disagreement is never resolved automatically.** Neither the AI label nor a human label is
  selected for the validated dataset until an adjudicator records a decision. An adjudication is
  tied to the exact AI labels and human annotation events it was based on; if any of them changes
  afterwards the adjudication is *stale* and the ticket is unresolved again.
* **The validated dataset is a separate file.** It is generated only when every ticket of a split is
  resolved, in source order, with the existing record schema and the status ``human_reviewed``.
  The source dataset, its manifest and the AI-review changelog are only read, never written.
* **The validation manifest is separate and backward compatible.** The original manifest is not
  changed. ``triage_human_validation_manifest_v1.json`` refers to it by hash, counts the records
  by state and carries the freeze flag. Nothing is described as human-validated until a validated
  dataset exists and verifies.
* **Freezing is explicit** (``freeze_split`` needs a confirmation) and fails unless every check in
  ``verify_validation`` passes.

Nothing here calls a model or provider.
"""

from __future__ import annotations

import csv
import json
import os
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from customer_support.evaluation.classification_metrics import cohen_kappa
from customer_support.evaluation.human_annotation import (
    GENESIS_HASH,
    STATUS_COMPLETE,
    STATUS_IN_PROGRESS,
    EventLog,
    LabelFields,
    annotations_path,
    canonical,
    check_actor_id,
    human_dir_for,
    label_view,
    latest_annotations,
    normalise_text,
    now_iso,
    parse_row,
    read_sheet,
    sha256_text,
)
from customer_support.evaluation.triage_dataset import (
    MANIFEST_FILENAME,
    AnnotationStatus,
    Slice,
    Split,
    TriageEvalRecord,
    dataset_sha256,
    load_triage_dataset,
    policy_ids_from_knowledge_base,
)
from customer_support.exceptions import EvaluationError, PersistenceError
from customer_support.schemas import TriageCategory

VALIDATION_SCHEMA_VERSION = 1
VALIDATION_MANIFEST_FILENAME = "triage_human_validation_manifest_v1.json"
REPORTS_DIRNAME = "reports"
ADJUDICATION_COLUMNS_INFO = (
    "ticket_id",
    "message",
    "disagreeing_fields",
    "ai_category",
    "ai_requires_human_review",
    "ai_review_basis",
    "ai_acceptable_alternates",
    "ai_policy_ids",
    "ai_rationale",
    "human_annotations",
    "fingerprint",
)
ADJUDICATION_COLUMNS_INPUT = (
    "decision",
    "final_category",
    "final_requires_human_review",
    "final_review_basis",
    "final_acceptable_alternates",
    "final_policy_ids",
    "final_slice",
    "final_confusable_with",
    "adjudication_rationale",
)
ADJUDICATION_COLUMNS = ADJUDICATION_COLUMNS_INFO + ADJUDICATION_COLUMNS_INPUT
CUSTOM_LABEL_COLUMNS = ADJUDICATION_COLUMNS_INPUT[
    1:6
]  # the five label columns of a custom decision
MIN_ADJUDICATION_RATIONALE_CHARS = 20
COMPARED_FIELDS = ("category", "requires_human_review", "acceptable_alternates", "policy_ids")
REPORT_LABEL = (
    "AI-VERSUS-HUMAN COMPARISON. The AI labels are not ground truth; agreement between two AI "
    "passes is not human validation."
)
LIMITATIONS = (
    "The tickets are synthetic (LLM-drafted) and follow the project's own category guide, so a "
    "validated dataset measures adherence to that specification, not real customer behaviour.",
    "A single human annotator validates labels but gives no inter-annotator agreement; that is "
    "only reported when two independent annotators have labelled the same tickets, and "
    "independence cannot be verified by the software.",
    "The adjudicator may be the annotator (recorded in the provenance); a decision then has no "
    "second opinion.",
    "No accuracy of the triage agent is verified by this dataset; any claim needs a scored run on "
    "a frozen, validated dataset.",
)


class TicketStateName(StrEnum):
    UNREVIEWED = "unreviewed"
    IN_PROGRESS = "in_progress"
    AWAITING_ANNOTATORS = "awaiting_annotators"  # fewer complete annotations than required
    HUMAN_REVIEWED = "human_reviewed"
    NEEDS_ADJUDICATION = "needs_adjudication"
    ADJUDICATED = "adjudicated"


RESOLVED = frozenset({TicketStateName.HUMAN_REVIEWED, TicketStateName.ADJUDICATED})


# --- paths and logs -----------------------------------------------------------------------------


def adjudications_path(human_dir: Path, split: Split) -> Path:
    return human_dir / f"adjudications_{split.value}_v1.jsonl"


def validated_filename(split: Split) -> str:
    return f"triage_{split.value}_human_validated_v1.jsonl"


def provenance_filename(split: Split) -> str:
    return f"triage_{split.value}_human_validated_v1.provenance.jsonl"


def source_filename(split: Split) -> str:
    return f"triage_{split.value}_v1.jsonl"


def _atomic_write(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


# --- AI labels and fingerprints -----------------------------------------------------------------


def ai_labels(record: TriageEvalRecord) -> dict[str, Any]:
    """The AI-reviewed labels of a source record (what a human is compared with)."""
    return {
        "category": record.expected_category.value,
        "requires_human_review": record.expected_requires_human_review,
        "review_basis": [b.value for b in record.review_basis],
        "acceptable_alternates": [c.value for c in record.acceptable_alternates],
        "policy_ids": list(record.expected_policy_ids),
        "rationale": record.rationale,
        "slice": record.slice.value,
        "annotation_status": record.annotation_status.value,
    }


def _differing(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    left, right = label_view(a), label_view(b)
    return [name for name in COMPARED_FIELDS if left[name] != right[name]]


def fingerprint(
    ai: Mapping[str, Any], source_sha256: str, human_events: Sequence[Mapping[str, Any]]
) -> str:
    """Identifies exactly which AI labels and human annotation events a decision is based on."""
    return sha256_text(
        canonical(
            {
                "ai": label_view(ai),
                "source_sha256": source_sha256,
                "human": sorted((e["annotator_id"], e["event_sha256"]) for e in human_events),
            }
        )
    )


# --- ticket states ------------------------------------------------------------------------------


@dataclass
class TicketState:
    ticket_id: str
    split: str
    state: TicketStateName
    annotators_complete: list[str] = field(default_factory=list)
    annotators_in_progress: list[str] = field(default_factory=list)
    ai_disagreements: dict[str, list[str]] = field(default_factory=dict)  # annotator -> fields
    human_disagreements: list[str] = field(default_factory=list)  # fields where humans differ
    informational_differences: list[str] = field(default_factory=list)  # e.g. review_basis
    fingerprint: str | None = None
    adjudication: dict[str, Any] | None = None  # the valid (current) adjudication event
    stale_adjudication: bool = False
    human_events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def disagreeing_fields(self) -> list[str]:
        fields: set[str] = set(self.human_disagreements)
        for names in self.ai_disagreements.values():
            fields.update(names)
        return [f for f in COMPARED_FIELDS if f in fields]

    @property
    def resolved(self) -> bool:
        return self.state in RESOLVED


def latest_adjudications(events: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for event in events:
        if event.get("kind") == "adjudication":
            latest[event["ticket_id"]] = dict(event)
    return latest


def evaluate_states(
    records: Sequence[TriageEvalRecord],
    annotation_events: Sequence[Mapping[str, Any]],
    adjudication_events: Sequence[Mapping[str, Any]],
    *,
    source_sha256: str,
    min_annotators: int = 1,
) -> list[TicketState]:
    """The state of every ticket, in source order, computed from the logs."""
    if min_annotators < 1:
        raise EvaluationError("min_annotators must be at least 1.")
    current = latest_annotations(annotation_events)
    by_ticket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (ticket_id, _), event in sorted(current.items()):
        by_ticket[ticket_id].append(event)
    adjudications = latest_adjudications(adjudication_events)

    states: list[TicketState] = []
    for record in records:
        events = by_ticket.get(record.ticket_id, [])
        complete = [e for e in events if e["status"] == STATUS_COMPLETE]
        partial = [e for e in events if e["status"] == STATUS_IN_PROGRESS]
        state = TicketState(
            record.ticket_id,
            record.split.value,
            TicketStateName.UNREVIEWED,
            annotators_complete=[e["annotator_id"] for e in complete],
            annotators_in_progress=[e["annotator_id"] for e in partial],
            human_events=complete,
        )
        if not complete:
            if partial:
                state.state = TicketStateName.IN_PROGRESS
            states.append(state)
            continue
        if len(complete) < min_annotators:
            state.state = TicketStateName.AWAITING_ANNOTATORS
            states.append(state)
            continue

        ai = ai_labels(record)
        for event in complete:
            differing = _differing(ai, event["fields"])
            if differing:
                state.ai_disagreements[event["annotator_id"]] = differing
            if sorted(event["fields"].get("review_basis") or []) != sorted(ai["review_basis"]):
                state.informational_differences.append(f"review_basis ({event['annotator_id']})")
        names: set[str] = set()
        for i, first in enumerate(complete):
            for second in complete[i + 1 :]:
                names.update(_differing(first["fields"], second["fields"]))
        state.human_disagreements = [f for f in COMPARED_FIELDS if f in names]
        state.fingerprint = fingerprint(ai, source_sha256, complete)

        if not state.disagreeing_fields:
            state.state = TicketStateName.HUMAN_REVIEWED
        else:
            event = adjudications.get(record.ticket_id)
            if event is not None and event["basis_fingerprint"] == state.fingerprint:
                state.state = TicketStateName.ADJUDICATED
                state.adjudication = event
            else:
                state.state = TicketStateName.NEEDS_ADJUDICATION
                state.stale_adjudication = event is not None
        states.append(state)
    return states


def state_counts(states: Iterable[TicketState]) -> dict[str, int]:
    counts = Counter(s.state.value for s in states)
    return {name.value: counts.get(name.value, 0) for name in TicketStateName}


# --- the final labels of a resolved ticket ------------------------------------------------------


def final_labels(state: TicketState) -> dict[str, Any]:
    """The approved labels: the adjudicated decision, or the (agreed) human annotation."""
    if state.state is TicketStateName.ADJUDICATED and state.adjudication is not None:
        event = state.adjudication
        final = dict(event["final"])
        return {
            "category": final["category"],
            "requires_human_review": final["requires_human_review"],
            "review_basis": list(final.get("review_basis") or []),
            "acceptable_alternates": list(final.get("acceptable_alternates") or []),
            "policy_ids": list(final["policy_ids"]),
            "rationale": event["rationale"],
            "slice": final.get("slice"),
            "confusable_with": final.get("confusable_with"),
        }
    if state.state is TicketStateName.HUMAN_REVIEWED:
        first = sorted(state.human_events, key=lambda e: e["annotator_id"])[0]["fields"]
        return {
            "category": first["category"],
            "requires_human_review": first["requires_human_review"],
            "review_basis": list(first.get("review_basis") or []),
            "acceptable_alternates": list(first.get("acceptable_alternates") or []),
            "policy_ids": list(first.get("policy_ids") or []),
            "rationale": first["rationale"],
            "slice": None,
            "confusable_with": None,
        }
    raise EvaluationError(f"{state.ticket_id} is not resolved ({state.state.value}).")


def build_validated_record(source: TriageEvalRecord, final: Mapping[str, Any]) -> TriageEvalRecord:
    """The validated record: source id, text and metadata, the approved labels, ``human_reviewed``.

    The slice and ``confusable_with`` come from the source unless an adjudicator set them. Raises
    ``ValidationError`` when the approved labels cannot form a valid record for that slice.
    """
    slice_value = Slice(final["slice"]) if final.get("slice") else source.slice
    if final.get("slice") or final.get("confusable_with"):
        confusable = final.get("confusable_with")
    else:
        confusable = source.confusable_with.value if source.confusable_with else None
    if slice_value is not Slice.CONFUSABLE and not final.get("confusable_with"):
        confusable = None
    return TriageEvalRecord.model_validate(
        {
            "ticket_id": source.ticket_id,
            "split": source.split.value,
            "message": source.message,
            "customer_metadata": source.customer_metadata,
            "expected_category": final["category"],
            "expected_requires_human_review": final["requires_human_review"],
            "review_basis": final["review_basis"],
            "slice": slice_value.value,
            "confusable_with": confusable,
            "acceptable_alternates": final["acceptable_alternates"],
            "expected_policy_ids": final["policy_ids"],
            "rationale": final["rationale"],
            "annotation_status": AnnotationStatus.HUMAN_REVIEWED.value,
        }
    )


def _validation_problem(ticket_id: str, exc: ValidationError) -> str:
    detail = "; ".join(e["msg"].removeprefix("Value error, ") for e in exc.errors())
    return f"{ticket_id}: {detail}"


# --- adjudication -------------------------------------------------------------------------------


def _human_cell(state: TicketState) -> str:
    parts = []
    for event in sorted(state.human_events, key=lambda e: e["annotator_id"]):
        f = event["fields"]
        parts.append(
            f"{event['annotator_id']} [r{event['revision']}]: category={f['category']}; "
            f"flag={str(f['requires_human_review']).lower()}; "
            f"basis={';'.join(f.get('review_basis') or [])}; "
            f"alternates={';'.join(f.get('acceptable_alternates') or [])}; "
            f"policy={';'.join(f.get('policy_ids') or [])}; rationale: {f['rationale']}"
        )
    return "\n".join(parts)


def adjudication_rows(
    records: Sequence[TriageEvalRecord],
    states: Sequence[TicketState],
    *,
    include_adjudicated: bool = False,
) -> list[dict[str, str]]:
    """Rows for the adjudication sheet: every disagreement that still needs a decision."""
    by_id = {r.ticket_id: r for r in records}
    wanted = {TicketStateName.NEEDS_ADJUDICATION}
    if include_adjudicated:
        wanted.add(TicketStateName.ADJUDICATED)
    rows: list[dict[str, str]] = []
    for state in states:
        if state.state not in wanted:
            continue
        record, ai = by_id[state.ticket_id], ai_labels(by_id[state.ticket_id])
        row = dict.fromkeys(ADJUDICATION_COLUMNS, "")
        row.update(
            ticket_id=state.ticket_id,
            message=record.message,
            disagreeing_fields=", ".join(state.disagreeing_fields),
            ai_category=ai["category"],
            ai_requires_human_review=str(ai["requires_human_review"]).lower(),
            ai_review_basis=";".join(ai["review_basis"]),
            ai_acceptable_alternates=";".join(ai["acceptable_alternates"]),
            ai_policy_ids=";".join(ai["policy_ids"]),
            ai_rationale=ai["rationale"],
            human_annotations=_human_cell(state),
            fingerprint=state.fingerprint or "",
        )
        rows.append(row)
    return rows


def write_adjudication_sheet(path: Path, rows: Sequence[Mapping[str, str]]) -> None:
    with path.open("x", encoding="utf-8-sig", newline="") as handle:  # never overwrite
        writer = csv.DictWriter(handle, fieldnames=ADJUDICATION_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


@dataclass
class AdjudicationResult:
    adjudicator_id: str
    recorded: int = 0
    undecided: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)
    written: bool = False

    def summary(self) -> dict[str, Any]:
        return {
            "adjudicator_id": self.adjudicator_id,
            "decisions_recorded": self.recorded,
            "rows_without_a_decision": self.undecided,
            "written": self.written,
        }


def _final_from_decision(
    decision: str,
    row: Mapping[str, str],
    state: TicketState,
    ai: Mapping[str, Any],
    valid_policy_ids: set[str],
) -> tuple[dict[str, Any] | None, list[str]]:
    """The final labels a decision selects, and any problems (never chooses on its own)."""
    custom_cells = [c for c in CUSTOM_LABEL_COLUMNS if (row.get(c) or "").strip()]
    if decision == "ai" or decision.startswith("human"):
        if custom_cells:
            return None, [
                f"decision '{decision}' cannot be combined with {', '.join(custom_cells)}"
            ]
        if decision == "ai":
            source: Mapping[str, Any] = ai
        else:
            wanted = decision.partition(":")[2].strip().lower()
            by_annotator = {e["annotator_id"]: e["fields"] for e in state.human_events}
            if not wanted:
                if len(by_annotator) != 1:
                    return None, ["several annotators: use decision human:<annotator id>"]
                wanted = next(iter(by_annotator))
            if wanted not in by_annotator:
                return None, [f"{wanted} has no complete annotation for this ticket"]
            source = by_annotator[wanted]
        final = {
            "category": source["category"],
            "requires_human_review": source["requires_human_review"],
            "review_basis": list(source.get("review_basis") or []),
            "acceptable_alternates": list(source.get("acceptable_alternates") or []),
            "policy_ids": list(source.get("policy_ids") or []),
        }
        return final, []
    if decision != "custom":
        return None, ["decision must be ai, human, human:<annotator id> or custom"]

    mapped = {
        "category": row.get("final_category", ""),
        "requires_human_review": row.get("final_requires_human_review", ""),
        "review_basis": row.get("final_review_basis", ""),
        "acceptable_alternates": row.get("final_acceptable_alternates", ""),
        "policy_ids": row.get("final_policy_ids", ""),
    }
    entered, problems = parse_row(mapped, valid_policy_ids)
    if problems:
        return None, problems
    entered.setdefault("review_basis", [])
    entered.setdefault("acceptable_alternates", [])
    entered.setdefault("policy_ids", [])
    for name in ("category", "requires_human_review"):
        if name not in entered:
            return None, [f"custom decisions need final_{name}"]
    return entered, []


def import_adjudications(
    sheet_path: Path,
    *,
    records: Sequence[TriageEvalRecord],
    states: Sequence[TicketState],
    source_sha256: str,
    adjudicator_id: str,
    valid_policy_ids: Iterable[str],
    log: EventLog,
    dry_run: bool = False,
    now: datetime | None = None,
) -> AdjudicationResult:
    """Record the decisions of a filled adjudication sheet (all or nothing, nothing automatic).

    Rows without a ``decision`` are left undecided. A decision needs a written rationale and must
    produce a valid validated record; the record's original AI annotation and the initial human
    annotations are stored beside the final labels.
    """
    check_actor_id(adjudicator_id, "adjudicator")
    by_id = {r.ticket_id: r for r in records}
    by_state = {s.ticket_id: s for s in states}
    rows = read_sheet(sheet_path, ADJUDICATION_COLUMNS)
    policies = set(valid_policy_ids)
    existing = latest_adjudications(log.read())
    result = AdjudicationResult(adjudicator_id)
    problems: list[str] = []
    seen: set[str] = set()
    when = now_iso(now)

    for number, row in enumerate(rows, start=2):
        ticket_id = (row.get("ticket_id") or "").strip()
        label = ticket_id or f"line {number}"
        state = by_state.get(ticket_id)
        if state is None:
            problems.append(f"{label}: not a ticket of this split")
            continue
        if ticket_id in seen:
            problems.append(f"{label}: duplicate row")
            continue
        seen.add(ticket_id)
        decision = (row.get("decision") or "").strip().lower()
        if not decision:
            result.undecided += 1
            continue
        if state.state not in {TicketStateName.NEEDS_ADJUDICATION, TicketStateName.ADJUDICATED}:
            problems.append(f"{label}: no disagreement to adjudicate (state {state.state.value})")
            continue
        if (row.get("fingerprint") or "").strip() != state.fingerprint:
            problems.append(
                f"{label}: the sheet is out of date (annotations changed); re-export it"
            )
            continue
        if normalise_text(row.get("message", "")) != normalise_text(by_id[ticket_id].message):
            problems.append(f"{label}: the message differs from its ticket")
            continue
        rationale = (row.get("adjudication_rationale") or "").strip()
        if len(rationale) < MIN_ADJUDICATION_RATIONALE_CHARS:
            problems.append(
                f"{label}: adjudication_rationale needs at least "
                f"{MIN_ADJUDICATION_RATIONALE_CHARS} characters"
            )
            continue

        ai = ai_labels(by_id[ticket_id])
        final, final_problems = _final_from_decision(decision, row, state, ai, policies)
        if final is None:
            problems.extend(f"{label}: {p}" for p in final_problems)
            continue
        try:
            LabelFields.model_validate(final)
        except ValidationError as exc:
            problems.append(_validation_problem(label, exc))
            continue
        overrides = {
            "slice": (row.get("final_slice") or "").strip().lower() or None,
            "confusable_with": (row.get("final_confusable_with") or "").strip().upper() or None,
        }
        if overrides["slice"] and overrides["slice"] not in {s.value for s in Slice}:
            problems.append(f"{label}: final_slice is not a known slice")
            continue
        if overrides["confusable_with"] and overrides["confusable_with"] not in {
            c.value for c in TriageCategory
        }:
            problems.append(f"{label}: final_confusable_with is not a category")
            continue
        final = {**final, **{k: v for k, v in overrides.items() if v}}
        try:  # the decision must be usable: it has to form a valid validated record
            build_validated_record(by_id[ticket_id], {**final, "rationale": rationale})
        except ValidationError as exc:
            problems.append(
                _validation_problem(label, exc) + " (set final_slice/final_confusable_with if the "
                "category change makes the ticket's slice inconsistent)"
            )
            continue

        previous = existing.get(ticket_id)
        result.events.append(
            {
                "kind": "adjudication",
                "ticket_id": ticket_id,
                "split": state.split,
                "adjudicator_id": adjudicator_id,
                "adjudicated_at": when,
                "revision": (previous["revision"] + 1) if previous else 1,
                "supersedes_event_sha256": previous["event_sha256"] if previous else None,
                "decision": decision,
                "rationale": rationale,
                "final": final,
                "ai_annotation": ai,
                "human_annotations": [
                    {
                        "annotator_id": e["annotator_id"],
                        "revision": e["revision"],
                        "event_sha256": e["event_sha256"],
                        "fields": e["fields"],
                    }
                    for e in sorted(state.human_events, key=lambda e: e["annotator_id"])
                ],
                "basis_fingerprint": state.fingerprint,
                "source_sha256": source_sha256,
                "adjudicator_is_annotator": adjudicator_id in state.annotators_complete,
            }
        )
        result.recorded += 1
    if problems:
        raise EvaluationError(
            f"{len(problems)} problem(s) in the adjudication sheet; nothing was recorded:\n  - "
            + "\n  - ".join(problems[:40])
        )
    if not dry_run and result.events:
        result.events = log.append(result.events)
        result.written = True
    return result


# --- the AI-versus-human report -----------------------------------------------------------------


def _pct(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def build_report(
    records: Sequence[TriageEvalRecord],
    states: Sequence[TicketState],
    *,
    split: Split,
    source_sha256: str,
    now: datetime | None = None,
) -> dict[str, Any]:
    """The comparison of AI and human labels. Contains ticket ids and labels, no ticket text."""
    by_id = {r.ticket_id: r for r in records}
    by_annotator: dict[str, list[tuple[TicketState, dict[str, Any]]]] = defaultdict(list)
    for state in states:
        for event in state.human_events:
            by_annotator[event["annotator_id"]].append((state, event))

    per_annotator: dict[str, Any] = {}
    for annotator, items in sorted(by_annotator.items()):
        n = len(items)
        counts = Counter()
        categories: dict[str, list[bool]] = defaultdict(list)
        confusions: Counter[tuple[str, str]] = Counter()
        for state, event in items:
            ai = ai_labels(by_id[state.ticket_id])
            differing = set(_differing(ai, event["fields"]))
            for name in COMPARED_FIELDS:
                counts[name] += name not in differing
            counts["all_fields"] += not differing
            same = event["fields"]["category"] == ai["category"]
            categories[ai["category"]].append(same)
            if not same:
                confusions[(ai["category"], event["fields"]["category"])] += 1
        per_annotator[annotator] = {
            "complete_annotations": n,
            "agreement": {
                name: {"agree": counts[name], "of": n, "rate": _pct(counts[name], n)}
                for name in (*COMPARED_FIELDS, "all_fields")
            },
            "disagreement_counts": {name: n - counts[name] for name in COMPARED_FIELDS},
            "per_category_agreement": {
                cat: {"n": len(v), "agree": sum(v), "rate": _pct(sum(v), len(v))}
                for cat, v in sorted(categories.items())
            },
            "category_confusions_ai_to_human": [
                {"ai": a, "human": h, "count": c} for (a, h), c in confusions.most_common()
            ],
        }

    pair_blocks: list[dict[str, Any]] = []
    names = sorted(by_annotator)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            a = {s.ticket_id: e for s, e in by_annotator[first]}
            b = {s.ticket_id: e for s, e in by_annotator[second]}
            shared = sorted(a.keys() & b.keys())
            if not shared:
                continue
            cat_a = [a[t]["fields"]["category"] for t in shared]
            cat_b = [b[t]["fields"]["category"] for t in shared]
            pair_blocks.append(
                {
                    "annotators": [first, second],
                    "tickets_labelled_by_both": len(shared),
                    "category_agreement": _pct(
                        sum(x == y for x, y in zip(cat_a, cat_b, strict=True)), len(shared)
                    ),
                    "cohens_kappa_category": round(cohen_kappa(cat_a, cat_b), 4)
                    if len(shared) > 1
                    else None,
                }
            )
    inter_annotator = (
        {
            "available": True,
            "pairs": pair_blocks,
            "independence": "declared by the annotators, not verifiable by the software",
        }
        if pair_blocks
        else {
            "available": False,
            "reason": "fewer than two independent human annotators have completed the same "
            "tickets; "
            "no inter-annotator agreement is claimed",
        }
    )

    counts_by_state = state_counts(states)
    needs = [s for s in states if s.disagreeing_fields]
    totals = {
        f"{name}_disagreement_tickets": sum(name in s.disagreeing_fields for s in states)
        for name in COMPARED_FIELDS
    }
    missing = [s for s in states if s.state not in RESOLVED and not s.disagreeing_fields]
    return {
        "label": REPORT_LABEL,
        "generated_at": now_iso(now),
        "split": split.value,
        "source_sha256": source_sha256,
        "tickets": len(states),
        "states": counts_by_state,
        "classification": {
            "agreement": counts_by_state[TicketStateName.HUMAN_REVIEWED.value],
            "disagreement": len(needs),
            "disagreement_resolved_by_adjudication": counts_by_state[
                TicketStateName.ADJUDICATED.value
            ],
            "unresolved_adjudication": counts_by_state[TicketStateName.NEEDS_ADJUDICATION.value],
            "missing_human_annotation": len(missing),
            "note": "agreement = every completed human annotation equals the AI labels on "
            "category, "
            "review flag, alternates and policy ids",
        },
        "totals": {
            "tickets_with_a_complete_human_annotation": sum(
                bool(s.annotators_complete) for s in states
            ),
            "tickets_with_any_disagreement": len(needs),
            "category_disagreements": totals["category_disagreement_tickets"],
            "review_flag_disagreements": totals["requires_human_review_disagreement_tickets"],
            "policy_reference_disagreements": totals["policy_ids_disagreement_tickets"],
            "alternates_disagreements": totals["acceptable_alternates_disagreement_tickets"],
        },
        "agreement_percentage_of_annotated_tickets": _pct(
            counts_by_state[TicketStateName.HUMAN_REVIEWED.value],
            sum(bool(s.annotators_complete) for s in states),
        ),
        "annotators": per_annotator,
        "inter_annotator_agreement": inter_annotator,
        "tickets_requiring_adjudication": [
            {
                "ticket_id": s.ticket_id,
                "disagreeing_fields": s.disagreeing_fields,
                "against_ai": s.ai_disagreements,
                "between_humans": s.human_disagreements,
                "status": (
                    "adjudicated"
                    if s.state is TicketStateName.ADJUDICATED
                    else "stale_adjudication"
                    if s.stale_adjudication
                    else "unresolved"
                ),
            }
            for s in needs
        ],
        "unresolved_adjudication": [
            s.ticket_id for s in states if s.state is TicketStateName.NEEDS_ADJUDICATION
        ],
        "missing_human_annotation": [s.ticket_id for s in missing],
        "informational_differences": {
            s.ticket_id: s.informational_differences for s in states if s.informational_differences
        },
        "limitations": list(LIMITATIONS),
    }


def render_report_markdown(report: Mapping[str, Any]) -> str:
    def pct(value: float | None) -> str:
        return "n/a" if value is None else f"{value * 100:.1f}%"

    c, t = report["classification"], report["totals"]
    lines = [
        f"# AI-versus-human comparison ({report['split']})",
        "",
        f"**{report['label']}**",
        "",
        f"- Tickets: {report['tickets']}; source sha256 `{report['source_sha256']}`",
        f"- States: {report['states']}",
        f"- Agreement {c['agreement']}, disagreement {c['disagreement']} "
        f"(adjudicated {c['disagreement_resolved_by_adjudication']}, unresolved "
        f"{c['unresolved_adjudication']}), missing human annotation "
        f"{c['missing_human_annotation']}",
        f"- Agreement of annotated tickets: "
        f"{pct(report['agreement_percentage_of_annotated_tickets'])}",
        f"- Disagreements: category {t['category_disagreements']}, review flag "
        f"{t['review_flag_disagreements']}, policy references "
        f"{t['policy_reference_disagreements']}, "
        f"alternates {t['alternates_disagreements']}",
        "",
    ]
    for annotator, block in report["annotators"].items():
        a = block["agreement"]
        lines += [
            f"## Annotator `{annotator}` ({block['complete_annotations']} complete)",
            "",
            "| Field | Agree | Rate |",
            "|---|---|---|",
            *(f"| {name} | {v['agree']}/{v['of']} | {pct(v['rate'])} |" for name, v in a.items()),
            "",
            "| AI category | n | agree | rate |",
            "|---|---|---|---|",
            *(
                f"| {cat} | {v['n']} | {v['agree']} | {pct(v['rate'])} |"
                for cat, v in block["per_category_agreement"].items()
            ),
            "",
        ]
    inter = report["inter_annotator_agreement"]
    lines.append("## Inter-annotator agreement")
    lines.append("")
    if inter["available"]:
        for pair in inter["pairs"]:
            lines.append(
                f"- {pair['annotators'][0]} / {pair['annotators'][1]}: "
                f"{pair['tickets_labelled_by_both']} shared tickets, category agreement "
                f"{pct(pair['category_agreement'])}, kappa {pair['cohens_kappa_category']}"
            )
        lines.append(f"- Independence: {inter['independence']}")
    else:
        lines.append(f"Not available: {inter['reason']}.")
    lines += ["", "## Tickets requiring adjudication", ""]
    lines += [
        f"- {x['ticket_id']} [{x['status']}]: {', '.join(x['disagreeing_fields'])}"
        for x in report["tickets_requiring_adjudication"]
    ] or ["None."]
    lines += ["", "Limitations: " + " ".join(report["limitations"]), ""]
    return "\n".join(lines)


def write_report(
    human_dir: Path, report: Mapping[str, Any], *, now: datetime | None = None
) -> tuple[Path, Path]:
    """Save the report as JSON and markdown in a new file (an existing report is never replaced)."""
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    directory = human_dir / REPORTS_DIRNAME
    base = f"comparison_{report['split']}_{stamp}"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        json_path, md_path = directory / f"{base}.json", directory / f"{base}.md"
        with json_path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(report, indent=2) + "\n")
        with md_path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(render_report_markdown(report))
    except FileExistsError as exc:
        raise EvaluationError("A report with this timestamp already exists; try again.") from exc
    except OSError as exc:
        raise PersistenceError(f"Could not save the report ({type(exc).__name__}).") from exc
    return json_path, md_path


# --- progress -----------------------------------------------------------------------------------


def progress_summary(
    states: Sequence[TicketState], annotation_events: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    total = len(states)
    per_annotator: dict[str, Counter[str]] = defaultdict(Counter)
    for (_, annotator), event in latest_annotations(annotation_events).items():
        per_annotator[annotator][event["status"]] += 1
    counts = state_counts(states)
    unresolved = [s.ticket_id for s in states if not s.resolved]
    return {
        "tickets": total,
        "states": counts,
        "annotators": {
            name: {
                "complete": c[STATUS_COMPLETE],
                "in_progress": c[STATUS_IN_PROGRESS],
                "not_started": total - c[STATUS_COMPLETE] - c[STATUS_IN_PROGRESS],
            }
            for name, c in sorted(per_annotator.items())
        },
        "adjudication": {
            "needed_and_unresolved": counts[TicketStateName.NEEDS_ADJUDICATION.value],
            "stale": sum(s.stale_adjudication for s in states),
            "done": counts[TicketStateName.ADJUDICATED.value],
        },
        "unresolved_tickets": len(unresolved),
        "ready_to_generate": not unresolved and total > 0,
    }


# --- the validation manifest --------------------------------------------------------------------


def read_validation_manifest(eval_dir: Path) -> dict[str, Any] | None:
    path = eval_dir / VALIDATION_MANIFEST_FILENAME
    if not path.exists():
        return None
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationError(
            f"Cannot read {VALIDATION_MANIFEST_FILENAME} ({type(exc).__name__})."
        ) from exc
    if not isinstance(manifest, dict):
        raise EvaluationError(f"{VALIDATION_MANIFEST_FILENAME} is not a JSON object.")
    return manifest


def _write_validation_manifest(eval_dir: Path, manifest: Mapping[str, Any]) -> None:
    try:
        _atomic_write(
            eval_dir / VALIDATION_MANIFEST_FILENAME, json.dumps(manifest, indent=2) + "\n"
        )
    except OSError as exc:
        raise PersistenceError(
            f"Could not save the validation manifest ({type(exc).__name__})."
        ) from exc


def split_is_frozen(eval_dir: Path, split: Split) -> bool:
    manifest = read_validation_manifest(eval_dir)
    return bool(manifest and manifest.get("splits", {}).get(split.value, {}).get("frozen"))


def refuse_if_frozen(eval_dir: Path, split: Split) -> None:
    if split_is_frozen(eval_dir, split):
        raise EvaluationError(
            f"The {split.value} human validation is frozen; the annotations, adjudications and "
            "validated dataset can no longer change. Create a new dataset version instead."
        )


def _log_block(log: EventLog) -> dict[str, Any]:
    events = log.read()
    return {
        "file": log.path.name,
        "events": len(events),
        "head_sha256": events[-1]["event_sha256"] if events else None,
    }


def refresh_validation_manifest(
    eval_dir: Path,
    *,
    split: Split,
    records: Sequence[TriageEvalRecord],
    states: Sequence[TicketState],
    source_path: Path,
    annotation_log: EventLog,
    adjudication_log: EventLog,
    min_annotators: int = 1,
    validated: Mapping[str, Any] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Create or update this split's block. The original manifest is only hashed, never written.

    ``validated`` is set only by ``generate_validated_dataset``; ``human_validated`` is true only
    while a generated validated dataset is recorded for the split.
    """
    manifest = read_validation_manifest(eval_dir) or {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "dataset_version": "v1",
        "description": (
            "Human-validation record for the triage evaluation datasets. The source files and "
            "manifest are unchanged; a split is human-validated only when a validated dataset "
            "was generated from complete human annotations and every disagreement was adjudicated."
        ),
        "source_manifest": {},
        "splits": {},
        "limitations": list(LIMITATIONS),
    }
    previous = manifest["splits"].get(split.value, {})
    if previous.get("frozen"):
        raise EvaluationError(f"The {split.value} human validation is frozen.")
    source_manifest = eval_dir / MANIFEST_FILENAME
    manifest["source_manifest"] = {
        "file": MANIFEST_FILENAME,
        "sha256": dataset_sha256(source_manifest) if source_manifest.exists() else None,
        "note": "the original manifest is not modified by the human-validation workflow",
    }
    keep = validated if validated is not None else previous.get("validated")
    annotation_events = annotation_log.read()
    adjudication_events = adjudication_log.read()
    current = (
        bool(keep)
        and keep.get("annotation_log_head")
        == (annotation_events[-1]["event_sha256"] if annotation_events else GENESIS_HASH)
        and keep.get("adjudication_log_head")
        == (adjudication_events[-1]["event_sha256"] if adjudication_events else GENESIS_HASH)
    )
    manifest["splits"][split.value] = {
        "source_file": source_path.name,
        "source_sha256": dataset_sha256(source_path),
        "source_records": len(records),
        "source_annotation_status_counts": dict(
            sorted(Counter(r.annotation_status.value for r in records).items())
        ),
        "records_by_state": {
            "ai_reviewed_source_records": sum(
                r.annotation_status is AnnotationStatus.AI_REVIEWED for r in records
            ),
            **state_counts(states),
        },
        "min_annotators": min_annotators,
        "annotators": sorted(
            {e["annotator_id"] for e in annotation_events if e["kind"] == "annotation"}
        ),
        "adjudicators": sorted({e["adjudicator_id"] for e in adjudication_events}),
        "annotation_log": _log_block(annotation_log),
        "adjudication_log": _log_block(adjudication_log),
        "validated": dict(keep) if keep else None,
        "human_validated": bool(keep) and current,
        "frozen": False,
        "frozen_at": None,
        "updated_at": now_iso(now),
    }
    manifest["human_validated_splits"] = sorted(
        name for name, block in manifest["splits"].items() if block.get("human_validated")
    )
    _write_validation_manifest(eval_dir, manifest)
    return manifest


# --- generating the validated dataset -----------------------------------------------------------


@dataclass
class GenerationResult:
    split: str
    records: int
    human_reviewed: int
    adjudicated: int
    validated_path: Path
    provenance_path: Path
    validated_sha256: str | None
    written: bool


def _provenance_line(
    record: TriageEvalRecord, state: TicketState, final: Mapping[str, Any], source_sha256: str
) -> dict[str, Any]:
    adjudication = state.adjudication
    return {
        "ticket_id": record.ticket_id,
        "split": record.split.value,
        "resolution": state.state.value,
        "ai_annotation": ai_labels(record),
        "human_annotations": [
            {
                "annotator_id": e["annotator_id"],
                "revision": e["revision"],
                "event_sha256": e["event_sha256"],
                "annotated_at": e["annotated_at"],
                "fields": e["fields"],
            }
            for e in sorted(state.human_events, key=lambda e: e["annotator_id"])
        ],
        "adjudication": (
            {
                "event_sha256": adjudication["event_sha256"],
                "adjudicator_id": adjudication["adjudicator_id"],
                "adjudicated_at": adjudication["adjudicated_at"],
                "decision": adjudication["decision"],
                "rationale": adjudication["rationale"],
                "revision": adjudication["revision"],
                "adjudicator_is_annotator": adjudication["adjudicator_is_annotator"],
            }
            if adjudication
            else None
        ),
        "final_labels_sha256": sha256_text(canonical(final)),
        "source_dataset_sha256": source_sha256,
    }


def generate_validated_dataset(
    eval_dir: Path,
    *,
    split: Split,
    records: Sequence[TriageEvalRecord],
    states: Sequence[TicketState],
    source_path: Path,
    valid_policy_ids: Iterable[str],
    annotation_log: EventLog,
    adjudication_log: EventLog,
    min_annotators: int = 1,
    overwrite: bool = False,
    dry_run: bool = False,
    now: datetime | None = None,
) -> GenerationResult:
    """Write the validated dataset and its provenance, only when every ticket is resolved."""
    valid_ids = set(valid_policy_ids)
    refuse_if_frozen(eval_dir, split)
    unresolved = [s for s in states if not s.resolved]
    if unresolved:
        counts = Counter(s.state.value for s in unresolved)
        sample = ", ".join(s.ticket_id for s in unresolved[:8])
        raise EvaluationError(
            f"Cannot generate the validated dataset: {len(unresolved)} of {len(states)} tickets "
            f"are not resolved ({dict(sorted(counts.items()))}); first: {sample}. Unresolved "
            "disagreements are never resolved automatically."
        )
    if [s.ticket_id for s in states] != [r.ticket_id for r in records] or len(
        {r.ticket_id for r in records}
    ) != len(records):
        raise EvaluationError("The states do not match the source records (order or duplicates).")

    source_sha = dataset_sha256(source_path)
    validated_records: list[TriageEvalRecord] = []
    provenance: list[dict[str, Any]] = []
    problems: list[str] = []
    for record, state in zip(records, states, strict=True):
        final = final_labels(state)
        try:
            built = build_validated_record(record, final)
        except ValidationError as exc:
            problems.append(_validation_problem(record.ticket_id, exc))
            continue
        invalid = [p for p in built.expected_policy_ids if p not in valid_ids]
        if invalid:
            problems.append(f"{record.ticket_id}: unknown policy id(s) {invalid}")
            continue
        validated_records.append(built)
        provenance.append(_provenance_line(record, state, final, source_sha))
    if problems:
        raise EvaluationError(
            f"{len(problems)} approved record(s) are not valid; nothing was written:\n  - "
            + "\n  - ".join(problems[:40])
        )

    validated_path = eval_dir / validated_filename(split)
    provenance_path = eval_dir / provenance_filename(split)
    counts = state_counts(states)
    result = GenerationResult(
        split.value,
        len(validated_records),
        counts[TicketStateName.HUMAN_REVIEWED.value],
        counts[TicketStateName.ADJUDICATED.value],
        validated_path,
        provenance_path,
        None,
        False,
    )
    if dry_run:
        return result
    if (validated_path.exists() or provenance_path.exists()) and not overwrite:
        raise EvaluationError(
            f"{validated_path.name} already exists; use --overwrite to regenerate it (refused once "
            "the split is frozen)."
        )

    text = "".join(
        json.dumps(r.model_dump(mode="json", exclude_defaults=True), ensure_ascii=False) + "\n"
        for r in validated_records
    )
    provenance_text = "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in provenance)
    temporary = validated_path.with_name(validated_path.name + ".tmp")
    try:
        temporary.write_text(text, encoding="utf-8", newline="\n")
        reloaded = load_triage_dataset(temporary, expected_split=split, valid_policy_ids=valid_ids)
        if [r.ticket_id for r in reloaded] != [r.ticket_id for r in records] or [
            r.message for r in reloaded
        ] != [r.message for r in records]:
            raise EvaluationError(
                "The generated dataset does not preserve the ticket ids and text."
            )
        os.replace(temporary, validated_path)
        _atomic_write(provenance_path, provenance_text)
    except OSError as exc:
        raise PersistenceError(
            f"Could not write the validated dataset ({type(exc).__name__})."
        ) from exc
    finally:
        temporary.unlink(missing_ok=True)

    result.validated_sha256 = dataset_sha256(validated_path)
    result.written = True
    refresh_validation_manifest(
        eval_dir,
        split=split,
        records=records,
        states=states,
        source_path=source_path,
        annotation_log=annotation_log,
        adjudication_log=adjudication_log,
        min_annotators=min_annotators,
        validated={
            "file": validated_path.name,
            "sha256": result.validated_sha256,
            "records": len(validated_records),
            "provenance_file": provenance_path.name,
            "provenance_sha256": dataset_sha256(provenance_path),
            "generated_at": now_iso(now),
            "source_sha256": source_sha,
            "annotation_log_head": annotation_log.head(),
            "adjudication_log_head": adjudication_log.head(),
            "records_human_reviewed": result.human_reviewed,
            "records_adjudicated": result.adjudicated,
        },
        now=now,
    )
    return result


# --- verification and freeze --------------------------------------------------------------------


def verify_validation(
    eval_dir: Path,
    human_dir: Path,
    *,
    split: Split,
    valid_policy_ids: Iterable[str],
) -> list[str]:
    """Problems that prevent trusting (or freezing) a split's validated dataset. Empty = sound."""
    manifest = read_validation_manifest(eval_dir)
    if manifest is None:
        return [f"{VALIDATION_MANIFEST_FILENAME} does not exist"]
    block = manifest.get("splits", {}).get(split.value)
    if not block:
        return [f"the {split.value} split is not in the validation manifest"]
    validated = block.get("validated")
    if not validated:
        return [f"no validated {split.value} dataset has been generated"]

    problems: list[str] = []
    valid_ids = set(valid_policy_ids)
    source_path = eval_dir / block["source_file"]
    validated_path = eval_dir / validated["file"]
    provenance_path = eval_dir / validated["provenance_file"]
    for label, path, expected in (
        ("source dataset", source_path, block["source_sha256"]),
        ("validated dataset", validated_path, validated["sha256"]),
        ("provenance file", provenance_path, validated["provenance_sha256"]),
    ):
        if not path.exists():
            problems.append(f"the {label} {path.name} is missing")
        elif dataset_sha256(path) != expected:
            problems.append(f"the {label} {path.name} does not match its recorded sha256")
    source_manifest = eval_dir / MANIFEST_FILENAME
    recorded = manifest.get("source_manifest", {}).get("sha256")
    if not source_manifest.exists() or recorded != dataset_sha256(source_manifest):
        problems.append("the original manifest does not match the hash recorded at validation")
    if problems:
        return problems

    try:
        source = load_triage_dataset(source_path, expected_split=split, valid_policy_ids=valid_ids)
        final = load_triage_dataset(
            validated_path, expected_split=split, valid_policy_ids=valid_ids
        )
        annotation_log = EventLog(annotations_path(human_dir, split))
        adjudication_log = EventLog(adjudications_path(human_dir, split))
        annotation_events, adjudication_events = annotation_log.read(), adjudication_log.read()
    except EvaluationError as exc:
        return [str(exc)]

    if [r.ticket_id for r in final] != [r.ticket_id for r in source]:
        problems.append("the validated dataset has different ticket ids or order than the source")
    if [r.message for r in final] != [r.message for r in source]:
        problems.append("the validated dataset changed ticket text")
    if any(r.annotation_status is not AnnotationStatus.HUMAN_REVIEWED for r in final):
        problems.append("a validated record is not human_reviewed")
    if len({r.ticket_id for r in final}) != len(final):
        problems.append("the validated dataset contains duplicate ticket ids")

    for label, _log, events in (
        ("annotation", annotation_log, annotation_events),
        ("adjudication", adjudication_log, adjudication_events),
    ):
        head = events[-1]["event_sha256"] if events else GENESIS_HASH
        if head != validated.get(f"{label}_log_head"):
            problems.append(
                f"the {label} log changed after the validated dataset was generated; regenerate it"
            )

    states = evaluate_states(
        source,
        annotation_events,
        adjudication_events,
        source_sha256=block["source_sha256"],
        min_annotators=block.get("min_annotators", 1),
    )
    unresolved = [s.ticket_id for s in states if not s.resolved]
    if unresolved:
        problems.append(f"{len(unresolved)} ticket(s) are unresolved, first {unresolved[0]}")

    try:
        provenance = [
            json.loads(line)
            for line in provenance_path.read_text(encoding="utf-8").splitlines()
            if line
        ]
    except (OSError, json.JSONDecodeError):
        return [*problems, "the provenance file is unreadable"]
    if [p.get("ticket_id") for p in provenance] != [r.ticket_id for r in source]:
        problems.append("the provenance does not cover every ticket in order")
    else:
        for line, state, record in zip(provenance, states, source, strict=True):
            if not state.resolved:
                continue
            if line.get("resolution") != state.state.value:
                problems.append(
                    f"{record.ticket_id}: provenance resolution does not match the logs"
                )
            if line.get("final_labels_sha256") != sha256_text(canonical(final_labels(state))):
                problems.append(f"{record.ticket_id}: provenance labels do not match the logs")
            if not line.get("ai_annotation") or not line.get("human_annotations"):
                problems.append(f"{record.ticket_id}: provenance lacks the AI or human annotation")
            adjudication = line.get("adjudication")
            if state.state is TicketStateName.ADJUDICATED and not (
                adjudication
                and adjudication.get("adjudicator_id")
                and adjudication.get("adjudicated_at")
                and adjudication.get("rationale")
            ):
                problems.append(f"{record.ticket_id}: adjudication provenance is incomplete")
    return problems


def freeze_split(
    eval_dir: Path,
    human_dir: Path,
    *,
    split: Split,
    valid_policy_ids: Iterable[str],
    confirm: bool,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Freeze a split's validation. Needs ``confirm`` and a clean ``verify_validation``."""
    if not confirm:
        raise EvaluationError("Freezing is permanent for this version; confirm it explicitly.")
    problems = verify_validation(
        eval_dir, human_dir, split=split, valid_policy_ids=valid_policy_ids
    )
    if problems:
        raise EvaluationError(
            "Cannot freeze: " + "; ".join(problems[:20]) + (" ..." if len(problems) > 20 else "")
        )
    manifest = read_validation_manifest(eval_dir)
    assert manifest is not None  # verify_validation proved it exists
    block = manifest["splits"][split.value]
    if block.get("frozen"):
        raise EvaluationError(f"The {split.value} human validation is already frozen.")
    block["frozen"] = True
    block["frozen_at"] = now_iso(now)
    _write_validation_manifest(eval_dir, manifest)
    return block


# --- loading a split ----------------------------------------------------------------------------


@dataclass
class SplitContext:
    """Everything the commands need for one split; reading it changes nothing on disk."""

    split: Split
    eval_dir: Path
    human_dir: Path
    source_path: Path
    records: list[TriageEvalRecord]
    policy_ids: set[str]
    source_sha256: str
    annotation_log: EventLog
    adjudication_log: EventLog

    def states(self, min_annotators: int = 1) -> list[TicketState]:
        return evaluate_states(
            self.records,
            self.annotation_log.read(),
            self.adjudication_log.read(),
            source_sha256=self.source_sha256,
            min_annotators=min_annotators,
        )

    def refresh_manifest(self, *, min_annotators: int = 1, now: datetime | None = None) -> None:
        refresh_validation_manifest(
            self.eval_dir,
            split=self.split,
            records=self.records,
            states=self.states(min_annotators),
            source_path=self.source_path,
            annotation_log=self.annotation_log,
            adjudication_log=self.adjudication_log,
            min_annotators=min_annotators,
            now=now,
        )


def load_split_context(eval_dir: Path, knowledge_base_dir: Path, split: Split) -> SplitContext:
    """Load a source split (validated against the policy documents) and open its logs."""
    source_path = eval_dir / source_filename(split)
    policy_ids = policy_ids_from_knowledge_base(knowledge_base_dir)
    records = load_triage_dataset(source_path, expected_split=split, valid_policy_ids=policy_ids)
    human_dir = human_dir_for(eval_dir)
    return SplitContext(
        split,
        eval_dir,
        human_dir,
        source_path,
        records,
        policy_ids,
        dataset_sha256(source_path),
        EventLog(annotations_path(human_dir, split)),
        EventLog(adjudications_path(human_dir, split)),
    )
