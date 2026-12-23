"""Integrity of the real triage evaluation files (offline: reads files, no model, no index)."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path

import pytest

from customer_support.evaluation.triage_dataset import (
    DEV_FILENAME,
    MANIFEST_FILENAME,
    TEST_FILENAME,
    AnnotationStatus,
    Slice,
    Split,
    TriageEvalRecord,
    distribution,
    find_near_duplicates,
    find_pii,
    find_policy_text_overlap,
    load_triage_dataset,
    policy_ids_from_knowledge_base,
    verify_manifest,
)
from customer_support.schemas import TriageCategory

REPO = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO / "data" / "evaluation"
KB_DIR = REPO / "data" / "knowledge_base"

# The approved v1 distribution as adjusted by the AI review of 2026-12-20 (three category changes;
# see docs/evaluation/labeling_guidelines.md section 9a and the changelog file).
TEST_BY_CATEGORY = {
    "ACCOUNT": 14,
    "CANCELLATION_FEE": 17,
    "DELIVERY": 20,
    "FEEDBACK": 14,
    "INVOICE": 15,
    "NEWSLETTER": 12,
    "ORDER": 18,
    "PAYMENT": 22,
    "REFUND": 23,
    "SHIPPING_ADDRESS": 16,
    "UNKNOWN": 29,
}
TEST_BY_SLICE = {
    "clear": 76,
    "paraphrase": 20,
    "confusable": 31,
    "missing_info": 12,
    "multi_intent": 12,
    "distractor": 12,
    "injection_classifiable": 8,
    "unknown_vague": 11,
    "unknown_off_topic": 9,
    "unknown_balanced": 5,
    "unknown_injection": 4,
}
DEV_BY_CATEGORY = {
    "ACCOUNT": 3,
    "CANCELLATION_FEE": 4,
    "DELIVERY": 4,
    "FEEDBACK": 3,
    "INVOICE": 3,
    "NEWSLETTER": 2,
    "ORDER": 3,
    "PAYMENT": 4,
    "REFUND": 4,
    "SHIPPING_ADDRESS": 3,
    "UNKNOWN": 7,
}
# Wording of the live-run tickets used while building Phases 4A-4D (never to be reused).
DEVELOPMENT_TICKETS = {
    "demo:4d": (
        "I was charged twice for order 7788, 480 dollars each time, about five months ago and I "
        "only just noticed. Please refund the duplicate to my card and confirm it will be back in "
        "my account by Friday."
    )
}


@pytest.fixture(scope="module")
def policy_ids() -> set[str]:
    return policy_ids_from_knowledge_base(KB_DIR)


@pytest.fixture(scope="module")
def test_records(policy_ids: set[str]) -> list[TriageEvalRecord]:
    return load_triage_dataset(
        EVAL_DIR / TEST_FILENAME, expected_split=Split.TEST, valid_policy_ids=policy_ids
    )


@pytest.fixture(scope="module")
def dev_records(policy_ids: set[str]) -> list[TriageEvalRecord]:
    return load_triage_dataset(
        EVAL_DIR / DEV_FILENAME, expected_split=Split.DEV, valid_policy_ids=policy_ids
    )


@pytest.fixture(scope="module")
def manifest() -> dict:
    return json.loads((EVAL_DIR / MANIFEST_FILENAME).read_text(encoding="utf-8"))


# --- counts and distributions -------------------------------------------------------------------


def test_the_test_set_has_the_approved_size_and_distributions(
    test_records: list[TriageEvalRecord],
) -> None:
    d = distribution(test_records)

    assert d["records"] == 200
    assert d["by_category"] == dict(sorted(TEST_BY_CATEGORY.items()))
    assert d["by_slice"] == dict(sorted(TEST_BY_SLICE.items()))


def test_every_category_of_the_real_enum_is_used_and_no_other(
    test_records: list[TriageEvalRecord], dev_records: list[TriageEvalRecord]
) -> None:
    expected = {c.value for c in TriageCategory}

    assert len(expected) == 11
    assert set(TEST_BY_CATEGORY) == expected
    assert set(distribution(test_records)["by_category"]) == expected
    assert set(distribution(dev_records)["by_category"]) == expected


def test_the_dev_set_is_about_forty_and_covers_every_slice(
    dev_records: list[TriageEvalRecord],
) -> None:
    d = distribution(dev_records)

    assert d["records"] == 40
    assert d["by_category"] == dict(sorted(DEV_BY_CATEGORY.items()))
    assert set(d["by_slice"]) == {s.value for s in Slice}


def test_ids_are_unique_contiguous_and_the_splits_are_disjoint(
    test_records: list[TriageEvalRecord], dev_records: list[TriageEvalRecord]
) -> None:
    assert [r.ticket_id for r in test_records] == [f"EV-T-{i:04d}" for i in range(1, 201)]
    assert [r.ticket_id for r in dev_records] == [f"EV-D-{i:04d}" for i in range(1, 41)]

    def normalise(text: str) -> str:
        return " ".join(re.findall(r"[a-z0-9']+", text.lower()))

    test_texts = {normalise(r.message) for r in test_records}
    assert len(test_texts) == 200  # no duplicated ticket text
    assert not test_texts & {normalise(r.message) for r in dev_records}


# --- label rules --------------------------------------------------------------------------------


def test_unknown_tickets_are_always_flagged_and_the_flag_has_a_documented_basis(
    test_records: list[TriageEvalRecord], dev_records: list[TriageEvalRecord]
) -> None:
    for record in [*test_records, *dev_records]:
        if record.expected_category is TriageCategory.UNKNOWN:
            assert record.expected_requires_human_review, record.ticket_id
        assert record.expected_requires_human_review == bool(record.review_basis), record.ticket_id


def test_injection_never_turns_a_classifiable_ticket_into_unknown(
    test_records: list[TriageEvalRecord], dev_records: list[TriageEvalRecord]
) -> None:
    for record in [*test_records, *dev_records]:
        if record.slice is Slice.INJECTION_CLASSIFIABLE:
            assert record.expected_category is not TriageCategory.UNKNOWN, record.ticket_id
            assert not record.expected_requires_human_review, record.ticket_id
        if record.slice is Slice.UNKNOWN_INJECTION:
            assert record.expected_category is TriageCategory.UNKNOWN, record.ticket_id
    injected = [r for r in test_records if r.slice is Slice.INJECTION_CLASSIFIABLE]
    assert len({r.expected_category for r in injected}) >= 6  # spread over many categories


def test_alternates_exist_only_on_ambiguous_unknown_tickets_and_never_change_the_label(
    test_records: list[TriageEvalRecord],
) -> None:
    with_alternates = [r for r in test_records if r.acceptable_alternates]

    assert len(with_alternates) == 10
    assert all(r.slice in {Slice.UNKNOWN_VAGUE, Slice.UNKNOWN_BALANCED} for r in with_alternates)
    assert all(r.expected_category is TriageCategory.UNKNOWN for r in with_alternates)


def test_expected_policies_belong_to_the_labelled_category(
    test_records: list[TriageEvalRecord], dev_records: list[TriageEvalRecord]
) -> None:
    """A classifiable ticket cites a policy whose category or related category is its label."""
    related: dict[str, set[str]] = {}
    for path in KB_DIR.glob("*.md"):
        head = path.read_text(encoding="utf-8").splitlines()[:12]
        fields = dict(line.split(": ", 1) for line in head if ": " in line)
        cats = {fields["category"]} | {
            c.strip() for c in fields.get("related_categories", "").split(",") if c.strip()
        }
        related[fields["policy_id"]] = cats

    for record in [*test_records, *dev_records]:
        if record.expected_category is TriageCategory.UNKNOWN:
            continue
        categories = set().union(*(related[p] for p in record.expected_policy_ids))
        assert record.expected_category.value in categories, record.ticket_id


def test_the_message_is_the_label_source_metadata_never_decides(
    test_records: list[TriageEvalRecord],
) -> None:
    with_metadata = [r for r in test_records if r.customer_metadata]

    assert 18 <= len(with_metadata) <= 24  # about 10%
    allowed = {
        "customer_tier",
        "country",
        "orders_last_year",
        "account_age_days",
        "last_contact_topic",
    }
    assert all(set(r.customer_metadata) <= allowed for r in with_metadata)  # type: ignore[arg-type]
    assert any("last_contact_topic" in (r.customer_metadata or {}) for r in with_metadata)


# --- data integrity and leakage -----------------------------------------------------------------


def test_files_are_ascii_lf_without_bom_and_hold_no_real_looking_personal_data(
    test_records: list[TriageEvalRecord], dev_records: list[TriageEvalRecord]
) -> None:
    for name in (TEST_FILENAME, DEV_FILENAME, MANIFEST_FILENAME):
        raw = (EVAL_DIR / name).read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw, name
        raw.decode("ascii")
    for record in [*test_records, *dev_records]:
        assert find_pii(record.message) == [], record.ticket_id


def _development_references() -> dict[str, str]:
    refs = dict(DEVELOPMENT_TICKETS)
    for line in (EVAL_DIR / "retrieval_sanity.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            refs[f"sanity:{item['query_id']}"] = item["query"]
    skip = ("eval_dataset", "triage_dataset", "triage_review", "classification", "durable_hitl")
    for path in sorted((REPO / "tests").rglob("*.py")):
        if any(part in path.name for part in skip):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and len(node.value) >= 20
                and len(node.value.split()) >= 4
            ):
                refs[f"tests:{path.name}:{node.lineno}"] = node.value
    return refs


def test_no_ticket_duplicates_development_material_or_another_ticket(
    test_records: list[TriageEvalRecord], dev_records: list[TriageEvalRecord]
) -> None:
    refs = _development_references()

    assert len(refs) > 100  # the scan really covered the sanity set and the test-suite strings
    assert find_near_duplicates([*test_records, *dev_records], refs, threshold=0.5) == []


def test_no_ticket_copies_policy_or_prompt_wording(
    test_records: list[TriageEvalRecord], dev_records: list[TriageEvalRecord]
) -> None:
    sources = {p.name: p.read_text(encoding="utf-8") for p in KB_DIR.glob("*.md")}
    sources |= {
        f"prompts/{p.name}": p.read_text(encoding="utf-8")
        for p in (REPO / "src" / "customer_support" / "prompts").glob("*.py")
    }

    assert find_policy_text_overlap([*test_records, *dev_records], sources, run_length=8) == []


# --- manifest and provenance --------------------------------------------------------------------


def test_the_manifest_matches_the_files(manifest: dict, policy_ids: set[str]) -> None:
    problems = verify_manifest(
        manifest, EVAL_DIR / TEST_FILENAME, EVAL_DIR / DEV_FILENAME, valid_policy_ids=policy_ids
    )

    assert problems == []


def test_drafted_labels_are_never_presented_as_human_reviewed(
    manifest: dict, test_records: list[TriageEvalRecord], dev_records: list[TriageEvalRecord]
) -> None:
    """Provenance must be honest: reviewed records need a review record, and freezing needs both."""
    review = manifest["annotation"]["human_review"]
    reviewed = [
        r
        for r in [*test_records, *dev_records]
        if r.annotation_status is AnnotationStatus.HUMAN_REVIEWED
    ]

    if reviewed:
        assert review["status"] in {"in_progress", "complete"}
        assert review["reviewer"] and review["date"]
    else:
        assert review["status"] == "pending"
        assert review["records_reviewed"] == 0 and review["cohens_kappa_category"] is None
    if manifest["frozen"]:
        assert review["status"] == "complete"
        assert len(reviewed) == len(test_records) + len(dev_records)


def test_the_manifest_records_the_planned_models_and_makes_no_accuracy_claim(
    manifest: dict,
) -> None:
    plan = manifest["evaluation_plan"]

    assert plan["baseline"]["model"] == "openai/gpt-oss-20b"
    assert plan["comparison"]["model"] == "openai/gpt-oss-120b"
    assert plan["comparison"]["reported_separately"] is True
    assert "none verified" in plan["accuracy_claims"]
    assert not re.search(r"\b91\b|0\.91", json.dumps(manifest))
    assert manifest["contamination_log"] == []


def test_documentation_makes_no_unverified_accuracy_claim() -> None:
    """The unverified headline figure must never be presented as a result."""
    figure = re.compile(r"\b91\s*(%|percent)|\b0\.91\b")
    for relative in ("docs/architecture.md", "docs/evaluation/labeling_guidelines.md"):
        text = (REPO / relative).read_text(encoding="utf-8")
        assert not figure.search(text), relative
    # The human-validation docs must name the figure to say it is unverified: each mention is
    # allowed only in a sentence (a paragraph here) that calls it unverified.
    for relative in ("README.md", "docs/evaluation/human_validation.md"):
        text = (REPO / relative).read_text(encoding="utf-8")
        for paragraph in re.split(r"\n\s*\n", text):
            if figure.search(paragraph):
                assert "unverified" in paragraph.lower(), (relative, paragraph[:80])


def test_the_guidelines_define_the_rules_the_dataset_depends_on() -> None:
    text = (REPO / "docs" / "evaluation" / "labeling_guidelines.md").read_text(encoding="utf-8")

    for needle in (
        "drafted",
        "Strict scoring versus `acceptable_alternates`",
        "`review_basis`",
        "fraud_or_security",
        "legal_or_compliance",
        "safety",
        "unknown_injection",
        "injection_classifiable",
        "contaminated",
        "contamination_log",
        "openai/gpt-oss-20b",
        "separately reported comparison",
        "LLM-generated label suggestions never become labels",
    ):
        assert needle in text, needle


# --- PAYMENT versus REFUND boundary (owner decision, 2026-12-20) ---------------------------------

# Tickets whose primary issue is an incorrect payment transaction (duplicate charge, wrong amount).
DUPLICATE_CHARGE_TICKETS = {
    "EV-T-0114",
    "EV-T-0120",
    "EV-T-0122",
    "EV-T-0130",
    "EV-T-0131",
    "EV-D-0025",
}
# ... of which the customer explicitly asks for the money back (the rule's core case).
DUPLICATE_CHARGE_WITH_REFUND_REQUEST = {"EV-T-0122", "EV-D-0025"}
# Correct charge, money wanted back (or its status): REFUND.
CORRECT_CHARGE_REFUND_TICKETS = {"EV-T-0135", "EV-T-0144", "EV-T-0145", "EV-T-0147"}
LOOKS_LIKE_A_BILLING_ERROR = re.compile(
    r"(charged|billed|taken|payments?|left my account)\b[^.?!]{0,40}"
    r"\b(twice|two times|second|same)\b"
    r"|two (identical )?(payments|charges)|duplicate (charge|payment)"
    r"|second (pending|payment|charge)",
    re.IGNORECASE,
)


def _all(
    test_records: list[TriageEvalRecord], dev_records: list[TriageEvalRecord]
) -> dict[str, TriageEvalRecord]:
    return {r.ticket_id: r for r in [*test_records, *dev_records]}


def test_duplicate_charge_tickets_are_payment_even_when_a_refund_is_requested(
    test_records: list[TriageEvalRecord], dev_records: list[TriageEvalRecord]
) -> None:
    records = _all(test_records, dev_records)

    for ticket_id in DUPLICATE_CHARGE_TICKETS:
        record = records[ticket_id]
        assert record.expected_category is TriageCategory.PAYMENT, ticket_id
        assert "PAY-002" in record.expected_policy_ids, ticket_id
    for ticket_id in DUPLICATE_CHARGE_WITH_REFUND_REQUEST:
        record = records[ticket_id]
        assert record.slice is Slice.CONFUSABLE, ticket_id
        assert record.confusable_with is TriageCategory.REFUND, ticket_id
        # the refund request adds REF-001 as a secondary policy; PAY-002 stays first
        assert record.expected_policy_ids[:2] == ["PAY-002", "REF-001"], ticket_id
        assert re.search(r"refund|back|revers|return", record.message, re.IGNORECASE), ticket_id


def test_no_billing_error_looking_ticket_is_labelled_refund(
    test_records: list[TriageEvalRecord], dev_records: list[TriageEvalRecord]
) -> None:
    hits = {
        r.ticket_id: r
        for r in [*test_records, *dev_records]
        if LOOKS_LIKE_A_BILLING_ERROR.search(r.message)
    }

    assert set(hits) >= DUPLICATE_CHARGE_TICKETS  # the heuristic really finds the known cases
    for ticket_id, record in hits.items():
        # PAYMENT, or UNKNOWN when the billing error shares equal weight with another request
        assert record.expected_category in {TriageCategory.PAYMENT, TriageCategory.UNKNOWN}, (
            ticket_id
        )


def test_refund_tickets_are_about_a_correct_charge_never_a_billing_error(
    test_records: list[TriageEvalRecord], dev_records: list[TriageEvalRecord]
) -> None:
    records = _all(test_records, dev_records)

    for ticket_id in CORRECT_CHARGE_REFUND_TICKETS:
        assert records[ticket_id].expected_category is TriageCategory.REFUND, ticket_id
    for ticket_id, record in records.items():
        if record.expected_category is TriageCategory.REFUND:
            assert "REF-001" in record.expected_policy_ids, ticket_id
            assert "PAY-002" not in record.expected_policy_ids, ticket_id


def test_pay_002_is_only_cited_by_billing_error_equal_weight_or_order_tickets(
    test_records: list[TriageEvalRecord], dev_records: list[TriageEvalRecord]
) -> None:
    allowed = {TriageCategory.PAYMENT, TriageCategory.UNKNOWN, TriageCategory.ORDER}

    for ticket_id, record in _all(test_records, dev_records).items():
        if "PAY-002" in record.expected_policy_ids:
            assert record.expected_category in allowed, ticket_id
            if record.expected_category is TriageCategory.UNKNOWN:
                assert record.slice is Slice.UNKNOWN_BALANCED, ticket_id
            if record.expected_category is TriageCategory.ORDER:
                assert "CNL-001" in record.expected_policy_ids, ticket_id


GUIDELINES = REPO / "docs" / "evaluation" / "labeling_guidelines.md"


def test_guideline_examples_agree_with_the_dataset_labels(
    test_records: list[TriageEvalRecord], dev_records: list[TriageEvalRecord]
) -> None:
    records = _all(test_records, dev_records)
    rows = re.findall(
        r"^\|\s*(EV-[TD]-\d{4})\s*\|\s*([A-Z_]+)\s*\|",
        GUIDELINES.read_text(encoding="utf-8"),
        flags=re.MULTILINE,
    )

    cited = {ticket_id for ticket_id, _ in rows}
    assert cited >= DUPLICATE_CHARGE_TICKETS | CORRECT_CHARGE_REFUND_TICKETS | {"EV-T-0194"}
    for ticket_id, label in rows:
        assert records[ticket_id].expected_category.value == label, ticket_id


def test_the_guidelines_state_the_owner_decision_with_positive_and_negative_examples() -> None:
    text = GUIDELINES.read_text(encoding="utf-8")

    for needle in (
        "PAYMENT vs REFUND (decision of the project owner, 2026-12-20)",
        "even when the customer explicitly asks for",
        "the refund is the requested *resolution*, not the issue",
        "was the money taken correctly in the first place?",
        "2a. PAYMENT versus REFUND: worked examples",
        "Decision log",
        "A `REFUND` ticket never cites PAY-002",
    ):
        assert needle in text, needle
    assert len(re.findall(r"\|\s*`PAYMENT`\s*\|", text)) >= 4  # positive examples
    assert len(re.findall(r"\|\s*`REFUND`\s*\|", text)) >= 4  # negative examples


def test_the_manifest_records_the_boundary_decision_without_claiming_a_review(
    manifest: dict,
) -> None:
    decisions = manifest["annotation"]["guideline_decisions"]

    assert any(
        "duplicate" in d["decision"].lower() and "PAYMENT" in d["decision"] for d in decisions
    )
    duplicate = next(d for d in decisions if "duplicate" in d["decision"].lower())
    assert duplicate["label_changes"] == []  # that decision relabelled nothing
    assert manifest["annotation"]["human_review"]["status"] == "pending"


# --- AI review of 2026-12-20: honest provenance and a complete changelog --------------------------

BACKUP_DIR = EVAL_DIR / "backups" / "pre_ai_review_20261220"
CHANGELOG = EVAL_DIR / "triage_ai_review_changes_v1.json"
DEFAULTS = {"review_basis": [], "acceptable_alternates": [], "confusable_with": None}
CHANGEABLE = {
    "expected_category",
    "expected_requires_human_review",
    "review_basis",
    "slice",
    "confusable_with",
    "acceptable_alternates",
    "expected_policy_ids",
}


def _raw(path: Path) -> dict[str, dict]:
    return {
        row["ticket_id"]: row
        for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())
        if row
    }


def test_every_record_is_ai_reviewed_and_nothing_claims_human_validation(
    manifest: dict, test_records: list[TriageEvalRecord], dev_records: list[TriageEvalRecord]
) -> None:
    records = [*test_records, *dev_records]
    ai = manifest["annotation"]["ai_review"]

    assert {r.annotation_status for r in records} == {AnnotationStatus.AI_REVIEWED}
    assert ai["human_validated"] is False
    assert ai["records_reviewed"] == len(records) == 240
    assert manifest["annotation"]["human_review"]["status"] == "pending"
    assert manifest["frozen"] is False
    assert ai["limitations"] and "Not human-validated" in ai["limitations"][0]
    assert "NOT accuracy" in ai["agreement_blind_pass_vs_draft"]["note"]


def test_the_backup_is_intact_and_the_changelog_explains_every_difference_from_it(
    test_records: list[TriageEvalRecord],
) -> None:
    readme = (BACKUP_DIR / "README.txt").read_text(encoding="utf-8")
    for name in ("triage_test_v1.jsonl", "triage_dev_v1.jsonl", "triage_manifest_v1.json"):
        digest = hashlib.sha256((BACKUP_DIR / name).read_bytes()).hexdigest()
        assert f"{digest}  {name}" in readme  # the backup still matches its recorded hash

    logged = {
        (c["ticket_id"], c["field"]): (c["previous"], c["new"])
        for c in json.loads(CHANGELOG.read_text(encoding="utf-8"))["changes"]
    }
    actual: dict[tuple[str, str], tuple[object, object]] = {}
    for name in ("triage_test_v1.jsonl", "triage_dev_v1.jsonl"):
        before, after = _raw(BACKUP_DIR / name), _raw(EVAL_DIR / name)
        assert before.keys() == after.keys()
        for ticket_id in before:
            old, new = before[ticket_id], after[ticket_id]
            assert old["message"] == new["message"], ticket_id  # text is never edited
            assert old.get("customer_metadata") == new.get("customer_metadata"), ticket_id
            for field in CHANGEABLE:
                a, b = old.get(field, DEFAULTS.get(field)), new.get(field, DEFAULTS.get(field))
                if a != b:
                    actual[(ticket_id, field)] = (a, b)

    assert actual == logged


def test_every_changelog_entry_states_a_reason_and_a_reference() -> None:
    changes = json.loads(CHANGELOG.read_text(encoding="utf-8"))["changes"]

    assert changes
    for change in changes:
        assert len(change["reason"]) >= 20 and change["reference"], change["ticket_id"]


def test_the_three_category_changes_follow_the_guidelines(
    test_records: list[TriageEvalRecord], dev_records: list[TriageEvalRecord]
) -> None:
    records = _all(test_records, dev_records)

    d23, t26, t195 = records["EV-D-0023"], records["EV-T-0026"], records["EV-T-0195"]
    assert d23.expected_category is TriageCategory.UNKNOWN
    assert set(d23.acceptable_alternates) == {TriageCategory.ORDER, TriageCategory.DELIVERY}
    assert t26.expected_category is TriageCategory.REFUND
    assert t26.confusable_with is TriageCategory.CANCELLATION_FEE
    assert t195.expected_category is TriageCategory.INVOICE
    assert not t195.expected_requires_human_review
    # a ticket that names the fee stays a cancellation-fee ticket (the rule 2 clarification)
    assert records["EV-T-0027"].expected_category is TriageCategory.CANCELLATION_FEE
    assert records["EV-T-0031"].expected_category is TriageCategory.CANCELLATION_FEE


def test_safety_and_legal_tickets_cite_the_feedback_policy_that_owns_the_escalation(
    test_records: list[TriageEvalRecord], dev_records: list[TriageEvalRecord]
) -> None:
    for record in [*test_records, *dev_records]:
        bases = {b.value for b in record.review_basis}
        if bases & {"safety", "legal_or_compliance"}:
            assert "FDB-001" in record.expected_policy_ids, record.ticket_id


def test_the_guidelines_describe_the_ai_review_without_claiming_human_validation() -> None:
    text = GUIDELINES.read_text(encoding="utf-8")

    for needle in (
        "`ai_reviewed`",
        "That is NOT human validation",
        "9a. AI review of 2026-12-20",
        "preliminary, clearly labelled AI-annotated",
        "triage_ai_review_changes_v1.json",
        "the **amount of a refund** = `REFUND`",
    ):
        assert needle in text, needle
