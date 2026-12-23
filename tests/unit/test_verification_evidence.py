"""Deterministic evidence validation: chunk ids and quotations are checked in application code."""

from __future__ import annotations

import pytest

from customer_support.agents.verification_evidence import (
    MAX_EVIDENCE_PER_FINDING,
    MAX_QUOTE_CHARS,
    find_rejection_reason,
    normalize_text,
)

CHUNKS = {
    "PAY-002::chunk-000": (
        "A pending authorisation plus a final charge can show as two lines.\n"
        "The authorisation line disappears by itself within **3 to 5 business days**."
    ),
    "PAY-002::chunk-001": (
        "Not eligible for this process: charges older than 120 days, which require "
        "supervisor review. Refunds above **$200** need supervisor approval."
    ),
}
QUOTE_0 = "The authorisation line disappears by itself within 3 to 5 business days"
QUOTE_1 = "charges older than 120 days, which require supervisor review"


def check(*references: tuple[str, str]) -> str | None:
    return find_rejection_reason(list(references), CHUNKS)


# --- accepted --------------------------------------------------------------------------------


def test_exact_quote_from_the_cited_chunk_is_valid() -> None:
    assert check(("PAY-002::chunk-001", QUOTE_1)) is None


def test_markdown_markers_and_line_breaks_are_ignored() -> None:
    # the chunk has **bold** markers and a line break; the model quotes plain words
    assert check(("PAY-002::chunk-000", QUOTE_0)) is None
    assert (
        check(("PAY-002::chunk-000", "show as two lines. The authorisation line disappears"))
        is None
    )
    assert check(("PAY-002::chunk-001", "Refunds above $200 need supervisor approval")) is None


def test_typographic_quotes_and_extra_whitespace_are_normalised() -> None:
    chunks = {"c": "The customer\u2019s bank may take   a further\n5 to 10 business days."}

    assert (
        find_rejection_reason([("c", "customer's bank may take a further 5 to 10")], chunks) is None
    )


def test_multiple_valid_references_to_different_chunks_are_valid() -> None:
    assert check(("PAY-002::chunk-000", QUOTE_0), ("PAY-002::chunk-001", QUOTE_1)) is None


def test_chunk_id_whitespace_is_trimmed_but_never_guessed() -> None:
    assert check(("  PAY-002::chunk-001  ", QUOTE_1)) is None
    assert check(("pay-002::chunk-001", QUOTE_1)) == "unknown_chunk"  # no case-folding


# --- rejected --------------------------------------------------------------------------------


def test_no_evidence_is_rejected() -> None:
    assert check() == "no_evidence"


def test_unknown_and_fabricated_chunk_ids_are_rejected() -> None:
    assert check(("PAY-999::chunk-000", QUOTE_1)) == "unknown_chunk"
    assert check(("", QUOTE_1)) == "unknown_chunk"
    assert check(("PAY-002::chunk-009", QUOTE_1)) == "unknown_chunk"


@pytest.mark.parametrize("quote", ["", "   ", "\n\t"])
def test_empty_quotes_are_rejected(quote: str) -> None:
    assert check(("PAY-002::chunk-001", quote)) == "empty_quote"


def test_too_short_quotes_are_rejected() -> None:
    assert check(("PAY-002::chunk-001", "120 days")) == "quote_too_short"


def test_overlong_quotes_are_rejected() -> None:
    chunks = {"c": "word " * 200}

    assert find_rejection_reason([("c", "word " * 100)], chunks) == "quote_too_long"
    assert len("word " * 100) > MAX_QUOTE_CHARS


def test_too_many_references_are_rejected() -> None:
    refs = [("PAY-002::chunk-001", QUOTE_1)] * (MAX_EVIDENCE_PER_FINDING + 1)

    assert find_rejection_reason(refs, CHUNKS) == "too_many_references"


def test_a_fabricated_quote_is_rejected() -> None:
    assert check(("PAY-002::chunk-001", "charges older than 90 days require review")) == (
        "quote_not_in_chunk"
    )


@pytest.mark.parametrize(
    "quote",
    [
        "charges older than 121 days, which require supervisor review",  # changed number
        "Charges Older Than 120 Days, which require supervisor review",  # case is significant
        "charges older than 120 days ... require supervisor review",  # elision
        "charges older than 120 days which require supervisor review",  # punctuation dropped
        "charges older than 120 days, which will require supervisor review",  # reworded
    ],
)
def test_near_matches_are_not_fuzzy_matched(quote: str) -> None:
    assert check(("PAY-002::chunk-001", quote)) == "quote_not_in_chunk"


def test_a_quote_that_exists_only_in_another_chunk_is_rejected_not_repointed() -> None:
    reason = check(("PAY-002::chunk-000", QUOTE_1))  # real text, wrong chunk

    assert reason == "quote_in_other_chunk"


def test_every_reference_is_validated_one_bad_reference_rejects_the_finding() -> None:
    good = ("PAY-002::chunk-001", QUOTE_1)

    assert check(good, ("PAY-002::chunk-000", "invented words that are not present")) == (
        "quote_not_in_chunk"
    )
    assert check(good, ("PAY-777::chunk-000", QUOTE_0)) == "unknown_chunk"
    assert check(("PAY-002::chunk-000", QUOTE_0), good, ("PAY-002::chunk-001", "")) == "empty_quote"


# --- normalisation ---------------------------------------------------------------------------


def test_normalize_text_is_small_and_predictable() -> None:
    assert normalize_text("  A\u2019s  **bold**\n`code`  ") == "A's bold code"
    assert normalize_text("Case STAYS") == "Case STAYS"
    assert normalize_text("") == ""
