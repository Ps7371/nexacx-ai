"""Deterministic validation of the evidence a verification finding cites.

The verifier model must back every finding with a chunk id and an exact quotation. This module
checks that claim in application code, without trusting the model:

* the chunk id must be one of the chunks supplied to the verifier;
* the quotation must appear in *that* chunk (exact substring after conservative normalization);
* a quotation that only exists in a different chunk is rejected, never re-pointed.

Passing these checks proves traceability only. A real quotation can still be irrelevant to the
finding or misread; judging that remains the model's job and is not guaranteed.

Normalization (applied identically to the quotation and the chunk text) is deliberately small:

1. Unicode NFC.
2. Typographic quotes become ASCII quotes (curly apostrophes and double quotes).
3. Markdown emphasis and code markers (``*`` and the backtick) are removed, because the stored
   chunks contain markdown such as ``**$200**`` while a model naturally quotes the plain words.
4. Runs of whitespace (including newlines and non-breaking spaces) collapse to one space.

Case, punctuation, word order and wording are untouched, so there is no fuzzy matching: a
paraphrase, an elision ("...") or a changed number is rejected.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence

MIN_QUOTE_CHARS = 12
MAX_QUOTE_CHARS = 400
MAX_EVIDENCE_PER_FINDING = 5

_TYPOGRAPHIC = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})
_MARKDOWN_MARKERS = re.compile(r"[*`]")
_WHITESPACE = re.compile(r"\s+")

REASON_TEXT = {
    "no_evidence": "no evidence was cited",
    "too_many_references": "too many evidence references",
    "unknown_chunk": "a cited chunk id is not in the retrieved evidence",
    "empty_quote": "a quotation is empty",
    "quote_too_short": "a quotation is too short to be meaningful",
    "quote_too_long": "a quotation is too long",
    "quote_not_in_chunk": "a quotation does not appear in the cited chunk",
    "quote_in_other_chunk": "a quotation appears only in a different chunk than the one cited",
}


def normalize_text(text: str) -> str:
    """Normalize ``text`` for quotation matching (see the module docstring)."""
    text = unicodedata.normalize("NFC", text).translate(_TYPOGRAPHIC)
    text = _MARKDOWN_MARKERS.sub("", text)
    return _WHITESPACE.sub(" ", text).strip()


def find_rejection_reason(
    references: Sequence[tuple[str, str]], chunks: Mapping[str, str]
) -> str | None:
    """Return a reason code if any reference is invalid, else ``None``.

    Args:
        references: ``(chunk_id, quote)`` pairs cited by one finding.
        chunks: the supplied evidence, ``chunk_id -> chunk text``.
    """
    if not references:
        return "no_evidence"
    if len(references) > MAX_EVIDENCE_PER_FINDING:
        return "too_many_references"

    normalized_chunks = {chunk_id: normalize_text(text) for chunk_id, text in chunks.items()}
    for chunk_id, quote in references:
        cited = chunk_id.strip()
        if cited not in normalized_chunks:
            return "unknown_chunk"
        needle = normalize_text(quote)
        if not needle:
            return "empty_quote"
        if len(needle) < MIN_QUOTE_CHARS:
            return "quote_too_short"
        if len(needle) > MAX_QUOTE_CHARS:
            return "quote_too_long"
        if needle not in normalized_chunks[cited]:
            others = (text for other, text in normalized_chunks.items() if other != cited)
            return (
                "quote_in_other_chunk"
                if any(needle in text for text in others)
                else ("quote_not_in_chunk")
            )
    return None
