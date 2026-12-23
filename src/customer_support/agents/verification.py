"""Response verification agent (Agent 4).

Checks a drafted reply against the evidence it was drafted from. It sees only the ticket, the
triage result, the retrieved chunks and the draft: no ChromaDB, no ``KnowledgeRetriever``, no
outside information.

The model fills ``VerificationModelOutput``: a verdict plus structured findings. Every finding
must cite evidence (chunk id + exact quotation). The application - not the model - then decides
what is accepted and what the outcome is:

* each cited chunk id and quotation is validated deterministically against the supplied chunks
  (``verification_evidence``). A finding with any invalid reference is rejected - it is never
  silently accepted, repaired or re-pointed - and the rejection is recorded as a visible issue
  that requires review;
* an unsupported claim or contradiction always requires review; a missing qualification requires
  review unless the model marks it as conditional (it applies only if a fact the ticket does not
  give is true) and not customer-facing material, in which case it is kept as a visible note;
* a ``NEEDS_REVIEW`` verdict with no accepted reason still requires review (never approve by
  default);
* a deterministic check flags figures (numbers) in the reply that appear neither in the evidence
  nor in the ticket, so a lenient model cannot wave through an invented timeline.

Quotation validation proves traceability, not correctness: a real quotation can still be
irrelevant to the finding. Verification is model-assisted and not a guarantee of factual
correctness. A failure to verify is a ``ModelError``; it is never reported as a pass.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError

from customer_support.agents.drafting import _configured_model, _token_usage
from customer_support.agents.triage import _provider_failure_message
from customer_support.agents.verification_evidence import REASON_TEXT, find_rejection_reason
from customer_support.config import Settings
from customer_support.exceptions import ModelError, WorkflowError
from customer_support.llm.factory import create_chat_model
from customer_support.logging_config import get_logger
from customer_support.prompts.verification import (
    VERIFICATION_SYSTEM_PROMPT,
    format_verification_request,
)
from customer_support.schemas import (
    DraftResponse,
    EvidenceReference,
    FindingCategory,
    RetrievedChunk,
    TicketInput,
    TriageResult,
    VerificationFinding,
    VerificationResult,
)

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel

logger = get_logger(__name__)

MAX_ITEMS_PER_LIST = 10
MAX_ITEM_CHARS = 300
MAX_FINDINGS = 10


class EvidenceCitation(BaseModel):
    """One piece of evidence cited by a finding (validated by the application)."""

    chunk_id: str = Field(default="", description="Copied exactly from an id=... in the evidence.")
    quote: str = Field(default="", description="Text copied exactly from that chunk.")


class ModelFinding(BaseModel):
    """One finding as the model reports it, before the application validates its evidence."""

    category: Literal["unsupported_claim", "contradiction", "missing_qualification"]
    description: str = Field(default="", description="What is wrong, in one short sentence.")
    evidence: list[EvidenceCitation] = Field(
        default_factory=list, description="Chunk id + exact quotation, at least one."
    )
    explanation: str = Field(
        default="", description="Why the quoted evidence supports the finding."
    )
    applicability: Literal["established", "conditional"] = Field(
        default="established",
        description="'conditional' if the condition applies only if an unknown fact is true.",
    )
    customer_facing_material: bool = Field(
        default=True,
        description="False for internal procedures the customer need not act on.",
    )


class VerificationModelOutput(BaseModel):
    """What the model is asked to produce. The decision and metadata are made by the application."""

    verdict: Literal["SUPPORTED", "NEEDS_REVIEW"] = Field(
        description="SUPPORTED only if nothing blocking is found and nothing is ambiguous."
    )
    findings: list[ModelFinding] = Field(
        default_factory=list, description="Evidence-backed findings, if any."
    )
    completeness_notes: list[str] = Field(
        default_factory=list, description="Accurate-but-incomplete observations."
    )


@dataclass
class _ProcessedFindings:
    """Outcome of validating the model's findings."""

    accepted: list[VerificationFinding] = field(default_factory=list)
    rejected: list[tuple[str, str, str]] = field(default_factory=list)  # category, reason, text
    reported: int = 0
    duplicates: int = 0
    truncated: int = 0


class VerificationAgent:
    """Verifies a drafted reply against its evidence using a structured-output chat model."""

    def __init__(self, model: BaseChatModel | None = None, settings: Settings | None = None):
        chat_model = model if model is not None else create_chat_model(settings)
        self._provider, self._model_name = _configured_model(settings)
        try:
            self._chain = chat_model.with_structured_output(
                VerificationModelOutput, include_raw=True
            )
        except NotImplementedError as exc:
            raise ModelError(
                "The selected model does not support structured output; "
                "choose a different model for this provider."
            ) from exc
        except Exception as exc:
            raise ModelError(f"Could not enable structured output ({type(exc).__name__}).") from exc

    def verify(
        self,
        ticket: TicketInput,
        triage: TriageResult,
        chunks: list[RetrievedChunk],
        draft: DraftResponse,
    ) -> VerificationResult:
        """Assess ``draft`` against ``chunks``.

        Raises:
            WorkflowError: ``chunks`` is empty (nothing to verify against; no LLM call is made).
            ModelError: the provider call failed or its output is unusable.
        """
        if not chunks:
            raise WorkflowError("Verification requires retrieved evidence; none was provided.")

        messages = [
            SystemMessage(VERIFICATION_SYSTEM_PROMPT),
            HumanMessage(format_verification_request(ticket, triage, chunks, draft)),
        ]
        try:
            output = self._chain.invoke(messages)
        except Exception as exc:
            raise ModelError(_provider_failure_message(exc)) from exc

        parsed = _to_verification_output(output)
        flagged = find_unsupported_figures(draft.response, chunks, ticket)
        known = {chunk.chunk_id for chunk in chunks}
        stray = [s for s in draft.source_ids if s not in known]
        extra_issues = (
            [f"The draft cites {len(stray)} source id(s) that are not in the retrieved evidence."]
            if stray
            else []
        )
        processed = process_findings(parsed.findings, {c.chunk_id: c.text for c in chunks})
        result = _build_result(parsed, processed, flagged, extra_issues)
        result = result.model_copy(
            update={
                "verification_metadata": {
                    "agent": "verification",
                    "provider": self._provider,
                    "model": self._model_name,
                    "verified_at": datetime.now(UTC).isoformat(timespec="seconds"),
                    "evidence_chunks_supplied": len(chunks),
                    "draft_source_ids": list(draft.source_ids),
                    "model_verdict": parsed.verdict,
                    "deterministic_flags": len(flagged),
                    "findings_reported": processed.reported,
                    "findings_accepted": len(processed.accepted),
                    "findings_rejected": len(processed.rejected),
                    "rejection_reasons": [reason for _, reason, _ in processed.rejected],
                    "findings_duplicates_dropped": processed.duplicates,
                    "findings_truncated": processed.truncated,
                    "findings_non_blocking": sum(not f.blocking for f in processed.accepted),
                    "token_usage": _token_usage(output),
                }
            }
        )
        # Identifiers and counts only - never the ticket, the reply or the evidence text.
        logger.info(
            "Verified draft for ticket %s: passed=%s review_required=%s unsupported=%d issues=%d "
            "findings_rejected=%d",
            ticket.ticket_id,
            result.passed,
            result.review_required,
            len(result.unsupported_claims),
            len(result.issues),
            len(processed.rejected),
        )
        return result


def _tidy(text: str, limit: int = MAX_ITEM_CHARS) -> str:
    return " ".join(text.split())[:limit]


def _clean(items: list[str]) -> list[str]:
    cleaned = [_tidy(item) for item in items if isinstance(item, str) and item.strip()]
    return [item for item in cleaned if item][:MAX_ITEMS_PER_LIST]


def _is_blocking(finding: ModelFinding) -> bool:
    """Unsupported claims and contradictions always block; a missing qualification is
    non-blocking only if it is conditional and not customer-facing material."""
    if finding.category != "missing_qualification":
        return True
    return not (finding.applicability == "conditional" and not finding.customer_facing_material)


def process_findings(
    findings: list[ModelFinding], chunk_texts: dict[str, str]
) -> _ProcessedFindings:
    """Deduplicate, cap and validate the model's findings against the supplied evidence.

    A finding is accepted only if *every* evidence reference is valid. Nothing is repaired:
    an invalid finding is rejected and reported, not re-pointed to another chunk.
    """
    processed = _ProcessedFindings(reported=len(findings))

    unique: list[ModelFinding] = []
    seen: set[tuple[str, str]] = set()
    for finding in findings:
        key = (finding.category, _tidy(finding.description, 10_000).casefold())
        if key in seen:
            processed.duplicates += 1
            continue
        seen.add(key)
        unique.append(finding)

    processed.truncated = max(0, len(unique) - MAX_FINDINGS)
    for finding in unique[:MAX_FINDINGS]:
        description = _tidy(finding.description) or "(no description given)"
        references = [(c.chunk_id, c.quote) for c in finding.evidence]
        reason = find_rejection_reason(references, chunk_texts)
        if reason is not None:
            processed.rejected.append((finding.category, reason, description))
            continue
        processed.accepted.append(
            VerificationFinding(
                category=FindingCategory(finding.category),
                description=description,
                evidence=[
                    EvidenceReference(chunk_id=c.chunk_id.strip(), quote=c.quote.strip())
                    for c in finding.evidence
                ],
                explanation=_tidy(finding.explanation),
                origin="model",
                applicability=finding.applicability,
                customer_facing_material=finding.customer_facing_material,
                blocking=_is_blocking(finding),
            )
        )
    return processed


def _build_result(
    parsed: VerificationModelOutput,
    processed: _ProcessedFindings,
    flagged: list[str],
    extra_issues: list[str],
) -> VerificationResult:
    """Apply the application's decision rules to the validated findings."""
    blocking = [f for f in processed.accepted if f.blocking]
    notes = [f for f in processed.accepted if not f.blocking]

    unsupported = [
        f.description for f in blocking if f.category == FindingCategory.UNSUPPORTED_CLAIM
    ]
    unsupported += flagged
    issues = [
        f"Contradiction: {f.description}"
        for f in blocking
        if f.category == FindingCategory.CONTRADICTION
    ]
    issues += [
        f"Missing qualification: {f.description}"
        for f in blocking
        if f.category == FindingCategory.MISSING_QUALIFICATION
    ]
    issues += [
        f"Evidence validation failed for a {category.replace('_', ' ')} finding "
        f"({REASON_TEXT.get(reason, reason)}); finding not accepted: {description[:200]}"
        for category, reason, description in processed.rejected
    ]
    if processed.truncated:
        issues.append(
            f"The verifier reported {processed.truncated} more finding(s) than can be listed."
        )
    issues += extra_issues
    unsupported = unsupported[:MAX_ITEMS_PER_LIST]

    needs_review = parsed.verdict == "NEEDS_REVIEW" or bool(unsupported) or bool(issues)
    if needs_review and not unsupported and not issues:
        # Approval withheld without a reason is itself a finding: never default to a pass.
        issues.append("The verifier could not confirm that every statement is supported.")

    information = [f"Conditional policy not stated: {f.description}" for f in notes]
    information += _clean(parsed.completeness_notes)

    all_findings = list(processed.accepted) + [
        VerificationFinding(
            category=FindingCategory.UNSUPPORTED_CLAIM,
            description=text,
            explanation="Deterministic check: the figure is absent from the evidence and ticket.",
            origin="application",
        )
        for text in flagged
    ]
    return VerificationResult(
        passed=not needs_review,
        unsupported_claims=unsupported,
        missing_information=information[:MAX_ITEMS_PER_LIST],
        issues=issues,
        review_required=needs_review,
        findings=all_findings,
    )


def _to_verification_output(output: Any) -> VerificationModelOutput:
    """Validate whatever the structured-output chain returned."""
    parsed: Any = output
    if isinstance(output, dict) and "parsed" in output:  # include_raw=True shape
        if output.get("parsing_error") is not None:
            raise ModelError(
                "The model returned a response that does not match the verification schema "
                f"({type(output['parsing_error']).__name__})."
            )
        parsed = output["parsed"]

    if parsed is None or parsed == {}:
        raise ModelError("The model returned an empty response.")
    if isinstance(parsed, VerificationModelOutput):
        return parsed
    try:
        return VerificationModelOutput.model_validate(parsed)
    except ValidationError as exc:
        fields = ", ".join(
            sorted({".".join(map(str, e["loc"])) or "response" for e in exc.errors()})
        )
        raise ModelError(f"The model returned an invalid verification (check: {fields}).") from exc


# --- deterministic figure check --------------------------------------------------------------

_NUMBER_WORDS = {
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "twelve": "12",
}
_DIGITS = re.compile(r"\d+(?:[.,]\d+)*")
_TIME_UNIT = r"(?:business\s+|working\s+)?(?:minutes?|hours?|days?|weeks?|months?)"
_WORD_FIGURE = re.compile(
    rf"\b({'|'.join(_NUMBER_WORDS)})\b(?=[\s-]+{_TIME_UNIT}\b)", re.IGNORECASE
)


def extract_figures(text: str) -> list[str]:
    """Numbers in ``text`` in order of appearance: digit runs, and spelled-out numbers that
    directly precede a time unit ("three business days" -> "3")."""
    found: list[tuple[int, str]] = []
    for match in _DIGITS.finditer(text):
        found.append((match.start(), match.group().replace(",", "").rstrip(".")))
    for match in _WORD_FIGURE.finditer(text):
        found.append((match.start(), _NUMBER_WORDS[match.group(1).lower()]))
    return [figure for _, figure in sorted(found)]


def find_unsupported_figures(
    reply: str, chunks: list[RetrievedChunk], ticket: TicketInput
) -> list[str]:
    """Figures in ``reply`` that appear in neither the evidence nor the ticket."""
    allowed: set[str] = set(extract_figures(ticket.message))
    for chunk in chunks:
        allowed.update(extract_figures(chunk.text))
    flagged = []
    for figure in dict.fromkeys(extract_figures(reply)):
        if figure not in allowed:
            flagged.append(
                f"The figure '{figure}' in the reply does not appear in the retrieved "
                "evidence or the ticket."
            )
    return flagged[:MAX_ITEMS_PER_LIST]
