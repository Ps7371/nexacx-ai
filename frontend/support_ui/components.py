"""Reusable rendering pieces. Everything that came from a customer, a model or the API is escaped
before it is placed in HTML; nothing dynamic is ever passed to ``unsafe_allow_html`` unescaped."""

from __future__ import annotations

import base64
import html
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from support_ui.client import ApiError

WORKFLOW_STATUS = {
    "pending_review": ("Pending review", "amber"),
    "approved": ("Approved", "green"),
    "rejected": ("Rejected", "red"),
    "completed": ("Completed", "green"),
    "no_evidence": ("No evidence", "grey"),
    "failed": ("Failed", "red"),
}
STAGE_TONE = {
    "SUCCESS": "green",
    "GENERATED": "green",
    "VERIFIED": "green",
    "NO_RESULTS": "grey",
    "NO_EVIDENCE": "grey",
    "REVIEW_REQUIRED": "amber",
    "FAILED": "red",
}
SCORE_NOTE = (
    "Relevance score = exp(-cosine distance); higher is more similar. "
    "It is not a probability or a confidence."
)
VERIFICATION_NOTE = (
    "Verification is model-assisted and is not a guarantee of factual correctness. "
    "Nothing is ever sent to a customer from this application."
)


def esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def badge(label: str, tone: str = "grey") -> str:
    return f'<span class="cs-badge cs-{tone}">{esc(label)}</span>'


def status_badge(status: str) -> str:
    label, tone = WORKFLOW_STATUS.get(status, (status, "grey"))
    return badge(label, tone)


def stage_badge(value: str | None) -> str:
    if not value:
        return badge("Not reached", "grey")
    return badge(value.replace("_", " "), STAGE_TONE.get(value, "grey"))


def html_block(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def text_block(text: str) -> None:
    html_block(f'<div class="cs-block">{esc(text)}</div>')


def page_header(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)


def empty_state(title: str, body: str) -> None:
    with st.container(border=True):
        html_block(
            f'<div style="padding:18px 6px;text-align:center">'
            f'<div style="font-weight:600;margin-bottom:6px">{esc(title)}</div>'
            f'<div class="cs-muted">{esc(body)}</div></div>'
        )


def api_error(error: ApiError) -> None:
    st.error(error.message)


def copy_button(text: str, label: str = "Copy") -> None:
    """A real copy-to-clipboard button. The text travels base64-encoded, so no customer or model
    text is ever interpolated into the script."""
    payload = base64.b64encode(text.encode("utf-8")).decode("ascii")
    components.html(
        f"""
<button id="copy" style="font:500 13px system-ui,sans-serif;color:#E6E8EE;background:#161A23;
border:1px solid #232838;border-radius:8px;padding:7px 14px;cursor:pointer">{esc(label)}</button>
<script>
const button = document.getElementById("copy");
const bytes = Uint8Array.from(atob("{payload}"), (c) => c.charCodeAt(0));
const text = new TextDecoder().decode(bytes);
button.onclick = async () => {{
  try {{ await navigator.clipboard.writeText(text); }}
  catch (e) {{
    const box = document.createElement("textarea");
    box.value = text; document.body.appendChild(box); box.select();
    document.execCommand("copy"); box.remove();
  }}
  button.textContent = "Copied";
  setTimeout(() => (button.textContent = "{esc(label)}"), 1500);
}};
</script>""",
        height=44,
    )


STAGES = {
    "triage": "Triage",
    "retrieval": "Retrieval",
    "drafting": "Drafting",
    "verification": "Verification",
}
FAILED_NOTES = {
    "triage": "no classification was returned",
    "retrieval": "the knowledge-base search failed",
    "drafting": "no reply was produced",
    "verification": "verification did not complete",
}


def failed_cell(stage: str) -> str:
    """The card of the agent whose step failed."""
    return (
        f"{badge('FAILED', 'red')}"
        f'<div class="cs-muted" style="margin-top:8px">{esc(FAILED_NOTES[stage])}</div>'
    )


def stage_overview(ticket: dict[str, Any]) -> None:
    """The four agents, each with what it actually produced, that it failed, or that it was not
    reached. The failed agent comes from the API's ``failed_stage``: the draft status alone cannot
    say which agent failed, because the graph also marks it FAILED when triage or retrieval fail."""
    triage, retrieval = ticket.get("triage"), ticket.get("retrieval")
    draft, verification = ticket.get("draft"), ticket.get("verification")
    failed = ticket.get("failed_stage")

    if failed == "triage":
        triage_cell = failed_cell("triage")
    elif triage:
        flag = "yes" if triage["requires_human_review"] else "no"
        triage_cell = (
            f"{badge(triage['category'], 'blue')}"
            f'<div class="cs-muted" style="margin-top:8px">{esc(triage["intent"])}<br>'
            f"confidence {triage['confidence']:.2f}<br>review flag: {flag} (advisory)</div>"
        )
    else:
        triage_cell = stage_badge(None)
    if failed == "retrieval":
        retrieval_cell = failed_cell("retrieval")
    elif retrieval:
        retrieval_cell = (
            f"{stage_badge(retrieval['status'])}"
            f'<div class="cs-muted" style="margin-top:8px">{len(retrieval["chunks"])} passage(s)'
            f"</div>"
        )
    else:
        retrieval_cell = stage_badge(None)
    if failed == "drafting":
        draft_cell = failed_cell("drafting")
    elif draft:
        draft_cell = (
            f"{stage_badge(draft['status'])}"
            f'<div class="cs-muted" style="margin-top:8px">cites {len(draft["source_ids"])} '
            f"source(s)</div>"
        )
    else:
        draft_cell = stage_badge(None)
    if failed == "verification":
        verification_cell = failed_cell("verification")
    elif verification:
        verification_cell = (
            f"{stage_badge(verification['status'])}"
            f'<div class="cs-muted" style="margin-top:8px">'
            f"{len(verification['unsupported_claims'])} unsupported claim(s)<br>"
            f"{len(verification['issues'])} issue(s)</div>"
        )
    else:
        verification_cell = stage_badge(None)

    cells = [
        ("1", "Triage", triage_cell),
        ("2", "Retrieval", retrieval_cell),
        ("3", "Drafting", draft_cell),
        ("4", "Verification", verification_cell),
    ]
    for column, (number, name, cell) in zip(st.columns(4), cells, strict=True):
        with column:
            html_block(
                f'<div class="cs-stage"><div class="cs-eyebrow">Agent {number}</div>'
                f'<div class="cs-name">{esc(name)}</div>{cell}</div>'
            )


def evidence_list(chunks: list[dict[str, Any]], cited: set[str], finding_ids: set[str]) -> None:
    for chunk in chunks:
        rank = chunk.get("metadata", {}).get("rank")
        policy = chunk.get("metadata", {}).get("policy_id", "")
        marks = []
        if chunk["chunk_id"] in cited:
            marks.append("cited in reply")
        if chunk["chunk_id"] in finding_ids:
            marks.append("cited by a finding")
        title = f"#{rank}  {policy}  ·  {chunk['source']}  ·  score {chunk['relevance_score']:.3f}"
        if marks:
            title += "  ·  " + ", ".join(marks)
        with st.expander(title, expanded=False):
            html_block(f'<div class="cs-muted">{esc(chunk["chunk_id"])}</div>')
            text_block(chunk["text"])


def findings_panel(verification: dict[str, Any]) -> None:
    findings = verification["findings"]
    if findings:
        for item in findings:
            label = item["category"].replace("_", " ")
            blocking = "blocking" if item["blocking"] else "note"
            with st.container(border=True):
                html_block(
                    f"{badge(label, 'amber' if item['blocking'] else 'grey')} "
                    f'<span class="cs-muted">{esc(blocking)} · {esc(item["origin"])}</span>'
                    f'<div style="margin:8px 0 4px 0">{esc(item["description"])}</div>'
                )
                if item["explanation"]:
                    html_block(f'<div class="cs-muted">{esc(item["explanation"])}</div>')
                for ref in item["evidence"]:
                    html_block(
                        f'<div class="cs-quote" style="margin-top:8px">“{esc(ref["quote"])}”'
                        f'<div class="cs-muted">{esc(ref["chunk_id"])}</div></div>'
                    )
    for text in verification["unsupported_claims"]:
        st.warning(f"Unsupported claim: {text}")
    for text in verification["issues"]:
        st.warning(text)
    for text in verification["missing_information"]:
        st.info(text)
    if not (findings or verification["unsupported_claims"] or verification["issues"]):
        st.caption("The verifier reported no findings.")


def evidence_ids_cited_by_findings(verification: dict[str, Any] | None) -> set[str]:
    if not verification:
        return set()
    return {ref["chunk_id"] for item in verification["findings"] for ref in item["evidence"]}
