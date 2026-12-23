"""The dashboard pages. Each page asks the API for data and shows exactly what it returns."""

from __future__ import annotations

import secrets
from collections.abc import Callable
from typing import Any

import streamlit as st

from support_ui import components as ui
from support_ui import eval_page
from support_ui.client import ApiClient, ApiError
from support_ui.samples import SAMPLES, by_title

PAGES = (
    "Dashboard",
    "New Ticket",
    "Sample Library",
    "Ticket Result",
    "Human Review",
    "History",
    "Evaluation Results",
)
MAX_MESSAGE_CHARS = 4000  # the API's limit
MAX_NOTE_CHARS = 1000  # the API's limit
RUNNING_TEXT = (
    "Running Triage, Retrieval, Drafting and Verification. This waits for the LLM provider "
    "and can take a little while."
)


# --- state and navigation --------------------------------------------------------------------


def new_ticket_id() -> str:
    return f"T-{secrets.token_hex(4).upper()}"


def init_state() -> None:
    """Defaults, plus any page change requested by a button (applied before the sidebar exists)."""
    state = st.session_state
    state.setdefault("nav", "Dashboard")
    state.setdefault("selected_thread", None)
    state.setdefault("draft_message", "")
    state.setdefault("draft_ticket_id", new_ticket_id())
    state.setdefault("session_submitted", [])
    target = state.pop("_goto", None)
    if target in PAGES:
        state["nav"] = target


def goto(page: str, thread_id: str | None = None) -> None:
    """Request a page (and optionally a ticket). Safe in callbacks and in page bodies."""
    st.session_state["_goto"] = page
    if thread_id is not None:
        st.session_state["selected_thread"] = thread_id
        st.session_state["_pick"] = thread_id  # applied once, by the page that has a picker


def flash(kind: str, message: str) -> None:
    st.session_state["_flash"] = (kind, message)


def show_flash() -> None:
    item = st.session_state.pop("_flash", None)
    if item is not None:
        kind, message = item
        {"success": st.success, "error": st.error, "info": st.info}.get(kind, st.info)(message)


def call(function: Callable[..., Any], *args: Any) -> Any:
    """Call the API; on failure show a safe message and return ``None``."""
    try:
        return function(*args)
    except ApiError as error:
        ui.api_error(error)
        return None


# --- sidebar ---------------------------------------------------------------------------------


def sidebar(client: ApiClient) -> None:
    with st.sidebar:
        ui.html_block(
            '<div class="cs-brand">Customer Support</div>'
            '<div class="cs-sub">Four-agent workflow · human review</div>'
        )
        st.radio("Navigation", PAGES, key="nav", label_visibility="collapsed")
        st.divider()
        try:
            health = client.health()
        except ApiError:
            ui.html_block(ui.badge("API offline", "red"))
            st.caption("Start the API, then reload this page.")
        else:
            ui.html_block(ui.badge("API online", "green" if health["status"] == "ok" else "amber"))
            checks = health["checks"]
            if not checks["llm_api_key_configured"]:
                st.caption("No LLM API key is configured: submitting a ticket will be refused.")
            if not checks["vector_index_present"]:
                st.caption("The knowledge-base index was not found.")
            st.caption(f"Provider: {health['llm_provider']}")
        st.caption("Drafts are never sent to customers.")


# --- shared row list -------------------------------------------------------------------------


def ticket_rows(items: list[dict[str, Any]], prefix: str) -> None:
    for item in items:
        with st.container(border=True):
            status, ids, category, preview, action = st.columns([1.3, 1.7, 1.3, 4, 0.9])
            with status:
                ui.html_block(ui.status_badge(item["workflow_status"]))
            with ids:
                ui.html_block(
                    f"<b>{ui.esc(item['ticket_id'])}</b>"
                    f'<div class="cs-muted">{ui.esc(item["thread_id"])}</div>'
                )
            with category:
                ui.html_block(
                    ui.badge(item["category"], "blue") if item["category"] else ui.badge("—")
                )
            with preview:
                ui.html_block(f'<div class="cs-muted">{ui.esc(item["message_preview"])}</div>')
            with action:
                st.button(
                    "Open",
                    key=f"{prefix}_open_{item['thread_id']}",
                    on_click=goto,
                    args=("Ticket Result", item["thread_id"]),
                )


# --- dashboard -------------------------------------------------------------------------------


def dashboard(client: ApiClient) -> None:
    ui.page_header("Dashboard", "Saved tickets and the review queue.")
    show_flash()
    data = call(client.list_tickets)
    if data is None:
        return
    counts = data["counts"]
    reviewed = counts.get("approved", 0) + counts.get("rejected", 0)
    tiles = [
        ("Tickets saved", data["total"]),
        ("Completed", counts.get("completed", 0)),
        ("Pending review", counts.get("pending_review", 0)),
        ("Reviewed", reviewed),
        ("Failed", counts.get("failed", 0)),
    ]
    for column, (label, value) in zip(st.columns(len(tiles)), tiles, strict=True):
        column.metric(label, value, border=True)
    st.caption(
        "These counts are read from the checkpoint database, so they persist across restarts. "
        f"No evidence: {counts.get('no_evidence', 0)}. "
        f"Submitted in this browser session: {len(st.session_state['session_submitted'])}."
    )
    if counts.get("pending_review", 0):
        st.warning(f"{counts['pending_review']} draft(s) are waiting for a human decision.")
        st.button(
            "Open the review queue", key="dash_to_review", on_click=goto, args=("Human Review",)
        )

    st.subheader("Recent tickets")
    if not data["items"]:
        ui.empty_state(
            "No tickets yet",
            "Submit a ticket or pick one from the sample library to see the four agents work.",
        )
        st.button(
            "Create a ticket", key="dash_new", on_click=goto, args=("New Ticket",), type="primary"
        )
        return
    ticket_rows(data["items"][:6], "recent")


# --- new ticket and sample library -----------------------------------------------------------


def use_sample(title: str | None) -> None:
    sample = by_title(title)
    if sample is not None:
        st.session_state["draft_message"] = sample.message


def use_sample_and_open(title: str) -> None:
    use_sample(title)
    goto("New Ticket")


def clear_form() -> None:
    st.session_state["draft_message"] = ""
    st.session_state["draft_ticket_id"] = new_ticket_id()
    st.session_state["sample_choice"] = None


def _remember(key: str, source: str) -> None:
    st.session_state[key] = st.session_state[source]


def new_ticket(client: ApiClient) -> None:
    ui.page_header("New Support Ticket", "Submit a customer message to the four-agent workflow.")
    show_flash()
    state = st.session_state
    # Widget state is dropped when a page is not shown, so the form is restored from these.
    state["ticket_id"] = state["draft_ticket_id"]
    state["ticket_message"] = state["draft_message"]

    form, aside = st.columns([3, 2])
    with form, st.container(border=True):
        st.text_input(
            "Ticket ID",
            key="ticket_id",
            max_chars=64,
            on_change=_remember,
            args=("draft_ticket_id", "ticket_id"),
        )
        picked = st.selectbox(
            "Start from a sample",
            [sample.title for sample in SAMPLES],
            index=None,
            placeholder="Choose a sample query…",
            key="sample_choice",
        )
        sample = by_title(picked)
        if sample is not None:
            st.caption(f"Topic hint: {sample.topic}. {sample.description}")
            st.button("Insert sample", key="insert_sample", on_click=use_sample, args=(picked,))
        st.text_area(
            "Customer message",
            key="ticket_message",
            height=210,
            max_chars=MAX_MESSAGE_CHARS,
            placeholder="Describe the customer's problem…",
            on_change=_remember,
            args=("draft_message", "ticket_message"),
        )
        st.info(
            "Submitting runs the four agents and sends up to four requests to the configured LLM "
            "provider, which uses its quota."
        )
        submit, clear, _ = st.columns([1.2, 1, 3])
        submitted = submit.button(
            "Submit ticket", key="submit_ticket", type="primary", width="stretch"
        )
        clear.button("Clear", key="clear_form", on_click=clear_form, width="stretch")

    with aside, st.container(border=True):
        ui.html_block('<div class="cs-eyebrow">What happens</div>')
        st.markdown(
            "1. **Triage** classifies the ticket.\n"
            "2. **Retrieval** searches the policy knowledge base through a tool call.\n"
            "3. **Drafting** writes a reply from that evidence only.\n"
            "4. **Verification** checks the draft against the evidence.\n\n"
            "A draft the verifier cannot confirm waits in **Human Review**."
        )
        st.caption("Every result shown comes from the workflow; nothing is pre-written.")

    if submitted:
        _submit(client)


def _submit(client: ApiClient) -> None:
    state = st.session_state
    message = state["ticket_message"].strip()
    if not message:
        st.warning("Enter the customer's message first.")
        return
    state["draft_message"] = state["ticket_message"]
    with st.spinner(RUNNING_TEXT):
        ticket = call(client.submit_ticket, message, state["ticket_id"].strip() or None)
    if ticket is None:
        return  # the error is shown and the form keeps its content
    state["session_submitted"].append(ticket["thread_id"])
    state["draft_message"] = ""
    state["draft_ticket_id"] = new_ticket_id()
    goto("Ticket Result", ticket["thread_id"])
    st.rerun()


def sample_library(client: ApiClient) -> None:
    ui.page_header(
        "Sample Library",
        "Seven realistic customer messages. Copy one, or use it in a new ticket and edit it first.",
    )
    st.caption(
        "The topic is only a hint for browsing. The category, evidence and reply for each ticket "
        "come from the agents."
    )
    for index, sample in enumerate(SAMPLES, start=1):
        with st.container(border=True):
            ui.html_block(
                f'<div class="cs-eyebrow">Sample {index}</div>'
                f'<div style="font-weight:600;margin:2px 0 4px 0">{ui.esc(sample.title)} '
                f"{ui.badge(sample.topic, 'blue')}</div>"
                f'<div class="cs-muted" style="margin-bottom:10px">'
                f"{ui.esc(sample.description)}</div>"
            )
            ui.text_block(sample.message)
            copy, use, _ = st.columns([1, 1.4, 4])
            with copy:
                ui.copy_button(sample.message, "Copy")
            use.button(
                "Use this query",
                key=f"use_{sample.key}",
                on_click=use_sample_and_open,
                args=(sample.title,),
                type="primary",
            )


# --- ticket result ---------------------------------------------------------------------------


def ticket_result(client: ApiClient) -> None:
    ui.page_header("Ticket Result", "What each agent produced for one ticket.")
    show_flash()
    history = call(client.list_tickets)
    if history is None:
        return
    items = history["items"]
    if not items:
        ui.empty_state("No tickets yet", "Submit a ticket to see its workflow here.")
        return
    options = [item["thread_id"] for item in items]
    labels = {i["thread_id"]: f"{i['ticket_id']}  ·  {i['thread_id']}" for i in items}
    picked = st.session_state.pop("_pick", None)
    if picked in options:
        st.session_state["result_pick"] = picked
    chosen = st.selectbox(
        "Ticket", options, key="result_pick", format_func=lambda t: labels.get(t, t)
    )
    st.session_state["selected_thread"] = chosen
    ticket = call(client.get_ticket, chosen)
    if ticket is not None:
        render_ticket(ticket)


def render_ticket(ticket: dict[str, Any]) -> None:
    status = ticket["workflow_status"]
    thread_id = ticket["thread_id"]
    ui.html_block(
        f'<div style="display:flex;gap:12px;align-items:center;margin:6px 0 2px 0">'
        f'<span style="font-size:1.25rem;font-weight:600">{ui.esc(ticket["ticket_id"])}</span>'
        f"{ui.status_badge(status)}</div>"
        f'<div class="cs-muted">thread {ui.esc(thread_id)} · created '
        f"{ui.esc(ticket['created_at'])}</div>"
    )
    st.write("")
    ui.html_block('<div class="cs-eyebrow">Customer message</div>')
    ui.text_block(ticket["customer_message"])
    st.write("")
    ui.html_block('<div class="cs-eyebrow">Agent workflow</div>')
    ui.stage_overview(ticket)
    st.caption(
        "Each card shows the finished result of that agent from the saved workflow state. The API "
        "returns the final state, so there is no live progress feed."
    )

    if status == "pending_review":
        st.warning(
            "Human review required. The verifier could not confirm this draft, so it is not "
            "treated as verified."
        )
        st.button(
            "Open in Human Review",
            key=f"to_review_{thread_id}",
            on_click=goto,
            args=("Human Review", thread_id),
        )
    elif status == "approved":
        st.success("A reviewer approved this draft. This is recorded only; nothing was sent.")
    elif status == "rejected":
        st.error("A reviewer rejected this draft. It must not be sent.")
    elif status == "no_evidence":
        st.info(
            "The search found no supporting policy evidence, so no reply was drafted. "
            "Escalate this ticket to a human agent."
        )
    elif status == "failed":
        where = ui.STAGES.get(ticket.get("failed_stage") or "")
        st.error(
            f"The workflow failed{f' at the {where} agent' if where else ''}: "
            f"{ticket['error'] or 'no details were recorded.'}"
        )

    tabs = st.tabs(["AI response", "Retrieved knowledge", "Verification", "Details"])
    with tabs[0]:
        response_tab(ticket)
    with tabs[1]:
        knowledge_tab(ticket)
    with tabs[2]:
        verification_tab(ticket)
    with tabs[3]:
        details_tab(ticket)


_RESPONSE_TITLES = {
    "pending_review": "Draft reply: NOT verified, awaiting human review",
    "approved": "Draft reply: approved by a reviewer (recorded only; nothing was sent)",
    "rejected": "Draft reply: REJECTED by a reviewer (do not send)",
}
NOT_VERIFIED_TITLE = "Draft reply: NOT VERIFIED"
NOT_VERIFIED_WARNING = (
    "NOT VERIFIED. Verification did not finish for this draft, so nothing confirms that it matches "
    "the policy evidence. Do not send it to a customer."
)


def is_verified(ticket: dict[str, Any]) -> bool:
    """True only for a finished workflow whose verifier returned VERIFIED."""
    verification = ticket.get("verification")
    return bool(
        ticket["workflow_status"] == "completed"
        and verification
        and verification["status"] == "VERIFIED"
        and verification["passed"]
    )


def draft_title(ticket: dict[str, Any]) -> str:
    """The heading over a displayed draft. A draft is called verified only when it was."""
    status = ticket["workflow_status"]
    if status in _RESPONSE_TITLES:
        return _RESPONSE_TITLES[status]
    if is_verified(ticket):
        return "Draft reply: verified against the retrieved evidence"
    if status == "failed":
        return f"{NOT_VERIFIED_TITLE} (the workflow failed before verification finished)"
    return NOT_VERIFIED_TITLE


def response_tab(ticket: dict[str, Any]) -> None:
    draft = ticket["draft"]
    if not draft or not draft["response"]:
        st.caption("No reply was generated for this ticket.")
        return
    verified = is_verified(ticket)
    if not verified and ticket["workflow_status"] not in _RESPONSE_TITLES:
        st.error(NOT_VERIFIED_WARNING)
    ui.html_block(f'<div class="cs-eyebrow">{ui.esc(draft_title(ticket))}</div>')
    ui.text_block(draft["response"])
    ui.copy_button(draft["response"], "Copy response" if verified else "Copy draft (not verified)")
    if draft["source_ids"]:
        st.caption("Based on: " + ", ".join(draft["source_ids"]))
    st.caption(ui.VERIFICATION_NOTE)


def knowledge_tab(ticket: dict[str, Any]) -> None:
    retrieval = ticket["retrieval"]
    if not retrieval:
        st.caption("Retrieval did not run for this ticket.")
        return
    if retrieval["query"]:
        ui.html_block(
            f'<div class="cs-eyebrow">Search query chosen by the retrieval agent</div>'
            f'<div style="margin:2px 0 10px 0">{ui.esc(retrieval["query"])}</div>'
        )
    if not retrieval["chunks"]:
        st.caption("The search returned no passages.")
        return
    cited = set(ticket["draft"]["source_ids"]) if ticket["draft"] else set()
    ui.evidence_list(
        retrieval["chunks"], cited, ui.evidence_ids_cited_by_findings(ticket["verification"])
    )
    st.caption(ui.SCORE_NOTE)


def verification_tab(ticket: dict[str, Any]) -> None:
    verification = ticket["verification"]
    if not verification:
        st.caption("Verification did not run because no draft was generated.")
        return
    ui.html_block(
        f"{ui.stage_badge(verification['status'])} "
        f'<span class="cs-muted">passed: {"yes" if verification["passed"] else "no"} · '
        f"review required: {'yes' if verification['review_required'] else 'no'}</span>"
    )
    st.write("")
    ui.findings_panel(verification)
    st.caption(ui.VERIFICATION_NOTE)


def details_tab(ticket: dict[str, Any]) -> None:
    triage = ticket["triage"]
    if triage:
        ui.html_block('<div class="cs-eyebrow">Triage</div>')
        st.write(
            f"Category **{triage['category']}**, intent `{triage['intent']}`, confidence "
            f"{triage['confidence']:.2f}."
        )
        ui.text_block(triage["reasoning"])
        st.caption(
            "Review flag set by the triage agent: "
            f"{'yes' if triage['requires_human_review'] else 'no'}. It is shown for information "
            "and does not change what happens to the ticket."
        )
    review = ticket["review"]
    if review:
        ui.html_block('<div class="cs-eyebrow" style="margin-top:14px">Human decision</div>')
        st.write(
            f"**{review['status']}**"
            + (f": {review['reviewer_note']}" if review["reviewer_note"] else "")
        )
    if not triage and not review:
        st.caption("No further details were recorded.")


# --- human review ----------------------------------------------------------------------------


def human_review(client: ApiClient) -> None:
    ui.page_header("Human Review", "Drafts the verifier could not confirm. A person decides.")
    show_flash()
    queue = call(client.pending_reviews)
    if queue is None:
        return
    items = queue["items"]
    if not items:
        ui.empty_state(
            "Nothing is waiting for review",
            "When the verifier cannot confirm a draft, it appears here until someone decides.",
        )
        return
    by_thread = {item["thread_id"]: item for item in items}
    picked = st.session_state.pop("_pick", None)
    if picked in by_thread:
        st.session_state["review_pick"] = picked
    st.caption(f"{queue['total']} review(s) pending, oldest first.")
    chosen = st.selectbox(
        "Pending review",
        list(by_thread),
        key="review_pick",
        format_func=lambda t: f"{by_thread[t]['ticket_id']}  ·  {t}",
    )
    review_detail(client, by_thread[chosen])


def review_detail(client: ApiClient, item: dict[str, Any]) -> None:
    thread_id = item["thread_id"]
    ui.html_block(
        f'<div style="display:flex;gap:12px;align-items:center">'
        f'<span style="font-size:1.25rem;font-weight:600">{ui.esc(item["ticket_id"])}</span>'
        f"{ui.status_badge('pending_review')}</div>"
        f'<div class="cs-muted">thread {ui.esc(thread_id)}</div>'
    )
    st.write("")
    ui.html_block('<div class="cs-eyebrow">Why this needs review</div>')
    st.warning(item["reason"])
    triage = item.get("triage")
    if triage:
        flag = "yes" if triage["requires_human_review"] else "no"
        st.caption(
            f"Triage: {triage['category']} / {triage['intent']} (confidence "
            f"{triage['confidence']:.2f}). Triage review flag: {flag} (advisory)."
        )
    ui.html_block('<div class="cs-eyebrow" style="margin-top:12px">Customer message</div>')
    ui.text_block(item["customer_message"])
    ui.html_block('<div class="cs-eyebrow" style="margin-top:12px">Draft under review</div>')
    ui.text_block(item["draft_response"])
    ui.copy_button(item["draft_response"], "Copy draft")
    ui.html_block('<div class="cs-eyebrow" style="margin-top:12px">Verification findings</div>')
    ui.findings_panel(item)
    if item["evidence"]:
        ui.html_block('<div class="cs-eyebrow" style="margin-top:12px">Evidence passages</div>')
        for passage in item["evidence"]:
            with st.expander(f"{passage['chunk_id']}  ·  {passage['source']}"):
                ui.text_block(passage["text"])

    st.divider()
    note = st.text_input(
        "Reviewer note (optional)", key=f"note_{thread_id}", max_chars=MAX_NOTE_CHARS
    )
    approve, reject, _ = st.columns([1, 1, 3])
    if approve.button("Approve", key=f"approve_{thread_id}", type="primary", width="stretch"):
        _decide(client.approve, thread_id, note, "approved")
    if reject.button("Reject", key=f"reject_{thread_id}", width="stretch"):
        _decide(client.reject, thread_id, note, "rejected")
    st.caption(
        "The decision resumes the saved workflow and is stored in SQLite. "
        "Nothing is sent to the customer."
    )


def _decide(action: Callable[..., Any], thread_id: str, note: str, verb: str) -> None:
    with st.spinner("Recording the decision…"):
        result = call(action, thread_id, note.strip())
    if result is None:
        return
    flash(
        "success", f"{result['ticket_id']} {verb}. The workflow resumed and the decision was saved."
    )
    goto("Human Review")
    st.rerun()


# --- history ---------------------------------------------------------------------------------


def history(client: ApiClient) -> None:
    ui.page_header("History", "Every ticket saved in the checkpoint database, newest first.")
    data = call(client.list_tickets)
    if data is None:
        return
    if not data["items"]:
        ui.empty_state("No tickets yet", "Tickets you submit are saved and listed here.")
        return
    statuses = ["All", *sorted({i["workflow_status"] for i in data["items"]})]
    chosen = st.selectbox("Status", statuses, key="history_filter")
    shown = [i for i in data["items"] if chosen == "All" or i["workflow_status"] == chosen]
    st.caption(f"{len(shown)} of {data['total']} ticket(s).")
    ticket_rows(shown, "history")


# --- entry ----------------------------------------------------------------------------------


PAGE_FUNCTIONS: dict[str, Callable[[ApiClient], None]] = {
    "Dashboard": dashboard,
    "New Ticket": new_ticket,
    "Sample Library": sample_library,
    "Ticket Result": ticket_result,
    "Human Review": human_review,
    "History": history,
    "Evaluation Results": lambda client: eval_page.evaluation_results(),
}


def run(client: ApiClient) -> None:
    init_state()
    sidebar(client)
    PAGE_FUNCTIONS[st.session_state["nav"]](client)
