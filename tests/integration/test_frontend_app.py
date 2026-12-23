"""The real Streamlit script, driven with Streamlit's ``AppTest``, against the real FastAPI app.

Chain under test: dashboard script -> HTTP client -> FastAPI app (in-process ``TestClient``) ->
real reviewed LangGraph graph with fake agents -> real SQLite checkpoints (a temporary file).
Nothing here can reach an LLM provider or the project's own databases.
"""

from __future__ import annotations

import base64
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import httpx
import pytest
import streamlit
from streamlit.testing.v1 import AppTest

from api_support import (
    FLAGGED,
    MESSAGE,
    REPLY,
    Harness,
    StubRetriever,
    api_harness,
    fake_model,
    submit,
)
from customer_support.api.service import SupportService
from customer_support.exceptions import ConfigurationError, RetrievalError
from fakes import FakeToolCallingModel, triage_payload

REPO = Path(__file__).resolve().parents[2]
FRONTEND = REPO / "frontend"
sys.path.insert(0, str(FRONTEND))

from support_ui import client as client_module  # noqa: E402
from support_ui import components, pages  # noqa: E402
from support_ui.client import ApiClient  # noqa: E402
from support_ui.samples import SAMPLES  # noqa: E402

APP = FRONTEND / "streamlit_app.py"


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "checkpoints" / "workflow.sqlite3"


@pytest.fixture(autouse=True)
def no_chat_model_can_be_created(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("a chat model was created; the dashboard tests must stay offline")

    for module in ("triage", "retrieval", "drafting", "verification"):
        monkeypatch.setattr(f"customer_support.agents.{module}.create_chat_model", boom)
    monkeypatch.setattr("customer_support.llm.factory.create_chat_model", boom)


@contextmanager
def dashboard(
    db: Path, monkeypatch: pytest.MonkeyPatch, **harness_options: Any
) -> Iterator[tuple[AppTest, Harness]]:
    with api_harness(db, **harness_options) as harness:
        monkeypatch.setattr(
            client_module,
            "build_client",
            lambda: ApiClient("http://testserver", http=harness.client),
        )
        app = AppTest.from_file(str(APP), default_timeout=30)
        app.run()
        assert not app.exception, app.exception
        yield app, harness


def page(app: AppTest, name: str) -> AppTest:
    app.sidebar.radio(key="nav").set_value(name).run()
    assert not app.exception, app.exception
    return app


def text(app: AppTest) -> str:
    """All visible text: markdown, captions and the status messages (sidebar included)."""
    values: list[str] = []
    for root in (app, app.sidebar):
        for kind in ("markdown", "caption", "warning", "error", "success", "info", "title"):
            values.extend(str(element.value) for element in getattr(root, kind))
    return "\n".join(values)


def counts(app: AppTest) -> dict[str, str]:
    return {metric.label: str(metric.value) for metric in app.metric}


# --- start up, navigation and the API connection ---------------------------------------------


def test_the_dashboard_starts_empty_and_shows_the_api_state(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with dashboard(db, monkeypatch) as (app, _):
        body = text(app)
        assert app.session_state["nav"] == "Dashboard"
        assert "API online" in body or "API offline" not in body
        assert "No tickets yet" in body
        assert counts(app)["Tickets saved"] == "0"
        assert "Drafts are never sent to customers." in body


def test_an_unreachable_api_is_reported_instead_of_crashing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    http = httpx.Client(transport=httpx.MockTransport(refuse), base_url="http://127.0.0.1:8000")
    monkeypatch.setattr(client_module, "build_client", lambda: ApiClient(http=http))
    app = AppTest.from_file(str(APP), default_timeout=30)
    app.run()

    assert not app.exception
    body = text(app)
    assert "API offline" in body and "Cannot reach the API" in body
    assert "uvicorn customer_support.api.app:create_app --factory" in body


def test_every_page_renders_without_error(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with dashboard(db, monkeypatch, model=fake_model(verify=FLAGGED)) as (app, harness):
        submit(harness.client, thread_id="th-1")
        for name in pages.PAGES:
            page(app, name)
            assert not app.exception, name


# --- the sample library ----------------------------------------------------------------------


def test_the_library_shows_all_seven_samples_with_copy_and_use_buttons(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[str] = []
    monkeypatch.setattr(components.components, "html", lambda markup, **kwargs: sent.append(markup))
    with dashboard(db, monkeypatch) as (app, _):
        page(app, "Sample Library")
        body = text(app)
        use_buttons = [b for b in app.button if str(b.key).startswith("use_")]

    assert len(use_buttons) == 7
    for sample in SAMPLES:
        assert sample.title in body and sample.message in body and sample.topic in body
    decoded = [
        base64.b64decode(m.group(1)).decode("utf-8")
        for markup in sent
        if (m := re.search(r'atob\("([^"]+)"\)', markup))
    ]
    assert decoded[-7:] == [s.message for s in SAMPLES]  # one working Copy button per sample


def test_using_a_sample_fills_the_ticket_form_and_it_stays_editable(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = SAMPLES[2]
    with dashboard(db, monkeypatch) as (app, _):
        page(app, "Sample Library")
        app.button(key=f"use_{sample.key}").click().run()

        assert app.session_state["nav"] == "New Ticket"
        assert app.text_area(key="ticket_message").value == sample.message
        edited = sample.message + " My order number is 1042."
        app.text_area(key="ticket_message").set_value(edited).run()
        assert app.text_area(key="ticket_message").value == edited
        # leaving and returning keeps the draft
        page(app, "Dashboard")
        page(app, "New Ticket")
        assert app.text_area(key="ticket_message").value == edited


def test_the_form_can_load_a_sample_from_the_selector_and_be_cleared(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = SAMPLES[4]
    with dashboard(db, monkeypatch) as (app, _):
        page(app, "New Ticket")
        assert app.text_area(key="ticket_message").value == ""
        app.selectbox(key="sample_choice").set_value(sample.title).run()
        assert sample.topic in text(app)
        app.button(key="insert_sample").click().run()
        assert app.text_area(key="ticket_message").value == sample.message
        app.button(key="clear_form").click().run()
        assert app.text_area(key="ticket_message").value == ""


# --- submitting a ticket ---------------------------------------------------------------------


def test_submitting_a_ticket_runs_the_agents_and_shows_the_actual_results(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with dashboard(db, monkeypatch) as (app, harness):
        page(app, "New Ticket")
        app.text_input(key="ticket_id").set_value("T-ABC")
        app.text_area(key="ticket_message").set_value(MESSAGE).run()
        app.button(key="submit_ticket").click().run()

        assert not app.exception, app.exception
        assert app.session_state["nav"] == "Ticket Result"
        body = text(app)
        assert "T-ABC" in body and MESSAGE in body
        assert REPLY in body  # the model's actual draft
        assert "REFUND" in body and "VERIFIED" in body and "SUCCESS" in body
        assert "verified against the retrieved evidence" in body
        assert "review flag: no (advisory)" in body
        assert len(app.session_state["session_submitted"]) == 1
        # the agents really ran, once, through the API
        assert (len(harness.model.calls), len(harness.model.draft_calls)) == (1, 1)
        assert len(harness.model.verify_calls) == 1 and harness.retriever.calls == 1
        saved = harness.client.get("/tickets").json()
        assert saved["total"] == 1 and saved["items"][0]["ticket_id"] == "T-ABC"


def test_the_result_page_shows_retrieved_evidence_and_the_verification(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with dashboard(db, monkeypatch) as (app, harness):
        submit(harness.client, thread_id="th-1")
        page(app, "Ticket Result")
        body = text(app)

    assert "Search query chosen by the retrieval agent" in body
    assert "REF-001::chunk-000" in body and "Policy text for REF-001." in body
    assert "Relevance score" in body and "not a probability" in body
    assert "Verification is model-assisted" in body
    assert "The verifier reported no findings." in body


def test_an_empty_message_is_not_submitted(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with dashboard(db, monkeypatch) as (app, harness):
        page(app, "New Ticket")
        app.button(key="submit_ticket").click().run()

        assert "Enter the customer's message first." in text(app)
        assert app.session_state["nav"] == "New Ticket"
        assert harness.model.calls == [] and app.session_state["session_submitted"] == []


def test_a_loading_message_is_shown_while_the_workflow_runs(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shown: list[str] = []

    def spinner(message: str, **kwargs: Any):
        shown.append(message)
        return nullcontext()

    monkeypatch.setattr(streamlit, "spinner", spinner)
    with dashboard(db, monkeypatch) as (app, _):
        page(app, "New Ticket")
        app.text_area(key="ticket_message").set_value(MESSAGE).run()
        app.button(key="submit_ticket").click().run()

    assert pages.RUNNING_TEXT in shown


def test_a_refused_submission_shows_the_api_error_and_keeps_the_message(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_key(saver: object) -> SupportService:
        def factory(_: object) -> object:
            raise ConfigurationError("GROQ_API_KEY is required when LLM_PROVIDER=groq.")

        return SupportService(saver, graph_factory=factory)

    with dashboard(db, monkeypatch, service_factory=no_key) as (app, _):
        page(app, "New Ticket")
        app.text_area(key="ticket_message").set_value(MESSAGE).run()
        app.button(key="submit_ticket").click().run()

        assert not app.exception
        assert [e.value for e in app.error] == ["GROQ_API_KEY is required when LLM_PROVIDER=groq."]
        assert app.session_state["nav"] == "New Ticket"
        assert app.text_area(key="ticket_message").value == MESSAGE
        assert app.session_state["session_submitted"] == []


def test_a_failed_workflow_is_shown_as_failed_with_its_reason(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with dashboard(db, monkeypatch, retriever=StubRetriever(ConfigurationError("x"))) as (app, _):
        page(app, "New Ticket")
        app.text_area(key="ticket_message").set_value(MESSAGE).run()
        app.button(key="submit_ticket").click().run()
        body = text(app)

    assert app.session_state["nav"] == "Ticket Result"
    assert "The workflow failed" in body and "Failed" in body


# --- which agent failed, and how a draft is labelled ------------------------------------------


class RateLimited(Exception):
    status_code = 429


def stage_cards(app: AppTest) -> dict[str, str]:
    """The four agent cards as {agent name: its visible text}, from the rendered markdown."""
    cards: dict[str, str] = {}
    for element in app.markdown:
        raw = str(element.value)
        if 'class="cs-stage"' not in raw:  # (the theme's CSS block mentions the class too)
            continue
        name = re.search(r'cs-name">([^<]+)<', raw)
        assert name, raw
        cards[name.group(1)] = re.sub(r"<[^>]+>", " ", raw)
    return cards


def open_ticket(app: AppTest, harness: Harness) -> str:
    """Submit one ticket through the API and open it on the Ticket Result page."""
    submit(harness.client, thread_id="th-1")
    page(app, "Ticket Result")
    return text(app)


def test_a_triage_failure_marks_triage_failed_and_the_rest_not_reached(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with dashboard(db, monkeypatch, model=fake_model(triage=RateLimited("quota"))) as (app, h):
        body = open_ticket(app, h)
        cards = stage_cards(app)

    assert "FAILED" in cards["Triage"] and "no classification" in cards["Triage"]
    for later in ("Retrieval", "Drafting", "Verification"):
        assert "Not reached" in cards[later] and "FAILED" not in cards[later]
    assert "The workflow failed at the Triage agent" in body
    assert "No reply was generated" in body


def test_a_retrieval_failure_marks_retrieval_failed(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with dashboard(db, monkeypatch, retriever=StubRetriever(RetrievalError("down"))) as (app, h):
        body = open_ticket(app, h)
        cards = stage_cards(app)

    assert "REFUND" in cards["Triage"] and "FAILED" not in cards["Triage"]
    assert "FAILED" in cards["Retrieval"]
    assert "Not reached" in cards["Drafting"] and "Not reached" in cards["Verification"]
    assert "failed at the Retrieval agent" in body


def test_a_drafting_failure_marks_drafting_failed(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = FakeToolCallingModel(
        payload=triage_payload("REFUND"), draft_payload=RateLimited("quota"), verify_payload={}
    )
    with dashboard(db, monkeypatch, model=model) as (app, h):
        body = open_ticket(app, h)
        cards = stage_cards(app)

    assert "SUCCESS" in cards["Retrieval"] and "FAILED" not in cards["Retrieval"]
    assert "FAILED" in cards["Drafting"] and "no reply was produced" in cards["Drafting"]
    assert "Not reached" in cards["Verification"]
    assert "failed at the Drafting agent" in body


def test_a_verification_failure_marks_verification_and_labels_the_draft_not_verified(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with dashboard(db, monkeypatch, model=fake_model(verify=RateLimited("quota"))) as (app, h):
        body = open_ticket(app, h)
        cards = stage_cards(app)
        warnings = [str(w.value) for w in app.error]

    assert "GENERATED" in cards["Drafting"] and "FAILED" not in cards["Drafting"]
    assert "FAILED" in cards["Verification"] and "did not complete" in cards["Verification"]
    assert "failed at the Verification agent" in body
    # The reply is shown, but never as verified or approved.
    assert REPLY in body
    assert "Draft reply: NOT VERIFIED" in body
    assert "verified against the retrieved evidence" not in body
    assert any("NOT VERIFIED" in w and "Do not send" in w for w in warnings)


def test_a_verified_draft_is_labelled_verified_and_has_no_warning(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with dashboard(db, monkeypatch) as (app, h):
        body = open_ticket(app, h)
        cards = stage_cards(app)
        errors = [str(e.value) for e in app.error]

    assert "Draft reply: verified against the retrieved evidence" in body
    assert "NOT VERIFIED" not in body and not errors
    assert all("FAILED" not in card and "Not reached" not in card for card in cards.values())


def test_a_draft_awaiting_review_is_not_called_verified_or_failed(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with dashboard(db, monkeypatch, model=fake_model(verify=FLAGGED)) as (app, h):
        body = open_ticket(app, h)
        cards = stage_cards(app)

    assert "Draft reply: NOT verified, awaiting human review" in body
    assert "REVIEW REQUIRED" in cards["Verification"]
    assert all("FAILED" not in card for card in cards.values())
    assert "The workflow failed" not in body


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ("approve", "Draft reply: approved by a reviewer"),
        ("reject", "Draft reply: REJECTED by a reviewer (do not send)"),
    ],
)
def test_reviewed_drafts_keep_their_review_labels(
    db: Path, monkeypatch: pytest.MonkeyPatch, action: str, expected: str
) -> None:
    with dashboard(db, monkeypatch, model=fake_model(verify=FLAGGED)) as (app, h):
        submit(h.client, thread_id="th-r")
        assert h.client.post(f"/reviews/th-r/{action}").status_code == 200
        page(app, "Ticket Result")
        body = text(app)
        cards = stage_cards(app)

    assert expected in body
    assert "REVIEW REQUIRED" in cards["Verification"]  # a human decision never rewrites it
    assert all("FAILED" not in card for card in cards.values())


def test_no_evidence_is_not_shown_as_a_failure(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with dashboard(db, monkeypatch, retriever=StubRetriever([])) as (app, h):
        body = open_ticket(app, h)
        cards = stage_cards(app)

    assert all("FAILED" not in card for card in cards.values())
    assert "The workflow failed" not in body and "No reply was generated" in body


def test_draft_title_and_verified_rule() -> None:
    base = {"workflow_status": "completed", "verification": None}
    verified = {"status": "VERIFIED", "passed": True}
    assert pages.draft_title({**base, "verification": verified}).endswith("retrieved evidence")
    assert pages.is_verified({**base, "verification": verified})
    # Completed but without a finished verification: never called verified.
    assert pages.draft_title(base) == "Draft reply: NOT VERIFIED"
    assert not pages.is_verified({**base, "verification": {"status": "VERIFIED", "passed": False}})
    failed = {**base, "workflow_status": "failed"}
    assert pages.draft_title(failed).startswith("Draft reply: NOT VERIFIED")
    assert "failed before verification" in pages.draft_title(failed)


def test_a_search_with_no_results_tells_the_reviewer_to_escalate(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with dashboard(db, monkeypatch, retriever=StubRetriever([])) as (app, harness):
        submit(harness.client, thread_id="th-1")
        page(app, "Ticket Result")
        body = text(app)

    assert "no supporting policy evidence" in body and "Escalate this ticket" in body
    assert "No reply was generated for this ticket." in body


# --- the review queue ------------------------------------------------------------------------


def test_a_flagged_draft_is_shown_as_pending_review_and_not_as_verified(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with dashboard(db, monkeypatch, model=fake_model(verify=FLAGGED)) as (app, harness):
        submit(harness.client, ticket_id="T-9", thread_id="th-9")
        page(app, "Ticket Result")
        body = text(app)
        pending_counts = counts(page(app, "Dashboard"))

    assert "Human review required" in body and "NOT verified, awaiting human review" in body
    assert "REVIEW REQUIRED" in body and "Pending review" in body
    assert "verified against the retrieved evidence" not in body
    assert pending_counts["Pending review"] == "1" and pending_counts["Completed"] == "0"


def test_the_review_page_shows_everything_a_reviewer_needs(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with dashboard(db, monkeypatch, model=fake_model(verify=FLAGGED)) as (app, harness):
        submit(harness.client, ticket_id="T-9", thread_id="th-9")
        page(app, "Human Review")
        body = text(app)
        buttons = {b.key for b in app.button}

    assert "1 review(s) pending" in body and "T-9" in body
    assert MESSAGE in body and REPLY in body
    assert "Verification could not confirm the draft" in body
    assert "Refund guaranteed." in body and "Policy text for REF-001." in body
    assert "Triage: REFUND" in body and "Triage review flag: no (advisory)" in body
    assert {"approve_th-9", "reject_th-9"} <= buttons


def test_approving_in_the_ui_resumes_the_saved_workflow_through_the_api(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with dashboard(db, monkeypatch, model=fake_model(verify=FLAGGED)) as (app, harness):
        submit(harness.client, ticket_id="T-9", thread_id="th-9")
        calls_before = len(harness.model.calls) + len(harness.model.verify_calls)
        page(app, "Human Review")
        app.text_input(key="note_th-9").set_value("Checked against policy.")
        app.button(key="approve_th-9").click().run()

        assert not app.exception, app.exception
        body = text(app)
        saved = harness.client.get("/tickets/th-9").json()
        calls_after = len(harness.model.calls) + len(harness.model.verify_calls)

    assert "T-9 approved." in body and "Nothing is waiting for review" in body
    assert saved["workflow_status"] == "approved"
    assert saved["review"] == {
        "status": "APPROVED",
        "decision": "approve",
        "reviewer_note": "Checked against policy.",
    }
    assert calls_after == calls_before  # resuming ran no agent


def test_rejecting_in_the_ui_is_recorded_and_shown_as_rejected(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with dashboard(db, monkeypatch, model=fake_model(verify=FLAGGED)) as (app, harness):
        submit(harness.client, ticket_id="T-9", thread_id="th-9")
        page(app, "Human Review")
        app.button(key="reject_th-9").click().run()
        assert "T-9 rejected." in text(app)
        page(app, "Ticket Result")
        body = text(app)
        saved = harness.client.get("/tickets/th-9").json()

    assert saved["workflow_status"] == "rejected" and saved["review"]["status"] == "REJECTED"
    assert "A reviewer rejected this draft. It must not be sent." in body
    assert "REJECTED by a reviewer (do not send)" in body


def test_a_review_decided_elsewhere_disappears_from_the_queue(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with dashboard(db, monkeypatch, model=fake_model(verify=FLAGGED)) as (app, harness):
        submit(harness.client, ticket_id="T-9", thread_id="th-9")
        page(app, "Human Review")
        harness.client.post("/reviews/th-9/reject")  # another reviewer decides first
        app.run()

        assert not app.exception
        assert "Nothing is waiting for review" in text(app)
        assert harness.client.get("/tickets/th-9").json()["review"]["status"] == "REJECTED"


def test_a_decision_that_loses_a_race_shows_the_api_conflict_message(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with dashboard(db, monkeypatch, model=fake_model(verify=FLAGGED)) as (app, harness):
        submit(harness.client, ticket_id="T-9", thread_id="th-9")
        stale = harness.client.get("/reviews/pending").json()
        harness.client.post("/reviews/th-9/reject")

        class StaleQueue(ApiClient):
            def pending_reviews(self) -> dict[str, Any]:
                return stale  # the page was rendered before the other decision

        monkeypatch.setattr(
            client_module,
            "build_client",
            lambda: StaleQueue("http://testserver", http=harness.client),
        )
        page(app, "Human Review")
        app.button(key="approve_th-9").click().run()

        assert not app.exception
        assert [e.value for e in app.error] == [
            "This review was already decided (REJECTED); it cannot be decided again."
        ]
        assert harness.client.get("/tickets/th-9").json()["review"]["status"] == "REJECTED"


def test_the_review_queue_survives_a_restart(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with dashboard(db, monkeypatch, model=fake_model(verify=FLAGGED)) as (_, first):
        submit(first.client, ticket_id="T-1", thread_id="th-1")

    with dashboard(db, monkeypatch, model=fake_model(verify=FLAGGED)) as (app, second):
        page(app, "Human Review")
        assert "1 review(s) pending" in text(app)
        app.button(key="approve_th-1").click().run()
        assert "T-1 approved." in text(app)
        assert len(second.model.calls) == 0


def test_the_empty_review_queue_has_a_clear_state(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with dashboard(db, monkeypatch) as (app, harness):
        submit(harness.client)  # verified: nothing to review
        page(app, "Human Review")
        assert "Nothing is waiting for review" in text(app)


# --- dashboard and history ---------------------------------------------------------------------


def test_the_dashboard_counts_come_from_the_saved_tickets(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with dashboard(db, monkeypatch) as (_, first):
        submit(first.client, thread_id="th-1")
        submit(first.client, thread_id="th-2")
    with dashboard(db, monkeypatch, model=fake_model(verify=FLAGGED)) as (app, second):
        submit(second.client, thread_id="th-3")
        app.run()
        tiles = counts(app)
        body = text(app)

    assert tiles == {
        "Tickets saved": "3",
        "Completed": "2",
        "Pending review": "1",
        "Reviewed": "0",
        "Failed": "0",
    }
    assert "persist across restarts" in body and "Submitted in this browser session: 0" in body
    assert "1 draft(s) are waiting for a human decision." in body


def test_history_lists_every_ticket_and_can_filter_and_open_one(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with dashboard(db, monkeypatch) as (app, harness):
        submit(harness.client, ticket_id="T-1", thread_id="th-1", message="first one")
        harness.retriever.result = []  # the second ticket finds no evidence
        submit(harness.client, ticket_id="T-2", thread_id="th-2", message="second one")
        page(app, "History")
        body = text(app)
        assert "2 of 2 ticket(s)." in body and "first one" in body and "second one" in body

        app.selectbox(key="history_filter").set_value("no_evidence").run()
        assert "1 of 2 ticket(s)." in text(app)
        assert "second one" in text(app) and "first one" not in text(app)

        app.selectbox(key="history_filter").set_value("All").run()
        app.button(key="history_open_th-1").click().run()
        assert app.session_state["nav"] == "Ticket Result"
        assert app.session_state["selected_thread"] == "th-1"
        assert "T-1" in text(app) and "first one" in text(app)


def test_the_ticket_picker_is_not_overridden_by_earlier_navigation(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with dashboard(db, monkeypatch) as (app, harness):
        submit(harness.client, ticket_id="T-1", thread_id="th-1", message="first one")
        submit(harness.client, ticket_id="T-2", thread_id="th-2", message="second one")
        page(app, "History")
        app.button(key="history_open_th-1").click().run()
        app.selectbox(key="result_pick").set_value("th-2").run()

        assert app.selectbox(key="result_pick").value == "th-2"
        assert "second one" in text(app)
