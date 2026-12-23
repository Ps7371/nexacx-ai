"""Phase 6 API: the FastAPI layer over the existing reviewed workflow (fully offline).

Real components: the FastAPI app, ``SupportService``, the reviewed LangGraph graph, the SQLite
checkpointer (a temporary file). Faked: the chat models and the retriever.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from api_support import (
    CHUNK_ID,
    FLAGGED,
    MESSAGE,
    QUOTE,
    REPLY,
    SUPPORTED,
    StubRetriever,
    api_harness,
    fake_model,
    make_settings,
    submit,
)
from customer_support.api.service import SupportService, failed_stage
from customer_support.exceptions import ConfigurationError, ModelError, RetrievalError
from customer_support.schemas import RetrievalStatus
from fakes import FakeToolCallingModel, triage_payload


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "checkpoints" / "workflow.sqlite3"


@pytest.fixture(autouse=True)
def no_chat_model_can_be_created(monkeypatch: pytest.MonkeyPatch) -> None:
    """The API must only ever use the agents it was given; nothing here may build a real model."""

    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("a chat model was created; the API tests must stay offline")

    for module in ("triage", "retrieval", "drafting", "verification"):
        monkeypatch.setattr(f"customer_support.agents.{module}.create_chat_model", boom)
    monkeypatch.setattr("customer_support.llm.factory.create_chat_model", boom)


# --- health and documentation ----------------------------------------------------------------


def test_health_reports_status_and_configuration_without_secrets(db: Path, tmp_path: Path) -> None:
    settings = make_settings(tmp_path, groq_api_key="gsk_SECRET_VALUE_12345")
    (settings.vector_db_dir).mkdir(parents=True)
    (settings.vector_db_dir / "chroma.sqlite3").write_bytes(b"")
    with api_harness(db, settings=settings) as h:
        response = h.client.get("/health")

    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "ok"
    assert body["checks"] == {
        "checkpoint_database": True,
        "vector_index_present": True,
        "llm_api_key_configured": True,
    }
    assert body["llm_provider"] == "groq"
    assert "gsk_SECRET_VALUE_12345" not in response.text


def test_health_is_degraded_not_failing_when_the_key_and_index_are_missing(db: Path) -> None:
    with api_harness(db) as h:
        body = h.client.get("/health").json()

    assert body["status"] == "degraded"
    assert body["checks"]["llm_api_key_configured"] is False
    assert body["checks"]["vector_index_present"] is False


def test_interactive_documentation_is_served(db: Path) -> None:
    with api_harness(db) as h:
        docs = h.client.get("/docs")
        redoc = h.client.get("/redoc")
        schema = h.client.get("/openapi.json").json()

    assert docs.status_code == 200 and "swagger" in docs.text.lower()
    assert redoc.status_code == 200
    assert {"/health", "/tickets", "/tickets/{thread_id}", "/reviews/pending"} <= set(
        schema["paths"]
    )
    assert "/reviews/{thread_id}/approve" in schema["paths"]
    assert "/reviews/{thread_id}/reject" in schema["paths"]
    assert schema["paths"]["/tickets"]["post"]["summary"]


# --- submitting a ticket ---------------------------------------------------------------------


def test_a_verified_ticket_completes_and_returns_every_stage(db: Path) -> None:
    with api_harness(db) as h:
        response = submit(h.client, ticket_id="T-100", thread_id="th-100")
        stored = h.client.get("/tickets/th-100").json()

    body = response.json()
    assert response.status_code == 201
    assert body == stored  # what POST returned is what was saved
    assert (body["ticket_id"], body["thread_id"]) == ("T-100", "th-100")
    assert body["customer_message"] == MESSAGE
    assert body["workflow_status"] == "completed"
    assert body["triage"]["category"] == "REFUND"
    assert body["triage"]["intent"] and 0 <= body["triage"]["confidence"] <= 1
    assert body["triage"]["requires_human_review"] is False
    assert body["retrieval"]["status"] == "SUCCESS"
    assert body["retrieval"]["query"]
    chunk = body["retrieval"]["chunks"][0]
    assert (chunk["chunk_id"], chunk["text"], chunk["source"]) == (
        CHUNK_ID,
        QUOTE,
        "refund_policy.md",
    )
    assert chunk["relevance_score"] == 0.8 and chunk["metadata"]["policy_id"] == "REF-001"
    assert body["draft"] == {"status": "GENERATED", "response": REPLY, "source_ids": [CHUNK_ID]}
    assert body["verification"]["status"] == "VERIFIED"
    assert body["verification"]["review_required"] is False
    assert body["review"] is None and body["error"] is None


def test_ids_are_generated_when_omitted_and_are_unique(db: Path) -> None:
    with api_harness(db) as h:
        first = submit(h.client).json()
        second = submit(h.client).json()

    assert first["ticket_id"].startswith("T-") and first["thread_id"].startswith("th-")
    assert first["thread_id"] != second["thread_id"]
    assert first["ticket_id"] != second["ticket_id"]


def test_a_flagged_ticket_pauses_for_review_and_is_reported_as_pending(db: Path) -> None:
    with api_harness(db, model=fake_model(verify=FLAGGED)) as h:
        response = submit(h.client, thread_id="th-9")

    body = response.json()
    assert response.status_code == 201
    assert body["workflow_status"] == "pending_review"
    assert body["verification"]["status"] == "REVIEW_REQUIRED"
    assert body["verification"]["review_required"] is True
    assert body["verification"]["unsupported_claims"] == ["Refund guaranteed."]
    finding = body["verification"]["findings"][0]
    assert finding["category"] == "unsupported_claim"
    assert finding["evidence"][0] == {"chunk_id": CHUNK_ID, "quote": QUOTE}
    assert body["draft"]["response"] == REPLY  # the draft is shown, but it is not "verified"
    assert body["review"] is None


def test_a_search_with_no_results_is_reported_without_a_draft(db: Path) -> None:
    with api_harness(db, retriever=StubRetriever([])) as h:
        body = submit(h.client).json()

    assert body["workflow_status"] == "no_evidence"
    assert body["retrieval"]["status"] == "NO_RESULTS" and body["retrieval"]["chunks"] == []
    assert body["draft"] == {"status": "NO_EVIDENCE", "response": None, "source_ids": []}
    assert body["verification"] is None


class RateLimited(Exception):
    status_code = 429


def test_a_triage_failure_is_reported_as_failed_and_stays_queryable(db: Path) -> None:
    model = fake_model(triage=RateLimited("quota"))
    with api_harness(db, model=model) as h:
        response = submit(h.client, thread_id="th-f")
        again = h.client.get("/tickets/th-f").json()

    body = response.json()
    assert response.status_code == 201
    assert body["workflow_status"] == "failed"
    assert body["error"] and "ModelError" in body["error"] and "HTTP 429" in body["error"]
    # The graph also marks draft_status FAILED here, but drafting never ran: no draft is reported.
    assert body["triage"] is None and body["draft"] is None
    assert body["failed_stage"] == "triage"
    assert again["workflow_status"] == "failed" and again["failed_stage"] == "triage"
    assert h.retriever.calls == 0


def test_a_retrieval_failure_is_reported_as_failed(db: Path) -> None:
    with api_harness(db, retriever=StubRetriever(RetrievalError("The index is unavailable."))) as h:
        body = submit(h.client).json()

    assert body["workflow_status"] == "failed"
    assert body["triage"]["category"] == "REFUND"  # the stages that did run are still shown
    assert body["retrieval"]["status"] == "FAILED"
    assert body["draft"] is None and body["verification"] is None
    assert body["failed_stage"] == "retrieval"


# --- which agent failed -----------------------------------------------------------------------


def test_a_drafting_failure_names_drafting(db: Path) -> None:
    model = FakeToolCallingModel(
        payload=triage_payload("REFUND"),
        draft_payload=RateLimited("quota"),
        verify_payload=SUPPORTED,
    )
    with api_harness(db, model=model) as h:
        body = submit(h.client).json()

    assert body["workflow_status"] == "failed" and body["failed_stage"] == "drafting"
    assert body["triage"]["category"] == "REFUND" and body["retrieval"]["status"] == "SUCCESS"
    # Drafting ran and failed, so its (empty) result is reported as such.
    assert body["draft"] == {"status": "FAILED", "response": None, "source_ids": []}
    assert body["verification"] is None


def test_a_verification_failure_names_verification_and_keeps_the_unverified_draft(
    db: Path,
) -> None:
    with api_harness(db, model=fake_model(verify=RateLimited("quota"))) as h:
        body = submit(h.client).json()

    assert body["workflow_status"] == "failed" and body["failed_stage"] == "verification"
    assert body["draft"]["status"] == "GENERATED" and body["draft"]["response"] == REPLY
    assert body["verification"] is None  # there is no verification result: the draft is unverified
    assert "ModelError" in body["error"]


@pytest.mark.parametrize(
    ("options", "expected_status"),
    [
        ({}, "completed"),
        ({"model": fake_model(verify=FLAGGED)}, "pending_review"),
        ({"retriever": StubRetriever([])}, "no_evidence"),
    ],
)
def test_failed_stage_is_only_set_when_the_workflow_failed(
    db: Path, options: dict, expected_status: str
) -> None:
    with api_harness(db, **options) as h:
        body = submit(h.client).json()

    assert body["workflow_status"] == expected_status
    assert body["failed_stage"] is None


def test_failed_stage_after_a_human_decision_stays_empty(db: Path) -> None:
    with api_harness(db, model=fake_model(verify=FLAGGED)) as h:
        thread = submit(h.client).json()["thread_id"]
        approved = h.client.post(f"/reviews/{thread}/approve").json()

    assert approved["workflow_status"] == "approved" and approved["failed_stage"] is None
    assert approved["draft"]["response"] == REPLY


def test_failed_stage_reads_what_each_agent_produced() -> None:
    have = object()
    ok = RetrievalStatus.SUCCESS
    values = {
        "triage_result": have,
        "retrieval_status": ok,
        "draft_response": have,
        "verification_result": have,
    }
    assert failed_stage({**values, "triage_result": None}, "failed") == "triage"
    assert failed_stage({**values, "retrieval_status": RetrievalStatus.FAILED}, "failed") == (
        "retrieval"
    )
    assert failed_stage({**values, "retrieval_status": None}, "failed") == "retrieval"
    assert failed_stage({**values, "draft_response": None}, "failed") == "drafting"
    assert failed_stage({**values, "verification_result": None}, "failed") == "verification"
    # Nothing is missing, or the workflow did not fail: do not guess.
    assert failed_stage(values, "failed") is None
    assert failed_stage({**values, "triage_result": None}, "completed") is None


def test_a_missing_api_key_is_a_safe_503_and_nothing_is_saved(db: Path) -> None:
    def no_key(saver: object) -> SupportService:
        def factory(_: object) -> object:
            raise ConfigurationError("GROQ_API_KEY is required when LLM_PROVIDER=groq.")

        return SupportService(saver, graph_factory=factory)

    with api_harness(db, service_factory=no_key) as h:
        response = submit(h.client, thread_id="th-k")
        listed = h.client.get("/tickets").json()
        health = h.client.get("/health").json()

    assert response.status_code == 503
    assert response.json() == {"detail": "GROQ_API_KEY is required when LLM_PROVIDER=groq."}
    assert listed["total"] == 0
    assert health["checks"]["checkpoint_database"] is True  # the service itself is up


def test_an_unexpected_error_is_a_generic_500_without_internals(db: Path) -> None:
    class Exploding(SupportService):
        def get_ticket(self, thread_id: str):
            raise RuntimeError("secret ticket text sk-live-123 /home/user/app.py")

    with api_harness(db, service_factory=lambda saver: Exploding(saver)) as h:
        response = h.client.get("/tickets/th-1")

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}
    assert "sk-live-123" not in response.text and "Traceback" not in response.text


# --- request validation ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"confirm_api_call": True},
        {"message": "", "confirm_api_call": True},
        {"message": "   ", "confirm_api_call": True},
        {"message": "x" * 4001, "confirm_api_call": True},
        {"message": "Hi", "ticket_id": "bad id!", "confirm_api_call": True},
        {"message": "Hi", "thread_id": "../etc/passwd", "confirm_api_call": True},
        {"message": "Hi", "thread_id": "x" * 65, "confirm_api_call": True},
        {"message": "Hi", "confirm_api_call": True, "unexpected": 1},
        {"message": 123, "confirm_api_call": True},
    ],
)
def test_invalid_requests_are_rejected_before_anything_runs(db: Path, body: dict) -> None:
    with api_harness(db) as h:
        response = h.client.post("/tickets", json=body)

    assert response.status_code == 422
    assert h.model.calls == [] and h.retriever.calls == 0


def test_a_non_json_body_is_rejected(db: Path) -> None:
    with api_harness(db) as h:
        response = h.client.post(
            "/tickets", content=b"not json", headers={"content-type": "application/json"}
        )

    assert response.status_code == 422


def test_without_confirmation_nothing_is_sent_to_the_provider(db: Path) -> None:
    with api_harness(db) as h:
        missing = h.client.post("/tickets", json={"message": MESSAGE})
        false = h.client.post("/tickets", json={"message": MESSAGE, "confirm_api_call": False})
        listed = h.client.get("/tickets").json()

    for response in (missing, false):
        assert response.status_code == 428
        assert "No request was sent" in response.json()["detail"]
    assert h.model.calls == [] and h.retriever.calls == 0 and listed["total"] == 0


def test_a_thread_id_can_be_used_once(db: Path) -> None:
    with api_harness(db) as h:
        assert submit(h.client, thread_id="th-1").status_code == 201
        again = submit(h.client, thread_id="th-1")
        calls_after = len(h.model.calls)

    assert again.status_code == 409
    assert "already been used" in again.json()["detail"]
    assert calls_after == 1  # the second request ran no agent


# --- reading tickets -------------------------------------------------------------------------


def test_an_unknown_thread_is_404_and_a_malformed_one_is_422(db: Path) -> None:
    with api_harness(db) as h:
        unknown = h.client.get("/tickets/th-nope")
        malformed = h.client.get("/tickets/bad%20id")
        decide = h.client.post("/reviews/th-nope/approve")

    assert unknown.status_code == 404 and unknown.json() == {
        "detail": "No workflow with this thread id exists."
    }
    assert malformed.status_code == 422
    assert decide.status_code == 404


def test_the_ticket_list_has_persisted_counts_and_newest_first(db: Path) -> None:
    with api_harness(db) as h:
        submit(h.client, thread_id="th-a", message="first message")
        submit(h.client, thread_id="th-b", message="second message")
        listed = h.client.get("/tickets").json()

    assert listed["total"] == 2 and listed["counts"] == {"completed": 2}
    assert [item["thread_id"] for item in listed["items"]] == ["th-b", "th-a"]
    first = listed["items"][1]
    assert first["category"] == "REFUND" and first["verification_status"] == "VERIFIED"
    assert first["message_preview"] == "first message"


def test_the_empty_list_is_valid(db: Path) -> None:
    with api_harness(db) as h:
        assert h.client.get("/tickets").json() == {"total": 0, "counts": {}, "items": []}
        assert h.client.get("/reviews/pending").json() == {"total": 0, "items": []}


def test_responses_never_carry_internal_state_or_secrets(db: Path, tmp_path: Path) -> None:
    settings = make_settings(tmp_path, groq_api_key="gsk_SECRET_VALUE_12345")
    with api_harness(db, settings=settings, model=fake_model(verify=FLAGGED)) as h:
        submit(h.client, thread_id="th-s")
        texts = [
            h.client.get(path).text
            for path in ("/tickets", "/tickets/th-s", "/reviews/pending", "/health")
        ]

    for text in texts:
        assert "gsk_SECRET_VALUE_12345" not in text
        assert "retrieval_messages" not in text and "token_usage" not in text
        assert "generation_metadata" not in text and "verification_metadata" not in text


# --- the review queue and decisions ----------------------------------------------------------


def test_pending_reviews_carry_what_a_reviewer_needs(db: Path) -> None:
    with api_harness(db, model=fake_model(verify=FLAGGED)) as h:
        submit(h.client, ticket_id="T-7", thread_id="th-7")
        queue = h.client.get("/reviews/pending").json()

    assert queue["total"] == 1
    item = queue["items"][0]
    assert (item["ticket_id"], item["thread_id"]) == ("T-7", "th-7")
    assert item["customer_message"] == MESSAGE
    assert item["draft_response"] == REPLY and item["verification_status"] == "REVIEW_REQUIRED"
    assert item["unsupported_claims"] == ["Refund guaranteed."]
    assert item["evidence"][0]["chunk_id"] == CHUNK_ID and item["evidence"][0]["text"] == QUOTE
    assert item["allowed_decisions"] == ["approve", "reject"]
    assert item["triage"]["category"] == "REFUND"


def test_a_verified_ticket_is_not_in_the_review_queue(db: Path) -> None:
    with api_harness(db) as h:
        submit(h.client)
        assert h.client.get("/reviews/pending").json()["total"] == 0


def test_approving_resumes_the_saved_workflow_and_records_the_decision(db: Path) -> None:
    with api_harness(db, model=fake_model(verify=FLAGGED)) as h:
        submit(h.client, thread_id="th-1")
        calls_before = (len(h.model.calls), len(h.model.draft_calls), len(h.model.verify_calls))
        response = h.client.post("/reviews/th-1/approve", json={"reviewer_note": "Checked."})
        after = h.client.get("/tickets/th-1").json()
        queue = h.client.get("/reviews/pending").json()
        calls_after = (len(h.model.calls), len(h.model.draft_calls), len(h.model.verify_calls))

    body = response.json()
    assert response.status_code == 200
    assert body == after
    assert body["workflow_status"] == "approved"
    assert body["review"] == {
        "status": "APPROVED",
        "decision": "approve",
        "reviewer_note": "Checked.",
    }
    assert body["verification"]["status"] == "REVIEW_REQUIRED"  # approval never rewrites it
    assert queue["total"] == 0
    assert calls_after == calls_before  # no agent ran again: no LLM call


def test_rejecting_resumes_the_saved_workflow_with_a_rejected_outcome(db: Path) -> None:
    with api_harness(db, model=fake_model(verify=FLAGGED)) as h:
        submit(h.client, thread_id="th-1")
        response = h.client.post(
            "/reviews/th-1/reject", json={"reviewer_note": "Promises too much."}
        )
        listed = h.client.get("/tickets").json()

    body = response.json()
    assert response.status_code == 200
    assert body["workflow_status"] == "rejected"
    assert body["review"]["status"] == "REJECTED" and body["review"]["decision"] == "reject"
    assert body["review"]["reviewer_note"] == "Promises too much."
    assert listed["counts"] == {"rejected": 1}


def test_a_decision_needs_no_body(db: Path) -> None:
    with api_harness(db, model=fake_model(verify=FLAGGED)) as h:
        submit(h.client, thread_id="th-1")
        body = h.client.post("/reviews/th-1/approve").json()

    assert body["review"]["reviewer_note"] == ""


def test_a_decided_review_cannot_be_decided_again(db: Path) -> None:
    with api_harness(db, model=fake_model(verify=FLAGGED)) as h:
        submit(h.client, thread_id="th-1")
        h.client.post("/reviews/th-1/reject")
        again_approve = h.client.post("/reviews/th-1/approve")
        again_reject = h.client.post("/reviews/th-1/reject")
        state = h.client.get("/tickets/th-1").json()

    for response in (again_approve, again_reject):
        assert response.status_code == 409
        assert "already decided (REJECTED)" in response.json()["detail"]
    assert state["review"]["status"] == "REJECTED"


def test_deciding_a_ticket_that_needs_no_review_is_a_conflict(db: Path) -> None:
    with api_harness(db) as h:
        submit(h.client, thread_id="th-1")
        response = h.client.post("/reviews/th-1/approve")
        state = h.client.get("/tickets/th-1").json()

    assert response.status_code == 409
    assert "without needing a human review" in response.json()["detail"]
    assert state["workflow_status"] == "completed" and state["review"] is None


def test_deciding_a_failed_thread_is_a_conflict(db: Path) -> None:
    with api_harness(db, model=fake_model(triage=ModelError("boom."))) as h:
        submit(h.client, thread_id="th-1")
        response = h.client.post("/reviews/th-1/reject")

    assert response.status_code == 409 and "failed" in response.json()["detail"]


@pytest.mark.parametrize(
    "body",
    [
        {"reviewer_note": "x" * 1001},
        {"reviewer_note": 5},
        {"decision": "approve"},
        {"edited_response": "hi"},
    ],
)
def test_an_invalid_decision_body_leaves_the_review_pending(db: Path, body: dict) -> None:
    with api_harness(db, model=fake_model(verify=FLAGGED)) as h:
        submit(h.client, thread_id="th-1")
        response = h.client.post("/reviews/th-1/approve", json=body)
        still = h.client.get("/reviews/pending").json()

    assert response.status_code == 422
    assert still["total"] == 1


def test_only_approve_or_reject_exist_so_edit_is_not_reachable(db: Path) -> None:
    with api_harness(db, model=fake_model(verify=FLAGGED)) as h:
        submit(h.client, thread_id="th-1")
        edit = h.client.post("/reviews/th-1/edit", json={"edited_response": "hi"})
        still = h.client.get("/reviews/pending").json()

    assert edit.status_code in (404, 405) and still["total"] == 1


# --- persistence across a restart ------------------------------------------------------------


def test_a_pending_review_survives_a_restart_and_can_be_decided(db: Path) -> None:
    with api_harness(db, model=fake_model(verify=FLAGGED)) as first:
        submit(first.client, ticket_id="T-1", thread_id="th-1")
        submit(first.client, ticket_id="T-2", thread_id="th-2")

    # A new process: new database connection, new service, new app, agents that cannot run.
    with api_harness(db, model=fake_model(verify=FLAGGED)) as second:
        queue = second.client.get("/reviews/pending").json()
        history = second.client.get("/tickets").json()
        decided = second.client.post("/reviews/th-1/approve", json={"reviewer_note": "ok"})
        after = second.client.get("/reviews/pending").json()
        calls = (
            len(second.model.calls) + len(second.model.draft_calls) + len(second.model.verify_calls)
        )

    assert [i["thread_id"] for i in queue["items"]] == ["th-1", "th-2"]  # oldest first
    assert history["total"] == 2 and history["counts"] == {"pending_review": 2}
    assert decided.status_code == 200 and decided.json()["workflow_status"] == "approved"
    assert [i["thread_id"] for i in after["items"]] == ["th-2"]
    assert calls == 0  # deciding after a restart ran no agent

    # And the decision itself is durable.
    with api_harness(db) as third:
        stored = third.client.get("/tickets/th-1").json()
        refused = third.client.post("/reviews/th-1/reject")

    assert stored["review"] == {"status": "APPROVED", "decision": "approve", "reviewer_note": "ok"}
    assert refused.status_code == 409


def test_a_thread_id_stays_used_after_a_restart(db: Path) -> None:
    with api_harness(db) as first:
        submit(first.client, thread_id="th-1")
    with api_harness(db) as second:
        again = submit(second.client, thread_id="th-1")

    assert again.status_code == 409 and second.model.calls == []


# --- configuration ---------------------------------------------------------------------------


def test_cors_is_off_by_default_and_exact_when_configured(db: Path) -> None:
    origin = {"Origin": "http://localhost:8501"}
    with api_harness(db) as off:
        assert (
            "access-control-allow-origin" not in off.client.get("/health", headers=origin).headers
        )
    with api_harness(db, cors="http://localhost:8501, http://127.0.0.1:8501") as on:
        allowed = on.client.get("/health", headers=origin)
        other = on.client.get("/health", headers={"Origin": "http://evil.example"})

    assert allowed.headers["access-control-allow-origin"] == "http://localhost:8501"
    assert "access-control-allow-origin" not in other.headers


def test_an_invalid_configuration_stops_the_app_from_being_created(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from customer_support.api.app import create_app

    monkeypatch.setenv("CHUNK_SIZE", "100")
    monkeypatch.setenv("CHUNK_OVERLAP", "500")
    with pytest.raises(ConfigurationError) as caught:
        create_app()
    assert "500" not in str(caught.value)


def test_the_service_is_a_thin_adapter_over_the_existing_workflow_functions() -> None:
    """The API must not carry agent, retrieval or review logic of its own."""
    import customer_support.api.service as service_module

    source = Path(service_module.__file__).read_text(encoding="utf-8")
    for existing in (
        "run_reviewed_workflow",
        "resume_reviewed_workflow",
        "pending_review",
        "inspect_thread",
        "build_resume_graph",
        "create_knowledge_base_tool",
    ):
        assert existing in source
    for forbidden in ("StateGraph", "interrupt(", "Command(", "chromadb", "SentenceTransformer"):
        assert forbidden not in source
