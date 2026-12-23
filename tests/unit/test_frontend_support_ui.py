"""Dashboard building blocks: the sample library, the API client and the HTML helpers."""

from __future__ import annotations

import base64
import re
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

REPO = Path(__file__).resolve().parents[2]
FRONTEND = REPO / "frontend"
sys.path.insert(0, str(FRONTEND))

from support_ui import components  # noqa: E402
from support_ui.client import START_API_HINT, ApiClient, ApiError  # noqa: E402
from support_ui.samples import SAMPLES, by_title  # noqa: E402

# The seven messages exactly as specified for the demo library (typed here independently of the
# module under test, so a typo in either place is caught).
EXPECTED_MESSAGES = [
    "I received my order today, but the product arrived damaged. The packaging was also torn when "
    "I received it. I would like to request a refund. Could you please explain the refund "
    "eligibility requirements and the steps I need to follow?",
    "I placed an order yesterday, but I no longer need the product. I would like to cancel the "
    "order before it is delivered. Could you please explain whether cancellation is possible and "
    "whether any cancellation charges will apply?",
    "I attempted to pay for my order, but the payment transaction failed. However, the amount has "
    "already been deducted from my bank account. I have not received an order confirmation "
    "either. Could you please help me understand how this issue can be resolved?",
    "My order was expected to arrive by the scheduled delivery date, but I have still not "
    "received it. The tracking information has not changed for several days. Could you please "
    "explain what I should do and how I can get an update on my delivery?",
    "I recently completed a purchase, but I have not received an invoice for my order. I need the "
    "invoice for my personal records. Could you please explain how I can download or request a "
    "copy of the invoice?",
    "I recently placed an order, but I accidentally entered my old shipping address. The order "
    "has not been delivered yet. Could you please help me understand whether I can update the "
    "delivery address and what steps I need to follow?",
    "I returned a product recently and was informed that I was eligible for a refund. However, I "
    "have not received the refund in my bank account yet. Could you please explain the usual "
    "refund process and how I can check the status of my refund?",
]


# --- samples ---------------------------------------------------------------------------------


def test_there_are_seven_samples_with_the_exact_specified_messages() -> None:
    assert [s.message for s in SAMPLES] == EXPECTED_MESSAGES


def test_every_sample_is_complete_and_unique() -> None:
    assert len({s.key for s in SAMPLES}) == len({s.title for s in SAMPLES}) == 7
    for sample in SAMPLES:
        assert sample.title and sample.topic and sample.description
        assert 1 <= len(sample.message) <= 4000  # fits the API's limit
        assert by_title(sample.title) is sample
    assert by_title("nope") is None and by_title(None) is None


def test_samples_carry_no_expected_classification_or_canned_reply() -> None:
    """A sample is an input. Its fields must not look like model output."""
    fields = set(SAMPLES[0].__dataclass_fields__)
    assert fields == {"key", "title", "topic", "description", "message"}
    source = (FRONTEND / "support_ui" / "samples.py").read_text(encoding="utf-8")
    assert "expected_category" not in source and "expected_" not in source


# --- API client ------------------------------------------------------------------------------


def client_for(handler: Any) -> ApiClient:
    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://api.test")
    return ApiClient("http://api.test", http=http)


def test_the_client_sends_the_confirmation_and_only_the_given_ids() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(201, json={"ok": True})

    client = client_for(handler)
    client.submit_ticket("Hello", ticket_id="T-1")
    client.submit_ticket("Hello")

    assert seen[0].url.path == "/tickets"
    assert seen[0].read() == b'{"message":"Hello","confirm_api_call":true,"ticket_id":"T-1"}'
    assert b"ticket_id" not in seen[1].read() and b"thread_id" not in seen[1].read()


def test_the_client_uses_the_documented_endpoints() -> None:
    paths: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append((request.method, request.url.path))
        return httpx.Response(200, json={})

    client = client_for(handler)
    client.health()
    client.list_tickets()
    client.get_ticket("th-1")
    client.pending_reviews()
    client.approve("th-1", "ok")
    client.reject("th-2")

    assert paths == [
        ("GET", "/health"),
        ("GET", "/tickets"),
        ("GET", "/tickets/th-1"),
        ("GET", "/reviews/pending"),
        ("POST", "/reviews/th-1/approve"),
        ("POST", "/reviews/th-2/reject"),
    ]


def test_an_unreachable_api_is_explained_with_the_start_command() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(ApiError) as caught:
        client_for(handler).health()
    assert "http://api.test" in caught.value.message and START_API_HINT in caught.value.message


def test_a_timeout_does_not_claim_the_ticket_failed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    with pytest.raises(ApiError) as caught:
        client_for(handler).submit_ticket("Hello")
    assert "still be processing" in caught.value.message


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (httpx.Response(409, json={"detail": "Already decided."}), "Already decided."),
        (httpx.Response(428, json={"detail": "No request was sent."}), "No request was sent."),
        (httpx.Response(422, json={"detail": [{"loc": ["body"], "input": "SECRET"}]}), "not valid"),
        (httpx.Response(500, text="Traceback (most recent call last): secret"), "HTTP 500"),
        (httpx.Response(502, json={"other": "x"}), "HTTP 502"),
    ],
)
def test_api_errors_become_safe_messages(response: httpx.Response, expected: str) -> None:
    with pytest.raises(ApiError) as caught:
        client_for(lambda request: response).get_ticket("th-1")
    assert expected in caught.value.message
    assert "SECRET" not in caught.value.message and "Traceback" not in caught.value.message
    assert caught.value.status_code == response.status_code


def test_the_api_address_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SUPPORT_API_URL", "http://example.test:9000/")
    assert ApiClient().base_url == "http://example.test:9000"
    monkeypatch.delenv("SUPPORT_API_URL")
    assert ApiClient().base_url == "http://127.0.0.1:8000"


# --- HTML helpers ----------------------------------------------------------------------------


def test_dynamic_text_is_escaped_before_it_reaches_html() -> None:
    hostile = '<script>alert("x")</script> & "quotes"'
    assert "<script>" not in components.esc(hostile)
    assert "<script>" not in components.badge(hostile, "red")
    assert components.esc(None) == ""


def test_the_copy_button_never_puts_the_text_into_the_script(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        components.components, "html", lambda markup, **kwargs: captured.update(markup=markup)
    )
    text = 'Hi "there" </script><script>alert(1)</script> \u00e9\u00e8 ticket'

    components.copy_button(text, "Copy response")

    markup = captured["markup"]
    assert "alert(1)" not in markup and "Hi" not in markup
    encoded = re.search(r'atob\("([^"]+)"\)', markup)
    assert encoded is not None
    assert base64.b64decode(encoded.group(1)).decode("utf-8") == text
    assert "Copy response" in markup


def test_the_frontend_never_imports_the_application_or_reads_secrets() -> None:
    """The dashboard talks to the API only: no agents, graph, knowledge base or keys."""
    for path in FRONTEND.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert not re.search(r"^\s*(from|import)\s+customer_support", source, re.M), path.name
        assert not re.search(r"API_KEY|SecretStr|\.env\b|chromadb|langgraph", source), path.name
