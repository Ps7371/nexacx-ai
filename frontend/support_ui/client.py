"""HTTP client for the FastAPI backend.

The dashboard never imports the agents, the graph, the knowledge base or the checkpoint database:
it only talks to the API. That keeps API keys out of the browser-facing process entirely.
"""

from __future__ import annotations

import os
from typing import Any

import httpx

DEFAULT_API_URL = "http://127.0.0.1:8000"
# Submitting a ticket waits for up to four LLM calls.
REQUEST_TIMEOUT_SECONDS = 180.0

START_API_HINT = "uv run uvicorn customer_support.api.app:create_app --factory --port 8000"


class ApiError(Exception):
    """A request to the API failed. The message is safe to show to the user."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _error_text(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    if isinstance(detail, str) and detail:
        return detail
    if response.status_code == 422:
        return "The request was not valid. Check the ticket text and identifiers."
    return f"The API returned an error (HTTP {response.status_code})."


class ApiClient:
    """Thin wrapper over the API's endpoints. Returns the decoded JSON as plain dicts."""

    def __init__(self, base_url: str | None = None, http: httpx.Client | None = None) -> None:
        self.base_url = (base_url or os.environ.get("SUPPORT_API_URL") or DEFAULT_API_URL).rstrip(
            "/"
        )
        self._http = (
            http
            if http is not None
            else httpx.Client(base_url=self.base_url, timeout=REQUEST_TIMEOUT_SECONDS)
        )

    def _request(self, method: str, path: str, json: dict[str, Any] | None = None) -> Any:
        try:
            response = self._http.request(method, path, json=json)
        except httpx.ConnectError:
            raise ApiError(
                f"Cannot reach the API at {self.base_url}. Start it with: {START_API_HINT}"
            ) from None
        except httpx.TimeoutException:
            raise ApiError(
                "The API did not answer in time. The ticket may still be processing; "
                "check History in a moment."
            ) from None
        except httpx.HTTPError:
            raise ApiError("The request to the API failed.") from None
        if response.status_code >= 400:
            raise ApiError(_error_text(response), response.status_code)
        return response.json()

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def submit_ticket(
        self, message: str, ticket_id: str | None = None, thread_id: str | None = None
    ) -> dict[str, Any]:
        """Run a ticket through the four agents. The caller asked for it, so it is confirmed."""
        body: dict[str, Any] = {"message": message, "confirm_api_call": True}
        if ticket_id:
            body["ticket_id"] = ticket_id
        if thread_id:
            body["thread_id"] = thread_id
        return self._request("POST", "/tickets", body)

    def get_ticket(self, thread_id: str) -> dict[str, Any]:
        return self._request("GET", f"/tickets/{thread_id}")

    def list_tickets(self) -> dict[str, Any]:
        return self._request("GET", "/tickets")

    def pending_reviews(self) -> dict[str, Any]:
        return self._request("GET", "/reviews/pending")

    def approve(self, thread_id: str, note: str = "") -> dict[str, Any]:
        return self._request("POST", f"/reviews/{thread_id}/approve", {"reviewer_note": note})

    def reject(self, thread_id: str, note: str = "") -> dict[str, Any]:
        return self._request("POST", f"/reviews/{thread_id}/reject", {"reviewer_note": note})


def build_client() -> ApiClient:
    """The client the app uses (tests replace this to point the app at an in-process API)."""
    return ApiClient()
