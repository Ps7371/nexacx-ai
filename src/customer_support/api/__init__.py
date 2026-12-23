"""FastAPI layer around the existing multi-agent workflow (Phase 6).

This package only *exposes* what already exists: it builds the reviewed LangGraph graph with the
existing SQLite checkpointer, submits tickets through ``run_reviewed_workflow`` and decides pending
reviews through ``resume_reviewed_workflow``. It contains no agent, retrieval or review logic.

Run it with ``uv run uvicorn customer_support.api.app:create_app --factory``.
"""

from customer_support.api.app import create_app

__all__ = ["create_app"]
