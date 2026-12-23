"""Ticket -> triage -> retrieval tool call -> ToolNode -> real retriever (temporary Chroma index)
-> drafting -> verification, and the `support` CLI. Only chat and embedding models are faked."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from chromadb.api.client import SharedSystemClient
from typer.testing import CliRunner

from customer_support import cli
from customer_support.agents.drafting import DraftingAgent
from customer_support.agents.retrieval import RetrievalAgent
from customer_support.agents.triage import TriageAgent
from customer_support.agents.verification import VerificationAgent, find_unsupported_figures
from customer_support.cli import app
from customer_support.config import DEFAULT_PROJECT_ROOT, Settings
from customer_support.exceptions import WorkflowError
from customer_support.graph.builder import build_verified_graph, run_verified_workflow
from customer_support.knowledge.indexer import build_knowledge_base
from customer_support.knowledge.retriever import KnowledgeRetriever
from customer_support.schemas import (
    DraftStatus,
    RetrievalStatus,
    TicketInput,
    VerificationStatus,
)
from customer_support.tools.knowledge_base import create_knowledge_base_tool
from fakes import FakeToolCallingModel, TopicEmbedding, finding, make_tool_call, triage_payload

REAL_KB = DEFAULT_PROJECT_ROOT / "data" / "knowledge_base"
runner = CliRunner(env={"COLUMNS": "200", "NO_COLOR": "1"})
MESSAGE = "My payment was deducted twice, but my order is still pending."
ARGS = ["support", "--ticket-id", "T-3001", "--thread-id", "th-3001", "--message", MESSAGE]

# The reply produced by the first live Groq acceptance run (Phase 4A), reused as a realistic draft.
LIVE_REPLY = (
    "Hello,\n\nI'm sorry you're seeing two deductions while your order is still pending. A "
    "duplicate charge is defined as two captured payments for the same order. However, a pending "
    "authorisation that later becomes a final charge can appear as two lines on your statement "
    "and the authorisation line should disappear on its own within 3 to 5 business days. If the "
    "two amounts are both captured, we'll need to verify the duplicate. Could you please provide "
    "the order number, the date and amount of each charge, and the last four digits of the card "
    "used? Once we confirm the duplicate, we can process a refund to the original payment method "
    "within 3 business days.\n\nThank you for your patience."
)
QUERY = "duplicate payment charge refund pending authorisation"


@pytest.fixture(autouse=True)
def release_chroma_clients() -> Iterator[None]:
    yield
    SharedSystemClient.clear_system_cache()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        project_root=tmp_path,
        knowledge_base_dir=REAL_KB,
        vector_db_dir=tmp_path / "vector_db",
        embedding_model="test/topic-embedding",
        llm_provider="groq",
        groq_model="groq-test-model",
    )


@pytest.fixture
def index(settings: Settings, monkeypatch: pytest.MonkeyPatch, project_root: Path) -> Settings:
    """A temporary index built from the real policy documents (never the production index)."""
    for key, value in {
        "KNOWLEDGE_BASE_DIR": settings.knowledge_base_dir,
        "VECTOR_DB_DIR": settings.vector_db_dir,
        "EMBEDDING_MODEL": "test/topic-embedding",
    }.items():
        monkeypatch.setenv(key, str(value))
    model = TopicEmbedding()
    build_knowledge_base(settings, embed_model=model)
    SharedSystemClient.clear_system_cache()
    monkeypatch.setattr(
        "customer_support.knowledge.retriever.create_embedding_model",
        lambda settings, **kwargs: model,
    )
    return settings


def ticket() -> TicketInput:
    return TicketInput(ticket_id="T-1", thread_id="th-1", message=MESSAGE)


def retrieved_ids(settings: Settings) -> list[str]:
    retriever = KnowledgeRetriever(settings, embed_model=TopicEmbedding())
    return [c.chunk_id for c in retriever.retrieve(QUERY, top_k=8)]


def evidence_for(settings: Settings, phrase: str) -> str:
    """The id of the retrieved chunk that really contains ``phrase`` (markdown ignored)."""
    chunks = KnowledgeRetriever(settings, embed_model=TopicEmbedding()).retrieve(QUERY, top_k=8)
    for c in chunks:
        if phrase in c.text.replace("*", ""):
            return c.chunk_id
    raise AssertionError(f"no retrieved chunk contains {phrase!r}")


SUPERVISOR_QUOTE = "Refunds above $200 need supervisor approval before they are issued"
DAY_LIMIT_QUOTE = "regardless of how long ago the order was placed"


def make_model(
    settings: Settings, reply: str = LIVE_REPLY, verify: object = None, **fields: object
) -> FakeToolCallingModel:
    ids = retrieved_ids(settings)
    return FakeToolCallingModel(
        payload=triage_payload("PAYMENT", intent="report_duplicate_charge"),
        tool_calls=[make_tool_call(QUERY, top_k=8, call_id="c-1")],
        draft_payload={"response": reply, "source_ids": ids[:2]},
        verify_payload={"verdict": "SUPPORTED"} if verify is None else verify,
        **fields,
    )


def workflow(settings: Settings, model: FakeToolCallingModel):
    tool = create_knowledge_base_tool(KnowledgeRetriever(settings, embed_model=TopicEmbedding()))
    return build_verified_graph(
        TriageAgent(model),
        RetrievalAgent(tool, model=model),
        tool,
        DraftingAgent(model, settings),
        VerificationAgent(model, settings),
    )


# --- graph -----------------------------------------------------------------------------------


def test_fully_supported_response_is_verified(index: Settings) -> None:
    model = make_model(index)

    state = run_verified_workflow(ticket(), workflow(index, model))

    assert state["retrieval_status"] is RetrievalStatus.SUCCESS
    assert state["draft_status"] is DraftStatus.GENERATED
    assert state["verification_status"] is VerificationStatus.VERIFIED
    result = state["verification_result"]
    assert result.passed and not result.review_required
    assert result.unsupported_claims == [] and result.issues == []
    # the verifier saw the real retrieved policy text and the actual draft
    prompt = model.verify_calls[0][1].content
    assert all(f'id="{c.chunk_id}"' in prompt for c in state["retrieved_context"])
    assert "Once we confirm the duplicate" in prompt
    # 4 LLM requests: triage, tool selection, drafting, verification
    assert (
        len(model.calls),
        len(model.requests),
        len(model.draft_calls),
        len(model.verify_calls),
    ) == (
        1,
        1,
        1,
        1,
    )


def test_a_good_real_world_reply_passes_the_figure_guard(index: Settings) -> None:
    chunks = KnowledgeRetriever(index, embed_model=TopicEmbedding()).retrieve(QUERY, top_k=8)

    assert find_unsupported_figures(LIVE_REPLY, chunks, ticket()) == []


def test_unsupported_response_requires_review(index: Settings) -> None:
    verify = {
        "verdict": "NEEDS_REVIEW",
        "findings": [
            finding(
                "unsupported_claim",
                "We have already reversed the duplicate payment.",
                evidence_for(index, DAY_LIMIT_QUOTE),
                DAY_LIMIT_QUOTE,
            )
        ],
    }
    model = make_model(index, "We have already reversed the duplicate payment.", verify)

    state = run_verified_workflow(ticket(), workflow(index, model))

    assert state["verification_status"] is VerificationStatus.REVIEW_REQUIRED
    assert state["verification_result"].unsupported_claims == [
        "We have already reversed the duplicate payment."
    ]
    assert state["draft_response"].response == "We have already reversed the duplicate payment."


def test_invented_timeline_requires_review_even_with_a_lenient_verifier(index: Settings) -> None:
    # 17 appears in no policy document, so it cannot be backed by any retrieved chunk.
    model = make_model(index, "Good news: your refund will arrive in 17 hours.")

    state = run_verified_workflow(ticket(), workflow(index, model))

    assert state["verification_status"] is VerificationStatus.REVIEW_REQUIRED
    assert "'17'" in state["verification_result"].unsupported_claims[0]


def test_figure_guard_checks_presence_not_meaning(index: Settings) -> None:
    """Known limitation: '48' occurs in a retrieved cancellation chunk, so the deterministic guard
    cannot tell it is the wrong policy for this claim. That judgement is the LLM verifier's."""
    model = make_model(index, "Good news: your refund will arrive in 48 hours.")

    state = run_verified_workflow(ticket(), workflow(index, model))

    assert state["verification_result"].unsupported_claims == []
    assert state["verification_status"] is VerificationStatus.VERIFIED  # lenient fake verifier


def test_missing_qualification_requires_review(index: Settings) -> None:
    verify = {
        "verdict": "NEEDS_REVIEW",
        "findings": [
            finding(
                "missing_qualification",
                "The refund depends on confirming the duplicate.",
                evidence_for(index, SUPERVISOR_QUOTE),
                SUPERVISOR_QUOTE,
            )
        ],
    }
    model = make_model(index, "We will refund you within 3 business days.", verify)

    state = run_verified_workflow(ticket(), workflow(index, model))

    assert state["verification_status"] is VerificationStatus.REVIEW_REQUIRED
    assert state["verification_result"].issues[0].startswith("Missing qualification:")


def test_verification_error_is_a_failure_not_a_pass(index: Settings) -> None:
    model = make_model(index, verify=RuntimeError("verifier down"))

    graph = workflow(index, model)
    state = graph.invoke({"ticket": ticket()})

    assert state["verification_status"] is VerificationStatus.FAILED
    assert "verification_result" not in state
    assert state["draft_response"].response == LIVE_REPLY  # draft and evidence preserved
    assert state["retrieved_context"]
    with pytest.raises(WorkflowError, match="ModelError"):
        run_verified_workflow(ticket(), graph)


def test_no_results_still_skips_drafting_and_verification(
    index: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = make_model(index)
    monkeypatch.setattr(KnowledgeRetriever, "retrieve", lambda self, *a, **k: [])

    state = run_verified_workflow(ticket(), workflow(index, model))

    assert state["draft_status"] is DraftStatus.NO_EVIDENCE
    assert model.draft_calls == [] and model.verify_calls == []
    assert "verification_status" not in state


def test_missing_index_still_fails_before_drafting_and_verification(
    settings: Settings, project_root: Path
) -> None:
    model = FakeToolCallingModel(
        payload=triage_payload("PAYMENT"),
        draft_payload={"response": "x", "source_ids": ["a"]},
        verify_payload={"verdict": "SUPPORTED"},
    )

    state = workflow(settings, model).invoke({"ticket": ticket()})

    assert state["retrieval_status"] is RetrievalStatus.FAILED
    assert state["draft_status"] is DraftStatus.FAILED
    assert model.draft_calls == [] and model.verify_calls == []
    assert "verification_status" not in state
    assert not (settings.vector_db_dir / "chroma.sqlite3").exists()


# --- CLI -------------------------------------------------------------------------------------


@pytest.fixture
def cli_model(index: Settings, monkeypatch: pytest.MonkeyPatch) -> FakeToolCallingModel:
    model = make_model(index)

    def fail_if_real_provider(*args: object, **kwargs: object) -> None:
        raise AssertionError("the real provider factory must not be used in tests")

    for module in ("triage", "retrieval", "drafting", "verification"):
        monkeypatch.setattr(
            f"customer_support.agents.{module}.create_chat_model", lambda settings=None: model
        )
    monkeypatch.setattr("customer_support.llm.factory._create_groq", fail_if_real_provider)
    monkeypatch.setattr("customer_support.llm.factory._create_gemini", fail_if_real_provider)
    return model


def test_support_still_requires_confirmation(cli_model: FakeToolCallingModel) -> None:
    result = runner.invoke(app, ARGS)

    assert result.exit_code == 1
    assert "No request was sent" in result.output and "four calls" in result.output
    assert (cli_model.calls, cli_model.requests, cli_model.draft_calls) == ([], [], [])
    assert cli_model.verify_calls == [] and cli_model.bind_records == []


def test_unconfirmed_support_builds_nothing(
    monkeypatch: pytest.MonkeyPatch, project_root: Path
) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("nothing may be constructed without confirmation")

    monkeypatch.setattr(cli, "_execute_drafting_workflow", boom)
    monkeypatch.setattr("customer_support.graph.builder.build_verified_graph", boom)
    monkeypatch.setattr("customer_support.llm.factory.create_chat_model", boom)

    assert runner.invoke(app, ARGS).exit_code == 1


def test_verified_run_shows_verification_status(cli_model: FakeToolCallingModel) -> None:
    result = runner.invoke(app, [*ARGS, "--confirm-api-call"])

    assert result.exit_code == 0, result.output
    out = result.output
    assert "VERIFIED" in out and "Review required" in out and "no" in out
    assert "0 unsupported claim(s)" in out
    assert "REVIEW REQUIRED" not in out
    assert "Drafted response" in out
    assert "not a guarantee of factual correctness" in out
    assert len(cli_model.verify_calls) == 1


def test_review_required_run_warns_and_lists_findings(
    cli_model: FakeToolCallingModel, index: Settings
) -> None:
    cli_model.verify_payload = {
        "verdict": "NEEDS_REVIEW",
        "findings": [
            finding(
                "unsupported_claim",
                "Refund guaranteed today.",
                evidence_for(index, DAY_LIMIT_QUOTE),
                DAY_LIMIT_QUOTE,
            ),
            finding(
                "missing_qualification",
                "Confirmation of the duplicate is required.",
                evidence_for(index, SUPERVISOR_QUOTE),
                SUPERVISOR_QUOTE,
            ),
        ],
    }

    result = runner.invoke(app, [*ARGS, "--confirm-api-call"])

    assert result.exit_code == 0, result.output  # review-required is an outcome, not an error
    out = result.output
    assert "REVIEW_REQUIRED" in out and "REVIEW REQUIRED" in out
    assert "1 unsupported claim(s), 1 issue(s)" in out
    assert "Refund guaranteed today." in out
    assert "Do not send it without a human check" in out
    assert "Drafted response" in out


def test_verification_failure_exits_1_and_shows_no_reply(cli_model: FakeToolCallingModel) -> None:
    cli_model.verify_payload = {"verdict": "MAYBE"}

    result = runner.invoke(app, [*ARGS, "--confirm-api-call"])

    assert result.exit_code == 1
    assert "Support workflow failed" in result.output
    assert "verification schema" in result.output
    assert "Drafted response" not in result.output and "Traceback" not in result.output


def test_no_evidence_run_shows_no_verification(
    cli_model: FakeToolCallingModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(KnowledgeRetriever, "retrieve", lambda self, *a, **k: [])

    result = runner.invoke(app, [*ARGS, "--confirm-api-call"])

    assert result.exit_code == 0, result.output
    assert "Drafting was skipped" in result.output
    assert "Verification" not in result.output and "Review required" not in result.output
    assert cli_model.verify_calls == []


def test_support_help_and_existing_commands_remain() -> None:
    support_help = runner.invoke(app, ["support", "--help"])
    top = runner.invoke(app, ["--help"])

    assert support_help.exit_code == 0 and "four requests" in " ".join(support_help.output.split())
    for command in ("doctor", "triage", "retrieve", "support", "kb"):
        assert command in top.output


# --- Phase 4C: `support --review` (in-process human review) -----------------------------------


@pytest.fixture
def flagged(cli_model: FakeToolCallingModel, index: Settings) -> FakeToolCallingModel:
    cli_model.verify_payload = {
        "verdict": "NEEDS_REVIEW",
        "findings": [
            finding(
                "unsupported_claim",
                "Refund guaranteed today.",
                evidence_for(index, DAY_LIMIT_QUOTE),
                DAY_LIMIT_QUOTE,
            )
        ],
    }
    return cli_model


REVIEW_ARGS = [*ARGS, "--confirm-api-call", "--review"]


def test_review_flag_without_confirmation_still_sends_nothing(
    cli_model: FakeToolCallingModel,
) -> None:
    result = runner.invoke(app, [*ARGS, "--review"])

    assert result.exit_code == 1 and "No request was sent" in result.output
    assert (cli_model.calls, cli_model.requests, cli_model.draft_calls) == ([], [], [])
    assert cli_model.verify_calls == []


def test_review_flag_does_not_prompt_for_a_verified_draft(cli_model: FakeToolCallingModel) -> None:
    result = runner.invoke(app, REVIEW_ARGS)  # no input supplied: any prompt would abort

    assert result.exit_code == 0, result.output
    assert "Human review" in result.output and "not required" in result.output
    assert "Human review required" not in result.output and "APPROVED" not in result.output


def test_review_shows_draft_findings_and_evidence_then_records_an_approval(
    flagged: FakeToolCallingModel,
) -> None:
    result = runner.invoke(app, REVIEW_ARGS, input="approve\nChecked the policy.\n")

    assert result.exit_code == 0, result.output
    out = result.output
    assert "Human review required" in out and "Draft under review" in out
    assert "Refund guaranteed today." in out  # the finding
    assert DAY_LIMIT_QUOTE in out and "Evidence passages" in out  # its evidence
    assert "APPROVED by the reviewer" in out and "no message" in out
    assert "REVIEW_REQUIRED" in out  # verification status is not rewritten by the review
    assert len(flagged.verify_calls) == 1 and len(flagged.draft_calls) == 1  # nothing re-run


def test_review_records_a_rejection(flagged: FakeToolCallingModel) -> None:
    result = runner.invoke(app, REVIEW_ARGS, input="reject\n\n")

    assert result.exit_code == 0, result.output
    assert "REJECTED by the reviewer" in result.output and "must not be sent" in result.output
    assert "Rejected draft (do not send)" in result.output
    assert "APPROVED" not in result.output


def test_review_asks_again_after_an_unclear_answer_and_never_defaults_to_approval(
    flagged: FakeToolCallingModel,
) -> None:
    result = runner.invoke(app, REVIEW_ARGS, input="yes\nok\napprov\nreject\n\n")

    assert result.exit_code == 0, result.output
    assert result.output.count("Please type exactly") == 3
    assert "REJECTED by the reviewer" in result.output and "APPROVED" not in result.output


def test_review_without_an_answer_records_nothing_and_exits_1(
    flagged: FakeToolCallingModel,
) -> None:
    result = runner.invoke(app, REVIEW_ARGS, input="")  # stdin closes at the prompt

    assert result.exit_code == 1
    assert "No review decision was recorded" in result.output
    assert "NOT approved" in result.output and "APPROVED by the reviewer" not in result.output


def test_review_gives_up_after_repeated_unclear_answers(flagged: FakeToolCallingModel) -> None:
    result = runner.invoke(app, REVIEW_ARGS, input="maybe\n" * 8)

    assert result.exit_code == 1
    assert "No review decision was recorded" in result.output
    assert "APPROVED by the reviewer" not in result.output


def test_without_the_review_flag_a_flagged_draft_still_only_warns(
    flagged: FakeToolCallingModel,
) -> None:
    result = runner.invoke(app, [*ARGS, "--confirm-api-call"])

    assert result.exit_code == 0, result.output
    assert (
        "REVIEW REQUIRED" in result.output
        and "Do not send it without a human check" in result.output
    )
    assert "Human review required" not in result.output and "APPROVED" not in result.output


# --- Phase 4D: the review is saved in SQLite and survives the terminal ---------------------------

RESUME_ARGS = ["resume-review", "--thread-id", "th-3001"]


def counts(model: FakeToolCallingModel) -> tuple[int, int, int, int]:
    return (len(model.calls), len(model.requests), len(model.draft_calls), len(model.verify_calls))


def test_closing_the_terminal_keeps_the_review_and_it_resumes_without_rerunning_agents(
    flagged: FakeToolCallingModel, index: Settings
) -> None:
    first = runner.invoke(app, REVIEW_ARGS, input="")  # the reviewer walks away at the prompt

    assert first.exit_code == 1
    assert "NOT approved" in first.output
    assert "resume-review --thread-id th-3001" in first.output
    assert (index.checkpoint_db_path).is_file()
    before = counts(flagged)
    assert before == (1, 1, 1, 1)

    # a new command (new graph, new connection, no chat model at all) finishes the review
    second = runner.invoke(app, RESUME_ARGS, input="approve\nLooks right.\n")

    assert second.exit_code == 0, second.output
    assert "Refund guaranteed today." in second.output and "Draft under review" in second.output
    assert "APPROVED by the reviewer" in second.output
    assert counts(flagged) == before  # triage, tool call, drafting, verification: not run again


def test_a_decided_thread_id_cannot_be_reused_by_support(flagged: FakeToolCallingModel) -> None:
    runner.invoke(app, REVIEW_ARGS, input="reject\n\n")
    before = counts(flagged)

    again = runner.invoke(app, REVIEW_ARGS, input="approve\n\n")

    assert again.exit_code == 1
    assert "already been used" in again.output and "Use a new thread id" in again.output
    assert counts(flagged) == before  # refused before any model call


def test_a_pending_thread_id_cannot_be_started_again(flagged: FakeToolCallingModel) -> None:
    runner.invoke(app, REVIEW_ARGS, input="")
    before = counts(flagged)

    again = runner.invoke(app, REVIEW_ARGS, input="approve\n\n")

    assert again.exit_code == 1 and "already has a review waiting" in again.output
    assert counts(flagged) == before
