# Durable human-in-the-loop demo

A reproducible, two-process demonstration of the Phase 4D durable review workflow:

1. **Process 1** runs the support workflow with a live LLM until the verifier requires a human
   review. The paused state is saved to a SQLite file and the process **exits without deciding**.
2. **Process 2** is a *separate* process. It restores the saved review from SQLite, shows you the
   draft, the findings and the evidence, and asks **you** to type `approve` or `reject`.

Nothing is decided automatically, and nothing is ever sent to a customer.

## What is real and what is synthetic

| Part | Real or synthetic |
| --- | --- |
| Triage agent (live Groq call) | **Real** |
| Retrieval agent + knowledge-base tool + ChromaDB index (live Groq tool call) | **Real** |
| Verification agent (live Groq call) | **Real** |
| Evidence validation of the verifier's quotes (`agents/verification_evidence.py`) | **Real**, unmodified |
| `REVIEW_REQUIRED` verdict | **Real** — decided by the live verifier and the app's own validation; never set by the demo |
| LangGraph `human_review` interrupt, SQLite checkpointer, serializer allowlist, `resume-review` CLI | **Real**, unmodified |
| Customer ticket (`T-SYNTHETIC-HITL-001`) | **Synthetic** |
| Draft reply | **Synthetic** — injected at the drafting boundary |

**Why the draft is synthetic.** The real drafting agent writes careful, qualified replies, and in
three live tickets it never produced a draft the verifier wanted reviewed. To exercise the human
review branch against a *real* verifier, the demo substitutes one deliberately incomplete draft,
clearly labelled `[SYNTHETIC TEST DRAFT - NOT FOR CUSTOMERS]`. It promises a refund "definitely" by
Friday and omits the policy's supervisor-approval and bank-processing caveats. The verifier
sees the draft exactly as written (label included), receives its normal prompt and evidence, and
is given no hint about what to conclude.

**Live verification is not guaranteed to flag it.** LLM output varies. If the live verifier
accepts the draft, the demo prints that no review is pending, exits with code 3 and stops — it
never forces a review. Just run it again (each run uses a fresh thread ID).

## Prerequisites

- Windows PowerShell and [uv](https://docs.astral.sh/uv/).
- Dependencies, including the checkpointing and Groq extras:
  ```powershell
  uv sync --locked --group dev --extra workflow --extra retrieval --extra embeddings --extra groq --extra checkpointing
  ```
- `GROQ_API_KEY` in `.env` (or the environment). The key is never printed or logged.
- A built knowledge-base index (`uv run customer-support kb status` should report 22 chunks).

The demo sets `GROQ_MODEL=openai/gpt-oss-120b` for its own process only (override with
`--model`); `.env` is only read, never modified.

## Run it

**Step 1 — live run until the review pauses** (3 Groq requests):

```powershell
uv run python examples/durable_hitl_demo/run_demo.py --confirm-api-call
```

Without `--confirm-api-call` the script prints what it would do and exits (code 1) before
creating any model. On success it prints the findings and the exact step-2 command, then exits.

**Step 2 — in a new terminal, resume and decide yourself** (0 LLM calls):

```powershell
.\examples\durable_hitl_demo\resume_demo.ps1
```

It resumes the thread recorded by step 1 (override with `-ThreadId` / `-Database`). It prompts
`Decision (approve / reject)` and an optional reviewer note, records your decision, then shows
`review-status`. Running it a second time for the same thread is refused ("already decided").

Exit codes of `run_demo.py`: `0` review pending · `1` not confirmed · `2` configuration problem ·
`3` verifier did not require review · `4` workflow error.

## Isolation and safety

- **Own database.** `examples/durable_hitl_demo/.demo_data/hitl_demo.sqlite3` (git-ignored). The
  script refuses any `--db` that is, or is inside the folder of, the production checkpoint
  database (`data/checkpoints/`). `resume_demo.ps1` sets `CHECKPOINT_DB_PATH` for its own
  process only and restores it afterwards.
- **Unique thread per run:** `th-hitl-demo-<UTC timestamp>-<random hex>`; the id is also saved
  to `.demo_data/last_thread_id.txt`. The workflow refuses to reuse a thread ID that was already used.
- **Never automatic.** The decision is typed by you in process 2; the script pipes nothing.
- No application code, `.env`, policy documents or ChromaDB are changed; the knowledge base is
  only read.
- Delete `.demo_data/` at any time to reset; it contains only demo data.

## Reference run (2026-12-20, Groq `openai/gpt-oss-120b`)

Process 1:

- Triage: `REFUND / refund_duplicate_charge` (0.97). Retrieval: `SUCCESS`, 5 chunks, led by
  `PAY-002::chunk-001` and `PAY-002::chunk-000`.
- Verifier: `NEEDS_REVIEW` with 3 findings reported — **2 accepted, 1 rejected** by evidence
  validation (`quote_not_in_chunk`). Accepted findings:
  - `unsupported_claim` — "Refund will definitely be back in the account by Friday" (the policy
    gives 3 business days plus 5–10 bank days);
  - `missing_qualification` — "Refunds above $200 require supervisor approval before issuance".
- Status `REVIEW_REQUIRED`; review saved to SQLite; process exited (no decision).

Process 2 (separate PowerShell/Python process): restored the review from SQLite, the reviewer
typed `reject` with a note, `review-status` showed `rejected` (verification status still
`REVIEW_REQUIRED`), and a second resume attempt was refused. The process-2 log contained no agent
lines: **0 LLM calls and 0 agent reruns on resume**.

Your own run will differ in wording, in which findings the model reports, and possibly in whether
the verifier flags the draft at all.

## Limitations

- The draft is synthetic. This demonstrates the durable review *mechanism* with a real verifier,
  not the real drafting agent producing a review case (it has not, so far).
- The live demonstration covered the **reject** path. The **approve** path is covered by offline
  tests only.
- Local, single-user SQLite: no locking or coordination across terminals; do not resume the same
  thread from two terminals at once.
- A crash between the start of step 1 and the pause leaves a used thread; just start a new run.
- Approval records a human decision in the checkpoint only — nothing is sent to a customer.
- A demo, not production hardening; there is no authentication or reviewer identity.
