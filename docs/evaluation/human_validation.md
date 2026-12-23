# Human validation workflow (Phase 5A.2)

This document describes how people can independently check the triage evaluation labels, how
disagreements with the AI labels are resolved, and what has to be true before a dataset may be called
human-validated or frozen. **The workflow is infrastructure only. No human has annotated anything yet,
so no record is human-validated.**

## Why human validation is needed

The 200 test and 40 development tickets were drafted with LLM assistance and then reviewed by AI
subagents (`annotation_status: "ai_reviewed"`). The drafter, the blind annotators and the adjudicator
were the same model family, so their agreement (237 of 240 categories) shows the labels are consistent
with each other, not that they are correct. Errors that a model family shares - a mistaken reading of a
guideline, a systematic bias in how a category is understood - pass through every AI pass unnoticed.
Only a person who labels the tickets without seeing the AI answer can expose them.

**The existing "91%" triage accuracy figure that appeared in the original project brief remains an
unverified claim.** It has no measurement behind it. A baseline run exists
(`data/evaluation/results/`), but it is incomplete and scored against AI-reviewed labels, so it is
preliminary. Nothing in this workflow changes that; a verified accuracy statement needs a complete run
scored against human-validated, frozen labels.

## AI-reviewed versus human-validated

| Term | Meaning | Where it is recorded |
|---|---|---|
| `drafted` | Written by one LLM-assisted pass; nobody checked it | dataset record |
| `ai_reviewed` | Re-labelled blind by AI subagents and adjudicated by an AI | dataset record + `triage_ai_review_changes_v1.json` |
| human-reviewed | A person labelled the ticket blind and **agrees** with the AI on every compared field | annotation log |
| adjudicated | A person's label **differs** from the AI (or two people differ) and an adjudicator decided, with a written rationale | annotation + adjudication logs |
| unreviewed | No complete human annotation exists | (nothing recorded) |

Only the last three rows are about people. A record is `human_reviewed` in the validated dataset when
its labels came from a human annotation that was either in agreement with the AI or settled by an
adjudication. The adjudicated/not-adjudicated distinction is kept in the provenance file and the
validation manifest, not in the dataset record (its `annotation_status` enum is unchanged).

## What is protected

The workflow **never modifies** the AI-reviewed datasets (`triage_test_v1.jsonl`,
`triage_dev_v1.jsonl`), the manifest (`triage_manifest_v1.json`), the AI-review change log, existing
baseline results or the guidelines. Everything new is written next to them:

```text
data/evaluation/
|-- triage_human_validation_manifest_v1.json        # human-validation state per split (this workflow only)
|-- triage_test_human_validated_v1.jsonl            # generated only when every ticket is resolved
|-- triage_test_human_validated_v1.provenance.jsonl # one provenance line per validated record
`-- human_validation/
    |-- annotations_test_v1.jsonl                   # append-only, hash-chained annotation log
    |-- adjudications_test_v1.jsonl                 # append-only, hash-chained adjudication log
    |-- reports/                                    # disagreement reports (no ticket text)
    |-- exports/                                    # blind sheets + keys (git-ignored)
    `-- adjudication_sheets/                        # git-ignored
```

Everything is the same for `dev` (`..._dev_...`). Every command is offline: none of them imports a model
provider, none can send a request, and none has a `--confirm-api-call` option.

## Workflow

1. **Export** a blind sheet for each annotator.
2. Each annotator fills in their sheet **without opening the dataset files or the AI review log**.
3. **Import** the sheets (validate first with `--dry-run` or `validate`).
4. Read the **report** and the **status**.
5. **Adjudicate** every disagreement.
6. **Generate** the validated dataset (it refuses while anything is unresolved).
7. **Verify**, and only then, deliberately, **freeze**.

```powershell
# 1. one sheet per annotator (never overwrites an earlier export)
uv run customer-support eval human export --annotator annotator1 --split test
uv run customer-support eval human export --annotator annotator1 --split test --dry-run   # plan only

# 3. check, then import a filled sheet (a bad value rejects the whole sheet)
uv run customer-support eval human validate --sheet <sheet.csv> --key <key.json>
uv run customer-support eval human import   --sheet <sheet.csv> --key <key.json>

# 4. progress and the AI-versus-human report
uv run customer-support eval human status --split test
uv run customer-support eval human report --split test

# 5. adjudication
uv run customer-support eval human adjudication-sheet --split test --out adjudication.csv
uv run customer-support eval human adjudicate --sheet adjudication.csv --adjudicator judge1 --dry-run
uv run customer-support eval human adjudicate --sheet adjudication.csv --adjudicator judge1

# 6-7. generate, verify, freeze
uv run customer-support eval human generate --split test --dry-run
uv run customer-support eval human generate --split test
uv run customer-support eval human verify   --split test
uv run customer-support eval human freeze   --split test --confirm-freeze
```

Use `--min-annotators 2` (on `status`, `report`, `adjudication-sheet`, `adjudicate`, `generate`) to
require two independent annotators before a ticket can count as reviewed.

## The blind sheet

The export contains only what a customer wrote: an opaque review id (`R001`...), the export id (it names
the export and the annotator, never a ticket), the ticket text and any customer metadata. It has **no** AI category, intent, review flag, policy id, rationale, slice,
`confusable_with`, `annotation_status` or review history. The rows are shuffled with a seed, and each
annotator gets a different order unless you pass the same `--seed`.

**Ticket ids are not exported by default.** The test file is sorted by category, so an id such as
`EV-T-0123` reveals the label. The mapping `review id -> ticket id` is in a separate `key.json`
that annotators should not open. `--expose-ticket-ids` is available if you really need ids in the sheet;
it prints a warning and the instructions state that the sheet is then not blind.

**Annotator guidelines.** `labeling_guidelines.md` is written for the project: it names dataset tickets
with their labels, describes the AI review and its change log, and explains scoring. Annotators must
not see any of that, so each export includes `annotator_guidelines.md`, which is **built** from the
original. It keeps the category definitions, the boundary rules, the review-flag rules, the kinds of
`UNKNOWN`, the policy-id rules and the neutral worked examples (new sentences, not dataset tickets).
It drops ticket ids and the table of dataset tickets, slice names, the AI-review history and dates,
the data-leakage, scoring and contamination rules, and the decision log. If the guidelines are reworded so that
the build no longer matches, or a hint about the dataset would remain, **the export fails and writes
nothing** (fail closed) until the annotator-copy rules in `human_annotation.py` are reviewed. The
original file is never modified.

**Export identity.** Every row carries the export id. `validate` and `import` refuse a sheet whose export
id differs from the one in `key.json` (or has lost it), so a sheet can never be attributed to another
annotator by pairing it with the wrong key, even when two sheets happen to have the same row order. This
needs no ticket id in the sheet. Exports made before this column existed are still accepted.

Each export directory holds `sheet.csv`, `key.json` (export id, annotator, split, seed, dataset hash,
guidelines hash, review-id mapping), `instructions.md` and `annotator_guidelines.md`.

## Handing the sheets to annotators

**The annotator only completes and returns the sheet.** The coordinator alone runs `validate` and
`import`. An annotator is never sent `key.json`, needs no repository and runs no command.

Send each annotator exactly three files from their own export folder, plus the policy documents, from
a folder **outside** the repository. The policy references are the ten Markdown files in
`data/knowledge_base/` (each has a `policy_id` in its front matter; they hold no labels or evaluation
material). Create the `policies` folder before copying into it:

```powershell
cd d:\AI-Engineering\PROJECTS\multi-agent-customer-support
$root    = (Get-Location).Path
$exports = "$root\data\evaluation\human_validation\exports"
$handoff = "$env:USERPROFILE\Desktop\annotation_handoff"

foreach ($who in 'annotator1','annotator2') {
  $e = Get-ChildItem $exports -Directory -Filter "test-$who-*" | Sort-Object Name | Select-Object -Last 1
  $dest = "$handoff\$who"
  New-Item -ItemType Directory -Force "$dest\policies" | Out-Null      # create the folder first
  Copy-Item "$($e.FullName)\sheet.csv", "$($e.FullName)\instructions.md", "$($e.FullName)\annotator_guidelines.md" $dest
  Copy-Item "$root\data\knowledge_base\*.md" "$dest\policies"
}
```

`key.json` is never copied. When an annotator returns a file, save it as `sheet_returned.csv` inside
that annotator's export folder (git-ignored), then run `validate` and `import` with the key from the
**same** folder:

```powershell
$e = Get-ChildItem $exports -Directory -Filter "test-annotator1-*" | Sort-Object Name | Select-Object -Last 1
uv run customer-support eval human validate --sheet "$($e.FullName)\sheet_returned.csv" --key "$($e.FullName)\key.json"
uv run customer-support eval human import   --sheet "$($e.FullName)\sheet_returned.csv" --key "$($e.FullName)\key.json"
```

## Annotation schema

One row per ticket. Lists use `;` as the separator. `category` is one of the existing 11
`TriageCategory` values; **no category is added**.

| Column | Required for `complete` | Notes |
|---|---|---|
| `category` | yes | One of the 11 categories (including `UNKNOWN`) |
| `intent` | yes (3+ chars) | Free-text label of what the customer wants; stored only in the annotation log |
| `requires_human_review` | yes | `true` / `false` |
| `review_basis` | if the flag is `true` | `unknown`, `ambiguous`, `fraud_or_security`, `legal_or_compliance`, `safety` |
| `acceptable_alternates` | no | Only for an `UNKNOWN` ticket that is genuinely ambiguous; at most 3 |
| `policy_ids` | unless `UNKNOWN` | Existing policy ids, e.g. `REF-001` |
| `rationale` | yes (10+ chars) | Why |
| `confidence` | no | `low` / `medium` / `high` |
| `uncertainty_note` | no | Anything the annotator was unsure about |

The same consistency rules as the dataset apply (the flag is `true` exactly when there is a review
basis, `unknown` exactly when the category is `UNKNOWN`, and so on).

**Saving partial work.** A row missing a required field is saved as `in_progress`, not `complete`, and
a ticket with no complete annotation never counts as reviewed. A blank row is left untouched, so an
annotator can import part of a sheet and continue later. An **invalid** value (a category that does not
exist, an unknown policy id, a malformed flag) rejects the whole import and writes nothing. Duplicate or
unknown review ids, a key that does not match the sheet, and a dataset that changed since the export are
also rejected.

Annotators and adjudicators are identified by **pseudonyms** (`^[a-z0-9][a-z0-9_-]{1,31}$`), not names
or email addresses.

## Audit trail and revisions

The annotation and adjudication logs are append-only JSON lines. Every event stores its sequence
number, the hash of the previous event and its own hash, so any edit, deletion or reordering is detected
the next time the log is read and blocks further changes. A correction is a **new revision** that points
to the one it supersedes; the earlier revision stays in the log. A complete annotation cannot be changed
back to an incomplete one.

An event records the ticket id, annotator, revision, status, timestamp, the labels, the missing fields
and where it came from (export id, review id, dataset hash). It contains no ticket text.

## Disagreements and the report

A ticket's human labels are compared with the AI labels on four fields: `category`,
`requires_human_review`, `acceptable_alternates` and `policy_ids` (as sets). A difference in
`review_basis` is shown for information only. **Any** difference - and any difference between two human
annotators - means the ticket needs adjudication. The AI label is never selected automatically, and the
human label is never accepted automatically either.

A ticket is always in exactly one state, computed from the logs and never stored: `unreviewed`,
`in_progress`, `awaiting_annotators`, `human_reviewed`, `needs_adjudication` or `adjudicated`.

`report` writes `human_validation/reports/comparison_<split>_<time>.json` and `.md` (never overwriting)
with: agreement and disagreement counts, missing human annotations, unresolved adjudications, per-field
agreement, per-category agreement, AI-to-human category confusions and the list of tickets needing
adjudication. It carries no ticket text, and is labelled as a comparison with a human, not as accuracy.

**Inter-annotator agreement** (Cohen's kappa) is reported only when at least two annotators have
completed the same tickets. With one annotator the report says it is not available and claims none.
Even with two, independence is **declared, not verifiable**: the tool cannot prove the annotators did
not talk.

## Adjudication

`adjudication-sheet` lists only the tickets that need a decision, with the AI labels, every human
annotation and the fields that differ. For each row the adjudicator fills in:

- `decision`: `ai` (use the AI labels), `human` (the only annotator's labels), `human:<id>` (a named
  annotator's labels) or `custom` (fill the `final_*` columns);
- `adjudication_rationale`: at least 20 characters;
- optionally `final_slice` / `final_confusable_with`, which are needed when the final category
  changes whether the ticket is `UNKNOWN` (the dataset ties the slice to that).

A row with no decision stays unresolved. The decision must form a valid dataset record or the whole
sheet is rejected. Each adjudication stores the AI annotation, every human annotation, the final
annotation, the rationale, the adjudicator id and a timestamp. If the AI labels, the dataset or any
human annotation change afterwards, the adjudication is **stale**, the ticket needs adjudication again
and a stale sheet is rejected. The adjudicator may be one of the annotators; that is recorded
(`adjudicator_is_annotator`) so it can be disclosed.

## Generating the validated dataset

`generate` writes `triage_<split>_human_validated_v1.jsonl` only when every ticket is resolved
(`human_reviewed` or `adjudicated`) and the result loads as a valid dataset. It keeps the source order,
ticket ids and ticket text, takes the labels from the annotation or the adjudication (never from the AI
record), sets `annotation_status: "human_reviewed"`, and writes a provenance line for every record. It
refuses to overwrite without `--overwrite` and refuses on a frozen split. `--dry-run` checks everything
and writes nothing.

## The validation manifest

`triage_human_validation_manifest_v1.json` is separate from the original manifest, which it references by
hash and which stays byte-identical. For each split it records counts by state (including
`ai_reviewed_source_records`), the annotators, the log heads and event counts, the validated dataset
(file, hash, source hash, record counts, log heads at generation) and `frozen`. `human_validated` is
true only if a validated dataset exists **and** the logs have not moved since it was generated; the
mere existence of workflow files never sets it.

## Freeze requirements

`freeze --confirm-freeze` fails, and changes nothing, unless `verify` finds no problem:

- the source dataset and original manifest hashes match what was recorded;
- the validated dataset and provenance hashes match, with the same ids, order and ticket text as the
  source;
- no unreviewed record, no duplicate, no missing field, no unresolved or stale disagreement;
- every record is `human_reviewed` and has complete provenance (annotation, and adjudication where
  needed);
- the annotation and adjudication logs are intact and unchanged since generation.

Nothing freezes automatically. After a freeze, `import`, `adjudicate` and `generate` are refused for
that split. The original manifest's own freeze checks (`human_review.status == "complete"` and every
record `human_reviewed`) are unchanged.

## Limitations

- **Independence cannot be verified.** The tool records pseudonymous ids; it cannot prove two people
  worked separately or that an annotator did not look at the AI labels.
- **One annotator gives no inter-annotator agreement.** Use two or more for that statement.
- The adjudicator can also be an annotator.
- The dataset is **synthetic** (LLM-drafted tickets following the project's own category guide). Even a
  fully human-validated copy measures adherence to that specification, not real customer behaviour.
- Human validation checks the labels; it does not make an incomplete or AI-labelled baseline run valid.
  The 91% figure stays unverified until a complete run is scored against frozen, human-validated labels.
- Review sheets, keys and adjudication sheets hold ticket text and are git-ignored; keep them private
  and do not publish them.
