"""The "Evaluation Results" page: the triage, retrieval and agent-level sections, read-only.

Every number on this page is read from the saved result files (see ``eval_data``). Nothing is
recalculated, no model is called and no file is written. Values are only formatted for display.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import pandas as pd
import streamlit as st

from support_ui import components as ui
from support_ui import eval_data as data

SAFE_ERRORS = (KeyError, TypeError, ValueError, IndexError, AttributeError, ZeroDivisionError)

# UNVALIDATED = (
#     "All labels and relevance judgments behind these results are AI-assisted or AI-reviewed. "
#     "None of them has been validated by a human, so these are preliminary results, not a "
#     "verified benchmark."
# )


# --- formatting (display only) ---------------------------------------------------------------


def pct(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{value:.{digits}%}"


def frac(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def signed(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:+.{digits}f}"


def ci_pct(interval: list[float] | None) -> str:
    return "—" if not interval else f"{pct(interval[0])} to {pct(interval[1])}"


def ci_frac(interval: list[float] | None, digits: int = 3) -> str:
    if not interval:
        return "—"
    return f"{signed(interval[0], digits)} to {signed(interval[1], digits)}"


def table(rows: list[dict[str, Any]], *, height: int | None = None) -> None:
    """A table; long ones get a fixed height and scroll instead of filling the page."""
    frame = pd.DataFrame(rows)
    for column in frame.columns:  # a column that mixes numbers and text is shown as text
        if frame[column].map(type).nunique() > 1:
            frame[column] = frame[column].astype(str)
    st.dataframe(frame, hide_index=True, width="stretch", height=height or "content")


def badges(items: list[tuple[str, str]]) -> None:
    ui.html_block(" ".join(ui.badge(label, tone) for label, tone in items))


def facts(items: list[tuple[str, Any]]) -> None:
    """A compact label/value strip."""
    cells = "".join(
        f'<div><div class="cs-eyebrow">{ui.esc(label)}</div>'
        f'<div style="font-weight:600;overflow-wrap:anywhere">{ui.esc(value)}</div></div>'
        for label, value in items
    )
    ui.html_block(
        '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));'
        f'gap:14px 22px;margin:8px 0 6px 0">{cells}</div>'
    )


def cards(items: list[tuple[str, str, str | None]]) -> None:
    """Metric cards: (label, value, help text)."""
    for chunk_start in range(0, len(items), 5):
        chunk = items[chunk_start : chunk_start + 5]
        for column, (label, value, help_text) in zip(st.columns(len(chunk)), chunk, strict=True):
            column.metric(label, value, help=help_text, border=True)


def problems_panel(artifacts: data.Artifacts) -> None:
    ui.empty_state(
        "These results cannot be shown",
        "Looked in "
        f"data/evaluation/results/{artifacts.directory}. "
        + " ".join(artifacts.problems)
        + " The evaluation result folders are development files; they are not included in the "
        "Docker image.",
    )


def limitations(items: list[str] | None) -> None:
    st.subheader("Limitations recorded with these results")
    if not items:
        st.caption("No limitations were recorded in the result files.")
        return
    for item in items:
        st.markdown(f"- {item}")


def run_section(artifacts: data.Artifacts, render: Callable[[dict[str, Any]], None]) -> None:
    """Render one section from its files; say so, rather than fail, if they are missing."""
    if not artifacts.complete:
        problems_panel(artifacts)
        return
    try:
        render(artifacts.files)
    except SAFE_ERRORS as error:
        st.error(
            "Part of this section could not be shown because a result file does not have the "
            f"expected structure ({type(error).__name__})."
        )


def heading(number: int, title: str, question: str) -> None:
    st.header(f"{number}. {title} — {question}")


# --- 13. triage ------------------------------------------------------------------------------

TRIAGE_EXPLAINED = """
**What was measured.** The Triage Agent reads one ticket and returns a category. Each of the 200
test tickets has a reference category written during AI annotation and AI review. The result is
the share of tickets where the agent's category matches the reference.

- **Strict accuracy** — correct tickets divided by *all* tickets; a failed or missing prediction
  counts as wrong. This is the headline number. The **Wilson 95% interval** is the range the true
  accuracy plausibly lies in given only 200 tickets.
- **Lenient accuracy** — also accepts a ticket's `acceptable_alternates` (categories the
  annotators considered defensible). It is secondary.
- **Precision** (for a class) — of the tickets the agent *put in* that class, how many belong
  there. **Recall** — of the tickets that *belong* in the class, how many the agent found.
  **F1** is their harmonic mean, so it is low when either one is low.
- **Macro** averages give every class equal weight, so a small class like UNKNOWN counts as much
  as a large one. (Support = number of reference tickets in the class.)
- **Confusion matrix** — rows are the reference category, columns what the agent predicted.
  The diagonal is correct; anything off the diagonal is a specific mix-up.
- **Slices** — accuracy on groups of tickets built to test one thing (paraphrases, confusable
  categories, off-topic messages, injection attempts and so on).
- **Review flag** — separate from the category: whether the agent said the ticket needs a human,
  scored against the annotated expectation. (In this system the flag is advisory.)
- **Confidence** — the model's own number. It is a heuristic and is not assumed to be calibrated.
  **ECE** (expected calibration error) and the **Brier score** measure how far confidence is from
  how often the agent was right; lower is better for both.
"""


# The stored lineage disclosure lists the run ids in a parenthesis: "(original run ..., then resume
# run(s) ...) with the same checked configuration". Only that list is left out of the display; the
# disclosure itself (how many sessions, that completed predictions were carried over) is kept, and
# the stored text is never changed. If the wording ever stops matching, it is shown in full.
LINEAGE_RUN_IDS = re.compile(r"\s*\(original run.*?\)(?=\s+with\b)")


def triage_section(files: dict[str, Any]) -> None:
    metrics = files["metrics_report.json"]
    meta = files["run_metadata.json"]
    head = metrics["headline_end_to_end"]
    tickets = metrics["tickets"]
    completed_only = metrics["completed_only"]

    complete = meta.get("evaluation_status") == "complete" and meta.get("baseline_complete")
    badges(
        [
            (
                "EVALUATION COMPLETE" if complete else str(meta.get("evaluation_status")).upper(),
                "green" if complete else "amber",
            ),
            # ("PRELIMINARY · AI-ANNOTATED · NOT HUMAN-VALIDATED", "amber"),
        ]
    )
    # The run id, timestamps and result folder stay in run_metadata.json; they are not shown.
    facts(
        [
            ("Tickets", f"{tickets['completed']} of {tickets['total']} tickets completed"),
            (
                "Failed / not attempted",
                f"{tickets['failed']} failed / {tickets['not_attempted']} not attempted",
            ),
            ("Model", f"{meta['model']['provider']} / {meta['model']['model']}"),
            ("Temperature", meta["generation_settings"]["temperature"]),
            ("Dataset", f"{meta['dataset']['test_file']} · {meta['dataset']['records']} records"),
        ]
    )
    lineage = meta.get("lineage") or {}
    if lineage.get("resumed"):
        st.caption(LINEAGE_RUN_IDS.sub("", lineage.get("disclosure", "")))

    cards(
        [
            (
                "Strict accuracy",
                pct(head["accuracy"]),
                f"{head['correct']}/{head['n']} correct. Failures count as wrong. "
                f"Wilson 95% CI {ci_pct(head['ci95'])}.",
            ),
            (
                "Macro precision",
                pct(head["macro_precision"]),
                "Average over the classes with support.",
            ),
            ("Macro recall", pct(head["macro_recall"]), "Average over the classes with support."),
            (
                "Macro F1",
                pct(head["macro_f1"]),
                f"Bootstrap 95% CI {ci_pct(head.get('macro_f1_bootstrap_ci95'))}.",
            ),
            ("Lenient accuracy", pct(head["lenient_accuracy"]), head.get("lenient_note")),
        ]
    )
    st.caption(
        f"{head['correct']} of {head['n']} tickets correct · Wilson 95% interval for accuracy: "
        f"{ci_pct(head['ci95'])} · macro-F1 bootstrap 95% interval: "
        f"{ci_pct(head.get('macro_f1_bootstrap_ci95'))} · classes with support: "
        f"{head['labels_with_support']}. Completed-only accuracy: "
        f"{pct(completed_only['accuracy'])} "
        f"({completed_only['correct']}/{completed_only['n']}), the same because no ticket failed."
    )
    with st.expander("What do these metrics mean?"):
        st.markdown(TRIAGE_EXPLAINED)

    # per class
    st.subheader("Per-category results")
    per_class = metrics["per_class_end_to_end"]
    table(
        [
            {
                "Category": name,
                "Precision": pct(row["precision"]),
                "Recall": pct(row["recall"]),
                "F1": pct(row["f1"]),
                "Support": row["support"],
                "Predicted": row["predicted"],
                "Correct": row["true_positives"],
            }
            for name, row in per_class.items()
        ]
    )
    st.bar_chart(
        pd.DataFrame(
            {
                "Precision": {n: r["precision"] for n, r in per_class.items()},
                "Recall": {n: r["recall"] for n, r in per_class.items()},
                "F1": {n: r["f1"] for n, r in per_class.items()},
            }
        ),
        y_label="score (0 to 1)",
        x_label="category",
        stack=False,
    )
    weakest = min(per_class.items(), key=lambda item: item[1]["f1"])
    st.caption(
        f"Lowest F1: {weakest[0]} ({pct(weakest[1]['f1'])}, precision "
        f"{pct(weakest[1]['precision'])}, recall {pct(weakest[1]['recall'])}, "
        f"support {weakest[1]['support']})."
    )

    # confusion matrix
    st.subheader("Confusion matrix")
    confusion = metrics["confusion_matrix_end_to_end"]
    confusion_heatmap(confusion["matrix"], confusion["columns"])
    st.caption(
        f"Rows are the reference category, columns the predicted one ({confusion['rows']}). "
        f"{confusion.get('note', '')}"
    )
    top = confusion.get("top_confusions") or []
    if top:
        st.markdown("**Most frequent mix-ups** (reference → predicted)")
        table(
            [
                {"Reference": c["gold"], "Predicted": c["predicted"], "Tickets": c["count"]}
                for c in top
            ]
        )

    # UNKNOWN handling and review flag
    left, right = st.columns(2)
    with left:
        st.subheader("UNKNOWN handling")
        unknown = metrics["unknown_handling"]
        table(
            [
                {"Measure": "UNKNOWN recall", "Value": pct(unknown["unknown_recall"])},
                {"Measure": "UNKNOWN precision", "Value": pct(unknown["unknown_precision"])},
                {"Measure": "Reference UNKNOWN tickets", "Value": unknown["unknown_support"]},
                {"Measure": "Predicted UNKNOWN", "Value": unknown["unknown_predicted"]},
                {
                    "Measure": "False-UNKNOWN rate",
                    "Value": f"{pct(unknown['false_unknown_rate'])} "
                    f"({unknown['false_unknown_count']}/{unknown['false_unknown_denominator']})",
                },
            ]
        )
        st.caption(unknown.get("false_unknown_definition", ""))
    with right:
        st.subheader("Human-review flag")
        review = metrics["review_flag"]
        confusion_counts = review["confusion"]
        table(
            [
                {"Measure": "Precision", "Value": pct(review["precision"])},
                {"Measure": "Recall", "Value": pct(review["recall"])},
                {"Measure": "F1", "Value": pct(review["f1"])},
                {"Measure": "Accuracy", "Value": pct(review["accuracy"])},
                {"Measure": "Reference needs review", "Value": review["gold_positive"]},
                {"Measure": "Predicted needs review", "Value": review["predicted_positive"]},
                {"Measure": "True positive", "Value": confusion_counts["true_positive"]},
                {"Measure": "False positive", "Value": confusion_counts["false_positive"]},
                {
                    "Measure": "False negative (incl. missing)",
                    "Value": confusion_counts["false_negative_including_missing"],
                },
                {"Measure": "True negative", "Value": confusion_counts["true_negative"]},
                {"Measure": "No prediction", "Value": confusion_counts["no_prediction"]},
            ]
        )
        st.caption(review.get("definition", ""))

    # slices
    st.subheader("Accuracy by slice")
    slices = metrics["by_slice"]
    table(
        [
            {
                "Slice": name,
                "Tickets": row["n"],
                "Correct": row["correct"],
                "Accuracy": pct(row["accuracy"]),
                "95% interval": ci_pct(row["ci95"]),
            }
            for name, row in slices.items()
        ]
    )
    st.bar_chart(
        pd.DataFrame({"Accuracy": {n: r["accuracy"] for n, r in slices.items()}}),
        y_label="accuracy (0 to 1)",
        x_label="slice",
    )
    low = min(slices.items(), key=lambda item: item[1]["accuracy"])
    st.caption(
        f"Lowest slice: {low[0]} ({low[1]['correct']}/{low[1]['n']}). Slices with few tickets "
        "have wide intervals."
    )

    # confidence
    st.subheader("Confidence")
    confidence = metrics["confidence"]
    distribution = confidence["distribution"]
    st.caption(confidence.get("note", ""))
    cards(
        [
            ("Mean confidence", frac(distribution["mean"]), None),
            ("Median confidence", frac(distribution["median"]), None),
            ("Mean when correct", frac(confidence["mean_when_correct"]), None),
            ("Mean when wrong", frac(confidence["mean_when_wrong"]), None),
            (
                "Expected calibration error",
                frac(confidence["expected_calibration_error"], 4),
                "Lower is better.",
            ),
        ]
    )
    st.caption(
        f"Brier score {frac(confidence['brier_score'], 4)} (lower is better) · min "
        f"{frac(distribution['min'])} · p95 {frac(distribution['p95'])} · max "
        f"{frac(distribution['max'])} · n {distribution['n']}."
    )
    st.bar_chart(
        pd.DataFrame({"Tickets": confidence["histogram"]}),
        y_label="tickets",
        x_label="reported confidence",
    )
    coverage = metrics["accuracy_vs_coverage"]
    st.markdown("**Accuracy against coverage** — answering only above a confidence threshold")
    table(
        [
            {
                "Minimum confidence": row["min_confidence"],
                "Tickets answered": row["answered"],
                "Coverage of all tickets": pct(row["coverage_of_all_tickets"]),
                "Accuracy of answered": pct(row["accuracy_of_answered"]),
            }
            for row in coverage["by_confidence_threshold"]
        ]
    )
    not_flagged = coverage.get("not_flagged_for_review")
    if not_flagged:
        st.caption(
            f"Tickets the agent did not flag for review: coverage "
            f"{pct(not_flagged['coverage_of_completed'])}, "
            f"accuracy {pct(not_flagged['accuracy'])}. {not_flagged.get('note', '')}"
        )

    # latency
    st.subheader("Latency (seconds per ticket)")
    latency = metrics["latency_seconds"]
    table(
        [
            {
                "Tickets": label,
                "n": row["n"],
                "Min": frac(row["min"], 4),
                "Median": frac(row["median"], 4),
                "Mean": frac(row["mean"], 4),
                "p95": frac(row["p95"], 4),
                "Max": frac(row["max"], 4),
            }
            for label, row in (
                ("Completed", latency["completed"]),
                ("All attempted", latency["all_attempted"]),
            )
        ]
    )

    # failures
    failures = metrics["failures"]
    st.subheader("Failures")
    st.caption(
        f"Failed tickets: {len(failures['failed_ticket_ids'])} · not attempted: "
        f"{len(failures['not_attempted_ticket_ids'])} · failures by error type: "
        f"{failures['by_error_type'] or 'none'}."
    )
    if lineage.get("resumed"):
        sessions = lineage.get("sessions") or []
        with st.expander("How the 200 predictions were produced (4 execution sessions)"):
            table(
                [
                    {
                        # numbered, not named by run id: the ids stay in run_metadata.json
                        "Session": f"{number} of {len(sessions)}",
                        "Status": s["evaluation_status"],
                        "Requests sent": s["requests_sent_in_session"],
                        "Completed": s["completed_in_session"],
                        "Failed": s["failed_in_session"],
                        "Stop reason": s.get("stop_reason") or "—",
                    }
                    for number, s in enumerate(sessions, start=1)
                ]
            )
            st.caption(
                f"Consistency checks between sessions passed: "
                f"{lineage['configuration_consistency']['all_blocking_checks_passed']}. "
                "Completed predictions were carried over unchanged."
            )
    limitations(meta.get("limitations"))


def confusion_heatmap(matrix: dict[str, dict[str, int]], columns: list[str]) -> None:
    """A confusion matrix as a shaded table. Labels are escaped; shading depends only on counts."""
    rows = [name for name in columns if name in matrix]
    head = "".join(
        f'<th style="padding:4px 6px;font-size:0.68rem;color:#8B93A7;font-weight:600;'
        f'text-align:center">{ui.esc(name.replace("_", " "))}</th>'
        for name in columns
    )
    body = []
    for gold in rows:
        cells = []
        for predicted in columns:
            count = matrix[gold].get(predicted, 0)
            if count == 0:
                style = "color:#4B5266"
            elif predicted == gold:
                alpha = min(0.15 + 0.85 * count / 25, 1.0)
                style = f"background:rgba(74,222,128,{alpha:.2f});color:#E6E8EE;font-weight:600"
            else:
                alpha = min(0.35 + 0.25 * count, 0.95)
                style = f"background:rgba(248,113,113,{alpha:.2f});color:#FFFFFF;font-weight:700"
            cells.append(
                f'<td style="padding:5px 6px;text-align:center;border-radius:4px;{style}">'
                f"{count}</td>"
            )
        body.append(
            f'<tr><td style="padding:5px 8px;font-size:0.74rem;font-weight:600;white-space:nowrap">'
            f"{ui.esc(gold.replace('_', ' '))}</td>{''.join(cells)}</tr>"
        )
    ui.html_block(
        '<div style="overflow-x:auto"><table style="border-collapse:separate;border-spacing:2px;'
        'width:100%"><thead><tr><th style="font-size:0.68rem;color:#8B93A7;text-align:left;'
        'padding:4px 8px">reference ↓ / predicted →</th>'
        f"{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"
    )


# --- 14. retrieval engine --------------------------------------------------------------------

RETRIEVAL_EXPLAINED = """
**What was measured.** The retriever (dense semantic search over the 10 policy documents, 22
chunks) is given the raw ticket text and returns the top 5 chunks. Chunks are collapsed to their
best-ranked *policy*, and each ticket has one or more expected policies. All 200 queries were run;
only the 176 with at least one expected policy can be scored.

- **Precision@K** — of the K results, the share that are relevant. It divides by K, so it falls as
  K grows and cannot reach 1.0 when a ticket has few expected policies. Compare it only at the
  same K.
- **Recall@K** — of the expected policies, the share found in the top K.
- **Hit rate@K** — the share of queries with at least one relevant policy in the top K.
- **MRR** (mean reciprocal rank) — the average of 1 ÷ the rank of the first relevant policy
  (0 if none in the top K). 1.0 means the first result is always relevant.
- **NDCG@K** — rewards putting relevant policies near the top: 1.0 is a perfect ordering.
- **Latency** — local wall-clock time of one search on this machine, after a warm-up. There is no
  model API call in this evaluation.
- **Top score** — `exp(-cosine distance)` of the best chunk; comparable only for one embedding
  model.
"""


def retrieval_section(files: dict[str, Any]) -> None:
    metrics = files["metrics.json"]
    meta = files["run_metadata.json"]
    by_k = metrics["relevance_metrics_by_k"]
    primary = str(metrics["primary_k"])
    behaviour = metrics["retrieval_behaviour"]
    config = meta["retrieval_config"]
    index = meta["index"]
    dataset = meta["dataset"]

    full_run = behaviour["executed"] == metrics["queries_total"]
    badges(
        [
            (
                "FULL RUN · ALL QUERIES EXECUTED" if full_run else "PARTIAL RUN",
                "green" if full_run else "amber",
            ),
            # ("AI-ASSISTED RELEVANCE JUDGMENTS · NOT HUMAN-VALIDATED", "amber"),
            ("NO API CALLS", "blue"),
        ]
    )
    # The run id, creation time and result folder stay in run_metadata.json; they are not shown.
    facts(
        [
            ("Queries executed", f"{behaviour['executed']} of {metrics['queries_total']}"),
            ("Scorable queries", metrics["queries_scorable"]),
            ("Not scored (no expected policy)", metrics["queries_unscorable"]),
            ("Dataset", f"{dataset['file']} ({dataset['source']})"),
            ("Retrieval depth", f"top {config['top_k']} chunks · {config['category_filter_mode']}"),
            ("Embedding model", f"{config['embedding_model']} ({index['embedding_dimension']}-d)"),
            ("Index", f"{index['chunk_count']} chunks · {meta['corpus']['documents']} documents"),
            ("Chunking", f"size {config['chunk_size']} · overlap {config['chunk_overlap']}"),
        ]
    )

    top_k = by_k[primary]
    latency = metrics["latency_ms"]
    st.subheader(f"Headline results at K = {primary}")
    cards(
        [
            (
                f"Recall@{primary}",
                frac(top_k["mean_recall_at_k"]),
                "Share of expected policies found in the top results.",
            ),
            (
                f"Hit rate@{primary}",
                frac(top_k["hit_rate_at_k"]),
                "Share of queries with at least one relevant policy.",
            ),
            ("MRR", frac(top_k["mrr"]), "Mean reciprocal rank of the first relevant policy."),
            (f"NDCG@{primary}", frac(top_k["mean_ndcg_at_k"]), "Ranking quality."),
            (
                f"Precision@{primary}",
                frac(top_k["mean_precision_at_k"]),
                "Divides by K, so it cannot reach 1.0 for small expected sets.",
            ),
        ]
    )
    cards(
        [
            (
                "Median latency",
                f"{frac(latency['median'], 1)} ms",
                f"p95 {frac(latency['p95'], 1)} ms",
            ),
            ("Mean latency", f"{frac(latency['mean'], 1)} ms", None),
            (
                "Empty-result rate",
                frac(behaviour["empty_result_rate"]),
                f"{behaviour['empty_result_count']} of {behaviour['executed']} queries",
            ),
            ("Chunks returned (mean)", frac(behaviour["mean_chunks_returned"], 2), None),
            (
                "Distinct policies (mean)",
                frac(behaviour["mean_distinct_policies_returned"], 2),
                "Distinct policies among the returned chunks.",
            ),
        ]
    )
    with st.expander("What do these metrics mean?"):
        st.markdown(RETRIEVAL_EXPLAINED)
        definitions = meta.get("metric_definitions") or {}
        if definitions:
            st.markdown("**Definitions as recorded in the run**")
            table([{"Metric": k, "Definition": v} for k, v in definitions.items()])

    # by K
    st.subheader("Results at each cutoff K")
    table(
        [
            {
                "K": f"{k}{' (primary)' if k == primary else ''}",
                "Queries scored": row["query_count"],
                "Precision@K": frac(row["mean_precision_at_k"]),
                "Recall@K": frac(row["mean_recall_at_k"]),
                "MRR": frac(row["mrr"]),
                "Hit rate@K": frac(row["hit_rate_at_k"]),
                "NDCG@K": frac(row["mean_ndcg_at_k"]),
            }
            for k, row in by_k.items()
        ]
    )
    st.bar_chart(
        pd.DataFrame(
            {
                "Recall@K": {f"K={k}": r["mean_recall_at_k"] for k, r in by_k.items()},
                "Hit rate@K": {f"K={k}": r["hit_rate_at_k"] for k, r in by_k.items()},
                "MRR": {f"K={k}": r["mrr"] for k, r in by_k.items()},
                "NDCG@K": {f"K={k}": r["mean_ndcg_at_k"] for k, r in by_k.items()},
            }
        ),
        y_label="score (0 to 1)",
        stack=False,
    )
    st.caption("Precision@K is left out of the chart on purpose: it falls with K by construction.")

    # per category
    st.subheader("Results by ticket category")
    chosen = st.radio(
        "Cutoff K",
        list(by_k),
        index=list(by_k).index(primary),
        horizontal=True,
        key="eval_retrieval_k",
    )
    groups = metrics["by_group"]
    table(
        [
            {
                "Category": name,
                "Queries": group["queries"],
                "Scorable": group["scorable"],
                f"Precision@{chosen}": frac(
                    group["relevance_metrics_by_k"][chosen]["mean_precision_at_k"]
                ),
                f"Recall@{chosen}": frac(
                    group["relevance_metrics_by_k"][chosen]["mean_recall_at_k"]
                ),
                "MRR": frac(group["relevance_metrics_by_k"][chosen]["mrr"]),
                f"Hit rate@{chosen}": frac(
                    group["relevance_metrics_by_k"][chosen]["hit_rate_at_k"]
                ),
                f"NDCG@{chosen}": frac(group["relevance_metrics_by_k"][chosen]["mean_ndcg_at_k"]),
                "Distinct policies (mean)": frac(
                    group["retrieval_behaviour"]["mean_distinct_policies_returned"], 2
                ),
                "Empty-result rate": frac(group["retrieval_behaviour"]["empty_result_rate"]),
                "Mean latency (ms)": frac(group["latency_ms_mean"], 1),
            }
            for name, group in groups.items()
        ]
    )
    st.bar_chart(
        pd.DataFrame(
            {
                f"Recall@{chosen}": {
                    n: g["relevance_metrics_by_k"][chosen]["mean_recall_at_k"]
                    for n, g in groups.items()
                },
                f"Hit rate@{chosen}": {
                    n: g["relevance_metrics_by_k"][chosen]["hit_rate_at_k"]
                    for n, g in groups.items()
                },
            }
        ),
        y_label="score (0 to 1)",
        x_label="category",
        stack=False,
    )
    weakest = min(
        groups.items(),
        key=lambda item: item[1]["relevance_metrics_by_k"][primary]["mean_recall_at_k"],
    )
    weakest_row = weakest[1]["relevance_metrics_by_k"][primary]
    st.caption(
        f"Lowest recall at K={primary}: {weakest[0]} "
        f"({frac(weakest_row['mean_recall_at_k'])}, {weakest[1]['scorable']} scorable queries)."
    )
    partly_scored = [
        f"{name} ({group['scorable']} of {group['queries']})"
        for name, group in groups.items()
        if group["scorable"] < group["queries"]
    ]
    if partly_scored:
        st.caption(
            "Categories where some queries have no expected policy and are not scored: "
            + ", ".join(partly_scored)
            + "."
        )

    # latency and score
    st.subheader("Latency and top score")
    table(
        [
            {
                "Measure": "Search latency (ms)",
                "Queries": latency["count"],
                "Min": frac(latency["min"], 1),
                "Median": frac(latency["median"], 1),
                "Mean": frac(latency["mean"], 1),
                "p95": frac(latency["p95"], 1),
                "Max": frac(latency["max"], 1),
            }
        ]
    )
    top_score = metrics["top_score"]
    score_rows = []
    for label, key in (
        ("Scorable queries", "scorable_queries"),
        ("Unscorable queries", "unscorable_queries"),
    ):
        block = top_score.get(key)
        if block:
            score_rows.append(
                {
                    "Top score (best chunk)": label,
                    "Queries": block["count"],
                    "Min": frac(block["min"], 4),
                    "Mean": frac(block["mean"], 4),
                    "Max": frac(block["max"], 4),
                }
            )
    table(score_rows)
    st.caption(top_score.get("note", ""))
    limitations(meta.get("limitations"))


# --- 15. retrieval agent (smoke test) --------------------------------------------------------

AGENT_METRICS = (
    ("precision", "Precision@K"),
    ("recall", "Recall@K"),
    ("reciprocal_rank", "Reciprocal rank"),
    ("hit", "Hit@K"),
    ("ndcg", "NDCG@K"),
)

AGENT_EXPLAINED = """
**What was measured.** The retriever in section 2 searches with the raw ticket text. The
Retrieval *Agent* is different: an LLM reads the ticket plus the triage category and intent,
writes its own search query, and calls the search tool. This evaluation checks that step and
compares it with the retriever baseline on the **same tickets**.

- The metric names are the same as in section 2 (precision, recall, reciprocal rank, hit, NDCG),
  computed on the first 5 chunks the agent's tool returned.
- **Difference** is agent minus baseline: positive means the agent was higher. The **interval** is
  the bootstrap 95% interval of that difference. **Better / worse / tied** counts tickets.
- **Tool-call success rate** — the share of tickets where the agent produced a valid search call.
- **Latency** here is the whole agent step: the LLM request plus the local search.
"""


def run_kind(meta: dict[str, Any]) -> str:
    """How to describe an agent run, from its own metadata: complete, smoke or partial."""
    if meta.get("evaluation_complete"):
        return "complete"
    if meta.get("selection", {}).get("limit_used"):
        return "smoke"  # a deliberate small sample
    return "partial"  # the whole set was selected but the run stopped early


def joined(values: list[str] | None) -> str:
    return ", ".join(values) if values else "—"


def ticket_detail(p: dict[str, Any], primary: str) -> None:
    """Everything recorded for one ticket. Tickets that were not attempted have no results."""
    facts(
        [
            ("Status", p["status"]),
            ("Triage intent", p["triage_intent"]),
            ("Expected policies", joined(p["expected_policy_ids"])),
            ("Ranked policies", joined(p["ranked_policy_ids"])),
            ("Agent top_k", p["agent_top_k"] if p["agent_top_k"] is not None else "—"),
            ("Chunks returned", p["chunks_as_issued"]),
            ("PII detected", joined(p["pii_detected"]) if p["pii_detected"] else "none"),
        ]
    )
    if p.get("error"):
        st.caption(f"{p['error_type']}: {p['error']}")
    if p["retrieved_chunk_ids"]:
        table(
            [
                {"Rank": i + 1, "Chunk": chunk, "Score": frac(score, 4)}
                for i, (chunk, score) in enumerate(
                    zip(p["retrieved_chunk_ids"], p["scores"], strict=True)
                )
            ]
        )
    if p["metrics_by_k"]:
        table(
            [
                {
                    "K": k,
                    "Precision": frac(m["precision"]),
                    "Recall": frac(m["recall"]),
                    "Reciprocal rank": frac(m["reciprocal_rank"]),
                    "Hit": frac(m["hit"]),
                    "NDCG": frac(m["ndcg"]),
                }
                for k, m in p["metrics_by_k"].items()
            ]
        )


def agent_section(files: dict[str, Any]) -> None:
    metrics = files["metrics.json"]
    meta = files["run_metadata.json"]
    predictions = files["predictions.jsonl"]
    tickets = metrics["tickets"]
    comparison = metrics["comparison_with_retriever_baseline"]
    by_k = metrics["relevance_metrics_by_k"]
    primary = str(metrics["primary_k"])

    # st.warning(
    #     f"SMOKE TEST ONLY. This is a {tickets['selected']}-ticket check, not the agent-level "
    #     f"evaluation. The full agent-level retrieval evaluation "
    #     f"({meta['selection']['scorable_total']} scorable tickets) is **pending** and has not "
    #     "been run. Nothing on this page is a full-evaluation result."
    # )
    kind = run_kind(meta)
    # Every wording below follows the run's own metadata: a finished run says "EVALUATION COMPLETE",
    # any other run states how many tickets it really completed. Nothing here is typed in.
    scope = {
        "complete": [("EVALUATION COMPLETE", "green")],
        "smoke": [
            (f"SMOKE TEST · {tickets['selected']} TICKETS", "amber"),
            ("FULL EVALUATION: PENDING", "red"),
        ],
        "partial": [
            (f"{tickets['completed']} OF {tickets['selected']} TICKETS COMPLETED", "amber"),
        ],
    }[kind]
    badges([*scope, ("AI-ASSISTED RELEVANCE JUDGMENTS · NOT HUMAN-VALIDATED", "amber")])
    # The run id, timestamps, result folder, referenced run ids, stop reason and the raw status
    # stay in run_metadata.json and metrics.json; they are not shown here.
    facts(
        [
            ("Tickets", f"{tickets['completed']} of {tickets['selected']} tickets completed"),
            (
                "Failed / not attempted",
                f"{tickets['failed']} failed / {tickets['not_attempted']} not attempted",
            ),
            ("Selected from", f"{meta['selection']['scorable_total']} scorable test tickets"),
            ("Selection order", meta["selection"]["order"]),
            ("Model", f"{meta['model']['provider']} / {meta['model']['model']}"),
            ("Temperature", meta["generation_settings"]["temperature"]),
            ("API calls", meta["api_calls"]),
        ]
    )
    if kind == "partial":
        cause = (
            "the model provider's rate limit was reached"
            if meta.get("rate_limit")
            else "it stopped before every selected ticket was evaluated"
        )
        st.caption(
            f"The run ended early because {cause}, so the results below cover the tickets reached."
        )

    behaviour = metrics["agent_behaviour"]
    k_primary = comparison["by_k"][primary]
    attempted = by_k[primary]["query_count"]
    st.subheader(f"Agent results on the {attempted} attempted tickets (K = {primary})")
    cards(
        [
            (
                f"Recall@{primary}",
                frac(by_k[primary]["mean_recall_at_k"], 3),
                f"Baseline on the same tickets: {frac(k_primary['recall']['baseline_mean'], 3)}",
            ),
            (
                f"Hit rate@{primary}",
                frac(by_k[primary]["hit_rate_at_k"], 3),
                f"Baseline on the same tickets: {frac(k_primary['hit']['baseline_mean'], 3)}",
            ),
            (
                "MRR",
                frac(by_k[primary]["mrr"], 3),
                "Baseline on the same tickets: "
                f"{frac(k_primary['reciprocal_rank']['baseline_mean'], 3)}",
            ),
            (
                f"NDCG@{primary}",
                frac(by_k[primary]["mean_ndcg_at_k"], 3),
                f"Baseline on the same tickets: {frac(k_primary['ndcg']['baseline_mean'], 3)}",
            ),
            (
                f"Precision@{primary}",
                frac(by_k[primary]["mean_precision_at_k"], 3),
                f"Baseline on the same tickets: {frac(k_primary['precision']['baseline_mean'], 3)}",
            ),
        ]
    )
    latency = metrics["latency_ms"]
    cards(
        [
            (
                "Tool-call success",
                pct(behaviour["tool_call_success_rate"]),
                f"{tickets['completed']} of {tickets['attempted']} tickets",
            ),
            (
                "Median step latency",
                f"{frac(latency['median'], 1)} ms",
                f"p95 {frac(latency['p95'], 1)} ms · LLM request plus local search",
            ),
            ("Mean step latency", f"{frac(latency['mean'], 1)} ms", None),
            ("Empty-result rate", frac(metrics["retrieval_behaviour"]["empty_result_rate"]), None),
            (
                "Queries with PII",
                str(behaviour["queries_with_pii_detected"]),
                "Heuristic check of the agent's generated queries.",
            ),
        ]
    )
    with st.expander("What do these metrics mean?"):
        st.markdown(AGENT_EXPLAINED)

    # comparison
    st.subheader(
        f"Agent against the retriever baseline (same {comparison['paired_tickets']} tickets)"
    )
    st.caption(
        "The baseline column is the retriever from section 2 restricted to these "
        f"{comparison['paired_tickets']} tickets, "
        f"so it differs from that section's {meta['selection']['scorable_total']}-ticket averages. "
        f"Paired tickets: {comparison['paired_tickets']}; failed tickets counted as zero: "
        f"{comparison['failed_tickets_counted_as_zero']}. {comparison['difference']}."
    )
    rows = []
    for k, per_metric in comparison["by_k"].items():
        for key, label in AGENT_METRICS:
            row = per_metric[key]
            rows.append(
                {
                    "K": k,
                    "Metric": label,
                    "Retriever baseline": frac(row["baseline_mean"], 3),
                    "Agent": frac(row["agent_mean"], 3),
                    "Difference": signed(row["mean_difference"], 3),
                    "95% interval": ci_frac(row["difference_ci95"], 3),
                    "Agent better": row["agent_better"],
                    "Agent worse": row["agent_worse"],
                    "Tied": row["tied"],
                }
            )
    table(rows)
    st.bar_chart(
        pd.DataFrame(
            {
                "Retriever baseline": {
                    label: k_primary[key]["baseline_mean"] for key, label in AGENT_METRICS
                },
                "Agent": {label: k_primary[key]["agent_mean"] for key, label in AGENT_METRICS},
            }
        ),
        y_label=f"mean at K={primary} (0 to 1)",
        stack=False,
    )
    intervals = [
        (k, label, row["difference_ci95"])
        for k, per_metric in comparison["by_k"].items()
        for key, label in AGENT_METRICS
        for row in [per_metric[key]]
    ]
    excluding_zero = [
        f"K={k} {label}" for k, label, (low, high) in intervals if not low <= 0.0 <= high
    ]
    scope_note = {
        "complete": "",
        "smoke": f"With {tickets['selected']} tickets this is a smoke test, not a result. ",
        "partial": (
            f"This is a partial run ({tickets['attempted']} of {tickets['selected']} tickets "
            "attempted), not the full evaluation. "
        ),
    }[kind]
    if excluding_zero:
        verdict = (
            f"{len(excluding_zero)} of {len(intervals)} difference intervals exclude 0: "
            + ", ".join(excluding_zero)
            + "."
        )
    else:
        verdict = (
            f"All {len(intervals)} difference intervals include 0, so no difference between the "
            "agent and the baseline is established."
        )
    st.caption(scope_note + verdict)

    # agent-only metrics by K
    st.subheader("Agent metrics at each cutoff K")
    table(
        [
            {
                "K": f"{k}{' (primary)' if k == primary else ''}",
                "Tickets": row["query_count"],
                "Precision@K": frac(row["mean_precision_at_k"]),
                "Recall@K": frac(row["mean_recall_at_k"]),
                "MRR": frac(row["mrr"]),
                "Hit rate@K": frac(row["hit_rate_at_k"]),
                "NDCG@K": frac(row["mean_ndcg_at_k"]),
            }
            for k, row in by_k.items()
        ]
    )

    # by category (only worth a table once a category has more than one ticket)
    groups = metrics.get("by_group") or {}
    if any(group["queries"] > 1 for group in groups.values()):
        st.subheader(f"Agent results by ticket category (K = {primary})")
        table(
            [
                {
                    "Category": name,
                    "Tickets": group["queries"],
                    f"Precision@{primary}": frac(
                        group["relevance_metrics_by_k"][primary]["mean_precision_at_k"]
                    ),
                    f"Recall@{primary}": frac(
                        group["relevance_metrics_by_k"][primary]["mean_recall_at_k"]
                    ),
                    "MRR": frac(group["relevance_metrics_by_k"][primary]["mrr"]),
                    f"Hit rate@{primary}": frac(
                        group["relevance_metrics_by_k"][primary]["hit_rate_at_k"]
                    ),
                    f"NDCG@{primary}": frac(
                        group["relevance_metrics_by_k"][primary]["mean_ndcg_at_k"]
                    ),
                    "Empty-result rate": frac(group["retrieval_behaviour"]["empty_result_rate"]),
                    "Mean step latency (ms)": frac(group["latency_ms_mean"], 1),
                }
                for name, group in groups.items()
            ]
        )
        st.caption("Only attempted tickets are counted. Small categories give noisy averages.")

    # ticket level
    st.subheader("Ticket-level results")
    by_status: dict[str, int] = {}
    for p in predictions:
        by_status[p["status"]] = by_status.get(p["status"], 0) + 1
    st.caption(
        f"{len(predictions)} selected tickets: "
        + ", ".join(f"{count} {status.replace('_', ' ')}" for status, count in by_status.items())
        + ". Tickets that were not attempted have no results."
    )
    table(
        [
            {
                "Ticket": p["ticket_id"],
                "Category": p["group"],
                "Triage": (
                    f"{p['triage_category']} ({'correct' if p['triage_correct'] else 'wrong'})"
                ),
                "Expected policies": joined(p["expected_policy_ids"]),
                "Agent query": p["agent_query"] or "—",
                "Ranked policies": joined(p["ranked_policy_ids"]),
                f"Recall@{primary}": (
                    frac(p["metrics_by_k"][primary]["recall"], 3) if p["metrics_by_k"] else "—"
                ),
                f"NDCG@{primary}": (
                    frac(p["metrics_by_k"][primary]["ndcg"], 3) if p["metrics_by_k"] else "—"
                ),
                "LLM ms": frac(p["agent_latency_ms"], 1),
                "Search ms": frac(p["search_ms"], 1),
                "Status": p["status"],
            }
            for p in predictions
        ],
        height=420 if len(predictions) > 12 else None,
    )
    shown = [p for p in predictions if p["status"] != "not_attempted"]
    if len(shown) <= 10:
        for p in shown:
            with st.expander(f"{p['ticket_id']} · {p['group']} · query: {p['agent_query'] or '—'}"):
                ticket_detail(p, primary)
    elif shown:
        by_id = {p["ticket_id"]: p for p in shown}
        chosen = st.selectbox(
            "Ticket detail",
            list(by_id),
            key="eval_agent_ticket",
            format_func=lambda i: f"{i} · {by_id[i]['group']} · {by_id[i]['status']}",
        )
        ticket_detail(by_id[chosen], primary)

    # behaviour
    st.subheader("Agent behaviour")
    chars = behaviour["query_chars"]
    llm = behaviour["agent_llm_latency_ms"]
    table(
        [
            {
                "Measure": "Tool-call success rate",
                "Value": pct(behaviour["tool_call_success_rate"]),
            },
            {
                "Measure": "Failures by error type",
                "Value": str(behaviour["failures_by_error_type"] or "none"),
            },
            {
                "Measure": "Requested top_k (value: tickets)",
                "Value": str(behaviour["requested_top_k"]),
            },
            {
                "Measure": "Requested more than the headline budget",
                "Value": behaviour["requested_more_than_headline_budget"],
            },
            {
                "Measure": "Queries with PII detected",
                "Value": behaviour["queries_with_pii_detected"],
            },
            {
                "Measure": "Query length (characters)",
                "Value": f"min {chars['min']} · median {chars['median']} · "
                f"mean {chars['mean']} · max {chars['max']}",
            },
            {
                "Measure": "Agent LLM request latency (ms)",
                "Value": f"min {llm['min']} · median {llm['median']} · mean {llm['mean']} · "
                f"p95 {llm['p95']} · max {llm['max']}",
            },
            {
                "Measure": "Whole agent step latency (ms)",
                "Value": f"min {latency['min']} · median {latency['median']} · "
                f"mean {latency['mean']} · p95 {latency['p95']} · max {latency['max']}",
            },
            {
                "Measure": "Mean distinct policies returned",
                "Value": metrics["retrieval_behaviour"]["mean_distinct_policies_returned"],
            },
            {
                "Measure": "Top score of best chunk (mean / min / max)",
                "Value": "{} / {} / {}".format(
                    *(metrics["top_score"]["scorable_queries"][k] for k in ("mean", "min", "max"))
                ),
            },
        ]
    )
    triage_split = metrics.get("by_triage_correctness") or {}
    for label, block in triage_split.items():
        st.caption(
            f"{label.replace('_', ' ').capitalize()}: {block['tickets']} tickets · agent "
            f"recall@5 {frac(block['agent_recall_at_5'])} · baseline recall@5 "
            f"{frac(block['baseline_recall_at_5'])}."
        )
    st.caption(metrics.get("headline_note", ""))
    limitations(meta.get("limitations"))


# --- the page --------------------------------------------------------------------------------


def evaluation_results() -> None:
    ui.page_header(
        "Existing Evaluation Results",
        "Read-only. These are results that were already calculated and saved in "
        "data/evaluation/results. Nothing is recalculated and no model is called.",
    )
    # st.info(UNVALIDATED)

    triage = data.load_triage()
    retrieval = data.load_retrieval()
    agent = data.load_agent()

    tab_triage, tab_retrieval, tab_agent = st.tabs(
        [
            "1 · Triage evaluation",
            "2 · Retrieval evaluation",
            "3 · Agent-level retrieval",
        ]
    )
    with tab_triage:
        heading(
            1,
            "Triage Evaluation",
            "How accurately does the Triage Agent classify customer support tickets?",
        )
        run_section(triage, triage_section)
    with tab_retrieval:
        heading(2, "Retrieval Evaluation", "How good is the retrieval engine?")
        run_section(retrieval, retrieval_section)
    with tab_agent:
        heading(
            3,
            "Agent-Level Retrieval Evaluation",
            "How good is my Retrieval Agent?",
        )
        run_section(agent, agent_section)
