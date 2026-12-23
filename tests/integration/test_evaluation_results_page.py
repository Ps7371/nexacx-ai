"""The read-only "Evaluation Results" dashboard page (triage, retrieval, agent-level sections).

The page shows results that were already calculated. These tests check that every displayed value
equals the value in the saved result files, that each run is described by its own metadata (a
partial run states its true completion count and is never shown as finished), that run ids,
timestamps and result folders stay out of the display, that missing or damaged files are reported
instead of crashing, and that rendering reads files only: no file is written and no network
connection is opened.
"""

from __future__ import annotations

import json
import re
import shutil
import socket
import sys
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

REPO = Path(__file__).resolve().parents[2]
FRONTEND = REPO / "frontend"
sys.path.insert(0, str(FRONTEND))

from support_ui import client as client_module  # noqa: E402
from support_ui import eval_data, pages  # noqa: E402
from support_ui.client import ApiClient  # noqa: E402
from support_ui.eval_page import LINEAGE_RUN_IDS  # noqa: E402

APP = FRONTEND / "streamlit_app.py"
RESULTS = REPO / "data" / "evaluation" / "results"
TRIAGE = RESULTS / eval_data.TRIAGE_RUN
RETRIEVAL = RESULTS / eval_data.RETRIEVAL_RUN
AGENT = RESULTS / eval_data.AGENT_RUN

needs_results = pytest.mark.skipif(
    not (TRIAGE.is_dir() and RETRIEVAL.is_dir() and AGENT.is_dir()),
    reason="the saved evaluation results are not present",
)

PAGE_SCRIPT = (
    "import sys\n"
    f"sys.path.insert(0, {str(FRONTEND)!r})\n"
    "from support_ui import eval_page\n"
    "eval_page.evaluation_results()\n"
)
SECTION_SCRIPT = (
    "import sys\n"
    f"sys.path.insert(0, {str(FRONTEND)!r})\n"
    "from support_ui import eval_data, eval_page\n"
    "eval_page.run_section(eval_data.{loader}(), eval_page.{renderer})\n"
)


def source(folder: Path, name: str) -> Any:
    return json.loads((folder / name).read_text(encoding="utf-8"))


def render(script: str) -> AppTest:
    app = AppTest.from_string(script, default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    return app


def section(loader: str, renderer: str) -> AppTest:
    return render(SECTION_SCRIPT.format(loader=loader, renderer=renderer))


def metrics(app: AppTest) -> dict[str, str]:
    return {m.label: str(m.value) for m in app.metric}


def frames(app: AppTest) -> list[pd.DataFrame]:
    return [d.value for d in app.dataframe]


def frame_with(app: AppTest, column: str) -> pd.DataFrame:
    for candidate in frames(app):
        if column in candidate.columns:
            return candidate
    raise AssertionError(f"no table has a column {column!r}")


def body(app: AppTest) -> str:
    parts: list[str] = []
    for kind in ("markdown", "caption", "warning", "error", "info", "header", "subheader"):
        parts.extend(str(e.value) for e in getattr(app, kind))
    for frame in frames(app):
        parts.append(frame.to_csv(index=False))
    return "\n".join(parts)


def pct(value: float) -> str:
    return f"{value:.1%}"


# --- 13. triage ------------------------------------------------------------------------------


@needs_results
def test_triage_headline_values_equal_the_saved_report() -> None:
    saved = source(TRIAGE, "metrics_report.json")
    meta = source(TRIAGE, "run_metadata.json")
    app = section("load_triage", "triage_section")
    shown = metrics(app)
    head = saved["headline_end_to_end"]

    assert shown["Strict accuracy"] == pct(head["accuracy"]) == "90.5%"
    assert shown["Macro precision"] == pct(head["macro_precision"]) == "91.5%"
    assert shown["Macro recall"] == pct(head["macro_recall"]) == "92.4%"
    assert shown["Macro F1"] == pct(head["macro_f1"]) == "91.7%"
    assert shown["Lenient accuracy"] == pct(head["lenient_accuracy"]) == "95.0%"
    text = body(app)
    assert meta["run_id"] == "20261222T133612Z-ebf846ea"  # still stored, just not displayed
    assert meta["run_id"] not in text
    assert "181 of 200 tickets correct" in text
    assert ci_text(head["ci95"]) in text and ci_text(head["macro_f1_bootstrap_ci95"]) in text
    assert "EVALUATION COMPLETE" in text
    assert "200 of 200 tickets completed" in text
    assert "0 failed / 0 not attempted" in text
    # the provenance note is kept, without its list of run ids
    assert "produced across 4 execution sessions with the same checked configuration" in text
    assert "carried over unchanged and not re-requested" in text
    for older_run in meta["lineage"]["resume_run_ids"] + [meta["lineage"]["original_run_id"]]:
        assert older_run not in text


def ci_text(interval: list[float]) -> str:
    return f"{pct(interval[0])} to {pct(interval[1])}"


@needs_results
def test_triage_per_class_slice_review_unknown_and_confidence_tables_match() -> None:
    saved = source(TRIAGE, "metrics_report.json")
    app = section("load_triage", "triage_section")

    per_class = frame_with(app, "Support").set_index("Category")
    for name, row in saved["per_class_end_to_end"].items():
        shown = per_class.loc[name]
        assert shown["Precision"] == pct(row["precision"])
        assert shown["Recall"] == pct(row["recall"])
        assert shown["F1"] == pct(row["f1"])
        assert (shown["Support"], shown["Predicted"], shown["Correct"]) == (
            row["support"],
            row["predicted"],
            row["true_positives"],
        )
    assert len(per_class) == len(saved["per_class_end_to_end"]) == 11

    slices = frame_with(app, "Slice").set_index("Slice")
    for name, row in saved["by_slice"].items():
        assert slices.loc[name, "Tickets"] == row["n"]
        assert slices.loc[name, "Correct"] == row["correct"]
        assert slices.loc[name, "Accuracy"] == pct(row["accuracy"])
        assert slices.loc[name, "95% interval"] == ci_text(row["ci95"])

    review = next(f for f in frames(app) if "Measure" in f and "True positive" in set(f["Measure"]))
    flag = saved["review_flag"]
    values = dict(zip(review["Measure"], review["Value"].astype(str), strict=True))
    assert values["Precision"] == pct(flag["precision"])
    assert values["Recall"] == pct(flag["recall"])
    assert values["F1"] == pct(flag["f1"])
    assert values["True positive"] == str(flag["confusion"]["true_positive"])
    assert values["True negative"] == str(flag["confusion"]["true_negative"])

    text = body(app)
    unknown = saved["unknown_handling"]
    assert f"{pct(unknown['false_unknown_rate'])} (6/171)" in text
    confidence = saved["confidence"]
    shown = metrics(app)
    assert shown["Expected calibration error"] == f"{confidence['expected_calibration_error']:.4f}"
    assert f"Brier score {confidence['brier_score']:.4f}" in text
    assert shown["Mean when wrong"] == f"{confidence['mean_when_wrong']:.3f}"

    coverage = frame_with(app, "Coverage of all tickets")
    for shown_row, row in zip(
        coverage.to_dict("records"),
        saved["accuracy_vs_coverage"]["by_confidence_threshold"],
        strict=True,
    ):
        assert shown_row["Tickets answered"] == row["answered"]
        assert shown_row["Accuracy of answered"] == pct(row["accuracy_of_answered"])

    latency = frame_with(app, "p95").set_index("Tickets")
    assert (
        latency.loc["Completed", "Median"]
        == f"{saved['latency_seconds']['completed']['median']:.4f}"
    )


@needs_results
def test_the_triage_confusion_matrix_shows_exactly_the_saved_counts() -> None:
    saved = source(TRIAGE, "metrics_report.json")["confusion_matrix_end_to_end"]
    app = section("load_triage", "triage_section")
    html = next(str(m.value) for m in app.markdown if "reference ↓ / predicted" in str(m.value))

    rows = re.findall(r"<tr><td[^>]*>(.*?)</td>(.*?)</tr>", html)
    assert len(rows) == len(saved["matrix"]) == 11
    for label, cells in rows:
        counts = [int(c) for c in re.findall(r">(\d+)</td>", cells)]
        gold = label.replace(" ", "_")
        assert counts == [saved["matrix"][gold][c] for c in saved["columns"]], gold
    assert sum(sum(row.values()) for row in saved["matrix"].values()) == 200


@needs_results
def test_triage_shows_the_recorded_limitations_and_lineage() -> None:
    meta = source(TRIAGE, "run_metadata.json")
    text = body(section("load_triage", "triage_section"))
    for limitation in meta["limitations"]:
        assert limitation in text
    # the disclosure is shown with only its parenthetical list of run ids left out
    shown = LINEAGE_RUN_IDS.sub("", meta["lineage"]["disclosure"])
    assert shown != meta["lineage"]["disclosure"]
    assert shown in text


# --- 14. retrieval engine --------------------------------------------------------------------


@needs_results
def test_retrieval_headline_latency_and_cutoff_values_equal_the_saved_metrics() -> None:
    saved = source(RETRIEVAL, "metrics.json")
    app = section("load_retrieval", "retrieval_section")
    shown = metrics(app)
    k5 = saved["relevance_metrics_by_k"]["5"]

    assert shown["Recall@5"] == f"{k5['mean_recall_at_k']:.3f}" == "0.946"
    assert shown["Hit rate@5"] == f"{k5['hit_rate_at_k']:.3f}" == "0.977"
    assert shown["MRR"] == f"{k5['mrr']:.3f}" == "0.903"
    assert shown["NDCG@5"] == f"{k5['mean_ndcg_at_k']:.3f}" == "0.897"
    assert shown["Precision@5"] == f"{k5['mean_precision_at_k']:.3f}" == "0.216"
    assert shown["Median latency"] == f"{saved['latency_ms']['median']:.1f} ms"
    assert shown["Mean latency"] == f"{saved['latency_ms']['mean']:.1f} ms"
    assert shown["Empty-result rate"] == "0.000"
    assert shown["Distinct policies (mean)"] == "3.33"

    by_k = frame_with(app, "Queries scored").set_index("K")
    assert len(by_k) == 3
    for k, row in saved["relevance_metrics_by_k"].items():
        label = f"{k} (primary)" if k == "5" else k
        assert by_k.loc[label, "Queries scored"] == 176
        assert by_k.loc[label, "Precision@K"] == f"{row['mean_precision_at_k']:.3f}"
        assert by_k.loc[label, "Recall@K"] == f"{row['mean_recall_at_k']:.3f}"
        assert by_k.loc[label, "NDCG@K"] == f"{row['mean_ndcg_at_k']:.3f}"

    text = body(app)
    assert saved["run_id"] not in text  # stored in the file, not displayed
    assert "200 of 200" in text and "176" in text
    assert "FULL RUN" in text and "NO API CALLS" in text


@needs_results
def test_retrieval_category_table_follows_the_selected_cutoff() -> None:
    saved = source(RETRIEVAL, "metrics.json")
    app = section("load_retrieval", "retrieval_section")

    for k in ("5", "1", "3"):
        if k != "5":
            app.radio(key="eval_retrieval_k").set_value(k).run()
            assert not app.exception
        table = frame_with(app, f"Recall@{k}").set_index("Category")
        assert len(table) == len(saved["by_group"]) == 11
        for name, group in saved["by_group"].items():
            row = group["relevance_metrics_by_k"][k]
            assert table.loc[name, "Queries"] == group["queries"]
            assert table.loc[name, "Scorable"] == group["scorable"]
            assert table.loc[name, f"Recall@{k}"] == f"{row['mean_recall_at_k']:.3f}"
            assert table.loc[name, f"NDCG@{k}"] == f"{row['mean_ndcg_at_k']:.3f}"
            assert table.loc[name, "Mean latency (ms)"] == f"{group['latency_ms_mean']:.1f}"
    assert table.loc["UNKNOWN", "Scorable"] == 5 and table.loc["UNKNOWN", "Queries"] == 29


@needs_results
def test_retrieval_shows_latency_score_statistics_and_the_documented_limitations() -> None:
    saved = source(RETRIEVAL, "metrics.json")
    meta = source(RETRIEVAL, "run_metadata.json")
    app = section("load_retrieval", "retrieval_section")

    latency = frame_with(app, "p95").iloc[0]
    for key, column in (
        ("min", "Min"),
        ("median", "Median"),
        ("mean", "Mean"),
        ("p95", "p95"),
        ("max", "Max"),
    ):
        assert latency[column] == f"{saved['latency_ms'][key]:.1f}"
    scores = frame_with(app, "Top score (best chunk)").set_index("Top score (best chunk)")
    assert (
        scores.loc["Scorable queries", "Mean"]
        == f"{saved['top_score']['scorable_queries']['mean']:.4f}"
    )
    assert scores.loc["Unscorable queries", "Queries"] == 24

    text = body(app)
    for limitation in meta["limitations"]:
        assert limitation in text
    assert "not independently human-validated" in text
    assert meta["retrieval_config"]["embedding_model"] in text


# --- 15. retrieval agent ---------------------------------------------------------------------

EARLIER_SMOKE = RESULTS / "retrieval_agent_eval_20261222T141939Z-dd1fcaa0"
AGENT_METRIC_NAMES = {
    "precision": "Precision@K",
    "recall": "Recall@K",
    "reciprocal_rank": "Reciprocal rank",
    "hit": "Hit@K",
    "ndcg": "NDCG@K",
}


def agent_section_for(folder: Path) -> AppTest:
    """Section 15 rendered from one named run folder."""
    return render(
        "import sys\n"
        f"sys.path.insert(0, {str(FRONTEND)!r})\n"
        "from support_ui import eval_data, eval_page\n"
        f"artifacts = eval_data.load({folder.name!r}, eval_data.AGENT_FILES)\n"
        "eval_page.run_section(artifacts, eval_page.agent_section)\n"
    )


def saved_predictions(folder: Path) -> list[dict[str, Any]]:
    lines = (folder / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def assert_comparison_table_matches(app: AppTest, saved: dict[str, Any]) -> None:
    rows = frame_with(app, "Retriever baseline").to_dict("records")
    expected = [
        (k, AGENT_METRIC_NAMES[key], row)
        for k, per_metric in saved["comparison_with_retriever_baseline"]["by_k"].items()
        for key, row in per_metric.items()
    ]
    assert len(rows) == len(expected) == 15  # 3 cutoffs x 5 metrics
    for shown_row, (k, label, row) in zip(rows, expected, strict=True):
        assert (str(shown_row["K"]), shown_row["Metric"]) == (k, label)
        assert shown_row["Retriever baseline"] == f"{row['baseline_mean']:.3f}"
        assert shown_row["Agent"] == f"{row['agent_mean']:.3f}"
        assert shown_row["Difference"] == f"{row['mean_difference']:+.3f}"
        assert shown_row["95% interval"] == (
            f"{row['difference_ci95'][0]:+.3f} to {row['difference_ci95'][1]:+.3f}"
        )
        assert (shown_row["Agent better"], shown_row["Agent worse"], shown_row["Tied"]) == (
            row["agent_better"],
            row["agent_worse"],
            row["tied"],
        )


@needs_results
def test_section_15_reads_the_latest_run_folder() -> None:
    assert eval_data.AGENT_RUN == "retrieval_agent_eval_20261223T124249Z-c0c04418"
    saved = source(AGENT, "metrics.json")
    assert saved["run_id"] == "20261223T124249Z-c0c04418"
    # the metrics shown come from this folder (see the value tests); the id itself is not shown
    assert saved["run_id"] not in body(section("load_agent", "agent_section"))


@needs_results
def test_section_15_shows_the_true_completion_count_for_the_latest_run() -> None:
    """The saved run stopped at 83 of 176 tickets: the page says so and never claims more."""
    meta = source(AGENT, "run_metadata.json")
    saved = source(AGENT, "metrics.json")
    assert meta["evaluation_status"] == "rate_limited"  # the stored status is unchanged
    assert meta["evaluation_complete"] is False
    assert saved["tickets"]["completed"] == 83 and saved["tickets"]["selected"] == 176
    app = section("load_agent", "agent_section")
    text = body(app)

    assert "83 OF 176 TICKETS COMPLETED" in text
    assert "83 of 176 tickets completed" in text
    assert "1 failed / 92 not attempted" in text
    assert "The run ended early because the model provider's rate limit was reached" in text
    assert "This is a partial run (84 of 176 tickets attempted)" in text
    assert "All 15 difference intervals include 0" in text
    assert "AI-ASSISTED RELEVANCE JUDGMENTS · NOT HUMAN-VALIDATED" in text
    # no technical status clutter ...
    for clutter in (
        "PARTIAL RUN",
        "FULL EVALUATION",
        "STATUS:",
        "rate_limited",
        "evaluation_complete",
        "HTTP 429",
        "retry-after",
        "remaining requests",
        "Stop reason",
    ):
        assert clutter not in text, clutter
    # ... and the run is never presented as finished, as a smoke test, or with invented counts
    assert "EVALUATION COMPLETE" not in text and "SMOKE TEST" not in text
    assert "176 of 176" not in text and "0 failed / 0 not attempted" not in text
    assert "FULL RUN" not in text


@needs_results
def test_section_15_values_equal_the_saved_latest_run() -> None:
    saved = source(AGENT, "metrics.json")
    app = section("load_agent", "agent_section")
    shown = metrics(app)
    k5 = saved["relevance_metrics_by_k"]["5"]

    assert shown["Recall@5"] == f"{k5['mean_recall_at_k']:.3f}" == "0.911"
    assert shown["Hit rate@5"] == f"{k5['hit_rate_at_k']:.3f}" == "0.952"
    assert shown["MRR"] == f"{k5['mrr']:.3f}" == "0.885"
    assert shown["NDCG@5"] == f"{k5['mean_ndcg_at_k']:.3f}" == "0.867"
    assert shown["Precision@5"] == f"{k5['mean_precision_at_k']:.3f}" == "0.212"
    assert shown["Tool-call success"] == "98.8%"
    assert shown["Median step latency"] == f"{saved['latency_ms']['median']:.1f} ms"
    assert shown["Mean step latency"] == f"{saved['latency_ms']['mean']:.1f} ms"
    assert shown["Empty-result rate"] == f"{saved['retrieval_behaviour']['empty_result_rate']:.3f}"
    assert shown["Queries with PII"] == "0"

    assert_comparison_table_matches(app, saved)
    k1_recall = frame_with(app, "Retriever baseline").iloc[1]  # K=1, Recall@K
    assert (k1_recall["Retriever baseline"], k1_recall["Agent"]) == ("0.732", "0.738")
    assert (k1_recall["Difference"], k1_recall["95% interval"]) == ("+0.006", "-0.077 to +0.083")
    assert (k1_recall["Agent better"], k1_recall["Agent worse"], k1_recall["Tied"]) == (7, 6, 71)

    by_k = next(f for f in frames(app) if {"K", "Tickets", "Recall@K"} <= set(f.columns))
    by_k = by_k.set_index("K")
    for k, row in saved["relevance_metrics_by_k"].items():
        label = f"{k} (primary)" if k == str(saved["primary_k"]) else k
        assert by_k.loc[label, "Tickets"] == row["query_count"] == 84
        assert by_k.loc[label, "Recall@K"] == f"{row['mean_recall_at_k']:.3f}"
        assert by_k.loc[label, "NDCG@K"] == f"{row['mean_ndcg_at_k']:.3f}"

    categories = frame_with(app, "Mean step latency (ms)").set_index("Category")
    assert set(categories.index) == set(saved["by_group"])
    for name, group in saved["by_group"].items():
        k5_group = group["relevance_metrics_by_k"]["5"]
        assert categories.loc[name, "Tickets"] == group["queries"]
        assert categories.loc[name, "Recall@5"] == f"{k5_group['mean_recall_at_k']:.3f}"
        assert categories.loc[name, "Mean step latency (ms)"] == f"{group['latency_ms_mean']:.1f}"
    assert categories["Tickets"].sum() == 84

    text = body(app)
    split = saved["by_triage_correctness"]
    assert f"Triage correct: {split['triage_correct']['tickets']} tickets" in text
    assert f"Triage wrong: {split['triage_wrong']['tickets']} tickets" in text
    assert "{'ModelError': 1}" in text


@needs_results
def test_section_15_ticket_table_lists_every_selected_ticket_including_the_unfinished() -> None:
    saved = saved_predictions(AGENT)
    app = section("load_agent", "agent_section")
    tickets = frame_with(app, "Ranked policies").set_index("Ticket")

    assert len(tickets) == len(saved) == 176
    assert tickets["Status"].value_counts().to_dict() == {
        "not_attempted": 92,
        "completed": 83,
        "failed": 1,
    }
    assert "176 selected tickets: 83 completed, 1 failed, 92 not attempted" in body(app)
    for prediction in saved:
        row = tickets.loc[prediction["ticket_id"]]
        assert row["Status"] == prediction["status"]
        assert row["Expected policies"] == ", ".join(prediction["expected_policy_ids"])
        if prediction["status"] == "completed":
            assert row["Agent query"] == prediction["agent_query"]
            assert row["Ranked policies"] == ", ".join(prediction["ranked_policy_ids"])
            assert row["Recall@5"] == f"{prediction['metrics_by_k']['5']['recall']:.3f}"
            assert row["LLM ms"] == f"{prediction['agent_latency_ms']:.1f}"
        elif prediction["status"] == "not_attempted":
            assert (row["Agent query"], row["Recall@5"], row["LLM ms"]) == ("—", "—", "—")


@needs_results
def test_section_15_ticket_detail_picker_shows_a_failed_and_a_completed_ticket() -> None:
    saved = {p["ticket_id"]: p for p in saved_predictions(AGENT)}
    app = section("load_agent", "agent_section")
    picker = app.selectbox(key="eval_agent_ticket")
    attempted = [i for i, p in saved.items() if p["status"] != "not_attempted"]
    assert len(picker.options) == len(attempted) == 84  # not-attempted tickets have no detail

    failed = next(i for i, p in saved.items() if p["status"] == "failed")
    picker.set_value(next(o for o in picker.options if o.startswith(failed))).run()
    assert not app.exception
    assert "ModelError: The LLM request failed (RateLimitError, HTTP 429)." in body(app)

    done = next(i for i, p in saved.items() if p["status"] == "completed")
    app.selectbox(key="eval_agent_ticket").set_value(
        next(o for o in app.selectbox(key="eval_agent_ticket").options if o.startswith(done))
    ).run()
    assert not app.exception
    chunk_table = frame_with(app, "Chunk")
    assert list(chunk_table["Chunk"]) == saved[done]["retrieved_chunk_ids"]


@needs_results
@pytest.mark.skipif(not EARLIER_SMOKE.is_dir(), reason="the earlier smoke test is not present")
def test_the_earlier_five_ticket_run_is_still_described_as_a_smoke_test() -> None:
    saved = source(EARLIER_SMOKE, "metrics.json")
    app = agent_section_for(EARLIER_SMOKE)
    text = body(app)
    shown = metrics(app)

    assert saved["run_id"] == "20261222T141939Z-dd1fcaa0" and saved["run_id"] not in text
    assert "SMOKE TEST · 5 TICKETS" in text and "FULL EVALUATION: PENDING" in text
    assert "With 5 tickets this is a smoke test, not a result." in text
    assert "TICKETS COMPLETED" not in text and "EVALUATION COMPLETE" not in text
    assert shown["Recall@5"] == "0.800" and shown["NDCG@5"] == "0.845"
    assert shown["Tool-call success"] == "100.0%"
    assert_comparison_table_matches(app, saved)

    expected = {p["ticket_id"] for p in saved_predictions(EARLIER_SMOKE)}
    assert len(expected) == 5 and set(re.findall(r"EV-T-\d{4}", text)) == expected
    labels = [e.label[:9] for e in app.expander if e.label.startswith("EV-T-")]
    assert labels == [p["ticket_id"] for p in saved_predictions(EARLIER_SMOKE)]
    # one ticket per category: no per-category table, and no picker (the five are expanders)
    assert not any(s.value.startswith("Agent results by ticket category") for s in app.subheader)
    assert not app.selectbox


# --- what the page shows and what it keeps out of sight ----------------------------------------


@needs_results
def test_no_section_shows_run_ids_timestamps_or_result_folders() -> None:
    """These stay in the stored JSON files; the dashboard does not display them."""
    t_meta = source(TRIAGE, "run_metadata.json")
    r_metrics, r_meta = source(RETRIEVAL, "metrics.json"), source(RETRIEVAL, "run_metadata.json")
    a_metrics, a_meta = source(AGENT, "metrics.json"), source(AGENT, "run_metadata.json")
    hidden = {
        "triage run id": t_meta["run_id"],
        "triage finished": t_meta["finished_at_utc"],
        "retrieval run id": r_metrics["run_id"],
        "retrieval created": r_meta["created_at_utc"],
        "agent run id": a_metrics["run_id"],
        "agent started": a_meta["started_at_utc"],
        "agent finished": a_meta["finished_at_utc"],
        "triage run id used by the agent run": a_meta["triage_run"]["run_id"],
        "baseline run id used by the agent run": a_metrics["comparison_with_retriever_baseline"][
            "baseline_run_id"
        ],
        "triage folder": eval_data.TRIAGE_RUN,
        "retrieval folder": eval_data.RETRIEVAL_RUN,
        "agent folder": eval_data.AGENT_RUN,
    }
    assert all(hidden.values())  # every one of them is still stored in the saved files

    text = body(render(PAGE_SCRIPT))
    for name, value in hidden.items():
        assert str(value) not in text, name
    for label in (
        "Run ID",
        "Result folder",
        "Started / finished (UTC)",
        "Finished (UTC)",
        "Created (UTC)",
        "Triage input from run",
        "Compared with retriever run",
    ):
        assert label not in text, label


@needs_results
def test_the_details_that_matter_are_still_shown() -> None:
    t_meta = source(TRIAGE, "run_metadata.json")
    r_meta = source(RETRIEVAL, "run_metadata.json")
    a_meta = source(AGENT, "run_metadata.json")
    config, index = r_meta["retrieval_config"], r_meta["index"]

    text = body(render(PAGE_SCRIPT))
    expected = [
        # triage: coverage, model, temperature, dataset
        "200 of 200 tickets completed",
        f"{t_meta['model']['provider']} / {t_meta['model']['model']}",
        t_meta["dataset"]["test_file"],
        # retrieval: dataset, depth, embedding model and index, chunking
        f"top {config['top_k']} chunks",
        f"{config['embedding_model']} ({index['embedding_dimension']}-d)",
        f"{index['chunk_count']} chunks",
        f"size {config['chunk_size']} · overlap {config['chunk_overlap']}",
        r_meta["dataset"]["file"],
        # agent: coverage, model, selection, API usage, the judgment disclaimer
        "83 of 176 tickets completed",
        f"{a_meta['model']['provider']} / {a_meta['model']['model']}",
        f"{a_meta['selection']['scorable_total']} scorable test tickets",
        a_meta["api_calls"],
        "AI-ASSISTED RELEVANCE JUDGMENTS · NOT HUMAN-VALIDATED",
    ]
    for item in expected:
        assert str(item) in text, item
    assert text.count("Temperature") >= 2  # the triage and the agent-level section both show it


def test_a_finished_agent_run_is_labelled_complete_from_its_own_counts(tmp_path: Path) -> None:
    """The wording follows the run's own metadata.

    This renders a throw-away copy in ``tmp_path`` whose metadata says the run finished. It tests
    the labelling logic only; it is not a result, and nothing in data/evaluation is touched.
    """
    if not AGENT.is_dir():
        pytest.skip("the saved agent-level run is not present")
    root = tmp_path / "results"
    folder = root / eval_data.AGENT_RUN
    shutil.copytree(AGENT, folder)
    meta, saved = source(folder, "run_metadata.json"), source(folder, "metrics.json")
    meta.update(evaluation_complete=True, evaluation_status="complete", stop_reason=None)
    meta.pop("rate_limit", None)
    saved["tickets"].update(attempted=176, completed=176, failed=0, not_attempted=0)
    (folder / "run_metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    (folder / "metrics.json").write_text(json.dumps(saved), encoding="utf-8")

    app = render(
        "import sys\n"
        f"sys.path.insert(0, {str(FRONTEND)!r})\n"
        "from pathlib import Path\n"
        "from support_ui import eval_data, eval_page\n"
        f"artifacts = eval_data.load({eval_data.AGENT_RUN!r}, eval_data.AGENT_FILES, "
        f"Path({str(root)!r}))\n"
        "eval_page.run_section(artifacts, eval_page.agent_section)\n"
    )
    text = body(app)
    assert "EVALUATION COMPLETE" in text
    assert "176 of 176 tickets completed" in text
    assert "0 failed / 0 not attempted" in text
    assert "TICKETS COMPLETED" not in text and "The run ended early" not in text
    assert "SMOKE TEST" not in text and "PARTIAL RUN" not in text


# --- missing and damaged files ---------------------------------------------------------------


def test_missing_result_folders_are_reported_not_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(eval_data, "RESULTS_DIR", tmp_path / "nothing-here")
    app = render(PAGE_SCRIPT)

    markdown = " ".join(str(m.value) for m in app.markdown)
    assert markdown.count("These results cannot be shown") == 3
    for folder in (eval_data.TRIAGE_RUN, eval_data.RETRIEVAL_RUN, eval_data.AGENT_RUN):
        assert f"The result folder {folder} was not found." in markdown
    assert "not included in the Docker image" in markdown
    assert not app.metric  # nothing was invented to fill the gap
    # the three headings and the read-only notice are still there
    assert [h.value[:2] for h in app.header] == ["1.", "2.", "3."]


@needs_results
def test_a_missing_file_and_a_damaged_file_are_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for folder in (TRIAGE, RETRIEVAL, AGENT):
        shutil.copytree(folder, tmp_path / folder.name)
    (tmp_path / TRIAGE.name / "run_metadata.json").unlink()
    (tmp_path / RETRIEVAL.name / "metrics.json").write_text("{ not json", encoding="utf-8")
    (tmp_path / AGENT.name / "predictions.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(eval_data, "RESULTS_DIR", tmp_path)

    triage = eval_data.load_triage()
    assert triage.problems == ["run_metadata.json is missing."]
    retrieval = eval_data.load_retrieval()
    assert retrieval.problems == ["metrics.json could not be read (JSONDecodeError)."]
    assert eval_data.load_agent().complete  # an empty predictions file parses to no rows

    app = render(PAGE_SCRIPT)
    markdown = " ".join(str(m.value) for m in app.markdown)
    assert "run_metadata.json is missing." in markdown
    assert "metrics.json could not be read (JSONDecodeError)." in markdown
    assert not app.error  # the agent section had no tickets but still rendered


@needs_results
def test_a_result_file_with_an_unexpected_structure_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shutil.copytree(TRIAGE, tmp_path / TRIAGE.name)
    path = tmp_path / TRIAGE.name / "metrics_report.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    del saved["confusion_matrix_end_to_end"]
    path.write_text(json.dumps(saved), encoding="utf-8")
    monkeypatch.setattr(eval_data, "RESULTS_DIR", tmp_path)

    app = section("load_triage", "triage_section")
    errors = " ".join(str(e.value) for e in app.error)
    assert "does not have the expected structure (KeyError)" in errors
    assert "Strict accuracy" in metrics(app)  # what came before the damage is still shown


# --- read-only, offline, navigation ----------------------------------------------------------


def tree(folder: Path) -> dict[str, tuple[int, int]]:
    return {
        str(p.relative_to(folder)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


@needs_results
def test_rendering_the_page_writes_nothing_and_opens_no_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts: list[object] = []
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def is_loopback(address: object) -> bool:
        # asyncio opens a loopback socket pair for its own event loop; that is not a connection out
        host = address[0] if isinstance(address, tuple) and address else address
        return host in ("127.0.0.1", "::1", "localhost")

    def guarded(real: Any) -> Any:
        def connect(self: socket.socket, address: Any) -> Any:
            if not is_loopback(address):
                attempts.append(address)
                raise AssertionError("the evaluation page opened a network connection")
            return real(self, address)

        return connect

    monkeypatch.setattr(socket.socket, "connect", guarded(real_connect))
    monkeypatch.setattr(socket.socket, "connect_ex", guarded(real_connect_ex))
    before = tree(RESULTS)
    app = render(PAGE_SCRIPT)
    app.radio(key="eval_retrieval_k").set_value("1").run()

    assert not app.exception
    assert attempts == []
    assert tree(RESULTS) == before and len(before) >= 14


def test_the_page_is_in_the_sidebar_and_works_when_the_api_is_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "Evaluation Results" in pages.PAGES
    assert "Evaluation Results" in pages.PAGE_FUNCTIONS

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    http = httpx.Client(transport=httpx.MockTransport(refuse), base_url="http://127.0.0.1:8000")
    monkeypatch.setattr(client_module, "build_client", lambda: ApiClient(http=http))
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    app.sidebar.radio(key="nav").set_value("Evaluation Results").run()

    assert not app.exception
    assert "Existing Evaluation Results" in [t.value for t in app.title]
    assert "API offline" in " ".join(str(m.value) for m in app.sidebar.markdown)
    if TRIAGE.is_dir():
        assert [h.value[:2] for h in app.header] == ["1.", "2.", "3."]
