"""Classification metrics and statistics, checked against values worked out by hand."""

from __future__ import annotations

import pytest

from customer_support.evaluation.classification_metrics import (
    FAILED,
    accuracy,
    accuracy_by_group,
    binary_metrics,
    bootstrap_ci,
    brier_score,
    cohen_kappa,
    confusion_matrix,
    expected_calibration_error,
    lenient_accuracy,
    macro_f1,
    mcnemar_exact,
    min_successes_for_lower_bound,
    per_class_metrics,
    selective_accuracy,
    top_confusions,
    wilson_interval,
)

Y_TRUE = ["A", "A", "B", "B", "C"]
Y_PRED = ["A", "B", "B", "B", None]  # the last prediction is a failed call


def test_accuracy_counts_a_failed_prediction_as_wrong() -> None:
    assert accuracy(["A", "A", "B", "B"], ["A", "B", "B", None]) == 0.5
    assert accuracy(Y_TRUE, Y_PRED) == pytest.approx(3 / 5)


@pytest.mark.parametrize(("true", "pred"), [([], []), (["A"], ["A", "B"])])
def test_invalid_inputs_are_rejected(true: list[str], pred: list[str]) -> None:
    with pytest.raises(ValueError, match=r"length|at least one"):
        accuracy(true, pred)


def test_lenient_accuracy_adds_alternates_but_strict_stays_lower() -> None:
    true = ["UNKNOWN", "UNKNOWN", "REFUND"]
    pred = ["REFUND", "ORDER", "REFUND"]
    alternates = [["REFUND", "PAYMENT"], [], []]

    assert accuracy(true, pred) == pytest.approx(1 / 3)  # strict
    assert lenient_accuracy(true, pred, alternates) == pytest.approx(2 / 3)
    assert lenient_accuracy(true, [None, None, None], alternates) == 0.0  # failures never count


def test_wilson_interval_matches_the_textbook_values() -> None:
    low, high = wilson_interval(182, 200)
    assert low == pytest.approx(0.8622, abs=1e-3)
    assert high == pytest.approx(0.9423, abs=1e-3)
    assert wilson_interval(0, 10)[0] == pytest.approx(0.0, abs=1e-12)
    assert wilson_interval(0, 10)[1] == pytest.approx(0.2775, abs=1e-3)
    assert wilson_interval(10, 10)[1] == pytest.approx(1.0, abs=1e-12)


def test_wilson_interval_rejects_impossible_counts() -> None:
    with pytest.raises(ValueError, match="successes"):
        wilson_interval(11, 10)
    with pytest.raises(ValueError, match="confidence"):
        wilson_interval(5, 10, confidence=1.0)


def test_how_many_correct_are_needed_to_support_91_percent_with_200_tickets() -> None:
    needed = min_successes_for_lower_bound(200, 0.91)

    assert needed == 190  # i.e. 95% observed accuracy; 182/200 (91%) is NOT enough
    assert wilson_interval(needed, 200)[0] >= 0.91 > wilson_interval(needed - 1, 200)[0]
    assert wilson_interval(182, 200)[0] < 0.91
    assert min_successes_for_lower_bound(5, 0.99) is None


def test_per_class_precision_recall_f1_and_macro_f1() -> None:
    metrics = per_class_metrics(["A", "B", "C"], Y_TRUE, Y_PRED)

    a, b, c = metrics["A"], metrics["B"], metrics["C"]
    assert (a.precision, a.recall, a.support, a.predicted) == (1.0, 0.5, 2, 1)
    assert a.f1 == pytest.approx(2 / 3)
    assert b.precision == pytest.approx(2 / 3) and b.recall == 1.0
    assert b.f1 == pytest.approx(0.8)
    assert (c.precision, c.recall, c.f1, c.support, c.predicted) == (0.0, 0.0, 0.0, 1, 0)
    assert macro_f1(metrics) == pytest.approx((2 / 3 + 0.8 + 0.0) / 3)


def test_macro_f1_ignores_labels_without_gold_support() -> None:
    metrics = per_class_metrics(["A", "Z"], ["A", "A"], ["A", "A"])

    assert metrics["Z"].support == 0
    assert macro_f1(metrics) == 1.0


def test_confusion_matrix_has_a_failed_column_and_top_confusions() -> None:
    matrix = confusion_matrix(["A", "B", "C"], Y_TRUE, Y_PRED)

    assert matrix["A"] == {"A": 1, "B": 1, "C": 0, FAILED: 0}
    assert matrix["C"][FAILED] == 1
    assert top_confusions(matrix) == [("A", "B", 1), ("C", FAILED, 1)]
    with pytest.raises(ValueError, match="not in labels"):
        confusion_matrix(["A"], ["Q"], ["A"])


def test_accuracy_by_group_gives_counts_and_intervals() -> None:
    result = accuracy_by_group(["x", "x", "y", "y", "y"], Y_TRUE, Y_PRED)

    assert (result["x"].n, result["x"].correct) == (2, 1)
    assert (result["y"].n, result["y"].correct) == (3, 2)
    assert result["x"].ci_low < result["x"].accuracy < result["x"].ci_high


def test_binary_metrics_treat_a_missing_prediction_as_wrong() -> None:
    m = binary_metrics([True, True, False, False], [True, None, True, False])

    assert (m.tp, m.fp, m.fn, m.tn) == (1, 1, 1, 1)
    assert m.precision == 0.5 and m.recall == 0.5 and m.f1 == 0.5 and m.accuracy == 0.5


def test_cohen_kappa() -> None:
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)
    assert cohen_kappa(["a", "b"], ["a", "b"]) == 1.0
    assert cohen_kappa(["a", "a"], ["a", "a"]) == 1.0  # both constant


def test_bootstrap_interval_is_deterministic_and_brackets_the_estimate() -> None:
    true = ["A"] * 60 + ["B"] * 40
    pred = ["A"] * 55 + ["B"] * 5 + ["B"] * 35 + ["A"] * 5

    first = bootstrap_ci(accuracy, true, pred, resamples=500, seed=7)

    assert first == bootstrap_ci(accuracy, true, pred, resamples=500, seed=7)
    assert first[0] < accuracy(true, pred) < first[1]

    def f1(t: object, p: object) -> float:  # continuous, so different seeds really differ
        return macro_f1(per_class_metrics(["A", "B"], t, p))  # type: ignore[arg-type]

    assert bootstrap_ci(f1, true, pred, resamples=500, seed=7) != bootstrap_ci(
        f1, true, pred, resamples=500, seed=8
    )
    assert bootstrap_ci(accuracy, ["A"] * 10, ["A"] * 10, resamples=50) == (1.0, 1.0)


def test_mcnemar_exact() -> None:
    result = mcnemar_exact([True] * 5 + [False] + [True] * 4, [False] * 5 + [True] + [True] * 4)

    assert (result.only_a_correct, result.only_b_correct) == (5, 1)
    assert result.p_value == pytest.approx(2 * 7 / 64)
    assert mcnemar_exact([True, False], [True, False]).p_value == 1.0


def test_calibration_helpers() -> None:
    confidences = [1.0, 1.0, 0.5, 0.5]
    correct = [True, False, True, False]

    assert expected_calibration_error(confidences, correct) == pytest.approx(0.25)
    assert brier_score(confidences, correct) == pytest.approx(1.5 / 4)
    with pytest.raises(ValueError, match="confidences"):
        expected_calibration_error([1.5], [True])


def test_selective_accuracy_over_unflagged_tickets() -> None:
    coverage, acc = selective_accuracy([True, False, True, True], [False, False, True, True])

    assert coverage == 0.5 and acc == 0.5
    assert selective_accuracy([True], [True]) == (0.0, None)
