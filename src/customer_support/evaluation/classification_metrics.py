"""Classification metrics and statistics for scoring the triage agent (pure Python, offline).

Conventions, so a reported number can always be traced to a definition:

* ``y_true`` are gold labels; ``y_pred`` are predictions. A prediction of ``None`` means the
  system produced **no usable answer** (a failed call). It is never equal to a label, so a failure
  counts as *wrong* in every metric; there is no silent dropping of failures.
* Precision, recall and F1 are 0.0 when their denominator is 0; the raw counts are returned
  beside them so the reader can see why.
* ``macro_f1`` averages F1 over the labels that have **gold support > 0**.
* Confidence intervals: Wilson score for proportions; a seeded percentile bootstrap for any other
  statistic. The same seed always gives the same interval.
* ``confidence`` values from the triage agent are a rough heuristic, not probabilities, so the
  calibration helpers *describe* them; they do not assume they are calibrated.

This module defines no accuracy target and asserts no result.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist

FAILED = "__FAILED__"  # column label used in confusion matrices for "no usable answer"


def _check_pair(y_true: Sequence[object], y_pred: Sequence[object]) -> None:
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true and y_pred differ in length ({len(y_true)} vs {len(y_pred)})")
    if not y_true:
        raise ValueError("at least one example is required")


# --- proportions and intervals ----------------------------------------------------------------


def accuracy(y_true: Sequence[Hashable], y_pred: Sequence[Hashable | None]) -> float:
    """Share of predictions equal to the gold label (a ``None`` prediction is wrong)."""
    _check_pair(y_true, y_pred)
    return sum(t == p for t, p in zip(y_true, y_pred, strict=True)) / len(y_true)


def lenient_accuracy(
    y_true: Sequence[Hashable],
    y_pred: Sequence[Hashable | None],
    alternates: Sequence[Sequence[Hashable]],
) -> float:
    """Secondary score: a prediction is also right if it is one of the record's alternates.

    Reported *beside* strict accuracy, never instead of it.
    """
    _check_pair(y_true, y_pred)
    if len(alternates) != len(y_true):
        raise ValueError("alternates must have one entry per example")
    right = sum(
        p is not None and (t == p or p in alt)
        for t, p, alt in zip(y_true, y_pred, alternates, strict=True)
    )
    return right / len(y_true)


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n < 1 or not 0 <= successes <= n:
        raise ValueError("need n >= 1 and 0 <= successes <= n")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def min_successes_for_lower_bound(n: int, threshold: float, confidence: float = 0.95) -> int | None:
    """Fewest correct answers out of ``n`` whose Wilson lower bound reaches ``threshold``.

    Answers "how many of n must be right before the data supports accuracy >= threshold?".
    Returns ``None`` if even a perfect score cannot reach it.
    """
    for successes in range(n + 1):
        if wilson_interval(successes, n, confidence)[0] >= threshold:
            return successes
    return None


@dataclass(frozen=True)
class GroupAccuracy:
    n: int
    correct: int
    accuracy: float
    ci_low: float
    ci_high: float


def accuracy_by_group(
    groups: Sequence[Hashable],
    y_true: Sequence[Hashable],
    y_pred: Sequence[Hashable | None],
    confidence: float = 0.95,
) -> dict[Hashable, GroupAccuracy]:
    """Accuracy and Wilson interval per group (for example per difficulty slice)."""
    _check_pair(y_true, y_pred)
    if len(groups) != len(y_true):
        raise ValueError("groups must have one entry per example")
    totals: Counter[Hashable] = Counter()
    rights: Counter[Hashable] = Counter()
    for group, t, p in zip(groups, y_true, y_pred, strict=True):
        totals[group] += 1
        rights[group] += t == p
    result: dict[Hashable, GroupAccuracy] = {}
    for group in sorted(totals, key=str):
        low, high = wilson_interval(rights[group], totals[group], confidence)
        result[group] = GroupAccuracy(
            totals[group], rights[group], rights[group] / totals[group], low, high
        )
    return result


# --- per-class metrics ------------------------------------------------------------------------


@dataclass(frozen=True)
class ClassMetrics:
    precision: float
    recall: float
    f1: float
    support: int  # gold examples of this label
    predicted: int  # predictions of this label
    true_positives: int


def per_class_metrics(
    labels: Sequence[Hashable],
    y_true: Sequence[Hashable],
    y_pred: Sequence[Hashable | None],
) -> dict[Hashable, ClassMetrics]:
    _check_pair(y_true, y_pred)
    result: dict[Hashable, ClassMetrics] = {}
    for label in labels:
        tp = sum(t == label and p == label for t, p in zip(y_true, y_pred, strict=True))
        support = sum(t == label for t in y_true)
        predicted = sum(p == label for p in y_pred)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result[label] = ClassMetrics(precision, recall, f1, support, predicted, tp)
    return result


def macro_f1(metrics: Mapping[Hashable, ClassMetrics]) -> float:
    """Mean F1 over labels with gold support > 0."""
    scored = [m.f1 for m in metrics.values() if m.support > 0]
    if not scored:
        raise ValueError("no label has gold support")
    return sum(scored) / len(scored)


def confusion_matrix(
    labels: Sequence[Hashable],
    y_true: Sequence[Hashable],
    y_pred: Sequence[Hashable | None],
) -> dict[Hashable, dict[Hashable, int]]:
    """``matrix[gold][predicted]`` counts. Predictions outside ``labels`` land in ``FAILED``."""
    _check_pair(y_true, y_pred)
    columns: list[Hashable] = [*labels, FAILED]
    matrix: dict[Hashable, dict[Hashable, int]] = {t: dict.fromkeys(columns, 0) for t in labels}
    for t, p in zip(y_true, y_pred, strict=True):
        if t not in matrix:
            raise ValueError(f"gold label {t!r} is not in labels")
        matrix[t][p if p in labels else FAILED] += 1
    return matrix


def top_confusions(
    matrix: Mapping[Hashable, Mapping[Hashable, int]], limit: int = 10
) -> list[tuple[Hashable, Hashable, int]]:
    """Most frequent off-diagonal cells as ``(gold, predicted, count)``, largest first."""
    cells = [
        (gold, pred, count)
        for gold, row in matrix.items()
        for pred, count in row.items()
        if count and pred != gold
    ]
    cells.sort(key=lambda c: (-c[2], str(c[0]), str(c[1])))
    return cells[:limit]


# --- binary metrics (the human-review flag) ---------------------------------------------------


@dataclass(frozen=True)
class BinaryMetrics:
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float
    accuracy: float


def binary_metrics(y_true: Sequence[bool], y_pred: Sequence[bool | None]) -> BinaryMetrics:
    """Positive class = True. A ``None`` prediction counts as the *wrong* answer."""
    _check_pair(y_true, y_pred)
    tp = sum(t is True and p is True for t, p in zip(y_true, y_pred, strict=True))
    fp = sum(t is False and p is True for t, p in zip(y_true, y_pred, strict=True))
    fn = sum(t is True and p is not True for t, p in zip(y_true, y_pred, strict=True))
    tn = sum(t is False and p is False for t, p in zip(y_true, y_pred, strict=True))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return BinaryMetrics(tp, fp, fn, tn, precision, recall, f1, (tp + tn) / len(y_true))


# --- agreement, bootstrap, paired comparison --------------------------------------------------


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Cohen's kappa between two annotators (1.0 = perfect, 0 = chance). 1.0 if both constant."""
    _check_pair(a, b)
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    count_a, count_b = Counter(a), Counter(b)
    expected = sum(count_a[k] * count_b[k] for k in count_a.keys() | count_b.keys()) / (n * n)
    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1 - expected)


def bootstrap_ci(
    statistic: Callable[[Sequence[Hashable], Sequence[Hashable | None]], float],
    y_true: Sequence[Hashable],
    y_pred: Sequence[Hashable | None],
    *,
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for ``statistic(y_true, y_pred)``; deterministic per seed."""
    _check_pair(y_true, y_pred)
    if resamples < 1 or not 0 < confidence < 1:
        raise ValueError("resamples must be >= 1 and confidence between 0 and 1")
    rng = random.Random(seed)
    n = len(y_true)
    values: list[float] = []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        values.append(statistic([y_true[i] for i in idx], [y_pred[i] for i in idx]))
    values.sort()
    tail = (1 - confidence) / 2
    low = values[math.floor(tail * (resamples - 1))]
    high = values[math.ceil((1 - tail) * (resamples - 1))]
    return low, high


@dataclass(frozen=True)
class McNemarResult:
    only_a_correct: int
    only_b_correct: int
    p_value: float


def mcnemar_exact(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> McNemarResult:
    """Exact two-sided McNemar test on paired per-ticket correctness of two configurations."""
    _check_pair(correct_a, correct_b)
    b = sum(x and not y for x, y in zip(correct_a, correct_b, strict=True))
    c = sum(y and not x for x, y in zip(correct_a, correct_b, strict=True))
    n = b + c
    if n == 0:
        return McNemarResult(b, c, 1.0)
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return McNemarResult(b, c, min(1.0, 2 * tail))


# --- confidence ------------------------------------------------------------------------------


def expected_calibration_error(
    confidences: Sequence[float], correct: Sequence[bool], bins: int = 10
) -> float:
    """ECE with equal-width bins: weighted mean |accuracy - mean confidence| per bin."""
    _check_pair(confidences, correct)
    if bins < 1:
        raise ValueError("bins must be >= 1")
    if any(not 0.0 <= c <= 1.0 for c in confidences):
        raise ValueError("confidences must be in [0, 1]")
    n = len(confidences)
    total = 0.0
    for b in range(bins):
        low, high = b / bins, (b + 1) / bins
        members = [
            (c, ok)
            for c, ok in zip(confidences, correct, strict=True)
            if (low <= c < high) or (b == bins - 1 and c == 1.0)
        ]
        if members:
            acc = sum(ok for _, ok in members) / len(members)
            conf = sum(c for c, _ in members) / len(members)
            total += len(members) / n * abs(acc - conf)
    return total


def brier_score(confidences: Sequence[float], correct: Sequence[bool]) -> float:
    """Mean squared gap between the stated confidence and whether the answer was right."""
    _check_pair(confidences, correct)
    return sum((c - float(ok)) ** 2 for c, ok in zip(confidences, correct, strict=True)) / len(
        confidences
    )


def selective_accuracy(
    correct: Sequence[bool], flagged: Sequence[bool]
) -> tuple[float, float | None]:
    """``(coverage, accuracy)`` over tickets NOT flagged for human review.

    Coverage is the share handled without review; accuracy is ``None`` when nothing was handled.
    """
    _check_pair(correct, flagged)
    handled = [ok for ok, f in zip(correct, flagged, strict=True) if not f]
    coverage = len(handled) / len(correct)
    return coverage, (sum(handled) / len(handled) if handled else None)
