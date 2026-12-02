"""Classifier evaluation metrics — pure numpy + stdlib, no sklearn.

Input contract: a list of ``(true_label, predicted_label, confidence)`` tuples
where labels are strings matching :pyclass:`api.schemas.predictions.DiseaseClass`
values.  The 5 classes are:

    Basal_Cell_Carcinoma, Eczema, Keratosis, Melanoma, Tinea

Every public function in this module is deterministic given its inputs (the
bootstrap helpers use a fixed seed by default).
"""
from __future__ import annotations

import math
import random
from collections import Counter
from typing import Sequence

import numpy as np

# Canonical label order — alphabetical, matches DiseaseClass enum values.
CLASSES: list[str] = [
    "Basal_Cell_Carcinoma",
    "Eczema",
    "Keratosis",
    "Melanoma",
    "Tinea",
]

# ---------------------------------------------------------------------------
# Type alias for the common input format
# ---------------------------------------------------------------------------
Triple = tuple[str, str, float]  # (true_label, predicted_label, confidence)


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

def confusion_matrix(
    triples: Sequence[Triple],
    classes: list[str] | None = None,
) -> dict[str, dict[str, int]]:
    """Row = true, column = predicted.  Returns ``{true: {pred: count}}``.

    Every class appears in both dimensions even if it has zero samples.
    """
    classes = classes or CLASSES
    matrix: dict[str, dict[str, int]] = {
        t: {p: 0 for p in classes} for t in classes
    }
    for true, pred, _conf in triples:
        matrix[true][pred] += 1
    return matrix


# ---------------------------------------------------------------------------
# Sensitivity (recall) and specificity — per class
# ---------------------------------------------------------------------------

def per_class_sensitivity(
    triples: Sequence[Triple],
    classes: list[str] | None = None,
) -> dict[str, float]:
    """Sensitivity = TP / (TP + FN) for each class (one-vs-rest)."""
    classes = classes or CLASSES
    cm = confusion_matrix(triples, classes)
    out: dict[str, float] = {}
    for cls in classes:
        tp = cm[cls][cls]
        fn = sum(cm[cls][p] for p in classes) - tp
        out[cls] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return out


def per_class_specificity(
    triples: Sequence[Triple],
    classes: list[str] | None = None,
) -> dict[str, float]:
    """Specificity = TN / (TN + FP) for each class (one-vs-rest)."""
    classes = classes or CLASSES
    cm = confusion_matrix(triples, classes)
    out: dict[str, float] = {}
    for cls in classes:
        # FP: other true classes predicted as `cls`
        fp = sum(cm[t][cls] for t in classes if t != cls)
        # TN: other true classes predicted as something other than `cls`
        tn = sum(
            cm[t][p]
            for t in classes if t != cls
            for p in classes if p != cls
        )
        out[cls] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return out


# ---------------------------------------------------------------------------
# Macro-F1
# ---------------------------------------------------------------------------

def macro_f1(
    triples: Sequence[Triple],
    classes: list[str] | None = None,
) -> float:
    """Unweighted mean of per-class F1 scores."""
    classes = classes or CLASSES
    cm = confusion_matrix(triples, classes)
    f1s: list[float] = []
    for cls in classes:
        tp = cm[cls][cls]
        fp = sum(cm[t][cls] for t in classes if t != cls)
        fn = sum(cm[cls][p] for p in classes) - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        if precision + recall > 0:
            f1s.append(2 * precision * recall / (precision + recall))
        else:
            f1s.append(0.0)
    return float(np.mean(f1s))


# ---------------------------------------------------------------------------
# Expected Calibration Error (ECE)
# ---------------------------------------------------------------------------

def expected_calibration_error(
    triples: Sequence[Triple],
    n_bins: int = 15,
) -> float:
    """ECE with equal-width bins over [0, 1].

    For each bin:
        accuracy  = fraction of predictions in the bin that are correct
        confidence = mean predicted confidence in the bin
        ECE += (n_bin / N) * |accuracy - confidence|
    """
    if not triples:
        return 0.0

    n = len(triples)
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        # Last bin is closed on the right: [lo, hi]
        in_bin = [
            (t, p, c) for t, p, c in triples
            if (lo <= c < hi) or (i == n_bins - 1 and c == hi)
        ]
        if not in_bin:
            continue
        n_bin = len(in_bin)
        accuracy = sum(1 for t, p, _c in in_bin if t == p) / n_bin
        avg_conf = sum(c for _t, _p, c in in_bin) / n_bin
        ece += (n_bin / n) * abs(accuracy - avg_conf)

    return float(ece)


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals
# ---------------------------------------------------------------------------

def bootstrap_ci(
    triples: Sequence[Triple],
    metric_fn,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return ``(point_estimate, ci_lower, ci_upper)`` for *metric_fn*.

    *metric_fn* must accept a sequence of triples and return a float.
    """
    rng = random.Random(seed)
    n = len(triples)
    point = metric_fn(triples)
    estimates: list[float] = []
    for _ in range(n_bootstrap):
        sample = [triples[rng.randint(0, n - 1)] for _ in range(n)]
        estimates.append(metric_fn(sample))
    estimates.sort()
    alpha = 1 - confidence
    lo_idx = max(0, int(math.floor(alpha / 2 * n_bootstrap)) - 1)
    hi_idx = min(n_bootstrap - 1, int(math.ceil((1 - alpha / 2) * n_bootstrap)) - 1)
    return point, estimates[lo_idx], estimates[hi_idx]


def bootstrap_sensitivity_ci(
    triples: Sequence[Triple],
    cls: str,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap CI for a single class's sensitivity."""
    def _sens(t: Sequence[Triple]) -> float:
        return per_class_sensitivity(t).get(cls, 0.0)
    return bootstrap_ci(triples, _sens, n_bootstrap, confidence, seed)
