"""Tests for src/eval/metrics_classifier.py."""
from __future__ import annotations

import pytest

from src.eval.metrics_classifier import (
    CLASSES,
    bootstrap_ci,
    bootstrap_sensitivity_ci,
    confusion_matrix,
    expected_calibration_error,
    macro_f1,
    per_class_sensitivity,
    per_class_specificity,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# A tiny, hand-verifiable dataset.
#   True  Pred  Conf
SMALL_TRIPLES = [
    ("Melanoma",              "Melanoma",              0.90),
    ("Melanoma",              "Melanoma",              0.85),
    ("Melanoma",              "Keratosis",             0.60),  # FN for Melanoma
    ("Eczema",                "Eczema",                0.95),
    ("Eczema",                "Eczema",                0.70),
    ("Keratosis",             "Keratosis",             0.80),
    ("Keratosis",             "Melanoma",              0.55),  # FP for Melanoma
    ("Basal_Cell_Carcinoma",  "Basal_Cell_Carcinoma",  0.75),
    ("Tinea",                 "Tinea",                 0.88),
    ("Tinea",                 "Eczema",                0.65),  # FN for Tinea
]


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

class TestConfusionMatrix:

    def test_diagonal_counts(self):
        cm = confusion_matrix(SMALL_TRIPLES)
        assert cm["Melanoma"]["Melanoma"] == 2
        assert cm["Eczema"]["Eczema"] == 2
        assert cm["Keratosis"]["Keratosis"] == 1
        assert cm["Basal_Cell_Carcinoma"]["Basal_Cell_Carcinoma"] == 1
        assert cm["Tinea"]["Tinea"] == 1

    def test_off_diagonal(self):
        cm = confusion_matrix(SMALL_TRIPLES)
        assert cm["Melanoma"]["Keratosis"] == 1   # Melanoma misclassified as Keratosis
        assert cm["Keratosis"]["Melanoma"] == 1   # Keratosis misclassified as Melanoma
        assert cm["Tinea"]["Eczema"] == 1

    def test_all_classes_present(self):
        cm = confusion_matrix(SMALL_TRIPLES)
        for cls in CLASSES:
            assert cls in cm
            for cls2 in CLASSES:
                assert cls2 in cm[cls]

    def test_total_equals_input_length(self):
        cm = confusion_matrix(SMALL_TRIPLES)
        total = sum(cm[t][p] for t in CLASSES for p in CLASSES)
        assert total == len(SMALL_TRIPLES)


# ---------------------------------------------------------------------------
# Sensitivity (recall)
# ---------------------------------------------------------------------------

class TestSensitivity:

    def test_known_values(self):
        sens = per_class_sensitivity(SMALL_TRIPLES)
        # Melanoma: 2 TP out of 3 total -> 2/3
        assert sens["Melanoma"] == pytest.approx(2 / 3, abs=1e-9)
        # Eczema: 2/2
        assert sens["Eczema"] == pytest.approx(1.0, abs=1e-9)
        # Keratosis: 1/2
        assert sens["Keratosis"] == pytest.approx(0.5, abs=1e-9)
        # BCC: 1/1
        assert sens["Basal_Cell_Carcinoma"] == pytest.approx(1.0, abs=1e-9)
        # Tinea: 1/2
        assert sens["Tinea"] == pytest.approx(0.5, abs=1e-9)


# ---------------------------------------------------------------------------
# Specificity
# ---------------------------------------------------------------------------

class TestSpecificity:

    def test_known_values(self):
        spec = per_class_specificity(SMALL_TRIPLES)
        # Melanoma: TN = samples from non-Melanoma classes not predicted as Melanoma
        # Non-melanoma samples: 7.  Of those, 1 is predicted Melanoma (Keratosis->Melanoma).
        # FP=1, TN=6.  Specificity = 6/7
        assert spec["Melanoma"] == pytest.approx(6 / 7, abs=1e-9)


# ---------------------------------------------------------------------------
# Macro-F1
# ---------------------------------------------------------------------------

class TestMacroF1:

    def test_perfect_predictions(self):
        perfect = [(c, c, 0.99) for c in CLASSES for _ in range(5)]
        assert macro_f1(perfect) == pytest.approx(1.0, abs=1e-9)

    def test_range(self):
        f1 = macro_f1(SMALL_TRIPLES)
        assert 0.0 <= f1 <= 1.0


# ---------------------------------------------------------------------------
# ECE
# ---------------------------------------------------------------------------

class TestECE:

    def test_perfectly_calibrated(self):
        """If confidence == accuracy in every bin, ECE should be 0."""
        # 100 correct predictions at confidence 1.0
        # 100 wrong predictions at confidence 0.0
        triples = (
            [("Melanoma", "Melanoma", 1.0)] * 100
            + [("Melanoma", "Eczema", 0.0)] * 100
        )
        ece = expected_calibration_error(triples, n_bins=15)
        assert ece == pytest.approx(0.0, abs=1e-9)

    def test_maximum_miscalibration(self):
        """All wrong at confidence 1.0 -> ECE close to 1.0."""
        triples = [("Melanoma", "Eczema", 1.0)] * 100
        ece = expected_calibration_error(triples, n_bins=15)
        assert ece == pytest.approx(1.0, abs=1e-9)

    def test_empty_input(self):
        assert expected_calibration_error([]) == 0.0

    def test_range(self):
        ece = expected_calibration_error(SMALL_TRIPLES)
        assert 0.0 <= ece <= 1.0


# ---------------------------------------------------------------------------
# Bootstrap CI
# ---------------------------------------------------------------------------

class TestBootstrapCI:

    def test_ci_contains_point_estimate(self):
        point, lo, hi = bootstrap_ci(SMALL_TRIPLES, macro_f1, n_bootstrap=500)
        assert lo <= point <= hi

    def test_perfect_data_narrow_ci(self):
        perfect = [(c, c, 0.99) for c in CLASSES for _ in range(50)]
        point, lo, hi = bootstrap_ci(perfect, macro_f1, n_bootstrap=500)
        assert point == pytest.approx(1.0, abs=1e-9)
        assert lo == pytest.approx(1.0, abs=1e-9)

    def test_sensitivity_ci_contains_point(self):
        point, lo, hi = bootstrap_sensitivity_ci(
            SMALL_TRIPLES, "Melanoma", n_bootstrap=500
        )
        assert lo <= point <= hi

    def test_deterministic_with_same_seed(self):
        a = bootstrap_ci(SMALL_TRIPLES, macro_f1, seed=123)
        b = bootstrap_ci(SMALL_TRIPLES, macro_f1, seed=123)
        assert a == b
