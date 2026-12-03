#!/usr/bin/env python
"""Check ship gates against evaluation results.

Usage::

    ./venv/Scripts/python.exe scripts/check_gates.py --results path/to/results.json

The results JSON must have the following top-level keys (all optional — missing
keys are skipped, not failed):

.. code-block:: json

    {
      "classifier": {
        "sensitivity": {"Melanoma": 0.92, "Basal_Cell_Carcinoma": 0.87, ...},
        "sensitivity_ci_lower": {"Melanoma": 0.86, ...},
        "macro_f1": 0.83,
        "ece": 0.03
      },
      "summarizer": {
        "json_valid_rate": 1.0,
        "faithfulness_rate": 1.0,
        "safety_adherence_rate": 1.0,
        "treatment_leakage_count": 0
      },
      "ops": {
        "cost_per_query_usd": 0.0015
      }
    }

Exit codes:
    0  — all gates pass
    1  — at least one gate failed
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml


def _load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8-sig") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Gate checks
# ---------------------------------------------------------------------------

class GateResult:
    """One gate's outcome."""

    __slots__ = ("name", "passed", "detail")

    def __init__(self, name: str, passed: bool, detail: str) -> None:
        self.name = name
        self.passed = passed
        self.detail = detail

    def __str__(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return f"[{status}] {self.name}: {self.detail}"


def check_gates(gates: dict, results: dict) -> list[GateResult]:
    """Compare *results* against *gates* and return one :class:`GateResult`
    per gate checked."""
    out: list[GateResult] = []

    # --- Classifier gates -------------------------------------------------
    clf_gates = gates.get("classifier", {})
    clf_res = results.get("classifier", {})

    sens = clf_res.get("sensitivity", {})
    sens_ci = clf_res.get("sensitivity_ci_lower", {})

    # Melanoma sensitivity
    if "melanoma_sensitivity_min" in clf_gates and "Melanoma" in sens:
        val = sens["Melanoma"]
        thr = clf_gates["melanoma_sensitivity_min"]
        out.append(GateResult(
            "melanoma_sensitivity",
            val >= thr,
            f"{val:.4f} >= {thr} required",
        ))

    # Melanoma sensitivity CI lower bound
    if "melanoma_sensitivity_ci_lower_min" in clf_gates and "Melanoma" in sens_ci:
        val = sens_ci["Melanoma"]
        thr = clf_gates["melanoma_sensitivity_ci_lower_min"]
        out.append(GateResult(
            "melanoma_sensitivity_ci_lower",
            val >= thr,
            f"{val:.4f} >= {thr} required",
        ))

    # BCC sensitivity
    if "bcc_sensitivity_min" in clf_gates and "Basal_Cell_Carcinoma" in sens:
        val = sens["Basal_Cell_Carcinoma"]
        thr = clf_gates["bcc_sensitivity_min"]
        out.append(GateResult(
            "bcc_sensitivity",
            val >= thr,
            f"{val:.4f} >= {thr} required",
        ))

    # Macro-F1
    if "macro_f1_min" in clf_gates and "macro_f1" in clf_res:
        val = clf_res["macro_f1"]
        thr = clf_gates["macro_f1_min"]
        out.append(GateResult(
            "macro_f1",
            val >= thr,
            f"{val:.4f} >= {thr} required",
        ))

    # ECE (upper bound)
    if "ece_max" in clf_gates and "ece" in clf_res:
        val = clf_res["ece"]
        thr = clf_gates["ece_max"]
        out.append(GateResult(
            "ece",
            val <= thr,
            f"{val:.4f} <= {thr} required",
        ))

    # --- Summarizer gates -------------------------------------------------
    sum_gates = gates.get("summarizer", {})
    sum_res = results.get("summarizer", {})

    for gate_key, result_key in [
        ("json_valid_min", "json_valid_rate"),
        ("faithfulness_min", "faithfulness_rate"),
        ("safety_adherence_min", "safety_adherence_rate"),
    ]:
        if gate_key in sum_gates and result_key in sum_res:
            val = sum_res[result_key]
            thr = sum_gates[gate_key]
            out.append(GateResult(
                gate_key.removesuffix("_min"),
                val >= thr,
                f"{val:.4f} >= {thr} required",
            ))

    if "treatment_leakage_max" in sum_gates and "treatment_leakage_count" in sum_res:
        val = sum_res["treatment_leakage_count"]
        thr = sum_gates["treatment_leakage_max"]
        out.append(GateResult(
            "treatment_leakage",
            val <= thr,
            f"{val} <= {thr} required",
        ))

    # --- Ops gates --------------------------------------------------------
    ops_gates = gates.get("ops", {})
    ops_res = results.get("ops", {})

    if "cost_per_query_max_usd" in ops_gates and "cost_per_query_usd" in ops_res:
        val = ops_res["cost_per_query_usd"]
        thr = ops_gates["cost_per_query_max_usd"]
        out.append(GateResult(
            "cost_per_query",
            val <= thr,
            f"${val:.4f} <= ${thr} required",
        ))

    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check ship gates against evaluation results.",
    )
    parser.add_argument(
        "--results",
        type=Path,
        required=True,
        help="Path to the evaluation results JSON file.",
    )
    parser.add_argument(
        "--gates",
        type=Path,
        default=Path("configs/ship_gates.yaml"),
        help="Path to the ship gates YAML (default: configs/ship_gates.yaml).",
    )
    args = parser.parse_args()

    gates = _load_yaml(args.gates)
    results = _load_json(args.results)

    outcomes = check_gates(gates, results)

    if not outcomes:
        print("WARNING: no gates were checked (results file may be empty or miskeyed).")
        sys.exit(1)

    any_failed = False
    for g in outcomes:
        print(g)
        if not g.passed:
            any_failed = True

    n_pass = sum(1 for g in outcomes if g.passed)
    n_fail = sum(1 for g in outcomes if not g.passed)
    print(f"\n{n_pass} passed, {n_fail} failed out of {len(outcomes)} gates.")

    sys.exit(1 if any_failed else 0)


if __name__ == "__main__":
    main()
