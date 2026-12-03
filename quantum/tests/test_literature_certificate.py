#!/usr/bin/env python3
"""Regression test: discovery certificates must carry the literature status.

Guards the fix in orchestrator.step_generate's generic discovery path: the
plan's literature anchor status (e.g. "optimal" for Grover / Bernstein-Vazirani)
must be threaded into run_quantum_discovery so the certificate reports
literature_status="optimal" and valuable=True for a verified algorithm that
matches a proven lower bound, instead of the default "unassessed"/False.

Run:  python3 quantum/tests/test_literature_certificate.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "quantum" / "pipeline"))
import orchestrator as o  # noqa: E402

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}" + (f" — {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"  [FAIL] {name}" + (f" — {detail}" if detail else ""))


def _model(problem, params):
    """Build a minimal saved-model dict for step_generate."""
    m = o.step_model(problem, params=params)
    return m


def test_grover_optimal():
    print("LIT-1 Grover certificate carries literature status=optimal")
    model = _model(
        "search a plasma disruption database for the one marked instability mode",
        {"n_bits": 4, "marked": 9},
    )
    gen = o.step_generate("lit-test-grover", plan_model=model)
    cert = gen.get("certificate", {})
    check("verified", cert.get("verified") is True, f"{cert.get('verified')}")
    check("literature_status=optimal", cert.get("literature_status") == "optimal",
          f"{cert.get('literature_status')}")
    check("valuable=True", cert.get("valuable") is True, f"{cert.get('valuable')}")


def test_bv_optimal():
    print("LIT-2 Bernstein-Vazirani certificate carries literature status=optimal")
    model = _model("recover the hidden string from a sensor calibration",
                   {"n_bits": 4, "secret": 11})
    gen = o.step_generate("lit-test-bv", plan_model=model)
    cert = gen.get("certificate", {})
    check("verified", cert.get("verified") is True, f"{cert.get('verified')}")
    check("literature_status=optimal", cert.get("literature_status") == "optimal",
          f"{cert.get('literature_status')}")
    check("valuable=True", cert.get("valuable") is True, f"{cert.get('valuable')}")


if __name__ == "__main__":
    test_grover_optimal()
    test_bv_optimal()
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)
