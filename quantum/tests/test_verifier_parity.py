#!/usr/bin/env python3
"""test_verifier_parity.py — lock the simulate-vs-reverify contract per token.

The pipeline records ``ok`` at simulate time via ``_verify_counts`` and the
report path re-derives it via ``_reverify_persisted_ok``. These must agree for
EVERY token, or a report can disagree with the live run it was built from.
``step_simulate`` verifies on ``counts_of`` (identity to the stored raw view),
so the contract reduces to:

    _verify_counts(counts, token, exp, n)  ==  _reverify_persisted_ok(
        {"ok": that_value, "expected": exp, "counts": counts})

for each token, on both an accepting and a rejecting readback. A disagreement
in either direction is a guard gap (the exact class of bug that let the
qft-phase n_bits false-reject reach four builders). The test also asserts the
guard RAISES when a stored flag contradicts the current contract.

Script-style harness (matches the other quantum/tests/*.py): prints PASS/FAIL
and exits 1 on any failure.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "quantum" / "pipeline"))
import orchestrator as o  # noqa: E402

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  OK   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}" + (f"  {detail}" if detail else ""))


def _rev(k):
    return k[::-1]


# (label, expected, accepting_counts, rejecting_counts, n_bits)
CASES = [
    ("secret",
     {"token": "secret", "secret": 0b0101, "n_bits": 4},
     {"0101": 900, "0000": 50, "1111": 50},
     {format(i, "04b"): 100 for i in range(16)},
     4),
    ("marked",
     {"token": "marked", "marked": 0b1010, "n_bits": 4},
     {"1010": 900, "0000": 50, "1111": 50},
     {format(i, "04b"): 100 for i in range(16)},
     4),
    ("constant",
     {"token": "constant", "n_bits": 3},
     {"000": 900, "111": 100},
     {"000": 400, "111": 600},
     3),
    ("balanced",
     {"token": "balanced", "n_bits": 3},
     {"111": 950, "000": 50},
     {format(i, "03b"): 125 for i in range(8)},
     3),
    ("qft-phase",
     {"token": "qft-phase", "n_bits": 3},
     {format(i, "03b"): 128 for i in range(8)},
     {"000": 1024},
     3),
    ("qpe-phase",
     {"token": "qpe-phase", "expected_peak": 0b011, "n_bits": 3},
     {"011": 900, "000": 50, "111": 50},
     {format(i, "03b"): 125 for i in range(8)},
     3),
    ("adder",
     {"token": "adder", "sum": 1, "b_in": 3, "n_bits": 2},
     {"1101": 900, "0000": 100},
     {"0000": 900, "0001": 100},
     2),
]


def _sim(exp, counts, stored):
    return {"ok": stored, "expected": dict(exp), "counts": dict(counts)}


def test_parity():
    print("verifier parity: simulate-ok == reverify-ok per token\n")
    for label, exp, good, bad, n in CASES:
        sim_ok = o._verify_counts(good, exp["token"], exp, n)
        check(f"{label}: simulate accepts the good readback", sim_ok is True)
        # Report path must agree with the live simulate verdict.
        try:
            rev_ok = o._reverify_persisted_ok(_sim(exp, good, sim_ok))
            check(f"{label}: reverify agrees on accept", rev_ok is sim_ok,
                  f"sim={sim_ok} rev={rev_ok}")
        except SystemExit as e:  # noqa: PERF203
            check(f"{label}: reverify agrees on accept", False, str(e)[:80])

        sim_bad = o._verify_counts(bad, exp["token"], exp, n)
        check(f"{label}: simulate rejects the bad readback", sim_bad is False)
        try:
            rev_bad = o._reverify_persisted_ok(_sim(exp, bad, sim_bad))
            check(f"{label}: reverify agrees on reject", rev_bad is sim_bad,
                  f"sim={sim_bad} rev={rev_bad}")
        except SystemExit as e:  # noqa: PERF203
            check(f"{label}: reverify agrees on reject", False, str(e)[:80])

        # Drift guard: a stored flag that contradicts the contract must raise.
        for stored in (True, False):
            try:
                o._reverify_persisted_ok(
                    _sim(exp, good if not stored else bad, stored))
                check(f"{label}: drift (stored={stored}) raises", False)
            except SystemExit:
                check(f"{label}: drift (stored={stored}) raises", True)


if __name__ == "__main__":
    test_parity()
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)
