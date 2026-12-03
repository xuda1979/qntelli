#!/usr/bin/env python3
"""Regression test: the DJ ``balanced`` readback token must reject a dead run.

Guards the fix in orchestrator._verify_counts's ``balanced`` branch.  The
token previously returned ``p0 <= 0.5`` (fraction of shots on 0^n below half).
A decoupled / fully-mixed circuit reads back *uniform* over all 2^n states,
whose p0 = 1/2^n is well below 0.5 — so a completely broken Deutsch-Jozsa
(parity) run was reported ok=True.  The honest predicate for a balanced oracle
is: P(0^n) ~ 0 (concentrated on a nonzero basis state) AND the distribution is
far from uniform (a uniform or partially-mixed readback is rejected).

Run:  python3 quantum/tests/test_dj_verification.py
"""
from __future__ import annotations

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


def test_balanced():
    print("DJ-1 balanced token verifies a concentrated nonzero readback")
    exp = {"n_bits": 3, "kind": "parity"}
    # Real live Kunlun/Aer readback for parity DJ on 3 bits: all shots on 111.
    real = {"111": 2000}
    check("concentrated nonzero accepted",
          o._verify_counts(real, "balanced", exp, 3) is True)
    # A realistic noisy readback, still dominated by the nonzero result.
    noisy = {"111": 1890, "000": 9, "101": 101}
    check("noisy-but-dominant accepted",
          o._verify_counts(noisy, "balanced", exp, 3) is True)

    # Negative controls: any dead/mixed circuit must be rejected.
    uniform = {format(i, "03b"): 128 for i in range(8)}
    check("uniform (dead circuit) rejected",
          o._verify_counts(uniform, "balanced", exp, 3) is False)
    half = {"000": 500, "111": 500}
    check("p0=0.5 half-mixed rejected",
          o._verify_counts(half, "balanced", exp, 3) is False)
    zero_dominated = {"000": 1800, "111": 200}
    check("0^n-dominated (constant-looking) rejected",
          o._verify_counts(zero_dominated, "balanced", exp, 3) is False)
    check("empty rejected", o._verify_counts({}, "balanced", exp, 3) is False)
    check("missing n_bits rejected",
          o._verify_counts(real, "balanced", {}, 0) is False)


def test_constant_still_works():
    print("DJ-2 constant token unchanged (P(0^n) > 0.5)")
    exp = {"n_bits": 3, "kind": "constant"}
    check("constant readback accepted",
          o._verify_counts({"000": 1990, "111": 10}, "constant", exp, 3) is True)
    check("balanced readback rejected under constant",
          o._verify_counts({"111": 2000}, "constant", exp, 3) is False)


if __name__ == "__main__":
    test_balanced()
    test_constant_still_works()
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)
