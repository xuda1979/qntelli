#!/usr/bin/env python3
"""Regression test: the QFT simulation step must actually verify something.

Guards the fix in orchestrator._verify_counts's ``qft-phase`` branch.  The
token previously returned True unconditionally, so a QFT run reported ok=True
no matter what the readback was.  QFT applied to |0...0> yields the uniform
superposition over all 2^n basis states, so the honest predicate is: full
support (every basis state populated) AND total-variation distance from
uniform below a device-noise-tolerant threshold (0.15, ~4x the worst TVD seen
over repeated live Kunlun runs, and well below the >=0.25 of a broken readback).

Run:  python3 quantum/tests/test_qft_verification.py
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


def test_qft_phase():
    print("QFT-1 qft-phase verifies the uniform-superposition target")
    exp = {"n_bits": 3}
    # Real live Kunlun-style readback for QFT|000>: ~128 shots over 8 states.
    real = {"000": 117, "001": 133, "010": 115, "011": 121,
            "100": 138, "101": 122, "110": 128, "111": 150}
    check("uniform readback accepted",
          o._verify_counts(real, "qft-phase", exp, 3) is True)

    # Negative controls: a broken distribution must be rejected.
    half = {"000": 128, "001": 128, "010": 128, "011": 128}  # half support
    check("half-support rejected",
          o._verify_counts(half, "qft-phase", exp, 3) is False)
    skewed = {"000": 1000, "001": 24}
    check("skewed rejected",
          o._verify_counts(skewed, "qft-phase", exp, 3) is False)
    check("one-state rejected",
          o._verify_counts({"000": 1024}, "qft-phase", exp, 3) is False)
    check("empty rejected",
          o._verify_counts({}, "qft-phase", exp, 3) is False)

    # Missing n_bits cannot be verified: must fail closed, not accept.
    check("missing n_bits rejected",
          o._verify_counts(real, "qft-phase", {}, 0) is False)

    # Root-fix guard: the branch must honour the n_bits ARGUMENT (like every
    # other token), not only expected["n_bits"]. A pre-edit run whose expected
    # omits n_bits is judged at the caller-resolved width (readback key width
    # == register width) instead of n=0. This is what let the false-reject
    # recur in four report guards; pin the verifier behaviour directly.
    check("n_bits argument honoured when expected omits it",
          o._verify_counts(real, "qft-phase", {}, 3) is True)


if __name__ == "__main__":
    test_qft_phase()
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)
