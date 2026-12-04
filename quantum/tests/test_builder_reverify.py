#!/usr/bin/env python3
"""test_builder_reverify.py — permanent guards for the reports/build_*.py
drift-guard.

The three case-study builders (fusion / operator / adder) each expose a
``reverify(sim)`` that recomputes a persisted simulate-ok under the *current*
verifier contract instead of trusting the frozen ``ok`` flag, so a published
ok=True can never go stale if the verifier tightens. After the four near-
identical copies were consolidated onto one shared helper
(``orchestrator._reverify_persisted_ok``), this test locks the delegation so a
future edit cannot reintroduce the qft-phase n_bits false-reject — or silently
drop the guard — in any one builder.

Checks, per builder:
  * DRIFT: a stored ok=True whose readback the live contract rejects (secret
    token over near-uniform noise) raises SystemExit instead of publishing.
  * ACCEPT: a dominant secret peak returns True.
  * QFT-NO-NBITS: a qft-phase readback whose expected omits n_bits is accepted
    (width recovered from the readback key width), never wrongly rejected at
    n=0.

Script-style harness (matches the other quantum/tests/*.py): prints PASS/FAIL
and exits 1 on any failure.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

QNT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(QNT / "quantum" / "pipeline"))

PASS = FAIL = 0


def check(name, cond, info=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  OK   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}  {info}")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


BUILDERS = {
    "fusion": QNT / "reports" / "build_fusion_case_study.py",
    "operator": QNT / "reports" / "build_operator_report.py",
    "adder": QNT / "reports" / "build_report_adder_sota.py",
}


def _fires_on_drift(reverify):
    # Stored True but near-uniform noise fails the secret-token peak guard.
    noise = {format(i, "04b"): 10 for i in range(16)}
    drift = {"ok": True,
             "expected": {"token": "secret", "n_bits": 4, "secret": 0b1010},
             "counts": noise}
    try:
        reverify(drift)
        return False
    except SystemExit:
        return True


def _accepts_dominant(reverify):
    good = {format(i, "04b"): 6 for i in range(16)}
    good["1010"] = 9000
    sim = {"ok": True, "expected": {"token": "secret", "n_bits": 4,
                                    "secret": 0b1010}, "counts": good}
    try:
        return reverify(sim) is True
    except SystemExit:
        return False


def _accepts_qft_no_nbits(reverify):
    uniform = {format(i, "03b"): 128 for i in range(8)}
    sim = {"ok": True, "expected": {"token": "qft-phase"}, "counts": uniform}
    try:
        return reverify(sim) is True
    except SystemExit:
        return False


def main():
    print("=== builder reverify (drift-guard) tests ===\n")
    for label, path in BUILDERS.items():
        try:
            m = _load(path, "build_" + label + "_reverify")
        except Exception as e:  # noqa: BLE001 - import failure is a real FAIL
            check(f"{label}: builder imports", False, repr(e))
            continue
        check(f"{label}: exposes reverify()", callable(getattr(m, "reverify", None)))
        if not callable(getattr(m, "reverify", None)):
            continue
        rv = m.reverify
        check(f"{label}: reverify fires on stored-True/contract-False drift",
              _fires_on_drift(rv))
        check(f"{label}: reverify accepts consistent dominant peak",
              _accepts_dominant(rv))
        check(f"{label}: reverify accepts qft-phase lacking n_bits",
              _accepts_qft_no_nbits(rv))
    print(f"\n=== {PASS} passed, {FAIL} failed ===")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
