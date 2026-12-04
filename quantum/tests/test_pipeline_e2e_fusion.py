#!/usr/bin/env python3
"""End-to-end regression: the four fusion families verify without live Kunlun.

Each family is run through the real pipeline steps 1-4
(model -> generate -> optimize -> code) and the emitted OpenQASM is then
executed on a *fresh local AerSimulator* via the pipeline's own ``_aer_check``.
The assertion is ``ok=True``: the family's own verification token must accept
the local-simulator readback.  This makes the "ok means verified" contract
testable in CI with no network / no Kunlun JWT.

It also cross-checks the analytic target per family:
  grover  token=marked      -> readback concentrated on the marked state (1001)
  qpe     token=qpe-phase   -> readback concentrated on bit_reverse(s=5, m=3)
  qft     token=qft-phase   -> full support + near-uniform (TVDFromUniform small)
  bv      token=secret      -> readback concentrated on the hidden secret (1011)

Run:  python3 quantum/tests/test_pipeline_e2e_fusion.py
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


def _run_to_code(problem, params, template=None):
    """Run steps 1-4 (model, generate, optimize, code) and return the code dict."""
    rid = o.new_run()
    m = o.step_model(problem, params=params, template=template)
    o.save_step(rid, "model", m)
    g = o.step_generate(rid, plan_model=m)
    o.save_step(rid, "generate", g)
    opt = o.step_optimize(rid, plan_model=m, generate=g)
    o.save_step(rid, "optimize", opt)
    c = o.step_code(rid, plan_model=m, generate=g, optimize=opt)
    o.save_step(rid, "code", c)
    return c


def _tvd_uniform(counts, dim):
    total = sum(counts.values())
    if total == 0 or dim <= 0:
        return float("nan")
    p = 1.0 / dim
    return 0.5 * sum(abs(v / total - p) for v in counts.values())


def verify_family(name, problem, params, template, *, expect_peak=None,
                  expect_uniform_dim=None):
    print(f"E2E-{name}")
    code = _run_to_code(problem, params, template)
    qasm = code.get("kunlun_qasm") or code["qasm"]
    expected = code.get("expected", {})
    token = expected.get("token")
    n_bits = expected.get("n_bits", 0)
    res = o._aer_check(qasm, expected)
    counts = res["counts"]
    total = sum(counts.values())
    peak = max(counts, key=counts.get) if counts else None
    peak_frac = (counts.get(peak, 0) / total) if total else 0.0

    check(f"{name}: code emits token={token}",
          token is not None, f"token={token} n_bits={n_bits}")
    check(f"{name}: local Aer ok=True", res["ok"] is True,
          f"ok={res['ok']} peak={peak} ({peak_frac:.1%})")

    if expect_peak is not None:
        # The readback must be dominated by the analytic peak (not just "one
        # nonzero state"): >=50% of shots on the expected basis string.
        check(f"{name}: readback concentrated on {expect_peak}",
              peak == expect_peak and peak_frac >= 0.5,
              f"peak={peak} frac={peak_frac:.1%} (want {expect_peak} >=50%)")
    if expect_uniform_dim is not None:
        support = len([k for k, v in counts.items() if v > 0])
        tvd = _tvd_uniform(counts, expect_uniform_dim)
        check(f"{name}: full support ({expect_uniform_dim} states)",
              support == expect_uniform_dim, f"support={support}")
        check(f"{name}: near-uniform (TVD<=0.15)", tvd <= 0.15, f"TVD={tvd:.3f}")


def verify_negative_controls():
    """The verifier must REJECT a near-uniform readback whose argmax only wins
    the target by noise.  Without the peak-dominance guard, ``ok=True`` would
    rubber-stamp a dead/decoupled circuit that reads back uniform (prob ~1/2^n
    that the target happens to be the tallest bar).  These are the negative
    controls that make the positive family checks meaningful."""
    print("NEG-controls")
    # secret: 16 uniform bars, secret 1011 nudged to argmax by a single shot.
    noise_s = {format(i, "04b"): 62 for i in range(16)}
    noise_s["1011"] = 63
    check("secret: uniform readback with noise-won argmax rejected",
          o._verify_counts(noise_s, "secret", {"secret": 11, "n_bits": 4}, 4)
          is False)
    # marked: same shape for grover's target.
    noise_m = {format(i, "04b"): 62 for i in range(16)}
    noise_m["1001"] = 63
    check("marked: uniform readback with noise-won argmax rejected",
          o._verify_counts(noise_m, "marked", {"marked": 9, "n_bits": 4}, 4)
          is False)
    # qpe-phase: 8 uniform bars, expected peak 5 nudged to argmax by one shot.
    noise_q = {format(i, "03b"): 128 for i in range(8)}
    noise_q["101"] = 129
    check("qpe-phase: uniform readback with noise-won argmax rejected",
          o._verify_counts(noise_q, "qpe-phase",
                           {"expected_peak": 5, "n_bits": 3}, 3)
          is False)
    # qft-phase: a *collapsed* readback (one state ~all shots) is far from the
    # uniform target and must be rejected even though it has "full" argmax.
    collapsed = {"010": 1980, "011": 20}
    check("qft-phase: collapsed readback rejected",
          o._verify_counts(collapsed, "qft-phase", {"n_bits": 3}, 3) is False)
    # qft-phase: half-support (missing states) must be rejected.
    half = {format(i, "03b"): 250 for i in range(4)}
    check("qft-phase: half-support readback rejected",
          o._verify_counts(half, "qft-phase", {"n_bits": 3}, 3) is False)
    # Positive control: a truly dominant target still passes.
    dom = {"1011": 1000, "1010": 24}
    check("secret: dominant target still accepted",
          o._verify_counts(dom, "secret", {"secret": 11, "n_bits": 4}, 4)
          is True)


def main():
    verify_family(
        "grover",
        "search a plasma disruption database for the one marked instability "
        "mode that triggers the disruption",
        {"n_bits": 4, "marked": 9},
        None,
        expect_peak="1001",
    )
    verify_family(
        "qpe",
        "estimate the eigenphase / energy eigenvalue of a Hamiltonian",
        {"n_bits": 3, "phase_s": 5},
        None,
        expect_peak="101",  # bit_reverse(5, 3) = 101
    )
    verify_family(
        "bv",
        "recover the hidden linear response code of the magnetic diagnostic "
        "sensor array",
        {"n_bits": 4, "secret": 11},
        "bernstein-vazirani",
        expect_peak="1011",
    )
    verify_family(
        "qft",
        "extract the frequency spectrum of turbulent density fluctuations in "
        "the plasma edge via the quantum Fourier transform",
        {"n_bits": 3},
        "qft",
        expect_uniform_dim=8,
    )
    verify_negative_controls()


if __name__ == "__main__":
    main()
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)
