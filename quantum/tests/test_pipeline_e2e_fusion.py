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


def verify_dj(name, params, *, expect_token):
    """Deutsch-Jozsa: constant oracles read back input register = 0^n (p0 ~ 1);
    balanced oracles concentrate on a nonzero state (p0 ~ 0).  Both must satisfy
    the family's own token so the DJ decision (commit 7908caf) stays guarded."""
    label = f"{name}[{params.get('kind')}]"
    print(f"E2E-{label}")
    code = _run_to_code(
        "distinguish a constant from a balanced oracle via the "
        "Deutsch-Jozsa algorithm", params=params, template=None)
    qasm = code.get("kunlun_qasm") or code["qasm"]
    expected = code.get("expected", {})
    token = expected.get("token")
    n_bits = expected.get("n_bits", 0)
    res = o._aer_check(qasm, expected)
    counts = res["counts"]
    total = sum(counts.values()) or 1
    p0 = sum(v for k, v in counts.items() if int(k, 2) == 0) / total

    check(f"{label}: code emits token={token}",
          token == expect_token, f"token={token} (want {expect_token})")
    check(f"{label}: local Aer ok=True", res["ok"] is True,
          f"ok={res['ok']} p0={p0:.3f}")
    if expect_token == "constant":
        check(f"{label}: input register ~0^n (p0>0.5)", p0 > 0.5, f"p0={p0:.3f}")
    else:
        check(f"{label}: input register ~nonzero (p0<=0.15)", p0 <= 0.15,
              f"p0={p0:.3f}")


def verify_live_artifacts():
    """Re-verify each persisted live Kunlun readback (the exact artifacts the
    fusion report cites) under the *current* verifier.  This keeps the report's
    'verified' claim honest as the contract tightens: a readback that passed an
    older, weaker verifier must still pass now.  Both endiannesses are tried;
    the suite skips cleanly if a run dir is absent (fresh checkout)."""
    print("LIVE-artifacts")
    runs_dir = ROOT / "quantum" / "pipeline" / "runs"
    families = [
        ("fusion-grover", "grover"),
        ("fusion-qft", "qft"),
        ("fusion-bv", "bv"),
        ("20261203-221546-1be157", "qpe"),
    ]
    found = 0
    for run_id, name in families:
        d = runs_dir / run_id
        if not (d / "code.json").exists() or not (d / "simulate.json").exists():
            print(f"  [SKIP] {name}: run dir {run_id} absent")
            continue
        found += 1
        code = json.loads((d / "code.json").read_text())
        sim = json.loads((d / "simulate.json").read_text())
        expected = code["expected"]
        token = expected["token"]
        n_bits = expected.get("n_bits", 0)
        counts = {k: int(v) for k, v in sim["counts"].items()}
        counts_le = {k: int(v) for k, v in sim.get("counts_le", {}).items()}
        ok_raw = o._verify_counts(counts, token, expected, n_bits)
        ok_le = (o._verify_counts(counts_le, token, expected, n_bits)
                 if counts_le else None)
        check(f"{name}: persisted readback still verified under current contract",
              ok_raw or bool(ok_le),
              f"token={token} raw_ok={ok_raw} le_ok={ok_le}")
    if found == 0:
        print("  [INFO] no live run dirs present; skipped")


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
    # balanced (DJ): a dead/decoupled circuit reads back uniform, whose p0 =
    # 1/2^n would slip under the old ``p0 <= 0.5`` rule.  The balanced token
    # must also demand a distribution far from uniform (tvd >= 0.4).
    noise_b = {format(i, "03b"): 250 for i in range(8)}
    check("balanced: uniform readback rejected",
          o._verify_counts(noise_b, "balanced", {"n_bits": 3}, 3) is False)
    # Positive control: a truly dominant target still passes.
    dom = {"1011": 1000, "1010": 24}
    check("secret: dominant target still accepted",
          o._verify_counts(dom, "secret", {"secret": 11, "n_bits": 4}, 4)
          is True)


def verify_aer_check_negative_controls():
    """``_aer_check`` produces the persisted ``local_check.ok`` the report
    renders as the 本地预检 (local pre-check) claim.  Every family test above
    only pins the *accept* side, so a blind-True regression there would render
    a false "local check passed".  Pin the negative side directly: the same
    circuit read back under a mismatched expected/token must be rejected."""
    print("NEG-aer-check")
    mods = o._import_qac()
    al = mods["al"]
    # A constant-0 DJ oracle reads back input register ~0^n.  Judged as the
    # *balanced* token (which demands p0<=0.15 + far-from-uniform) it must fail.
    qasm = o.circuit_to_qasm(al.build_deutsch_jozsa(3, kind="constant0"),
                             measure_wires=list(range(3)))
    check("aer: constant0 circuit judged balanced-token rejected",
          o._aer_check(qasm, {"token": "balanced", "n_bits": 3})["ok"] is False)
    check("aer: constant0 circuit judged constant-token accepted",
          o._aer_check(qasm, {"token": "constant", "n_bits": 3})["ok"] is True)
    # A BV oracle for secret 11 read back against the wrong secret must fail.
    qasm_bv = o.circuit_to_qasm(al.build_bernstein_vazirani(4, 11),
                                measure_wires=list(range(4)))
    check("aer: bv secret=11 judged secret=5 rejected",
          o._aer_check(qasm_bv, {"token": "secret", "secret": 5,
                                 "n_bits": 4})["ok"] is False)
    check("aer: bv secret=11 judged secret=11 accepted",
          o._aer_check(qasm_bv, {"token": "secret", "secret": 11,
                                 "n_bits": 4})["ok"] is True)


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
    verify_dj("deutsch-jozsa", params={"n_bits": 3, "kind": "parity"},
              expect_token="balanced")
    verify_dj("deutsch-jozsa", params={"n_bits": 3, "kind": "constant0"},
              expect_token="constant")
    verify_dj("deutsch-jozsa", params={"n_bits": 3, "kind": "constant1"},
              expect_token="constant")
    verify_family(
        "adder",
        "add two n-bit classical inputs on an in-place quantum adder "
        "(CDKM ripple-carry), a+b mod 2^n read from the a register",
        {"n_bits": 3, "a_in": 2, "b_in": 3},
        "adder",
        # expected full register = (a+b) | (b << n) = 5 | (3<<3) = 29 = 011101
        expect_peak="011101",
    )
    verify_negative_controls()
    verify_aer_check_negative_controls()
    verify_live_artifacts()


if __name__ == "__main__":
    main()
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)
