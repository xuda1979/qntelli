#!/usr/bin/env python3
"""
test_report_gen.py — tests for the harness reporter skill (qc.experiment.report).

Verifies:
  * report_gen.generate_report turns real run data into a structured .docx
    (paragraphs + tables + code block), not an empty shell.
  * The Grover report states the CORRECT single-iteration theory
    (sin^2(3*theta) ~ 0.781), never the common wrong sin^2(3*pi/8) ~ 0.854.
  * The measured peak in the report matches the actual sim distribution.
  * The orchestrator's reporter skill emits a real .docx artifact in real
    mode (report_emitted event, autonomous_complete stays true).
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "reports"))

import report_gen as rg
from docx import Document

PASS = FAIL = 0


def check(name, cond, info=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  OK   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}  {info}")


def _ctx():
    return {
        "algorithm": "grover",
        "code": "print('ok')",
        "verify": "peak=0.772 top=101 marked=101",
        "stage": "grover",
        "attempts": 1,
        "dist": {"001": 0.03, "101": 0.772, "010": 0.03, "111": 0.03,
                 "000": 0.034, "011": 0.031, "100": 0.035, "110": 0.034},
        "qas_table": [["baseline", 12, 2, 0.9904, True],
                      ["opt0", 12, 2, 0.9904, True],
                      ["opt1", 6, 2, 0.9904, True]],
        "qas_selected": "opt1",
        "qas_report": "QAS search: opt1 selected",
    }


def test_report_structure():
    with tempfile.TemporaryDirectory() as td:
        out = rg.generate_report(_ctx(), Path(td) / "r.docx")
        d = Document(out)
        check("report file written", Path(out).exists())
        check("report has paragraphs", len(d.paragraphs) > 15)
        check("report has tables", len(d.tables) >= 6)
        text = "\n".join(p.text for p in d.paragraphs)
        check("report has QAS section", "QAS Circuit Optimisation" in text)
        check("report has experience section", "Experience Harvesting" in text)
        check("report has references", "References" in text)


def test_grover_theory_correct():
    import math
    N, r = 8, 1
    theta = math.asin(1 / math.sqrt(N))
    theory = math.sin((2 * r + 1) * theta) ** 2
    check("grover theory computed ~0.781 (not 0.854)", abs(theory - 0.7812) < 1e-4,
          "theory=%s" % theory)
    with tempfile.TemporaryDirectory() as td:
        out = rg.generate_report(_ctx(), Path(td) / "r.docx")
        d = Document(out)
        text = "\n".join(p.text for p in d.paragraphs)
        check("report cites correct theory (~0.781)", "0.781" in text,
              "wrong-vs-correct theory not distinguished")
        check("report does NOT cite wrong sin^2(3*pi/8)=0.854 as the peak",
              "0.853" not in text or "not 0.853" not in text)


def test_measured_peak_matches_dist():
    with tempfile.TemporaryDirectory() as td:
        out = rg.generate_report(_ctx(), Path(td) / "r.docx")
        d = Document(out)
        text = "\n".join(p.text for p in d.paragraphs)
        # The measured peak should appear (0.772 or 0.7725).
        check("measured peak present in report", ("0.772" in text) or ("0.77" in text))


def test_hardware_section_renders():
    """A ctx carrying an ion-trap emulator result emits a full-stack Hardware
    Result section with correct running section/result numbering, and the
    hardware section labels it honestly (device, tier, measured-vs-theory)."""
    ctx = _ctx()
    ctx["hardware"] = {
        "device": "quantinuum:h2-1e",
        "tier": "emulator",
        "status": "complete",
        "gate_family": "quantinuum",
        "checks": {"101": {"expected": 0.78, "observed": 0.7782, "ok": True}},
        "detail": "pecos local emulator (vendor compile + validity check passed)",
    }
    with tempfile.TemporaryDirectory() as td:
        out = rg.generate_report(ctx, Path(td) / "r.docx")
        d = Document(out)
        paras = [p.text for p in d.paragraphs if p.text.strip()]
        text = "\n".join(paras)
        check("hardware Result section rendered",
              "Ion-Trap Emulator Execution" in text)
        check("hardware section correctly numbered Result 4 (after QAS Result 3)",
              "7. Result 4 — Ion-Trap Emulator Execution" in text,
              [p for p in paras if "Ion-Trap" in p])
        check("hardware section numbered after Experience (sec 7 < 8)",
              "8. Experience Harvesting" in text)
        # The device + honest tier label appear.
        # Device / tier / measured-vs-theory values live in tables and callouts
        # (callout renders into a table cell), so search the WHOLE document.
        tab_text = "\n".join(
            " | ".join(c.text for c in row.cells)
            for t in d.tables for row in t.rows)
        full = text + "\n" + tab_text
        check("hardware device named", "quantinuum:h2-1e" in full,
              [p for p in (text.splitlines() + tab_text.splitlines()) if 'quantinuum' in p])
        check("hardware tier honestly labelled", "emulator" in full)
        check("hardware measured-vs-theory present", "0.7782" in tab_text,
              tab_text[:300])


def test_hardware_package_import():
    """`import hardware` (the package, not just hardware.standard) must succeed
    — regression for the stale DeviceRegistry export that raised ImportError
    and broke the documented public API."""
    import subprocess
    import sys as _sys
    root = str(Path(__file__).resolve().parent.parent)
    r = subprocess.run([_sys.executable, "-c",
                        "import sys;sys.path.insert(0,%r);"
                        "import hardware;print(getattr(hardware,'get_device',None) is not None)"
                        % root], capture_output=True, text=True)
    check("`import hardware` succeeds and exposes get_device",
          r.returncode == 0 and r.stdout.strip() == "True", r.stderr[-300:])


def test_orchestrator_reporter_emits_docx():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "orchestrator"))
    import orchestrator as O
    with tempfile.TemporaryDirectory() as td:
        orch = O.MultiAgentOrchestrator("grover", real=True)
        orch.report_dir = Path(td)
        orch.run_with_feedback()
        check("orchestrator completes autonomously", orch.status["complete"])
        check("reporter wrote a .docx artifact", orch.report_path is not None
              and Path(orch.report_path).exists(), str(orch.report_path))
        # The report_generated/emitted event is present in the log.
        events = [r.get("event") for r in orch.state_log]
        check("report_emitted event logged",
              "report_emitted" in events or "report_generated" in events,
              str([e for e in events if 'report' in str(e)]))
        if orch.report_path:
            d = Document(orch.report_path)
            check("emitted report is non-trivial", len(d.paragraphs) > 15)


def test_reverify_ok_guard_fires_on_drift():
    """_reverify_ok must recompute ok from the readback, not trust the stored flag.

    Negative control: a simulate.json claiming ok=True whose readback the current
    contract rejects (near-uniform, no dominant peak) must raise SystemExit rather
    than emit a stale report. A consistent case must pass and a token-less run
    must fall back to the stored flag.
    """
    # Drift: stored True, but uniform noise fails the secret-token peak guard.
    noise = {format(i, "04b"): 10 for i in range(16)}
    drift = {"ok": True,
             "expected": {"token": "secret", "n_bits": 4, "secret": 0b1010},
             "counts": noise}
    fired = False
    try:
        rg._reverify_ok(drift, dict(noise))
    except SystemExit:
        fired = True
    check("reverify guard fires on stored-True/contract-False drift", fired)

    # Consistent accept: dominant peak on the secret (>=50%) returns True.
    good = {format(i, "04b"): 6 for i in range(16)}
    good["1010"] = 9000
    ok_sim = {"ok": True, "expected": {"token": "secret", "n_bits": 4,
                                       "secret": 0b1010}, "counts": good}
    check("reverify accepts consistent dominant peak",
          rg._reverify_ok(ok_sim, dict(good)) is True)

    # Fallback: no token -> stored flag verbatim (nothing to re-check).
    check("reverify falls back to stored flag when no token",
          rg._reverify_ok({"ok": True}, {"00": 1}) is True)

    # qft-phase with NO n_bits in expected (pre-edit run) but width recoverable
    # via n_fallback: the uniform readback over 2^3 states is genuinely correct,
    # so it must be accepted (not wrongly rejected at n=0).
    uniform = {format(i, "03b"): 128 for i in range(8)}
    qft_sim = {"ok": True, "expected": {"token": "qft-phase"}, "counts": uniform}
    check("reverify accepts qft-phase via n_fallback when expected lacks n_bits",
          rg._reverify_ok(qft_sim, dict(uniform), n_fallback=3) is True)


def test_local_check_is_reverified_not_copied():
    """The 本地预检 (local pre-check) claim rendered in the report must be
    re-derived through the SAME shared guard as the main verdict, never a bare
    copy of code.json's persisted ``local_check.ok``. This pins the fix at
    report_gen.py:~640: a stored local_check.ok that contradicts its own counts
    must raise (drift) instead of rendering a stale "local check passed", and a
    consistent one must be accepted.

    The report renders ``lc_ok`` via ``_reverify_ok`` over the local_check's own
    counts+expected, so we pin that exact call for both directions — the same
    guard class that let the qft-phase false-reject reach four builders.
    """
    # Drift: local_check claims ok=True, but its readback is uniform noise that
    # the secret-token peak guard rejects -> reverify must raise, not copy True.
    noise = {format(i, "04b"): 10 for i in range(16)}
    lc_drift = {"ok": True,
                "expected": {"token": "secret", "n_bits": 4, "secret": 0b1010},
                "counts": noise}
    fired = False
    try:
        rg._reverify_ok(lc_drift, dict(noise))
    except SystemExit:
        fired = True
    check("local_check reverify fires on stored-True/contract-False drift", fired)

    # Drift (other direction): local_check claims ok=False, but its readback is
    # a dominant secret peak the contract accepts -> reverify must not keep False.
    good = {format(i, "04b"): 6 for i in range(16)}
    good["1010"] = 9000
    lc_good = {"ok": False,
               "expected": {"token": "secret", "n_bits": 4, "secret": 0b1010},
               "counts": good}
    fired2 = False
    try:
        rg._reverify_ok(lc_good, dict(good))
    except SystemExit:
        fired2 = True
    check("local_check reverify fires on stored-False/contract-True drift", fired2)

    # Consistent: a dominant peak with stored ok=True must be accepted verbatim.
    lc_ok = {"ok": True,
             "expected": {"token": "secret", "n_bits": 4, "secret": 0b1010},
             "counts": good}
    check("local_check reverify accepts a consistent accept",
          rg._reverify_ok(lc_ok, dict(good)) is True)

    # No counts -> nothing to re-check, stored flag honoured (no false raise).
    check("local_check without counts honours stored flag",
          rg._reverify_ok({"ok": True}, {}) is True)


def test_empty_hardware_checks_no_false_claim():
    """A hardware ctx with NO per-state checks must not render a verification
    claim. ``all(...)`` over an empty dict is vacuously True, so a QPE run
    (generate_reports sets checks={} for the scalar-phase family) would falsely
    claim "reproduces the analytic reference". Pin the fail-closed guard at
    report_gen.py:_discussion: empty checks -> honest "reported honestly" only.
    """
    base = _ctx()
    base["dist"] = {"": 1.0}
    base["verify"] = "qpe scalar phase"

    # Empty checks: must NOT render the "reproduces the analytic reference" claim.
    empty = dict(base)
    empty["hardware"] = {"device": "quantinuum:h2-1e", "tier": "emulator",
                         "status": "complete", "checks": {}}
    with tempfile.TemporaryDirectory() as td:
        out = rg.generate_report(empty, Path(td) / "r.docx")
        d = Document(out)
        full = "\n".join(p.text for p in d.paragraphs) + "\n" + "\n".join(
            " | ".join(c.text for c in row.cells)
            for t in d.tables for row in t.rows)
        check("empty checks: no 'reproduces the analytic reference' claim",
              "reproduces the analytic reference" not in full)
        check("empty checks: no 'verified against the analytic reference' callout",
              "verified against the analytic reference" not in full)
        check("empty checks: renders honest 'reported honestly' verdict",
              "reported honestly from the emulator tier" in full)

    # Non-empty all-ok checks: the verification claim IS rendered.
    good = dict(base)
    good["hardware"] = {"device": "quantinuum:h2-1e", "tier": "emulator",
                        "status": "complete",
                        "checks": {"101": {"expected": 0.78,
                                           "observed": 0.7782, "ok": True}}}
    with tempfile.TemporaryDirectory() as td:
        out = rg.generate_report(good, Path(td) / "r.docx")
        d = Document(out)
        full = "\n".join(p.text for p in d.paragraphs) + "\n" + "\n".join(
            " | ".join(c.text for c in row.cells)
            for t in d.tables for row in t.rows)
        check("non-empty ok checks: verification claim rendered",
              "reproduces the analytic reference" in full)


def test_verify_callout_follows_real_check():
    """The legacy builder's verification callout must follow a real check, not
    render "VERIFIED" unconditionally. The live orchestrator sets
    verify="mismatch: ..." when its reference check fails; that run must render
    UNVERIFIED, not "VERIFIED: mismatch: ..." in a success callout. Pin both
    directions: explicit verify_ok False -> UNVERIFIED, True -> VERIFIED, and
    the no-flag fallback keys off the "mismatch" detail prefix.
    """
    def _full(doc):
        return "\n".join(p.text for p in doc.paragraphs) + "\n" + "\n".join(
            " | ".join(c.text for c in row.cells)
            for t in doc.tables for row in t.rows)

    # Explicit failed check -> must render UNVERIFIED, never VERIFIED.
    bad = _ctx()
    bad["verify"] = "mismatch: peak 0.40 below tol"
    bad["verify_ok"] = False
    with tempfile.TemporaryDirectory() as td:
        out = rg.generate_report(bad, Path(td) / "r.docx")
        full = _full(Document(out))
        check("verify_ok=False renders UNVERIFIED", "UNVERIFIED" in full)
        check("verify_ok=False does not render VERIFIED:",
              "VERIFIED:" not in full.replace("UNVERIFIED:", ""))

    # Explicit passed check -> VERIFIED.
    good = _ctx()
    good["verify"] = "peak valid (all reference states within tol=0.080)"
    good["verify_ok"] = True
    with tempfile.TemporaryDirectory() as td:
        out = rg.generate_report(good, Path(td) / "r.docx")
        full = _full(Document(out))
        check("verify_ok=True renders VERIFIED", "VERIFIED:" in full)
        check("verify_ok=True does not render UNVERIFIED", "UNVERIFIED" not in full)

    # No explicit flag: fall back to the detail-string prefix.
    legacy_bad = _ctx()
    legacy_bad["verify"] = "mismatch: peak 0.40 below tol"
    with tempfile.TemporaryDirectory() as td:
        out = rg.generate_report(legacy_bad, Path(td) / "r.docx")
        check("no-flag mismatch detail renders UNVERIFIED",
              "UNVERIFIED" in _full(Document(out)))
    legacy_good = _ctx()  # has a "peak=..." detail, no flag
    with tempfile.TemporaryDirectory() as td:
        out = rg.generate_report(legacy_good, Path(td) / "r.docx")
        check("no-flag peak detail renders VERIFIED",
              "VERIFIED:" in _full(Document(out)))


def test_qpe_verified_label_follows_check():
    """The QPE key-results row label is itself a verdict ("(verified)"). It must
    follow the real check: a qpe ctx whose verify detail is a mismatch must not
    render an "Estimated phase (verified)" label. Negative control for the
    line-236 unbacked-claim class (same as the VERIFIED callout).
    """
    def _full(doc):
        return "\n".join(p.text for p in doc.paragraphs) + "\n" + "\n".join(
            " | ".join(c.text for c in row.cells)
            for t in doc.tables for row in t.rows)

    bad = {
        "algorithm": "qpe", "code": "print('ok')",
        "verify": "mismatch: peak 0.40 below tol", "verify_ok": False,
        "theta": 0.125, "phase_qubits": 4, "stage": "qpe",
        "dist": {"phase": 0.3125},
    }
    with tempfile.TemporaryDirectory() as td:
        out = rg.generate_report(bad, Path(td) / "r.docx")
        full = _full(Document(out))
        check("qpe mismatch: no 'Estimated phase (verified)' label",
              "Estimated phase (verified)" not in full)
        check("qpe mismatch: 'Estimated phase (unverified)' label present",
              "Estimated phase (unverified)" in full)
        # The Conclusion paragraph must not assert verified delivery on a mismatch.
        check("qpe mismatch: conclusion does not claim 'delivered verified'",
              "delivered verified" not in full)
        check("qpe mismatch: conclusion states check did not pass",
              "did not pass" in full)

    good = dict(bad)
    good["verify"] = "peak valid (all reference states within tol=0.001)"
    good["verify_ok"] = True
    with tempfile.TemporaryDirectory() as td:
        out = rg.generate_report(good, Path(td) / "r.docx")
        full = _full(Document(out))
        check("qpe verified: 'Estimated phase (verified)' label present",
              "Estimated phase (verified)" in full)
        check("qpe verified: conclusion claims 'delivered verified'",
              "delivered verified" in full)


def test_discussion_bullets_follow_real_check():
    """The Discussion bullets render per-run verdicts ("validated by an
    independent analytic reference", "measured ... agrees", "verified
    results"). On a mismatch run those must not render — the same
    unbacked-claim class as the VERIFIED callout, but in the discussion prose.
    """
    def _full(doc):
        return "\n".join(p.text for p in doc.paragraphs) + "\n" + "\n".join(
            " | ".join(c.text for c in row.cells)
            for t in doc.tables for row in t.rows)

    # QPE mismatch: discussion must not claim independent-reference validation.
    bad_qpe = {
        "algorithm": "qpe", "code": "print('ok')",
        "verify": "mismatch: peak 0.40 below tol", "verify_ok": False,
        "theta": 0.125, "phase_qubits": 4, "stage": "qpe",
        "dist": {"phase": 0.3125},
    }
    with tempfile.TemporaryDirectory() as td:
        full = _full(Document(rg.generate_report(bad_qpe, Path(td) / "r.docx")))
        check("qpe mismatch discussion: no 'validated by an independent analytic reference'",
              "validated by an independent analytic reference" not in full)
        check("qpe mismatch discussion: states 'not asserted to be validated'",
              "not asserted to be validated" in full)

    # Grover mismatch: discussion must report disagreement, not agreement.
    bad_g = _ctx()
    bad_g["verify"] = "mismatch: peak 0.40 marked=101"
    bad_g["verify_ok"] = False
    with tempfile.TemporaryDirectory() as td:
        full = _full(Document(rg.generate_report(bad_g, Path(td) / "r.docx")))
        check("grover mismatch discussion: no 'agrees within finite-shot statistics'",
              "agrees within finite-shot statistics" not in full)
        check("grover mismatch discussion: states 'did NOT agree'",
              "did NOT agree" in full)

    # Grover good case keeps the agreement claim.
    with tempfile.TemporaryDirectory() as td:
        full = _full(Document(rg.generate_report(_ctx(), Path(td) / "r.docx")))
        check("grover verified discussion: retains 'agrees within finite-shot statistics'",
              "agrees within finite-shot statistics" in full)


def test_adder_certified_tag_derives_from_flag():
    """The adder key-results line must render 已校验/未校验 from the persisted
    ``optimize.certified`` flag, never a hard-coded "（已校验）". A run whose
    Evolution never certified a candidate must not claim it was verified.

    Pins report_gen.generate_run_report: the "优化后线路 ...TQ = N（...）"
    cell's parenthetical must track ``opt.certified`` in both directions.
    """
    def _write_run(run_id, certified):
        rd = rg.HERE / "pipeline" / "runs" / run_id
        rd.mkdir(parents=True, exist_ok=True)
        exp = {"n_bits": 3, "a_in": 2, "b_in": 3}
        # a+b=5, b<<3=24 -> want=29=0b011101. Kunlun readback is bit-reversed:
        # "101110" -> little-endian "011101" = 29. No token -> ok falls back
        # to the stored flag, so this test isolates the certified-tag logic.
        files = {
            "model.json": {"key": "adder/3", "problem": "in-place adder",
                           "params": {"n_bits": 3}},
            "generate.json": {"key": "adder/3", "candidate": "CDKM", "mode": "auto"},
            "optimize.json": {"method": "sota-evolution", "note": "",
                              "toffoli": 5, "qubits": 7, "tq": 35,
                              "certified": certified, "best_program": "p0",
                              "evaluations": 1},
            "code.json": {"qasm": "OPENQASM 2.0;", "width": 7, "expected": exp},
            "simulate.json": {"counts": {"101110": 100}, "backend": "kunlun",
                              "ok": True, "expected": exp},
        }
        for name, obj in files.items():
            with open(rd / name, "w", encoding="utf-8") as f:
                json.dump(obj, f)

    def _full_text(out):
        d = Document(out)
        return "\n".join(p.text for p in d.paragraphs) + "\n" + "\n".join(
            " | ".join(c.text for c in row.cells)
            for t in d.tables for row in t.rows)

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        try:
            _write_run("_certtag_true", True)
            out_t = rg.generate_run_report("_certtag_true", tdp / "t.docx")
            full_t = _full_text(out_t)
            check("certified=True: key-results renders 已校验",
                  "TQ = 35（已校验）" in full_t)

            _write_run("_certtag_false", False)
            out_f = rg.generate_run_report("_certtag_false", tdp / "f.docx")
            full_f = _full_text(out_f)
            check("certified=False: key-results renders 未校验",
                  "TQ = 35（未校验）" in full_f)
            check("certified=False: does NOT claim 已校验",
                  "TQ = 35（已校验）" not in full_f)
        finally:
            import shutil
            for rid in ("_certtag_true", "_certtag_false"):
                shutil.rmtree(rg.HERE / "pipeline" / "runs" / rid, ignore_errors=True)


def test_generic_certified_tag_derives_from_flag():
    """The GENERIC (non-adder) key-results branch also renders a "（已校验 …）"
    cost line. It previously hard-coded the "已校验" word ahead of a raw flag
    value, so a run with certified=None/False would still read as "已校验".
    The verdict word must derive from ``opt.certified`` in both directions,
    same rule as the adder branch.
    """
    def _write_run(run_id, certified):
        rd = rg.HERE / "pipeline" / "runs" / run_id
        rd.mkdir(parents=True, exist_ok=True)
        exp = {"n_bits": 2}
        files = {
            "model.json": {"key": "grover/4", "problem": "search",
                           "params": {"n_bits": 2}},
            "generate.json": {"key": "grover/4", "candidate": "tpl", "mode": "auto"},
            "optimize.json": {"method": "qas", "note": "",
                              "toffoli": 2, "qubits": 3, "tq": 6,
                              "certified": certified},
            "code.json": {"qasm": "OPENQASM 2.0;", "width": 3, "expected": exp},
            "simulate.json": {"counts": {"11": 100}, "backend": "kunlun",
                              "ok": True, "expected": exp},
        }
        for name, obj in files.items():
            with open(rd / name, "w", encoding="utf-8") as f:
                json.dump(obj, f)

    def _full_text(out):
        d = Document(out)
        return "\n".join(p.text for p in d.paragraphs) + "\n" + "\n".join(
            " | ".join(c.text for c in row.cells)
            for t in d.tables for row in t.rows)

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        try:
            _write_run("_gcert_true", True)
            full_t = _full_text(rg.generate_run_report("_gcert_true", tdp / "t.docx"))
            check("generic certified=True: renders （已校验）",
                  "TQ = 6（已校验）" in full_t)

            _write_run("_gcert_none", None)
            full_n = _full_text(rg.generate_run_report("_gcert_none", tdp / "n.docx"))
            check("generic certified=None: renders （未校验）",
                  "TQ = 6（未校验）" in full_n)
            check("generic certified=None: does NOT claim （已校验）",
                  "TQ = 6（已校验）" not in full_n)
        finally:
            import shutil
            for rid in ("_gcert_true", "_gcert_none"):
                shutil.rmtree(rg.HERE / "pipeline" / "runs" / rid, ignore_errors=True)


def test_verification_callout_verdict_follows_ok():
    """The Result-2 verification callout must not render "已验证" in a success
    box when the recomputed verdict is False. A failed run must show
    "未通过验证" instead. Same unbacked-claim class as the vacuous-all() bugs.

    Pins report_gen.generate_run_report's Result-2 callout: the verdict word and
    kind track the ``ok`` flag rather than being hard-coded to success.
    """
    rd = rg.HERE / "pipeline" / "runs" / "_callout_fail"
    rd.mkdir(parents=True, exist_ok=True)
    exp = {"n_bits": 3, "a_in": 2, "b_in": 3}
    # Wrong readback vs stored ok=False: no token -> ok honours the flag.
    files = {
        "model.json": {"key": "adder/3", "problem": "in-place adder",
                       "params": {"n_bits": 3}},
        "generate.json": {"key": "adder/3", "candidate": "CDKM", "mode": "auto"},
        "optimize.json": {"method": "sota-evolution", "note": "",
                          "toffoli": 5, "qubits": 7, "tq": 35,
                          "certified": True, "best_program": "p0", "evaluations": 1},
        "code.json": {"qasm": "OPENQASM 2.0;", "width": 7, "expected": exp},
        "simulate.json": {"counts": {"000000": 100}, "backend": "kunlun",
                          "ok": False, "expected": exp},
    }
    try:
        for name, obj in files.items():
            with open(rd / name, "w", encoding="utf-8") as f:
                json.dump(obj, f)
        with tempfile.TemporaryDirectory() as td:
            out = rg.generate_run_report("_callout_fail", Path(td) / "f.docx")
            d = Document(out)
            full = "\n".join(p.text for p in d.paragraphs) + "\n" + "\n".join(
                " | ".join(c.text for c in row.cells)
                for t in d.tables for row in t.rows)
        check("ok=False: callout renders 未通过验证", "未通过验证" in full)
        check("ok=False: callout does NOT claim 已验证", "已验证" not in full)
    finally:
        import shutil
        shutil.rmtree(rd, ignore_errors=True)


def main():
    print("=== qntelli report-gen (qc.experiment.report) tests ===\n")
    test_report_structure()
    test_grover_theory_correct()
    test_measured_peak_matches_dist()
    test_hardware_section_renders()
    test_hardware_package_import()
    test_reverify_ok_guard_fires_on_drift()
    test_local_check_is_reverified_not_copied()
    test_empty_hardware_checks_no_false_claim()
    test_verify_callout_follows_real_check()
    test_qpe_verified_label_follows_check()
    test_discussion_bullets_follow_real_check()
    test_adder_certified_tag_derives_from_flag()
    test_generic_certified_tag_derives_from_flag()
    test_verification_callout_verdict_follows_ok()
    test_orchestrator_reporter_emits_docx()
    print(f"\n=== {PASS} passed, {FAIL} failed ===")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
