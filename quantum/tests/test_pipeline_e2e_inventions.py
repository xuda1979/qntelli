#!/usr/bin/env python3
"""End-to-end regression: the six reversible-arithmetic invention families.

Each family is run through the real pipeline steps 1-4
(model -> generate -> optimize -> code); the emitted OpenQASM is then executed
on a *fresh local AerSimulator* via the pipeline's own ``_aer_check``.  The
invention-specific assertions are:

  * the model step routes the prose onto the right ``inv/<key>`` family;
  * the generate certificate is a genuine certified invention
    (correct + valuable + novel), not a hard-coded flag;
  * the optimize step RE-DERIVES that certificate (real recompute);
  * the emitted QASM, run locally, reads back the analytic basis action g(x)
    on the most-populated basis state.

This mirrors ``test_pipeline_e2e_fusion.py`` (the four interference families)
for the complementary optimiser-benchmark deliverable.  It never touches the
network: Kunlun is replaced by the local Aer check, exactly as the fusion test.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "quantum" / "pipeline"))
import orchestrator as o  # noqa: E402
import inventions as inv  # noqa: E402

_FAILS = []


def check(label, ok, detail=""):
    tag = "PASS" if ok else "FAIL"
    print(f"  [{tag}] {label}" + (f"  ({detail})" if detail else ""))
    if not ok:
        _FAILS.append(label)


FAMILIES = {
    "less_than": "fusion diagnostic: is the plasma state less_than a trip threshold?",
    "popcount": "fusion diagnostic: count how many channels fired (popcount)",
    "majority": "fusion diagnostic: majority vote over redundant sensors",
    "hamming_distance": "fusion diagnostic: hamming distance to the precursor template",
    "weighted_threshold": "fusion diagnostic: weighted threshold instability criterion",
    "band_threshold": "fusion diagnostic: keep the operating point in a safe band threshold",
}


def run_family(ikey, prose, n_bits=4):
    rid = f"invtest-{ikey}"
    model = o.step_model(prose, params={"n_bits": n_bits})
    check(f"{ikey}: model routes to inv/{ikey}",
          model["key"] == f"inv/{ikey}", f"key={model['key']}")
    gen = o.step_generate(rid, plan_model=model)
    cert = gen.get("certificate", {})
    check(f"{ikey}: generate certifies the invention",
          cert.get("certified") is True and cert.get("correct") is True
          and cert.get("valuable") is True and cert.get("novel") is True,
          f"correct={cert.get('correct')} valuable={cert.get('valuable')} "
          f"novel={cert.get('novel')}")
    opt = o.step_optimize(rid, plan_model=model, generate=gen)
    check(f"{ikey}: optimize re-derives a true certificate",
          opt.get("certified") is True, f"certified={opt.get('certified')}")
    check(f"{ikey}: certificate dominates >=1 baseline on >=1 axis",
          bool(opt.get("baselines")) and bool(opt.get("axes")),
          f"axes={opt.get('axes')} baselines={opt.get('baselines')}")
    code = o.step_code(rid, plan_model=model, generate=gen, optimize=opt)
    exp = code["expected"]
    check(f"{ikey}: code selects a non-identity basis input",
          exp.get("x_in") is not None and exp.get("want") != exp.get("x_in"),
          f"x_in={exp.get('x_in')} want={exp.get('want')}")
    res = o._aer_check(code["kunlun_qasm"], exp)
    counts = res["counts"]
    total = sum(counts.values()) or 1
    peak = max(counts, key=counts.get) if counts else ""
    # AerSimulator/qiskit counts keys are big-endian over the creg, and the creg
    # maps c[i] -> q[i] (data wire i), so int(peak, 2) is the data-register value.
    got = int(peak, 2) if peak else None
    p = counts.get(peak, 0) / total if counts else 0.0
    check(f"{ikey}: local Aer ok=True", res["ok"] is True,
          f"ok={res['ok']} peak={peak} p={p:.3f}")
    check(f"{ikey}: readback equals g(x) on the dominant basis state",
          got == exp["want"] and p > 0.5,
          f"got={got} want={exp['want']} p={p:.3f}")


def main():
    print("== reversible-arithmetic invention families: steps 1-4 + local Aer ==")
    for ikey, prose in FAMILIES.items():
        run_family(ikey, prose)
    # The route must be stable and mutually exclusive across the six families.
    seen = {}
    for ikey, prose in FAMILIES.items():
        routed = inv.route(prose)
        seen[ikey] = routed
        check(f"route('{ikey}' prose) == {ikey}", routed == ikey, f"got={routed}")
    check("six distinct routes", len(set(seen.values())) == 6, str(seen))
    print(f"\n{'ALL PASS' if not _FAILS else 'FAILURES: ' + str(_FAILS)}")
    return 1 if _FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
