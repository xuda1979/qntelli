#!/usr/bin/env python3
"""
qntelli GUI worker - runs harness operations in an isolated subprocess so that
a crash (e.g. a C-extension segfault in quantum simulation) cannot take down
the GUI server. Called by gui_app.py via subprocess with a JSON payload on
stdin; writes a JSON result on stdout.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUANTUM = HERE.parent
ROOT = QUANTUM.parent  # project root, so `import quantum.pipeline...` works
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(QUANTUM))

# Ensure the model-endpoint env (base URL + API key) is populated exactly like
# the CLI launchers. When spawned by gui_app.py the env is already inherited and
# this is a no-op (idempotent); when run standalone this lets the online solve
# reach a real model for general/custom questions. Idempotent + respects
# caller-set env; QNTELLI_GUI_NO_AUTOCONFIG=1 opts out.
sys.path.insert(0, str(HERE))
import envcfg  # noqa: E402
envcfg.configure_endpoint()


def op_qas(experiment: str) -> dict:
    import qas_agent
    from orchestrator.orchestrator import _build_circuit, _REFERENCE
    qc = _build_circuit(experiment)
    ref = _REFERENCE.get(experiment)
    res = qas_agent.qas_search(circuit=qc, ref=ref, tol=0.08, shots=2000,
                               max_depth=None, max_2q=None)
    return {"rc": 0, "result": res}


def op_solve(question: str, online: bool) -> dict:
    """Run the one-enter solver in this isolated subprocess. The model-backed
    (online) path for general questions RUNS generated quantum code (importing
    qiskit/qiskit_aer C-extensions) — a segfault there must never take down the
    GUI server, so it runs here, crash-isolated from the server.

    Mirrors gui_app.api.solver_solve: related-family questions always use the
    offline golden (never require a model); general/custom questions use the
    online path when requested AND an endpoint is configured, else a clear
    no-endpoint error."""
    import solve
    try:
        cls = solve.classify(question)
        has_golden = cls.get("ref_type") is not None
    except Exception:
        has_golden = False
    if has_golden:
        # Supported family → always offline golden (no model needed).
        res = solve.solve(question, mode="qntelli", offline=True)
        res["solve_mode"] = "offline-golden"
        return {"rc": 0, "result": res}
    # GENERAL / CUSTOM question → auto-online when an endpoint is configured
    # (so clicking Solve in the GUI actually produces code), else a clear,
    # non-silent error. `online` still forces/permits this even if the caller
    # didn't explicitly request it.
    if not solve.BASE_URL or not solve.API_KEY:
        return {"rc": 0, "result": {
            "ok": False, "attempts": 0, "stage": "no-endpoint",
            "detail": ("no model endpoint configured (set QNTELLI_BASE_URL + "
                       "QNTELLI_API_KEY) — cannot produce code for this custom "
                       "question offline.")}}
    res = solve.solve(question, mode="qntelli", offline=False)
    res["solve_mode"] = "online"
    return {"rc": 0, "result": res}


def op_pipeline_full(problem: str, params=None, template=None,
                     max_rounds: int = 12) -> dict:
    """Run the full quantum-algorithm pipeline (model -> generate -> optimize ->
    code -> simulate) in one shot. Executed in this isolated subprocess so a
    crash in generated-code simulation (qiskit Aer) can never take down the GUI
    server. The live Kunlun call happens inside step_simulate (crash-isolated
    here). Shared core logic: quantum/pipeline/orchestrator.run_full."""
    import quantum.pipeline.orchestrator as po
    rid, artifacts = po.run_full(problem, params=params, template=template,
                                 max_rounds=int(max_rounds or 12))
    return {"rc": 0, "run_id": rid, "artifacts": artifacts}


def op_pipeline_step(n: int, run_id: str, problem=None, params=None,
                     template=None, max_rounds: int = 12) -> dict:
    """Run ONE pipeline step (1-indexed, shared core logic:
    quantum/pipeline/orchestrator.run_step). Reads prior steps from
    runs/<run_id>/. When run_id is empty (first step), mint a fresh run so
    later steps can chain on the returned run_id. Returns the accumulated
    artifacts map so the UI can render the whole run in per-step mode."""
    import quantum.pipeline.orchestrator as po
    if not run_id:
        run_id = po.new_run()
    res = po.run_step(int(n), run_id, problem=problem, params=params,
                      template=template, max_rounds=int(max_rounds or 12))
    artifacts = {}
    for s in po.STEPS:
        a = po.load_step(run_id, s)
        if a:
            artifacts[s] = a
    res["run_id"] = run_id
    res["step"] = int(n)
    return {"rc": 0, "result": res, "run_id": run_id,
            "artifacts": artifacts}


def op_pipeline_report(run_id: str, out_path=None) -> dict:
    """Render the operator-approved Chinese case-study .docx for a finished
    pipeline run (quantum/report_gen.generate_run_report). Purely local (docx
    via python-docx); crash-isolated here like the other heavy ops.

    Incomplete runs (missing artifacts) return rc=1 with an actionable message
    listing the run dir, so the GUI never surfaces a bare FileNotFoundError."""
    import quantum.pipeline.orchestrator as po
    run_dir = po.run_dir(run_id) if hasattr(po, "run_dir") else None
    if run_dir is not None and run_dir.is_dir():
        missing = [s for s in po.STEPS if not po.load_step(run_id, s)]
        if missing:
            return {"rc": 1, "run_id": run_id,
                    "error": ("cannot render report: run '%s' is incomplete — "
                              "missing step artifact(s): %s. Run those steps in "
                              "order first (or use 一键全自动)." %
                              (run_id, ", ".join(missing)))}
    elif run_dir is not None:
        return {"rc": 1, "run_id": run_id,
                "error": "cannot render report: run dir not found: %s" % run_dir}
    from quantum.report_gen import generate_run_report
    path = generate_run_report(run_id, out_path)
    return {"rc": 0, "run_id": run_id, "report": path}


def main():
    payload = json.loads(sys.stdin.read() or "{}")
    op = payload.get("op")
    args = payload.get("args", {})
    try:
        if op == "qas":
            out = op_qas(args.get("experiment", "bell"))
        elif op == "solve":
            out = op_solve(args.get("question", ""),
                           bool(args.get("online", False)))
        elif op == "pipeline_full":
            out = op_pipeline_full(args.get("problem", ""),
                                   params=args.get("params"),
                                   template=args.get("template"),
                                   max_rounds=int(args.get("max_rounds", 12)))
        elif op == "pipeline_step":
            out = op_pipeline_step(args.get("step"), args.get("run_id", ""),
                                   problem=args.get("problem"),
                                   params=args.get("params"),
                                   template=args.get("template"),
                                   max_rounds=int(args.get("max_rounds", 12)))
        elif op == "pipeline_report":
            out = op_pipeline_report(args.get("run_id", ""),
                                     out_path=args.get("out_path"))
        else:
            out = {"rc": 1, "error": "unknown op " + str(op)}
        print(json.dumps({"ok": True, "result": out}))
    except Exception as e:
        print(json.dumps({"ok": False, "error": str(e),
                          "type": type(e).__name__}))


if __name__ == "__main__":
    main()
