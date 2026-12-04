# Reports — Canonical Deliverables

This directory holds the **curated, peer-review deliverables** for QNTelli.
Timestamped run dumps and generated intermediates are kept out of version
control (see `../.gitignore`): run-stamped `Case_Study_*_<date>-*.docx`
artifacts live in `reports/artifacts/` (ignored) and are reproducible from the
`build_*.py` builders below.

## Canonical set

| Deliverable | Files | Builder |
| --- | --- | --- |
| Fusion quantum-algorithm case study | `Fusion_Case_Study_20261204.docx` + `.pdf` | `build_fusion_case_study.py` |
| Reversible-arithmetic accelerators | `Fusion_Reversible_Accelerators_20261204.docx` + `.pdf` | `build_fusion_accelerators_report.py` |
| Operator summary report | `QNTelli_Operator_Report_20261203.docx` + `.pdf` | `build_operator_report.py` |
| Numbered case studies (1–3) | `Case_Study_1_QPE.docx`, `Case_Study_2_Grover.docx`, `Case_Study_3_BernsteinVazirani_PennyLane.docx` | `build_report1.py`, `build_report2.py`, `build_report3.py` |
| In-place adder (SOTA) | `Case_Study_Adder_InPlace_sota.docx` | `build_report_adder_sota.py` |
| Prior fusion case study (archive) | `Fusion_Case_Study_20261203.docx` + `.pdf` | `build_fusion_case_study.py` |

Shared rendering helpers: `docx_helpers.py` (python-docx styling) and the
harness renderer `../quantum/report_gen.py`, which the `build_report*.py`
wrappers delegate to.

## Regenerating PDFs

The `.docx` files are the source of truth; PDFs are produced with LibreOffice:

```bash
soffice --headless --convert-to pdf --outdir . Fusion_Case_Study_20261204.docx
```

## Notes on experimental artifacts

- **Ablation logs** (`../integrated/sota_quantum_circuits/sota_harness/results_ablation/`)
  are tracked as reproducibility evidence. Several `noLlm` arms share identical
  byte sizes across `n`; this is expected — see `summarize_ablation.py` for the
  arm definitions (subtractor phase A, the "unchanged operator" arm, is
  structurally identical between its `base` and `structural` mutators by design).
- Superseded per-run case studies and legacy lowercase `*_case_study.docx`
  files were pruned in favor of the canonical numbered set above.
