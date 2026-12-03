# Nonlinear (PA + phase noise) study artifacts

Scenario: Saleh PA at IBO=6 dB (per Tx antenna, power renormalized) +
common-LO Wiener phase noise sigma_phi=3e-3, built by
`../mimo_qrc_harness/nonlinear_scenario.py`. The receiver sees the same
inputs as the linear study; only the traversed channel is impaired.
Protocol unchanged: 7-point Eb/N0 grid, strict per-point wins vs the
LMMSE reference (`detect_estimated_csi`).

- `nl_dev1.json` — initial sweep (sliced/CPE/ESN/QRC): all 0/7. The LMMSE
  reference's shrinkage is accidentally robust to PA EVM; sharper sliced-ML
  decisions amplify the model mismatch.
- `nl_dev10_paboost.json` — dev-10 with `nl_paboost_nn` (PA-EVM-boosted
  equalizer + NN decision): 7/7; sliced/QRC controls still 0/7.
- `nl_heldout30_paboost.json` — sealed heldout-30 confirmation: 7/7
  (mean BER 0.09135 vs 0.09216; 30 dB: 107,501 vs 113,580).

Regeneration: Section 6 of `../QRC_MIMO_RESULTS_REPORT.md`.
