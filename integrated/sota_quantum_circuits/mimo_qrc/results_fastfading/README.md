# Fast-fading (Doppler-overridden) study artifacts

All runs use the standard protocol (7-point Eb/N0 grid, strict per-point
wins vs the LMMSE reference) with `cfg.doppler_hz` overridden; nothing else
changes. Regeneration commands are in Section 6 of
`../QRC_MIMO_RESULTS_REPORT.md`.

- `ff_dev10_fast.json`, `ff_dev10_tqrc.json` — fd=300 dev-10 sweep of the
  sliced / CPE / ESN / temporal-QRC families (all 6/7, losing 0 dB).
- `ff_dev10_fd70.json` — fd=70 dev-10: `tf_sliced_top4` 7/7,
  `tf_tqrc_top4_ptrain_d025` 7/7 (temporal reservoirs competitive here).
- `ff_reg_dev10_fd300.json`, `rows_dev10_fd300.jsonl` — fd=300 dev-10 with
  the λ-regularized decision rule: `tf_reg_top4`/`tf_reg_top5` 7/7.
- `ff_reg_heldout30_fd300.json`, `rows_heldout30_fd300.jsonl` — sealed
  heldout-30 confirmation: `tf_reg_top5` 7/7, mean BER 20.5% below LMMSE.
