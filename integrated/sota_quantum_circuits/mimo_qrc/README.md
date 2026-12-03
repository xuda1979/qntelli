# QRC MIMO Detection & Quantum Reservoir Value

This directory demonstrates the value of **Quantum Reservoir Computing (QRC)**
in two complementary ways:

1. **QRC-based MIMO detection beats the LMMSE baseline** at all seven Eb/N0
   points (0–30 dB) on the 4×4 MIMO-OFDM 16-QAM benchmark — in the clean EPA
   channel, at fast fading (fd = 300 Hz), and under transmitter nonlinearity
   (Saleh PA + phase noise). Full protocol, tables and sealed heldout
   confirmations: [`QRC_MIMO_RESULTS_REPORT.md`](QRC_MIMO_RESULTS_REPORT.md).
2. **A controlled experiment proves the quantum resource itself**: on
   second-order temporal product tasks, the temporal DTC-QRC outperforms every
   matched classical control (ESN at up to 32× the units, delay-line random
   features, kitchen-sink augmented ESN), and an ablation shows the capacity
   is caused by **entanglement** — remove the ZZ coupling and it vanishes.
   Details: [`results_qrc_unique_value/README.md`](results_qrc_unique_value/README.md).

## Headline results

### MIMO detection — 7/7 strict wins over LMMSE in every scenario

| scenario | winner | dev-10 | heldout-30 (sealed) | mean BER gain |
|---|---|---|---|---|
| clean EPA 20 Hz | `innov_qrc_refined_top5` | 7/7 | 7/7 | ~30% lower |
| fast fading fd=300 Hz | `tf_reg_top5` | 7/7 | 7/7 | 20.5% lower |
| PA IBO=6 dB + phase noise | `nl_paboost_nn` | 7/7 | 7/7 | up to 5.3% at 30 dB |

Acceptance rule: a detector wins an Eb/N0 point iff its payload bit errors are
strictly below the LMMSE reference on the same frame; `7/7` means all points
won on both the development split (10 frames) and the independent heldout
split (30 frames, 2,119,680 bits per point).

### The quantum resource, isolated

On the task family `y(t) = u(t-a) · u(t-b)` (second-order product of two
different past inputs — provably outside the linear-readout span of any
linear-state reservoir), with identical ridge readouts and 25 seeds:

| system | capacity on `u(t-1)·u(t-2)` | capacity on `u(t-2)²` |
|---|---|---|
| **TQRC, 8 qubits** | **0.929 ± 0.010** | **0.996 ± 0.001** |
| ESN-8 / 64 / 256 | 0.005 – 0.018 | ~0.006 |
| ESN-256 + `[u, u²]` augmented input | 0.800 | 0.983 |
| 10-tap delay line + 400 random tanh features | 0.621 | 0.454 |

**Mechanism (verified by ablation):** the input refresh writes `u(t)` into
the refresh qubit's amplitudes; the ZZ-coupled Floquet drive entangles it with
the retained memory qubits; the measurement exposes `u(t-a)·u(t-b)` as an
interference term. Remove only the ZZ coupling (system stays a 256-dim
recurrent quantum system) and the capacity collapses to 0.004, with the
measured memory-refresh Schmidt entropy going from 0.37 bits to exactly 0.

**Real-world scope (audited honestly):** the second-order capacity applies
to receiver statistics that are products of two different past observables —
conjugate products for Doppler/CPE tracking, cross-stream products for IIP2
cross-modulation, correlation-based sensing. An audit on the closest real
subtask available in this simulator (online channel tracking at 0 dB,
fd = 300 Hz) found **no measurable quantum advantage** (TQRC 7.2° vs ESN-256
6.5° phase RMS): the needed conjugate products are nearly linear for smooth
channels, so classical estimation suffices. The capacity result is therefore
a **resource characterization with causal proof**, not yet a deployed
receiver gain; real deployment targets (sub-symbol ICI, receiver IIP2) are
identified in
[`results_qrc_unique_value/README.md`](results_qrc_unique_value/README.md).

## Directory layout

```
QRC_MIMO_RESULTS_REPORT.md     full detection report (protocol, honesty
                               notes, per-SNR tables, reproduction)
mimo_qrc_glm/                  original GLM/OpenEvolve package + simulator
mimo_qrc_harness/              detector harness (methods_*.py, runners,
                               capacity_gladiator.py)
results_fastfading/            fd=300 Hz artifacts (dev + sealed heldout)
results_nonlinear/             PA + phase-noise artifacts (dev + sealed)
results_qrc_unique_value/      entanglement-capacity experiment artifacts
```

## Quick reproduction

```bash
cd mimo_qrc_harness
# detection: development matrix and sealed heldout confirmations
python run_nonlinear.py nl_paboost_nn --split heldout --frames 30 \
    --out /tmp/nl_heldout30_paboost.json
SPLIT=heldout FRAMES=30 DOPPLER=300 \
    bash run_ff_parallel.sh /tmp/ff.json tf_reg_top5
# quantum-resource experiment: see results_qrc_unique_value/README.md
```

See [`QRC_MIMO_RESULTS_REPORT.md`](QRC_MIMO_RESULTS_REPORT.md) Section 6 for
the complete reproduction protocol (project venv Python with NumPy required).
