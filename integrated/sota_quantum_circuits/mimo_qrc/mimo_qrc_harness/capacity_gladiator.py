"""Capacity gladiator: does the temporal DTC-QRC have memory capacity beyond
matched classical reservoirs with the SAME number of physical units?

Physics under test: an n-qubit quantum reservoir carries memory in a 2^n
dimensional Hilbert space; an ESN with m units carries memory in m real
coordinates. If quantum state dimension is a real computational resource,
TQRC-n must beat ESN-n on long-memory tasks, and ESN-2^n should be needed
to match it.

Tasks (all scalar-input, scalar-target, ridge readout, washout excluded):
  MC(k)      : y(t) = u(t-k)                (linear memory capacity at lag k)
  MC2(a,b)   : y(t) = u(t-a)*u(t-b)         (second-order product memory)
  NARMA-10   : 10th-order nonlinear autoregressive moving average

Competitors (identical readout protocol for all):
  tqrc_nq    : TemporalQRCReservoir, n_qubits=nq
  esn_m      : ESNReservoir, n_state=m
  rflag_L    : random tanh features on the last L inputs (static window)

Verdict rule (declared BEFORE running):
  TQRC has demonstrated unique value iff, on some task family,
  best(TQRC-nq) > best(ESN-nq) AND best(TQRC-nq) > best(RFLAG) by more than
  2 standard errors across seeds, for at least one nq in {4, 6, 8}.
  ESN with MORE units (up to 2^nq) is expected to match — that is the
  quantum-vs-classical dimension tradeoff, not a failure.

Usage:
  python capacity_gladiator.py [--seeds 20] [--quick]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HARNESS = Path(__file__).resolve().parent
GLM = HARNESS.parent / "mimo_qrc_glm"
sys.path.insert(0, str(HARNESS))
sys.path.insert(0, str(GLM))

from tqrcnet_sim.reservoirs.temporal_qrc import TemporalQRCReservoir  # noqa: E402
from tqrcnet_sim.reservoirs.esn import ESNReservoir  # noqa: E402

WASHOUT = 100
N_TRAIN = 1500
N_TEST = 500
N_TOTAL = WASHOUT + N_TRAIN + N_TEST
RIDGE = 1e-6
MC_LAGS = (5, 10, 20, 30, 40, 50)
MC2_PAIRS = ((5, 10), (10, 20), (20, 30), (30, 40), (40, 50))


def make_data(seed: int) -> np.ndarray:
    """Scalar input sequence, iid uniform [-1, 1]."""
    rng = np.random.default_rng(10_000 + seed)
    return rng.uniform(-1.0, 1.0, size=N_TOTAL)


def narma_target(u: np.ndarray) -> np.ndarray:
    """Standard NARMA-10 (iid uniform [0, 0.5] input convention rescaled)."""
    u01 = (u + 1.0) * 0.25  # [0, 0.5]
    y = np.zeros_like(u01)
    for t in range(10, len(u01)):
        y[t] = (0.3 * y[t - 1]
                + 0.05 * y[t - 1] * np.sum(y[t - 10:t])
                + 1.5 * u01[t - 10] * u01[t - 1] + 0.1)
    return y


def features_tqrc(u: np.ndarray, n_qubits: int, g: float, n_refresh: int,
                  seed: int) -> np.ndarray:
    res = TemporalQRCReservoir(
        input_dim=1, n_qubits=n_qubits, g=g, seed=1000 + seed,
        n_refresh=n_refresh)
    return res.forward_sequence(u[:, None])


def features_esn(u: np.ndarray, n_state: int, radius: float, seed: int,
                 scale: float = 0.5) -> np.ndarray:
    esn = ESNReservoir(input_dim=1, n_state=n_state, spectral_radius=radius,
                       input_scale=scale, seed=1000 + seed)
    out = np.empty((len(u), esn.feature_dim))
    for t in range(len(u)):
        out[t] = esn.step(u[t:t + 1])
    return out


def features_rflag(u: np.ndarray, lags: tuple[int, ...], seed: int,
                   n_feat: int = 400) -> np.ndarray:
    """Static random tanh features on delay-embedded input (no recurrence)."""
    rng = np.random.default_rng(1000 + seed)
    D = np.stack([np.roll(u, lag) for lag in lags], axis=1)
    D[:max(lags)] = 0.0
    W = rng.normal(size=(len(lags), n_feat))
    b = rng.uniform(0, 2 * np.pi, size=n_feat)
    return np.tanh(D @ W + b)


def nmse(pred: np.ndarray, target: np.ndarray) -> float:
    denom = np.var(target)
    return float(np.mean((pred - target) ** 2) / max(denom, 1e-12))


def ridge_fit_eval(F: np.ndarray, Y: np.ndarray, ridge: float = RIDGE):
    Xtr = F[WASHOUT:WASHOUT + N_TRAIN]
    Ytr = Y[WASHOUT:WASHOUT + N_TRAIN]
    Xte = F[WASHOUT + N_TRAIN:]
    Yte = Y[WASHOUT + N_TRAIN:]
    Xtr = np.concatenate([Xtr, np.ones((len(Xtr), 1))], axis=1)
    Xte = np.concatenate([Xte, np.ones((len(Xte), 1))], axis=1)
    gram = Xtr.T @ Xtr + ridge * np.eye(Xtr.shape[1])
    W = np.linalg.solve(gram, Xtr.T @ Ytr)
    return nmse(Xte @ W, Yte)


def run_family(name: str, feature_fn, targets: dict, seeds: range) -> dict:
    """One competitor family across seeds; returns per-task mean/std NMSE."""
    per_task = {k: [] for k in targets}
    for seed in seeds:
        u = make_data(seed)
        F = feature_fn(u, seed)
        for k, Y in targets.items():
            per_task[k].append(ridge_fit_eval(F, Y(seed) if callable(Y) else Y))
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in per_task.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--quick", action="store_true",
                   help="2 seeds, subset of competitors (smoke test)")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    seeds = range(2 if args.quick else args.seeds)

    t0 = time.time()
    u0 = make_data(0)

    def build_targets(u):
        t = {}
        for k in MC_LAGS:
            t[f"mc{k}"] = np.roll(u, k)
        for a, b in MC2_PAIRS:
            t[f"mc2_{a}_{b}"] = np.roll(u, a) * np.roll(u, b)
        t["narma10"] = narma_target(u)
        return t

    targets0 = build_targets(u0)

    families = {}
    # --- TQRC family -------------------------------------------------------
    tq_configs = ([(4, 0.99, 1), (4, 0.995, 2)] if not args.quick
                  else [(4, 0.99, 1)])
    for nq, g, nr in tq_configs:
        key = f"tqrc_q{nq}_g{g}_r{nr}"
        def fn(u, seed, nq=nq, g=g, nr=nr):
            return features_tqrc(u, nq, g, nr, seed)
        families[key] = fn
    if not args.quick:
        for nq, g, nr in [(6, 0.99, 1), (8, 0.99, 2)]:
            key = f"tqrc_q{nq}_g{g}_r{nr}"
            def fn(u, seed, nq=nq, g=g, nr=nr):
                return features_tqrc(u, nq, g, nr, seed)
            families[key] = fn

    # --- ESN family: physical-unit-matched and state-matched ---------------
    esn_configs = ([(4, 0.98), (4, 0.995), (8, 0.98), (8, 0.995),
                    (16, 0.995), (64, 0.995), (256, 0.995)]
                   if not args.quick else [(4, 0.995), (16, 0.995)])
    for m, r in esn_configs:
        key = f"esn_m{m}_r{r}"
        def fn(u, seed, m=m, r=r):
            return features_esn(u, m, r, seed)
        families[key] = fn

    # --- Static random-features control ------------------------------------
    def fn_rf(u, seed):
        return features_rflag(u, tuple(range(0, 51, 2)), seed)
    families["rflag_26lags"] = fn_rf

    results = {}
    for key, fn in families.items():
        per_seed = {}
        for task in targets0:
            per_seed[task] = []
        for seed in seeds:
            u = make_data(seed)
            F = fn(u, seed)
            tg = build_targets(u)
            for task, Y in tg.items():
                per_seed[task].append(ridge_fit_eval(F, Y))
        results[key] = {
            task: {"mean": float(np.mean(v)), "std": float(np.std(v))}
            for task, v in per_seed.items()}
        mc_total = sum(results[key][f"mc{k}"]["mean"] for k in MC_LAGS
                        if f"mc{k}" in results[key])
        print(f"[{key}] MCsum(6 lags)={mc_total:.3f} "
              f"narma10={results[key]['narma10']['mean']:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    if args.out:
        args.out.write_text(json.dumps(results, indent=2) + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
