"""Per-SNR worker for the fast-fading study: one process per (method, SNR).

Splits the 7-SNR grid across processes so the slow TQRC detectors can use
all cores. Each worker rebuilds the frames for its SNR only (frames are
generated per-SNR independently in build_trial_observations, verified by
identical results through run_fastfading.py).

Usage:
  python run_ff_worker.py METHOD SNR_DB [--split development] [--frames N]
      [--doppler 300] [--out base.json]
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import numpy as np

HARNESS = Path(__file__).resolve().parent
GLM = HARNESS.parent / "mimo_qrc_glm"
sys.path.insert(0, str(HARNESS))
sys.path.insert(0, str(GLM))

from evaluator import (  # noqa: E402
    ofdm_config, scored_bits, FIRST_SEEDS, MODEL_SEED_START,
    DEFAULT_FRAMES, BITS_PER_FRAME,
)
from tqrcnet_sim.experiments.core import build_trial_observations  # noqa: E402
from tqrcnet_sim.models.lmmse import detect_estimated_csi  # noqa: E402
from tqrcnet_sim.mimo_ofdm.channel import noise_variance_from_ebn0  # noqa: E402

import methods_temporal  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("method")
    p.add_argument("snr", type=float)
    p.add_argument("--split", choices=list(FIRST_SEEDS), default="development")
    p.add_argument("--frames", type=int, default=None)
    p.add_argument("--doppler", type=float, default=300.0)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    cfg = replace(ofdm_config(), doppler_hz=args.doppler)
    frames = DEFAULT_FRAMES[args.split] if args.frames is None else args.frames
    det = methods_temporal.METHODS[args.method]

    t0 = time.monotonic()
    lmmse_total, cand_total = 0, 0
    for f in range(frames):
        obs_list = build_trial_observations(
            cfg, [args.snr], FIRST_SEEDS[args.split] + f)
        obs = obs_list[0]
        v = noise_variance_from_ebn0(obs.frame["x_time"], obs.cfg)
        base = detect_estimated_csi(
            obs.received_time, obs.frame["x_freq"][:cfg.n_ts],
            obs.frame["x_freq"][cfg.n_ts:][:, :, cfg.pilot_indices],
            obs.cfg, v, True)
        lmmse_total += scored_bits(base, obs)
        model_seed = MODEL_SEED_START[args.split] + 100 * f
        pred = det(obs.received_time, obs.frame["x_freq"][:cfg.n_ts],
                   obs.frame["x_freq"][cfg.n_ts:][:, :, cfg.pilot_indices],
                   obs.cfg, v, model_seed)
        cand_total += scored_bits(pred, obs)
    wall = round(time.monotonic() - t0, 2)

    bits = BITS_PER_FRAME * frames
    row = {
        "method": args.method, "split": args.split, "frames": frames,
        "ebn0_db": args.snr, "doppler_hz": args.doppler,
        "payload_bits": bits, "candidate_errors": cand_total,
        "lmmse_errors": lmmse_total,
        "candidate_ber": cand_total / bits, "lmmse_ber": lmmse_total / bits,
        "strict_win": cand_total < lmmse_total, "wall_seconds": wall,
    }
    payload = json.dumps(row) + "\n"
    print(payload, end="", flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a") as fh:
            fh.write(payload)


if __name__ == "__main__":
    main()
