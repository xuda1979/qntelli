"""Evaluate detectors on the FAST-FADING scenario (config-overridden
Doppler, default fd=300 Hz) against the same LMMSE reference pipeline.

The scenario is a pure config override of the clean builder: replace only
cfg.doppler_hz. Everything else (frame, pilots, scoring) is the standard
study. All detectors in methods_temporal.py are evaluated with the SAME
impaired frames; the LMMSE reference rows are computed once per setting.

Usage:
  python run_fastfading.py tf_tqrc_top4 tf_esn_top4 [--doppler 300]
      [--split development] [--frames N] [--workers W] [--out report.json]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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
    ofdm_config, scored_bits, GRID, FIRST_SEEDS, MODEL_SEED_START,
    DEFAULT_FRAMES, BITS_PER_FRAME,
)
from tqrcnet_sim.experiments.core import build_trial_observations  # noqa: E402
from tqrcnet_sim.models.lmmse import detect_estimated_csi  # noqa: E402
from tqrcnet_sim.mimo_ofdm.channel import noise_variance_from_ebn0  # noqa: E402

import methods_temporal  # noqa: E402


def evaluate_method(name, split, frames, doppler, workers, shared_frames):
    det = methods_temporal.METHODS[name]

    def run_frame(f):
        entries = shared_frames[f]
        model_seed = MODEL_SEED_START[split] + 100 * f
        cand = []
        for (l_errors, variance, obs) in entries:
            cfg = obs.cfg
            p = np.asarray(det(obs.received_time,
                               obs.frame["x_freq"][:cfg.n_ts],
                               obs.frame["x_freq"][cfg.n_ts:][:, :, cfg.pilot_indices],
                               cfg, variance, model_seed))
            cand.append(scored_bits(p, obs))
        return cand

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=min(workers, frames)) as pool:
        results = list(pool.map(run_frame, range(frames)))
    wall = round(time.monotonic() - t0, 2)

    bits = BITS_PER_FRAME * frames
    rows = []
    for i, snr in enumerate(GRID):
        c = sum(r[i] for r in results)
        l = sum(shared_frames[f][i][0] for f in range(frames))
        rows.append({
            "ebn0_db": snr, "payload_bits": bits,
            "candidate_errors": c, "lmmse_errors": l,
            "candidate_ber": c / bits, "lmmse_ber": l / bits,
            "strict_win": c < l,
        })
    wins = sum(r["strict_win"] for r in rows)
    return {
        "method": name, "split": split, "frames": frames,
        "doppler_hz": doppler, "wall_seconds": wall,
        "mean_candidate_ber": sum(r["candidate_ber"] for r in rows) / 7.0,
        "mean_lmmse_ber": sum(r["lmmse_ber"] for r in rows) / 7.0,
        "points_beaten": wins, "target_met": wins == 7,
        "per_snr": rows,
    }


def build_shared_frames(split, frames, doppler, workers):
    cfg = replace(ofdm_config(), doppler_hz=doppler)

    def one(f):
        obs_list = build_trial_observations(cfg, GRID, FIRST_SEEDS[split] + f)
        entries = []
        for obs in obs_list:
            v = noise_variance_from_ebn0(obs.frame["x_time"], obs.cfg)
            base = detect_estimated_csi(
                obs.received_time, obs.frame["x_freq"][:cfg.n_ts],
                obs.frame["x_freq"][cfg.n_ts:][:, :, cfg.pilot_indices],
                obs.cfg, v, True)
            entries.append((scored_bits(base, obs), v, obs))
        return entries
    with ThreadPoolExecutor(max_workers=min(workers, frames)) as pool:
        return {f: entries for f, entries in
                enumerate(pool.map(one, range(frames)))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("methods", nargs="*", default=None)
    p.add_argument("--doppler", type=float, default=300.0)
    p.add_argument("--split", choices=list(FIRST_SEEDS), default="development")
    p.add_argument("--frames", type=int, default=None)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    if not args.methods:
        args.methods = ["tf_sliced_top4", "tf_cpe_top4", "tf_esn_top4",
                        "tf_tqrc_top4"]
    unknown = [m for m in args.methods
               if m not in methods_temporal.METHODS]
    if unknown:
        raise SystemExit(f"unknown methods {unknown}; available: "
                         f"{sorted(methods_temporal.METHODS)}")

    frames = DEFAULT_FRAMES[args.split] if args.frames is None else args.frames
    t0 = time.monotonic()
    shared = build_shared_frames(args.split, frames, args.doppler, args.workers)
    print(f"shared fd={args.doppler}Hz frames built in {time.monotonic()-t0:.1f}s")

    reports = []
    for m in args.methods:
        r = evaluate_method(m, args.split, frames, args.doppler,
                            args.workers, shared)
        reports.append(r)
        print(f"[{m}] points_beaten={r['points_beaten']}/7 "
              f"mean_ber={r['mean_candidate_ber']:.5f} "
              f"(lmmse {r['mean_lmmse_ber']:.5f}) wall={r['wall_seconds']}s")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(reports, indent=2) + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
