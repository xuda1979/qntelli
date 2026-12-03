"""Decision-directed tracking prototype: fd=300 Hz, 30 dB.

Interleaves per-symbol NN detection with full-band LS channel refits using
the sliced hard decisions as pseudo-known symbols. Measures channel tracking
error + payload BER vs the plain pilot-Kalman tracker.
"""
import sys
from pathlib import Path

HARNESS = Path(__file__).resolve().parent
GLM = HARNESS.parent / "mimo_qrc_glm"
sys.path.insert(0, str(GLM))

import numpy as np

from evaluator import ofdm_config, FIRST_SEEDS, scored_bits
from tqrcnet_sim.experiments.core import build_trial_observations
from tqrcnet_sim.mimo_ofdm.channel import (
    epa_profile, epa_frequency_basis, noise_variance_from_ebn0,
)
from tqrcnet_sim.mimo_ofdm.frame import remove_cp_fft
from tqrcnet_sim.models.lmmse import (
    LmmseChannelEstimator, frequency_noise_variance,
)
from methods_innovative import ALPHABET
from dataclasses import replace


def run(snr_db=30.0, fd=300.0, dd=True):
    cfg = replace(ofdm_config(), doppler_hz=fd)
    obs = build_trial_observations(cfg, [snr_db], FIRST_SEEDS["development"])[0]
    v = noise_variance_from_ebn0(obs.frame["x_time"], obs.cfg)
    coef = obs.channel_realization.coefficients
    _, _, powers = epa_profile()
    B = epa_frequency_basis(cfg)
    wb_all = B * np.sqrt(powers)[None, :]
    received = remove_cp_fft(obs.received_time, cfg.ncp,
                             cfg.transform_normalization)
    ktf = obs.frame["x_freq"][:cfg.n_ts]
    kp = obs.frame["x_freq"][cfg.n_ts:][:, :, cfg.pilot_indices]
    pilot_idx = np.asarray(cfg.pilot_indices)
    data_mask = obs.frame["data_mask"]
    data_idx = np.where(data_mask)[0]
    fvar = frequency_noise_variance(v, cfg)
    I = np.eye(cfg.nt)

    est = LmmseChannelEstimator(cfg, v)
    est.fit_ts(received[:cfg.n_ts], ktf)
    pred_all = np.zeros((cfg.n_data, cfg.nt, cfg.nsc), dtype=complex)
    chan_err = []
    for i in range(cfg.n_data):
        sym = received[cfg.n_ts + i]
        est.update_pilots(sym[:, pilot_idx], kp[i])
        H = est.frequency_channel()
        xhat = np.zeros((cfg.nt, cfg.nsc), dtype=complex)
        for f in data_idx:
            Hf = H[f]
            xhat[:, f] = np.linalg.solve(
                Hf.conj().T @ Hf + fvar * I, Hf.conj().T @ sym[:, f])
        dist = np.abs(xhat[:, data_idx][:, :, None] - ALPHABET[None, None, :])
        hard = ALPHABET[np.argmin(dist, axis=-1)]
        pred_full = np.zeros((cfg.nt, cfg.nsc), dtype=complex)
        pred_full[:, data_idx] = hard
        pred_all[i] = pred_full
        if dd:
            # LS refit on pilots + pseudo-known data subcarriers:
            # y[f, r] = sum_{t,p} known[t, f] * wb[f, p] * mean[t*7+p, r]
            known_full = np.zeros((cfg.nt, cfg.nsc), dtype=complex)
            known_full[:, pilot_idx] = kp[i].T
            known_full[:, data_idx] = pred_full[:, data_idx]
            idxs = np.concatenate([pilot_idx, data_idx])
            D = np.einsum("t f,f p->f t p",
                          known_full[:, idxs], wb_all[idxs])
            D = D.reshape(len(idxs), -1)
            ys = np.concatenate([sym[:, pilot_idx].T,
                                 sym[:, data_idx].T], axis=0)
            est.mean = np.linalg.lstsq(D, ys, rcond=None)[0]
        # true channel at this symbol: H[f, r, t] = sum_p c[r, t, p] B[f, p]
        Ht = np.einsum("r t p,f p->f r t", coef[cfg.n_ts + i], B)
        chan_err.append(np.abs(est.frequency_channel() - Ht).mean())
    chan_err = np.asarray(chan_err)
    full = np.zeros((cfg.n_data, cfg.nt, cfg.nsc), dtype=complex)
    full[:, :, data_mask] = pred_all[:, :, data_mask]
    return chan_err, scored_bits(full, obs)


if __name__ == "__main__":
    for dd in [False, True]:
        ce, errs = run(dd=dd)
        print(f"dd={dd}: channel err first5={np.round(ce[:5], 3)} "
              f"last5={np.round(ce[-5:], 3)}  BER errors={errs}")
