"""Matched temporal-reservoir detectors for the fast-fading (fd=300 Hz)
scenario: one shared reservoir consumed by a per-subcarrier bank.

Innovation: a STATEFUL temporal DTC-QRC (`TemporalQRCReservoir`) whose
quantum state carries memory across OFDM symbols, applied as a channel
trajectory tracker. The reference LMMSE pilot tracker uses a fixed J0
prior (rho ~ J0(2*pi*fd*Ts) ~ 0.99999), which lags the actual channel
drift over the 92-symbol frame (empirical lag-46 correlation 0.996, i.e.
the channel is a smooth trajectory the per-symbol pilot updates cannot
follow quickly enough). A reservoir consuming the sequence of raw
received symbols can learn that trajectory.

Matched design (identical across all kinds):
  - input per subcarrier k and symbol t:
      u_{t,k} = [Re/Im y_{t,k} (Nr), Re/Im ref_{t,k} (Nt)] optionally
      delay-embedded with `lags` past samples, TS-standardized;
  - ONE shared reservoir applied sequentially over the 100-symbol frame
    per subcarrier (state reset per subcarrier);
  - ridge readout on the 880 legitimately knowable rows
      (8 TS symbols x 64 subcarriers + 92 data symbols x 4 pilots);
  - predicted residual (damped) added to the gain-normalized LMMSE soft
    reference feeding the sliced joint-ML (top-k) decision.

The ONLY difference between kind="tqrc"/"esn"/"none" is the reservoir
producing the features:
  - tqrc: TemporalQRCReservoir (stateful quantum, memory in the quantum
    state, refreshed-qubit input injection);
  - esn:  ESNReservoir (stateful classical, tanh memory);
  - none: no reservoir (bias only) - isolates the constant-term and
    slicing effects.
A per-symbol CPE de-rotation control (kind="cpe") is also provided.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HARNESS = Path(__file__).resolve().parent
GLM = HARNESS.parent / "mimo_qrc_glm"
for _p in (str(HARNESS), str(GLM)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import methods_innovative as base  # noqa: E402
from tqrcnet_sim.mimo_ofdm.frame import remove_cp_fft  # noqa: E402
from tqrcnet_sim.models.lmmse import (  # noqa: E402
    LmmseChannelEstimator,
    equalize_lmmse,
    frequency_noise_variance,
)
from tqrcnet_sim.reservoirs.esn import ESNReservoir  # noqa: E402
from tqrcnet_sim.reservoirs.temporal_qrc import TemporalQRCReservoir  # noqa: E402


def _soft_reference_sequence(received, known_ts_frequency, known_pilots,
                             cfg, variance):
    """Per-symbol gain-normalized LMMSE soft reference [n_total, Nt, Nsc]."""
    pilot_idx = np.asarray(cfg.pilot_indices)
    estimator = LmmseChannelEstimator(cfg, variance)
    estimator.fit_ts(received[:cfg.n_ts], known_ts_frequency)
    soft_all = np.zeros((cfg.n_total, cfg.nt, cfg.nsc), dtype=np.complex128)
    fvar = frequency_noise_variance(variance, cfg)
    for i in range(cfg.n_ts):
        soft_all[i] = equalize_lmmse(received[i],
                                     estimator.frequency_channel(), fvar,
                                     gain_normalization=True)
    for i, sym in enumerate(received[cfg.n_ts:]):
        estimator.update_pilots(sym[:, pilot_idx], known_pilots[i])
        soft_all[cfg.n_ts + i] = equalize_lmmse(
            sym, estimator.frequency_channel(), fvar, gain_normalization=True)
    return soft_all


def _subcarrier_inputs(received, soft_all, cfg, lags, include_ref):
    """Per-subcarrier delay-embedded inputs, TS-standardized
    -> U [n_total, nsc, D]."""
    u = np.moveaxis(np.concatenate([received.real, received.imag], axis=1),
                    1, -1)
    if include_ref:
        r = np.moveaxis(np.concatenate([soft_all.real, soft_all.imag], axis=1),
                        1, -1)
        u = np.concatenate([u, r], axis=-1)
    if lags > 0:
        lagged = [u]
        for lag in range(1, lags + 1):
            shifted = np.zeros_like(u)
            shifted[lag:] = u[:-lag]
            lagged.append(shifted)
        u = np.concatenate(lagged, axis=-1)
    mu = u[:cfg.n_ts].mean(axis=0, keepdims=True)
    sd = u[:cfg.n_ts].std(axis=0, keepdims=True)
    sd = np.where(sd > 1e-9, sd, 1.0)
    return (u - mu) / sd


def _bank_features(kind, U, cfg, model_seed, n_qubits, cycles,
                   measurement_count, g, n_refresh, refresh_scale,
                   input_scale, esn_states, esn_spectral_radius):
    """One SHARED reservoir applied per subcarrier's temporal sequence
    -> features [n_total, nsc, n_feat]."""
    n_total, nsc, dim = U.shape
    if kind == "tqrc":
        reservoir = TemporalQRCReservoir(
            input_dim=dim,
            n_qubits=n_qubits,
            cycles=cycles,
            measurement_count=measurement_count,
            g=g,
            seed=model_seed,
            n_refresh=n_refresh,
            refresh_scale=refresh_scale,
            include_input=False,
        )
        feats = np.empty((n_total, nsc, reservoir.feature_dim))
        for k in range(nsc):
            reservoir.reset_state()
            feats[:, k] = reservoir.forward_sequence(U[:, k])
        return feats
    if kind == "esn":
        esn = ESNReservoir(
            input_dim=dim,
            n_state=esn_states,
            spectral_radius=esn_spectral_radius,
            input_scale=input_scale,
            seed=model_seed,
        )
        feats = np.empty((n_total, nsc, esn.feature_dim), dtype=np.float64)
        for k in range(nsc):
            esn.reset_state()
            for t in range(n_total):
                feats[t, k] = esn.step(U[t, k])
        return feats
    raise ValueError(f"unknown reservoir kind: {kind}")


def _cpe_bias(soft_all, known_pilots, cfg, damp=1.0):
    pilot_idx = np.asarray(cfg.pilot_indices)
    est = soft_all[cfg.n_ts:, :, pilot_idx]
    cross = np.sum(np.conj(est) * known_pilots, axis=(1, 2))
    phi = -np.angle(cross)
    rot = np.exp(-1j * phi)[:, None, None]
    return damp * soft_all[cfg.n_ts:] * (rot - 1.0)


def _residual_bias_bank(kind, received_time, known_ts_frequency,
                        known_pilots, cfg, variance, model_seed,
                        lags=1, include_ref=True, n_qubits=8, cycles=12,
                        measurement_count=4, g=0.84, n_refresh=2,
                        refresh_scale=1.0, input_scale=0.5, ridge=1e-3,
                        damp=0.5, esn_states=64, esn_spectral_radius=0.2,
                        train_rows="all"):
    """Reservoir-bank ridge readout -> damped soft-reference bias."""
    received = remove_cp_fft(received_time, cfg.ncp, cfg.transform_normalization)
    soft_all = _soft_reference_sequence(received, known_ts_frequency,
                                        known_pilots, cfg, variance)
    if kind == "cpe":
        return _cpe_bias(soft_all, known_pilots, cfg, damp=damp), soft_all
    if kind == "none":
        return np.zeros((cfg.n_data, cfg.nt, cfg.nsc)), soft_all
    U = _subcarrier_inputs(received, soft_all, cfg, lags, include_ref)
    F = _bank_features(kind, U, cfg, model_seed, n_qubits, cycles,
                       measurement_count, g, n_refresh, refresh_scale,
                       input_scale, esn_states, esn_spectral_radius)

    pilot_idx = np.asarray(cfg.pilot_indices)
    res_ts = known_ts_frequency - soft_all[:cfg.n_ts]
    Y_ts = np.moveaxis(res_ts, 1, -1).reshape(cfg.n_ts * cfg.nsc, cfg.nt)
    X_ts = F[:cfg.n_ts].reshape(cfg.n_ts * cfg.nsc, -1)

    res_p = known_pilots - soft_all[cfg.n_ts:, :, pilot_idx]
    Y_p = np.moveaxis(res_p, 1, -1).reshape(cfg.n_data * len(pilot_idx), cfg.nt)
    X_p = F[cfg.n_ts:, pilot_idx].reshape(cfg.n_data * len(pilot_idx), -1)

    if train_rows == "all":
        X = np.concatenate([X_ts, X_p], axis=0)
        Y = np.concatenate([Y_ts, Y_p], axis=0)
    elif train_rows == "pilots":
        X, Y = X_p, Y_p
    else:
        raise ValueError(f"unknown train_rows: {train_rows}")
    Y = np.concatenate([Y.real, Y.imag], axis=1)
    X = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)
    n_feat = X.shape[1]
    gram = X.T @ X + ridge * np.eye(n_feat)
    W = np.linalg.solve(gram, X.T @ Y)

    X_data = F[cfg.n_ts:].reshape(cfg.n_data * cfg.nsc, -1)
    X_data = np.concatenate([X_data, np.ones((X_data.shape[0], 1))], axis=1)
    pred = X_data @ W
    pred_r = pred[:, :cfg.nt].reshape(cfg.n_data, cfg.nsc, cfg.nt)
    pred_i = pred[:, cfg.nt:].reshape(cfg.n_data, cfg.nsc, cfg.nt)
    bias = np.moveaxis(pred_r + 1j * pred_i, 1, -1)
    return damp * bias, soft_all


def _nearest_neighbor(ref, cfg):
    dist = np.abs(ref[:, :, :, None] - base.ALPHABET[None, None, None, :])
    return base.ALPHABET[np.argmin(dist, axis=-1)]


def _regularized_sliced_ml(received_time, known_ts_frequency, known_pilots,
                           cfg, variance, top=4, mu=3.0, channels=None,
                           soft_ref_correction=None):
    """λ-regularized sliced joint-ML:

        c* = argmin_{c in top^Nt slice}  ||y - Hc||^2
                                          + mu*fvar*||c - ref||^2

    where `ref` is the gain-normalized LMMSE soft reference that generates
    the slice and `fvar = frequency_noise_variance(variance, cfg)` the same
    frequency-domain noise variance used by the LMMSE equalizer. mu->0
    recovers the pure sliced joint-ML; mu->inf converges to quantizing the
    LMMSE reference (the baseline decision). At fast fading the channel
    estimate lags, so the pure ML metric mis-ranks candidates at low SNR;
    anchoring to the LMMSE reference with the known noise scale closes the
    low-SNR point without touching mid/high SNR.
    """
    from tqrcnet_sim.models.lmmse import frequency_noise_variance
    received = base.remove_cp_fft(received_time, cfg.ncp,
                                  cfg.transform_normalization)
    if channels is None:
        channels = base._lmmse_channels(received_time, known_ts_frequency,
                                        known_pilots, cfg, variance)
    lam = mu * frequency_noise_variance(variance, cfg)
    data_idx = np.asarray(cfg.resolved_data_indices)
    combos = np.arange(top ** cfg.nt)
    digits = np.zeros((cfg.nt, top ** cfg.nt), dtype=int)
    c = combos
    for t in range(cfg.nt):
        digits[t] = c % top
        c = c // top
    fvar = frequency_noise_variance(variance, cfg)
    prediction = np.zeros((cfg.n_data, cfg.nt, cfg.nsc), dtype=np.complex128)
    for i in range(cfg.n_data):
        H = channels[i][data_idx]
        y = received[cfg.n_ts + i].T[data_idx]
        ref_full = base.equalize_lmmse(received[cfg.n_ts + i], channels[i],
                                       fvar, gain_normalization=True)
        if soft_ref_correction is not None:
            ref_full = ref_full + soft_ref_correction[i]
        ref = ref_full[:, data_idx].T
        top_idx = base._slice_top_indices(ref, top)
        n_k = top_idx.shape[0]
        chosen = np.empty((n_k, cfg.nt), dtype=np.complex128)
        for k in range(n_k):
            s_set = base.ALPHABET[top_idx[k]]
            cand = np.empty((cfg.nt, top ** cfg.nt), dtype=np.complex128)
            for t in range(cfg.nt):
                cand[t] = s_set[t][digits[t]]
            hc = np.einsum("rt,tc->rc", H[k], cand)
            e1 = np.sum(np.abs(y[k][:, None] - hc) ** 2, axis=0)
            e2 = lam * np.sum(np.abs(cand - ref[k][:, None]) ** 2, axis=0)
            chosen[k] = cand[:, int(np.argmin(e1 + e2))]
        prediction[i, :, data_idx] = chosen
    return prediction


def _make_detector(kind, top, decision="sliced", **bias_kw):
    def detect(received_time, known_ts_frequency, known_pilots, cfg,
               noise_variance, model_seed):
        bias, soft_all = _residual_bias_bank(
            kind, received_time, known_ts_frequency, known_pilots,
            cfg, noise_variance, model_seed, **bias_kw)
        if decision == "nn":
            return _nearest_neighbor(soft_all[cfg.n_ts:] + bias, cfg)
        channels = base._lmmse_channels(received_time, known_ts_frequency,
                                        known_pilots, cfg, noise_variance)
        pred, _ = base._sliced_ml(received_time, known_ts_frequency,
                                  known_pilots, cfg, noise_variance, top=top,
                                  channels=channels,
                                  soft_ref_correction=bias)
        return pred
    detect.__name__ = f"detect_tf_{kind}_{decision}_top{top}"
    return detect


# --- nearest-neighbor diagnostics -------------------------------------------
detect_tf_nn_none = _make_detector("none", 0, decision="nn")
detect_tf_nn_cpe = _make_detector("cpe", 0, decision="nn")
detect_tf_nn_esn = _make_detector("esn", 0, decision="nn")
detect_tf_nn_tqrc = _make_detector("tqrc", 0, decision="nn")

# --- primary matched set at top=4 --------------------------------------------
detect_tf_sliced_top4 = _make_detector("none", 4)
detect_tf_cpe_top4 = _make_detector("cpe", 4)
detect_tf_esn_top4 = _make_detector("esn", 4)
detect_tf_tqrc_top4 = _make_detector("tqrc", 4)

# --- primary matched set at top=5 --------------------------------------------
detect_tf_sliced_top5 = _make_detector("none", 5)
detect_tf_esn_top5 = _make_detector("esn", 5)
detect_tf_tqrc_top5 = _make_detector("tqrc", 5)

# --- pilots-only training -----------------------------------------------------
detect_tf_esn_top4_ptrain = _make_detector("esn", 4, train_rows="pilots")
detect_tf_tqrc_top4_ptrain = _make_detector("tqrc", 4, train_rows="pilots")

# --- QRC structure ablations --------------------------------------------------
detect_tf_tqrc_top4_q6 = _make_detector("tqrc", 4, n_qubits=6)
detect_tf_tqrc_top4_q4 = _make_detector("tqrc", 4, n_qubits=4)
detect_tf_tqrc_top4_q2 = _make_detector("tqrc", 4, n_qubits=2)
detect_tf_tqrc_top4_cyc4 = _make_detector("tqrc", 4, cycles=4, measurement_count=2)
detect_tf_tqrc_top4_cyc24 = _make_detector("tqrc", 4, cycles=24, measurement_count=4)
detect_tf_tqrc_top4_norefresh4 = _make_detector("tqrc", 4, n_refresh=4)
detect_tf_tqrc_top4_norefresh1 = _make_detector("tqrc", 4, n_refresh=1)
detect_tf_tqrc_top4_lags0 = _make_detector("tqrc", 4, lags=0)
detect_tf_tqrc_top4_lags2 = _make_detector("tqrc", 4, lags=2)
detect_tf_tqrc_top4_noref = _make_detector("tqrc", 4, include_ref=False)
detect_tf_tqrc_top4_g098 = _make_detector("tqrc", 4, g=0.98)

# --- ESN sizing controls -------------------------------------------------------
detect_tf_esn_top4_s32 = _make_detector("esn", 4, esn_states=32)
detect_tf_esn_top4_s128 = _make_detector("esn", 4, esn_states=128)
detect_tf_esn_top4_s256 = _make_detector("esn", 4, esn_states=256)
detect_tf_esn_top4_sr09 = _make_detector("esn", 4, esn_spectral_radius=0.9)
detect_tf_esn_top4_sr05 = _make_detector("esn", 4, esn_spectral_radius=0.5)


METHODS = {
    "tf_nn_none": detect_tf_nn_none,
    "tf_nn_cpe": detect_tf_nn_cpe,
    "tf_nn_esn": detect_tf_nn_esn,
    "tf_nn_tqrc": detect_tf_nn_tqrc,
    "tf_sliced_top4": detect_tf_sliced_top4,
    "tf_cpe_top4": detect_tf_cpe_top4,
    "tf_esn_top4": detect_tf_esn_top4,
    "tf_tqrc_top4": detect_tf_tqrc_top4,
    "tf_sliced_top5": detect_tf_sliced_top5,
    "tf_esn_top5": detect_tf_esn_top5,
    "tf_tqrc_top5": detect_tf_tqrc_top5,
    "tf_esn_top4_ptrain": detect_tf_esn_top4_ptrain,
    "tf_tqrc_top4_ptrain": detect_tf_tqrc_top4_ptrain,
    "tf_tqrc_top4_q6": detect_tf_tqrc_top4_q6,
    "tf_tqrc_top4_q4": detect_tf_tqrc_top4_q4,
    "tf_tqrc_top4_q2": detect_tf_tqrc_top4_q2,
    "tf_tqrc_top4_cyc4": detect_tf_tqrc_top4_cyc4,
    "tf_tqrc_top4_cyc24": detect_tf_tqrc_top4_cyc24,
    "tf_tqrc_top4_norefresh4": detect_tf_tqrc_top4_norefresh4,
    "tf_tqrc_top4_norefresh1": detect_tf_tqrc_top4_norefresh1,
    "tf_tqrc_top4_lags0": detect_tf_tqrc_top4_lags0,
    "tf_tqrc_top4_lags2": detect_tf_tqrc_top4_lags2,
    "tf_tqrc_top4_noref": detect_tf_tqrc_top4_noref,
    "tf_tqrc_top4_g098": detect_tf_tqrc_top4_g098,
    "tf_esn_top4_s32": detect_tf_esn_top4_s32,
    "tf_esn_top4_s128": detect_tf_esn_top4_s128,
    "tf_esn_top4_s256": detect_tf_esn_top4_s256,
    "tf_esn_top4_sr09": detect_tf_esn_top4_sr09,
    "tf_esn_top4_sr05": detect_tf_esn_top4_sr05,
}


# --- λ-regularized sliced joint-ML (closes the 0 dB point at fd=300) -----------
def _make_reg_detector(mu, top):
    def detect(received_time, known_ts_frequency, known_pilots, cfg,
               noise_variance, model_seed):
        return _regularized_sliced_ml(
            received_time, known_ts_frequency, known_pilots, cfg,
            noise_variance, top=top, mu=mu)
    detect.__name__ = f"detect_tf_reg_mu{mu}_top{top}"
    return detect


detect_tf_reg_top4 = _make_reg_detector(mu=3.0, top=4)
detect_tf_reg_top5 = _make_reg_detector(mu=3.0, top=5)


# --- TQRC residual bias + λ-regularized decision (quantum track, fd=300) -------
def _make_tqrc_reg_detector(mu=3.0, top=4, damp=0.5, train_rows="all"):
    def detect(received_time, known_ts_frequency, known_pilots, cfg,
               noise_variance, model_seed):
        bias, _ = _residual_bias_bank(
            "tqrc", received_time, known_ts_frequency, known_pilots,
            cfg, noise_variance, model_seed, damp=damp,
            train_rows=train_rows)
        return _regularized_sliced_ml(
            received_time, known_ts_frequency, known_pilots, cfg,
            noise_variance, top=top, mu=mu, soft_ref_correction=bias)
    detect.__name__ = f"detect_tf_tqrc_reg_mu{mu}_top{top}"
    return detect


detect_tf_tqrc_reg_top4 = _make_tqrc_reg_detector()
detect_tf_tqrc_reg_top4_ptrain = _make_tqrc_reg_detector(train_rows="pilots")


# --- damp-tuned pilots-only variants (fd=70 EPA study) -------------------------
detect_tf_esn_top4_ptrain_d025 = _make_detector("esn", 4, train_rows="pilots", damp=0.25)
detect_tf_tqrc_top4_ptrain_d025 = _make_detector("tqrc", 4, train_rows="pilots", damp=0.25)


METHODS.update({
    "tf_esn_top4_ptrain_d025": detect_tf_esn_top4_ptrain_d025,
    "tf_tqrc_top4_ptrain_d025": detect_tf_tqrc_top4_ptrain_d025,
    "tf_reg_top4": detect_tf_reg_top4,
    "tf_reg_top5": detect_tf_reg_top5,
    "tf_tqrc_reg_top4": detect_tf_tqrc_reg_top4,
    "tf_tqrc_reg_top4_ptrain": detect_tf_tqrc_reg_top4_ptrain,
})
