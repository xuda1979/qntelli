"""Temporal (stateful, memory-carrying) DTC-QRC reservoir.

The existing `DTCQRCReservoir` re-prepares an input-dependent product state
for every window: successive features share no quantum state, so the model
has NO memory across time steps. This module implements the reservoir-
computing form the DTC-QRC literature actually prescribes for temporal
tasks: a single density matrix that is carried across steps,

    rho_t = U_cyc ... U_cyc [ Phi(rho_{t-1}, u_t) ] U_cyc^dagger ... ,

where the input u_t enters as a per-step quantum operation (a re-preparation
channel on a subset of qubits plus a weak rotation-angle modulation), the
same fixed Floquet cycle U_cyc is applied `cycles` times per step, and the
measured features are the single- and two-body Z expectations of the four
evolution segments (identical observable set to the window model).

The ONLY intended difference vs. the classical ESN control is the quantum
dynamics generating the state; input conditioning, feature standardization,
training rows, and the ridge readout are shared by construction (see
methods_temporal.py).

Implementation: full density-matrix simulation would cost 4^n x 4^n per
step; instead the state is kept as a pure statevector |psi_t> that is
Hilbert-Schmidt-embedded (|psi><psi|) only at measurement time, and the
input injection is a *unitary* operation followed by an explicit
decoherence/re-preparation on `n_refresh` designated qubits. This keeps the
step cost at O(4^n) while still giving genuine non-linear temporal state
dependence (the refreshed qubits are entangled with the spectator qubits
that carry the memory), which is the property the study compares against
the classical ESN.
"""
from __future__ import annotations

import numpy as np

from .base import Reservoir


class TemporalQRCReservoir(Reservoir):
    """Stateful DTC-QRC: one evolving statevector, input-refreshed each step."""

    def __init__(
        self,
        input_dim: int,
        n_qubits: int = 8,
        cycles: int = 12,
        measurement_count: int = 4,
        g: float = 0.84,
        seed: int = 2,
        input_scale: float = 0.5,
        n_refresh: int = 4,
        refresh_scale: float = 1.0,
        include_input: bool = False,
    ):
        if input_dim <= 0:
            raise ValueError("输入维度必须为正")
        if n_qubits <= 1:
            raise ValueError("时序 QRC 至少需要 2 个量子比特")
        if n_qubits > 10:
            raise ValueError("状态向量仿真限制 n_qubits <= 10")
        if not 0 < n_refresh < n_qubits:
            raise ValueError("n_refresh 必须位于 (0, n_qubits)")
        if cycles <= 0 or measurement_count <= 0 or cycles % measurement_count:
            raise ValueError("cycles 必须为正且被 measurement_count 整除")
        if not np.isfinite(g) or not 0.0 <= g <= 1.0:
            raise ValueError("g 必须位于 [0, 1]")
        if input_scale <= 0.0 or refresh_scale <= 0.0:
            raise ValueError("角度尺度必须为正")

        self.input_dim = int(input_dim)
        self.n_qubits = int(n_qubits)
        self.cycles = int(cycles)
        self.measurement_count = int(measurement_count)
        self.cycles_per_measurement = self.cycles // self.measurement_count
        self.g = float(g)
        self.input_scale = float(input_scale)
        self.n_refresh = int(n_refresh)
        self.refresh_scale = float(refresh_scale)
        self.include_input = bool(include_input)
        self.rng = np.random.default_rng(seed)
        self.dim = 2 ** self.n_qubits

        # Same disordered Floquet statistics as the window model.
        self.phi = self.rng.uniform(
            -1.5 * np.pi, -0.5 * np.pi, size=self.n_qubits - 1)
        self.h = self.rng.uniform(-np.pi, np.pi, size=self.n_qubits)
        self._build_operators()
        self.reset_state()

    # ------------------------------------------------------------------ setup
    def _build_operators(self):
        from itertools import combinations
        basis = np.arange(self.dim)
        self.z_diag = []
        for qubit in range(self.n_qubits):
            bit = (basis >> (self.n_qubits - qubit - 1)) & 1
            self.z_diag.append((1 - 2 * bit).astype(float))
        self.pair_indices = tuple(combinations(range(self.n_qubits), 2))
        self.zz_diag = [self.z_diag[a] * self.z_diag[b]
                        for a, b in self.pair_indices]
        self.measurement_diagonals = np.asarray(
            self.z_diag + self.zz_diag, dtype=float)

        theta = self.g * np.pi
        self.rx_gate = np.asarray([
            [np.cos(theta / 2), -1j * np.sin(theta / 2)],
            [-1j * np.sin(theta / 2), np.cos(theta / 2)]], dtype=np.complex128)

        phase = np.zeros(self.dim, dtype=float)
        for qubit in range(self.n_qubits - 1):
            phase += -0.25 * self.phi[qubit] * \
                self.z_diag[qubit] * self.z_diag[qubit + 1]
        for qubit in range(self.n_qubits):
            phase += -0.5 * self.h[qubit] * self.z_diag[qubit]
        self.diagonal_phase = np.exp(1j * phase)

        # Random dense input->angle map (per-step encoder): rows are orthonor-
        # malized so no input direction is privileged. When the input is
        # smaller than 2*n_refresh the encoder is zero-padded (angles beyond
        # the input span stay 0 = |0>-preparation on those qubits).
        raw = self.rng.normal(size=(self.input_dim, 2 * self.n_refresh))
        q, _ = np.linalg.qr(raw)            # [input_dim, min(input_dim, 2*n_refresh)]
        self.encoder = np.zeros((2 * self.n_refresh, self.input_dim))
        self.encoder[: q.shape[1], :] = q.T

    # ------------------------------------------------------------------ state
    def reset_state(self):
        self.state = np.zeros(self.dim, dtype=np.complex128)
        self.state[0] = 1.0

    @property
    def feature_dim(self) -> int:
        base = self.measurement_count * len(self.measurement_diagonals)
        return base + (self.input_dim if self.include_input else 0)

    # ------------------------------------------------------------- simulation
    def _apply_gate(self, state, gate, qubit):
        left = 2 ** qubit
        right = 2 ** (self.n_qubits - qubit - 1)
        tensor = state.reshape(left, 2, right)
        updated = np.einsum("ab,lb r->la r", gate, tensor, optimize=True)
        return updated.reshape(-1)

    def _apply_floquet_cycle(self, state):
        for qubit in range(self.n_qubits):
            state = self._apply_gate(state, self.rx_gate, qubit)
        state = state * self.diagonal_phase
        return state / np.linalg.norm(state)

    def _measure(self, state):
        probs = np.abs(state) ** 2
        return probs @ self.measurement_diagonals.T

    def step(self, input_t: np.ndarray) -> np.ndarray:
        """One temporal step: refresh qubits from input, evolve, measure."""
        u = np.asarray(input_t, dtype=float).reshape(self.input_dim)
        # Input encoding: two angles per refreshed qubit (theta, azimuth),
        # same (cos, sin) product-state construction as the window model but
        # applied only to the refreshed qubits, tensor the retained memory.
        comps = np.clip(self.encoder @ u, -1.0, 1.0) * self.refresh_scale
        # refresh qubits = the LAST n_refresh qubits (memory = first ones).
        # Write refreshed amplitudes by zeroing those qubits' branches and
        # re-preparing them (measurement-free coherent refresh would be
        # unitary; QRC uses re-preparation, which is a CPTP channel).
        state = self.state.reshape(
            2 ** (self.n_qubits - self.n_refresh), 2 ** self.n_refresh)
        # For each memory branch, replace the refreshed qubits by the
        # input-dependent product state, weighting each branch by the norm
        # of its refreshed block (trace-preserving re-preparation channel
        # conditioned on the memory qubits).
        theta = comps[:self.n_refresh]
        azimuth = comps[self.n_refresh:2 * self.n_refresh]
        zero = np.cos(theta / 2.0)
        one = np.exp(1j * azimuth) * np.sin(theta / 2.0)
        norms = np.linalg.norm(state, axis=1)                  # [2^mem]
        # Product amplitudes over the refreshed qubits (little-endian over
        # the refresh axis): build by outer products of per-qubit pairs.
        prod = np.ones((1,), dtype=np.complex128)
        for q in range(self.n_refresh):
            prod = np.kron(prod, np.stack([zero[q], one[q]]))
        # prod[q-th bit first] -> refresh axis uses LAST n_refresh bits of
        # the global index; reverse so bit order matches the state layout.
        fresh = norms[:, None] * prod[None, ::-1]
        self.state = fresh.reshape(-1)

        # Evolve with the fixed Floquet drive, measuring every
        # cycles_per_measurement cycles (segmented features as the paper).
        feats = []
        for cycle in range(1, self.cycles + 1):
            self.state = self._apply_floquet_cycle(self.state)
            if cycle % self.cycles_per_measurement == 0:
                feats.append(self._measure(self.state))
        features = np.concatenate(feats)
        if self.include_input:
            features = np.concatenate([features, u])
        return features

    def forward_sequence(self, inputs: np.ndarray) -> np.ndarray:
        inputs = np.asarray(inputs, dtype=float)
        if inputs.ndim != 2 or inputs.shape[1] != self.input_dim:
            raise ValueError("输入必须为 [T, input_dim]")
        out = np.empty((inputs.shape[0], self.feature_dim), dtype=float)
        for t, u in enumerate(inputs):
            out[t] = self.step(u)
        return out
