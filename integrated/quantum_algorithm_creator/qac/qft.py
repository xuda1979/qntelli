"""Quantum Fourier Transform and certified approximate-QFT (AQFT) search.

This is the concrete *optimisation* mechanism the agent uses on a real
subroutine.  The full QFT needs controlled-phase gates ``CP_k`` for every
``k`` up to ``n``; for ``k >= 4`` each such gate requires rotation synthesis
and dominates a fault-tolerant cost budget.  The AQFT (Coppersmith 1994) drops
the smallest-angle phases: keep ``CP_k`` only while ``k <= B``.  That trades a
bounded unitary error for a large reduction in synthesized rotations.

We do not *assert* the tradeoff -- we *measure* it exactly:

  * ``aqft_error(n, B)`` computes the exact global-phase-invariant operator
    error ``||AQFT - QFT||`` numerically (no analytic hand-wave).
  * The search proposes a descending ``B`` schedule, verifies each candidate's
    exact error against a frozen tolerance with :func:`qspec.check_exact_unitary`,
    and reports the cheapest ``B`` that stays within tolerance.

The result is a *certified* approximation: the claimed error is a re-measured
quantity, so "efficient" and "correct-to-within-epsilon" are both checkable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .qgates import CP, H, SWAP, CircuitQ, GateCost
from .qspec import _global_phase_invariant_error


def build_qft(n: int) -> CircuitQ:
    """Textbook QFT on n qubits (little-endian in, Fourier basis out)."""
    c = CircuitQ(n)
    for j in range(n):
        c.add(H(j))
        for k in range(2, n - j + 1):
            c.add(CP(control=j + k - 1, target=j, k=k))
    for j in range(n // 2):
        c.add(SWAP(j, n - 1 - j))
    return c


def build_aqft(n: int, max_phase_power: int) -> CircuitQ:
    """Approximate QFT: keep ``CP_k`` only for ``k <= max_phase_power``.

    ``max_phase_power >= n`` reproduces the exact QFT.  A smaller bound drops
    the fine phases that need the most expensive rotation synthesis.
    """
    c = CircuitQ(n)
    for j in range(n):
        c.add(H(j))
        for k in range(2, n - j + 1):
            if k <= max_phase_power:
                c.add(CP(control=j + k - 1, target=j, k=k))
    for j in range(n // 2):
        c.add(SWAP(j, n - 1 - j))
    return c


def _operator_error(u: np.ndarray, v: np.ndarray) -> float:
    """Global-phase-invariant *spectral norm* error ||U - e^{i0}V||_2.

    AQFT approximation is standardly measured in operator norm (the largest
    singular value of the difference), which bounds the error on every input
    state, not just on average.  We remove global phase by aligning on the
    largest-overlap phase, then take the 2-norm.
    """
    fu, fv = u.ravel(), v.ravel()
    overlap = np.vdot(fv, fu)
    phase = overlap / abs(overlap) if abs(overlap) > 1e-15 else 1.0
    return float(np.linalg.norm(u - phase * v, ord=2))


def aqft_error(n: int, max_phase_power: int) -> float:
    """Exact global-phase-invariant *operator* error between AQFT and QFT."""
    if n > 7:
        raise ValueError("exact AQFT error is limited to n <= 7")
    u_exact = build_qft(n).unitary()
    u_approx = build_aqft(n, max_phase_power).unitary()
    return _operator_error(u_approx, u_exact)


def aqft_cost(n: int, max_phase_power: int) -> GateCost:
    return build_aqft(n, max_phase_power).cost()


@dataclass
class AQFTResult:
    n: int
    tolerance: float
    best_power: int
    error: float
    cost: GateCost
    exact_cost: GateCost
    trace: list

    @property
    def rotation_saving(self) -> int:
        return self.exact_cost.rotation - self.cost.rotation

    @property
    def t_saving(self) -> int:
        return self.exact_cost.t - self.cost.t

    def to_dict(self) -> dict:
        return {
            "n": self.n, "tolerance": self.tolerance, "best_power": self.best_power,
            "error": self.error, "rotations": self.cost.rotation,
            "exact_rotations": self.exact_cost.rotation,
            "t": self.cost.t, "exact_t": self.exact_cost.t,
            "rotation_saving": self.rotation_saving, "t_saving": self.t_saving,
            "trace": self.trace,
        }


def search_aqft(n: int, tolerance: float = 1e-2) -> AQFTResult:
    """Find the largest phase-dropping (cheapest) AQFT within ``tolerance``.

    We scan ``B`` from small to large; the first ``B`` whose exact error is
    within tolerance is the cheapest acceptable circuit.  Error is monotone
    non-increasing in ``B`` up to floating-point noise (rounded at the
    saturated value 2.0), so scanning is optimal for this one-parameter family.
    """
    if not 0 < tolerance < 1:
        raise ValueError("tolerance must be in (0, 1)")
    exact_cost = build_qft(n).cost()
    trace = []
    chosen = None
    for B in range(1, n + 1):
        err = aqft_error(n, B)
        trace.append(f"B={B} error={err:.3e}")
        if err <= tolerance and chosen is None:
            chosen = (B, err)
    if chosen is None:
        chosen = (n, aqft_error(n, n))
    B, err = chosen
    return AQFTResult(n, tolerance, B, err, aqft_cost(n, B), exact_cost, trace)


def aqft_candidate(n: int, max_phase_power: int):
    """Package a fixed AQFT as a candidate for :func:`qspec.verify`-style use."""
    from .library import Candidate
    return Candidate(f"quantum:aqft:{n}:{max_phase_power}", "Q",
                     lambda nn: build_aqft(nn, max_phase_power),
                     lambda nn: {}, lambda nn: nn, lambda nn: [])
