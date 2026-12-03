"""Quantum Phase Estimation (QPE) on a single-qubit phase oracle.

This is the fusion-case-study workhorse: estimating the eigenphase of a unitary
is exactly how a quantum computer reads out a *frequency/energy eigenvalue* of a
physical model.  In the controlled-fusion case study the unitary is a
single-mode phase accumulator ``U|1> = exp(2*pi*i*s/2^m)|1>`` whose phase
``s/2^m`` stands in for a normalised plasma / oscillator frequency (or a
Hamiltonian eigenvalue) that a real device would prepare via block-encoding.

Construction (verified exactly against the complex statevector):

  * counting register qubits ``0..m-1`` (little-endian), data qubit ``m``.
  * ``X(m)`` prepares the ``|1>`` eigenstate of the phase oracle.
  * ``H(j)`` for every counting qubit -> uniform superposition.
  * controlled-``U^{2^j}`` realised as ``CU1(j, m, 2*pi*s*2^(m-1-j)/2^m)``
    (matches this repo's little-endian counting order).
  * inverse QFT on the counting register (``build_qft(m)`` reversed, with every
    ``CP_k`` mapped to ``CU1(..., -2*pi/2^k)``).

The reading: the counting register peaks with probability 1.0 on the integer
``bit_reverse(s, m)`` (the QFT's famous output-order bit reversal).  We do NOT
undo the reversal with extra SWAPs -- that both costs gates and, with our
low-bits measurement marginal, was empirically wrong -- instead the analytic
outcome (``qpe_expected_peak``) reports the bit-reversed index that the
verification token checks against.
"""

from __future__ import annotations

import numpy as np

from .qgates import CU1, H, SWAP, X, CircuitQ, GateCost
from .qft import build_qft


def bit_reverse(value: int, width: int) -> int:
    """Reverse the low ``width`` bits of ``value`` (little-endian swap)."""
    out = 0
    for i in range(width):
        if (value >> i) & 1:
            out |= 1 << (width - 1 - i)
    return out


def build_inverse_qft(m: int) -> CircuitQ:
    """Inverse QFT on ``m`` qubits: reverse of :func:`qac.qft.build_qft` gates.

    ``H(j)`` and ``SWAP(a,b)`` are self-inverse; each ``CP_k`` becomes a
    controlled phase of the opposite sign (``CU1(..., -2*pi/2^k)``).
    """
    fwd = build_qft(m)
    inv = CircuitQ(m)
    two_pi = 2.0 * np.pi
    for gate in reversed(fwd.gates):
        name = gate.name
        if name == "H":
            inv.add(H(gate.target))
        elif name == "SWAP":
            inv.add(SWAP(gate.a, gate.b))
        elif name.startswith("CP"):
            k = int(name[2:])
            inv.add(CU1(gate.controls[0], gate.controls[1], -two_pi / (2 ** k)))
        else:  # pragma: no cover - build_qft only emits H/CP/SWAP
            raise ValueError(f"build_inverse_qft: unexpected gate {name!r}")
    return inv


def build_qpe(m: int, s: int, *, data_qubit: int | None = None) -> CircuitQ:
    """Phase-estimate ``s / 2^m`` to ``m`` bits of precision.

    ``m`` counting qubits + one data qubit (total width ``m + 1``).  The
    physical eigenphase is ``theta = s / 2^m`` with ``s`` an integer in
    ``[0, 2^m)``; exact integer phases are reproduced with probability 1.
    """
    if m < 1:
        raise ValueError("QPE needs at least one counting qubit")
    if not 0 <= s < (1 << m):
        raise ValueError(f"s={s} out of range for m={m} counting bits")
    data = m if data_qubit is None else data_qubit
    n = m + 1
    c = CircuitQ(n)
    c.add(X(data))
    for j in range(m):
        c.add(H(j))
    two_pi = 2.0 * np.pi
    for j in range(m):
        angle = two_pi * s * (2 ** (m - 1 - j)) / (2 ** m)
        c.add(CU1(j, data, angle))
    c.extend(build_inverse_qft(m).gates)
    return c


def qpe_expected_peak(m: int, s: int) -> int:
    """Counting-register index (little-endian int) the circuit peaks on.

    Equal to ``bit_reverse(s, m)``; kept as a named function so reports and
    verification tokens never re-derive the bit-reversal ad hoc.
    """
    return bit_reverse(s, m)


def qpe_peak_probability(m: int, s: int) -> tuple[int, float]:
    """Exact statevector readback: (peak counting index, its probability).

    Marginalises the data qubit and returns the most-populated counting value.
    """
    c = build_qpe(m, s)
    psi = c.statevector()
    marg = np.zeros(1 << m)
    for idx, amp in enumerate(psi):
        marg[idx & ((1 << m) - 1)] += abs(amp) ** 2
    peak = int(np.argmax(marg))
    return peak, float(marg[peak])


def qpe_succeeds(m: int, s: int, tol: float = 1e-6) -> bool:
    """True iff the counting register peaks on the expected index with P=1."""
    peak, prob = qpe_peak_probability(m, s)
    return peak == qpe_expected_peak(m, s) and prob >= 1.0 - tol


def qpe_cost(m: int) -> GateCost:
    return build_qpe(m, 0).cost()


def qpe_spec(m: int, s: int) -> "QuantumSpec":
    """Frozen spec: after QPE, the counting register measures the integer
    ``bit_reverse(s, m)`` with probability 1.  Correctness is checked by
    ``qpe_succeeds`` (a dedicated predicate), not by the generic basis-action
    verifier, because the peak index is the QFT's bit-reversed order."""
    from .qspec import QuantumSpec, SpecKind

    if not 0 <= s < (1 << m):
        raise ValueError(f"s={s} out of range for m={m} counting bits")
    return QuantumSpec(
        key=f"qpe/{m}/{s}", kind=SpecKind.SAMPLED_BASIS,
        target=lambda n: {x: bit_reverse(s, m) for x in range(1 << m)},
        sizes=(m,), cost_class="poly", cost_symbol="spacetime",
        success_prob=1.0, input_states=lambda n: (0,),
        valid_sizes=lambda n: n == m,
        reference="Cleve, Ekert, Macchiavello & Mosca, Proc. R. Soc. A 454 (1998)",
        notes={"data_n": lambda n: n,
               "eigenphase": f"{s}/{1 << m}",
               "peak_index": bit_reverse(s, m)},
    )
