"""Exact complex-amplitude gate layer: the quantum substrate.

The reversible-arithmetic sandbox in ``kickmix.py`` deliberately restricts
itself to basis-permuting and diagonal gates, so it *cannot represent
superposition*: every basis input stays single-support.  Any algorithm whose
value comes from interference (Grover, Deutsch-Jozsa, phase estimation, QFT)
is therefore unrepresentable there.  This module supplies the missing layer:
an exact complex statevector simulator over a Clifford+T + Hadamard gate set
with an attached, explicitly-labelled cost model.

Design contract (mirrors the Lean layer of arXiv:2611.09822):
  * ``apply`` is the *definition* of every gate -- an exact 2^n complex
    unitary action, not an approximation.
  * ``cost()`` is a *separate, auditable* claim.  Cost is reported in
    (T, Clifford, rotation-depth) units and each gate declares whether its
    claim is exact or is a numbered model assumption.  The paper's central
    discipline is that cost is a theorem proved against the program, so a
    cost number here is never conflated with a correctness number.

Bit convention matches the rest of the repo: qubit ``i`` holds bit ``i`` of
the little-endian integer ``x``.  In a numpy statevector of length 2^n the
index is ``x`` itself, so bit ``i`` is axis ``n-1-i`` of ``psi.reshape((2,)*n)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# 2x2 building blocks (exact complex matrices)
# ---------------------------------------------------------------------------

SQ2 = 1.0 / np.sqrt(2.0)
I2 = np.eye(2, dtype=complex)
H2 = np.array([[1, 1], [1, -1]], dtype=complex) * SQ2
X2 = np.array([[0, 1], [1, 0]], dtype=complex)
Y2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z2 = np.array([[1, 0], [0, -1]], dtype=complex)
S2 = np.array([[1, 0], [0, 1j]], dtype=complex)
Sdg2 = np.array([[1, 0], [0, -1j]], dtype=complex)
T2 = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
Tdg2 = np.array([[1, 0], [0, np.exp(-1j * np.pi / 4)]], dtype=complex)


# ---------------------------------------------------------------------------
# Cost model.  Every number below is a *declared* unit, never a correctness
# claim.  ``exact=True`` means the value follows from an exact Clifford+T
# identity (S, T, CNOT, Toffoli); ``exact=False`` means a referenced model
# (rotation synthesis) is being used and the entry is flagged as such.
# ---------------------------------------------------------------------------

TOFFOLI_T = 7          # standard Clifford+T decomposition of CCX
ROTATION_MODEL = "3*(k-2) T for a 2*pi/2^k phase, k>=3 (Ross-Selinger style)"


@dataclass(frozen=True)
class GateCost:
    t: int = 0
    clifford: int = 0
    rotation: int = 0          # count of rotation gates needing synthesis
    exact: bool = True
    oracle_queries: int = 0
    note: str = ""

    def __add__(self, other: "GateCost") -> "GateCost":
        return GateCost(
            t=self.t + other.t,
            clifford=self.clifford + other.clifford,
            rotation=self.rotation + other.rotation,
            exact=self.exact and other.exact,
            oracle_queries=self.oracle_queries + other.oracle_queries,
            note=self.note or other.note,
        )


# ---------------------------------------------------------------------------
# Core application primitives (vectorised over the whole 2^n vector)
# ---------------------------------------------------------------------------

def _apply_controlled(psi: np.ndarray, controls, target: int, mat: np.ndarray) -> None:
    """Apply ``mat`` to ``target`` on every basis index where all controls are 1."""
    dim = psi.size
    step = 1 << target
    cmask = 0
    for c in controls:
        cmask |= 1 << c
    for base in range(0, dim, step * 2):
        idx = np.arange(base, base + step)
        if cmask:
            idx = idx[(idx & cmask) == cmask]
        if idx.size == 0:
            continue
        a = idx
        b = idx + step
        pa = psi[a]
        pb = psi[b]
        psi[a] = mat[0, 0] * pa + mat[0, 1] * pb
        psi[b] = mat[1, 0] * pa + mat[1, 1] * pb


def _apply_diagonal_phase(psi: np.ndarray, controls, phase: complex) -> None:
    """Multiply every basis index whose control bits are all 1 by ``phase``."""
    dim = psi.size
    cmask = 0
    for c in controls:
        cmask |= 1 << c
    if cmask:
        idx = np.arange(dim)
        idx = idx[(idx & cmask) == cmask]
        psi[idx] *= phase
    else:
        psi *= phase


def _apply_swap(psi: np.ndarray, a: int, b: int) -> None:
    if a == b:
        return
    dim = psi.size
    idx = np.arange(dim)
    ba = (idx >> a) & 1
    bb = (idx >> b) & 1
    sel = ba != bb
    src = idx[sel]
    dst = src ^ (1 << a) ^ (1 << b)
    psi[dst] = psi[src].copy()


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------

class QGate:
    """Base class.  Subclasses must implement ``apply`` and ``cost``."""

    name = "QGate"

    def targets(self) -> tuple[int, ...]:
        return ()

    def apply(self, psi: np.ndarray, n: int) -> None:  # pragma: no cover
        raise NotImplementedError

    def cost(self) -> GateCost:
        return GateCost()

    def bind(self, f) -> "QGate":
        """Return a copy with any symbolic function fixed (oracles override)."""
        return self


class _Unitary(QGate):
    """Controlled 2x2 unitary on one target qubit."""

    def __init__(self, controls, target: int, mat: np.ndarray, name: str, cost: GateCost):
        self.controls = tuple(controls)
        self.target = target
        self.mat = mat
        self.name = name
        self._cost = cost

    def targets(self):
        return (*self.controls, self.target)

    def apply(self, psi, n):
        _apply_controlled(psi, self.controls, self.target, self.mat)

    def cost(self):
        return self._cost


class _Phase(QGate):
    """Diagonal phase applied on the all-ones pattern of ``controls``."""

    def __init__(self, controls, phase: complex, name: str, cost: GateCost):
        self.controls = tuple(controls)
        self.phase = phase
        self.name = name
        self._cost = cost

    def targets(self):
        return self.controls

    def apply(self, psi, n):
        _apply_diagonal_phase(psi, self.controls, self.phase)

    def cost(self):
        return self._cost


class _Swap(QGate):
    name = "SWAP"

    def __init__(self, a: int, b: int):
        self.a, self.b = a, b

    def targets(self):
        return (self.a, self.b)

    def apply(self, psi, n):
        _apply_swap(psi, self.a, self.b)

    def cost(self):
        return GateCost(clifford=3)


def H(target: int) -> QGate:
    return _Unitary((), target, H2, "H", GateCost(clifford=1))


def X(target: int) -> QGate:
    return _Unitary((), target, X2, "X", GateCost(clifford=1))


def Y(target: int) -> QGate:
    return _Unitary((), target, Y2, "Y", GateCost(clifford=1))


def Z(target: int) -> QGate:
    return _Phase((target,), -1.0, "Z", GateCost(clifford=1))


def S(target: int) -> QGate:
    return _Unitary((), target, S2, "S", GateCost(clifford=1))


def Sdg(target: int) -> QGate:
    return _Unitary((), target, Sdg2, "Sdg", GateCost(clifford=1))


def T(target: int) -> QGate:
    return _Unitary((), target, T2, "T", GateCost(t=1))


def Tdg(target: int) -> QGate:
    return _Unitary((), target, Tdg2, "Tdg", GateCost(t=1))


def CNOT(control: int, target: int) -> QGate:
    return _Unitary((control,), target, X2, "CNOT", GateCost(clifford=1))


def CY(control: int, target: int) -> QGate:
    return _Unitary((control,), target, Y2, "CY", GateCost(clifford=1))


def CZ(control: int, target: int) -> QGate:
    return _Phase((control, target), -1.0, "CZ", GateCost(clifford=1))


def SWAP(a: int, b: int) -> QGate:
    return _Swap(a, b)


def Toffoli(c1: int, c2: int, target: int) -> QGate:
    return _Unitary((c1, c2), target, X2, "CCX", GateCost(t=TOFFOLI_T))


def MCZ(controls) -> QGate:
    """Multi-controlled Z on all listed qubits (last one included)."""
    controls = tuple(controls)
    return _Phase(controls, -1.0, f"MCZ{len(controls)}", GateCost(t=max(0, len(controls) - 2) * TOFFOLI_T))


def CP(control: int, target: int, k: int) -> QGate:
    """Controlled phase ``exp(2*pi*i / 2**k)`` on |11> of (control, target).

    k=1 -> Z, k=2 -> S, k=3 -> T are *exact* Clifford+T.  k>=4 needs rotation
    synthesis; those entries are flagged ``exact=False`` and costed by
    ``ROTATION_MODEL``.  The unitary itself is always exact.
    """
    if k < 1:
        raise ValueError("CP power k must be >= 1")
    phase = np.exp(2j * np.pi / (1 << k))
    if k == 1:
        return _Phase((control, target), phase, "CP1", GateCost(clifford=1))
    if k == 2:
        return _Phase((control, target), phase, "CP2", GateCost(clifford=1))
    if k == 3:
        return _Phase((control, target), phase, "CP3", GateCost(t=1))
    return _Phase((control, target), phase, f"CP{k}",
                  GateCost(t=3 * (k - 2), rotation=1, exact=False, note=ROTATION_MODEL))


def CU1(control: int, target: int, angle: float) -> QGate:
    """Controlled phase ``exp(i*angle)`` on |11> of (control, target).

    Arbitrary (continuous) angle -- the primitive phase-estimation needs:
    controlled-``U^{2^j}`` applies ``exp(2*pi*i * s * 2^j / 2^m)`` which is not a
    power-of-two ``CP_k`` unless ``s`` is a power of two.  The unitary is exact;
    cost is booked as one rotation-synthesis entry (``exact=False``) since an
    arbitrary angle must be synthesized, except when it is a multiple of pi/4
    (then it is an exact Clifford/S/T combination).
    """
    phase = complex(np.exp(1j * angle))
    quarter = abs(angle / (np.pi / 4) - round(angle / (np.pi / 4))) < 1e-12
    cost = GateCost(rotation=0 if quarter else 1, exact=quarter,
                    note="" if quarter else "arbitrary controlled-phase synthesis")
    g = _Phase((control, target), phase, "CU1", cost)
    g.angle = float(angle)
    return g


def Rz(target: int, k: int) -> QGate:
    """Phase gate ``exp(2*pi*i / 2**k)`` on |1> (single-qubit Z rotation)."""
    if k < 1:
        raise ValueError("Rz power k must be >= 1")
    phase = np.exp(2j * np.pi / (1 << k))
    if k == 1:
        return _Phase((target,), phase, "Z", GateCost(clifford=1))
    if k == 2:
        return _Phase((target,), phase, "S", GateCost(clifford=1))
    if k == 3:
        return _Phase((target,), phase, "T", GateCost(t=1))
    return _Phase((target,), phase, f"Rz{k}",
                  GateCost(t=3 * (k - 2), rotation=1, exact=False, note=ROTATION_MODEL))


# ---------------------------------------------------------------------------
# Oracles (symbolic, bindable to a concrete function for exact simulation)
# ---------------------------------------------------------------------------

class BitOracle(QGate):
    """``|x>|y> -> |x>|y xor f(x)>`` over ``input_qubits``; ``y`` is ``out_qubit``.

    This is the oracle form used by Deutsch-Jozsa and Bernstein-Vazirani.
    A ``None`` function means symbolic (unbound); ``bind(f)`` yields a copy
    that can be simulated exactly.
    """

    name = "BitOracle"

    def __init__(self, input_qubits, out_qubit: int, f=None, label: str = ""):
        self.input_qubits = tuple(input_qubits)
        self.out_qubit = out_qubit
        self.f = f
        self.label = label

    @property
    def is_bound(self) -> bool:
        return self.f is not None

    def targets(self):
        return (*self.input_qubits, self.out_qubit)

    def bind(self, f) -> "BitOracle":
        return BitOracle(self.input_qubits, self.out_qubit, f, self.label)

    def _eval(self, x: int) -> int:
        arg = 0
        for pos, q in enumerate(self.input_qubits):
            arg |= ((x >> q) & 1) << pos
        return 1 if self.f(arg) else 0

    def apply(self, psi, n):
        if self.f is None:
            raise ValueError("cannot simulate an unbound BitOracle; call bind(f) first")
        dim = psi.size
        step = 1 << self.out_qubit
        for base in range(0, dim, step * 2):
            for off in range(step):
                a = base + off
                if self._eval(a):
                    b = a + step
                    psi[a], psi[b] = psi[b], psi[a].copy()

    def cost(self):
        return GateCost(oracle_queries=1, note="oracle cost is problem-dependent")


class PhaseOracle(QGate):
    """``|x> -> (-1)**f(x) |x>`` over ``qubits`` (Grover-style marking oracle)."""

    name = "PhaseOracle"

    def __init__(self, qubits, f=None, label: str = ""):
        self.qubits = tuple(qubits)
        self.f = f
        self.label = label

    @property
    def is_bound(self) -> bool:
        return self.f is not None

    def targets(self):
        return self.qubits

    def bind(self, f) -> "PhaseOracle":
        return PhaseOracle(self.qubits, f, self.label)

    def apply(self, psi, n):
        if self.f is None:
            raise ValueError("cannot simulate an unbound PhaseOracle; call bind(f) first")
        dim = psi.size
        # Vectorised evaluation of f over every basis index.
        args = np.zeros(dim, dtype=np.int64)
        for pos, q in enumerate(self.qubits):
            args |= ((np.arange(dim) >> q) & 1) << pos
        uniq = np.unique(args)
        marked_vals = {int(v) for v in uniq if self.f(int(v))}
        if not marked_vals:
            return
        lo = min(marked_vals)
        hi = max(marked_vals)
        if len(marked_vals) == hi - lo + 1:
            mask = np.isin(args, np.fromiter(marked_vals, dtype=np.int64))
        else:
            mask = np.array([int(a) in marked_vals for a in args], dtype=bool)
        psi[mask] *= -1.0

    def cost(self):
        return GateCost(oracle_queries=1, note="oracle cost is problem-dependent")


# ---------------------------------------------------------------------------
# Circuit container
# ---------------------------------------------------------------------------

@dataclass
class CircuitQ:
    """Ordered quantum gate list over ``n`` qubits."""

    n: int
    gates: list = field(default_factory=list)

    def validate(self) -> None:
        if type(self.n) is not int or self.n < 0:
            raise ValueError(f"invalid circuit width: {self.n!r}")
        for gate in self.gates:
            if not isinstance(gate, QGate):
                raise ValueError(f"invalid gate: {gate!r}")
            wires = gate.targets()
            if any(type(w) is not int or not 0 <= w < self.n for w in wires):
                raise ValueError(f"{gate.name} has an out-of-range operand: {wires}")
            if len(set(wires)) != len(wires):
                raise ValueError(f"{gate.name} has repeated operands: {wires}")

    # -- construction helpers -------------------------------------------------
    def add(self, *gates) -> "CircuitQ":
        self.gates.extend(gates)
        return self

    def extend(self, gates) -> "CircuitQ":
        self.gates.extend(gates)
        return self

    def copy(self) -> "CircuitQ":
        return CircuitQ(self.n, list(self.gates))

    def bind(self, f) -> "CircuitQ":
        return CircuitQ(self.n, [g.bind(f) for g in self.gates])

    def bound(self) -> bool:
        return all(getattr(g, "is_bound", True) for g in self.gates)

    # -- exact evaluation -----------------------------------------------------
    def statevector(self, initial: int = 0) -> np.ndarray:
        self.validate()
        psi = np.zeros(1 << self.n, dtype=complex)
        psi[initial] = 1.0
        for gate in self.gates:
            gate.apply(psi, self.n)
        return psi

    def apply_to(self, psi: np.ndarray) -> np.ndarray:
        psi = np.array(psi, dtype=complex, copy=True)
        for gate in self.gates:
            gate.apply(psi, self.n)
        return psi

    def unitary(self) -> np.ndarray:
        """Full 2^n x 2^n matrix (small n only)."""
        dim = 1 << self.n
        u = np.zeros((dim, dim), dtype=complex)
        for col in range(dim):
            psi = np.zeros(dim, dtype=complex)
            psi[col] = 1.0
            for gate in self.gates:
                gate.apply(psi, self.n)
            u[:, col] = psi
        return u

    # -- cost -----------------------------------------------------------------
    def cost(self) -> GateCost:
        total = GateCost()
        for gate in self.gates:
            total = total + gate.cost()
        return total

    def gate_count(self) -> int:
        return len(self.gates)

    def two_qubit_gates(self) -> int:
        return sum(1 for g in self.gates if len(g.targets()) >= 2 and not isinstance(g, _Phase))

    def oracle_queries(self) -> int:
        return self.cost().oracle_queries

    def depth(self) -> int:
        t = [0] * self.n
        for g in self.gates:
            wires = g.targets()
            start = max((t[i] for i in wires), default=0)
            end = start + 1
            for i in wires:
                t[i] = end
        return max(t) if self.n else 0

    def spacetime(self) -> int:
        """Logical spacetime volume = width * depth (the paper's headline metric)."""
        return self.n * self.depth()

    def __len__(self) -> int:
        return len(self.gates)
