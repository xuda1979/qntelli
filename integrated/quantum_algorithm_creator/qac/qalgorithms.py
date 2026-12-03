"""Known-good quantum algorithms, expressed as verifiable candidates.

Every candidate here is a *traditional* algorithm (reproduced, not invented)
whose value is anchored in published lower bounds rather than in a post-hoc
comparison with this repo's own baselines.  The purpose is twofold:

  1. It proves the new quantum substrate (``qgates``/``qspec``) can express
     genuine interference algorithms exactly, end to end.
  2. It gives the discovery loop honest "known-good" seeds and an honest
     *value ceiling*: a claimed invention is only valuable if it beats, or
     provably matches optimally, a published result -- not merely a sibling
     circuit in this repository.

Each ``Candidate`` exposes ``build(n) -> CircuitQ`` already closed over the
concrete oracle for that ``n`` so it is exactly simulable in the verifier.
The accompanying ``spec(n)`` is the frozen problem statement.
"""

from __future__ import annotations

import numpy as np

from .qgates import (CNOT, CZ, H, MCZ, X, Z, CircuitQ, PhaseOracle,
                     BitOracle)
from .qspec import QuantumSpec, SpecKind


# ---------------------------------------------------------------------------
# Deutsch-Jozsa: constant vs balanced, one query, certainty.
# Lower bound: 1 query (classical deterministic needs 2^{n-1}+1).  Optimal.
# ---------------------------------------------------------------------------

def _dj_factory(n: int, kind: str):
    """Return (concrete f, spec target matrix) for an n-bit DJ instance.

    We verify the *unitary* action of the DJ circuit for a fixed representative
    oracle of each type; the algorithm's claim (constant -> all-|0> output,
    balanced -> orthogonal to all-|0>) is checked separately below.
    """
    if kind == "constant0":
        f = lambda a: 0
    elif kind == "constant1":
        f = lambda a: 1
    elif kind == "parity":           # balanced: f = parity
        f = lambda a: bin(a).count("1") & 1
    elif kind == "balanced_half":    # balanced: f = top bit
        f = lambda a: (a >> (n - 1)) & 1
    elif kind == "balanced_half_lo":  # balanced: f=1 on the lower half of inputs
        f = lambda a: 1 if a < (1 << (n - 1)) else 0
    else:
        raise ValueError(kind)
    return f


def build_deutsch_jozsa(n: int, kind: str = "parity") -> CircuitQ:
    """Single-query DJ circuit.  Qubits 0..n-1 = input, qubit n = ancilla
    (initialised to |1> by the X).  After H^all, oracle, H^all the input
    register is all-|0> iff f is constant."""
    f = _dj_factory(n, kind)
    c = CircuitQ(n + 1)
    c.add(*[X(n)])
    c.add(*[H(q) for q in range(n + 1)])
    c.add(BitOracle(tuple(range(n)), n, f, label=kind))
    c.add(*[H(q) for q in range(n)])
    return c


def deutsch_jozsa_is_constant(n: int, kind: str) -> bool:
    """Register measurement outcome: P(input==0) is 1 for constant, 0 for balanced."""
    c = build_deutsch_jozsa(n, kind)
    psi = c.statevector()
    p_all_zero = 0.0
    for idx in range(1 << (n + 1)):
        if (idx & ((1 << n) - 1)) == 0:
            p_all_zero += abs(psi[idx]) ** 2
    return p_all_zero > 0.5


def dj_candidate(n_bits: int, kind: str = "parity"):
    """Package a fixed-size DJ instance as a verify-able candidate."""
    from .library import Candidate  # reuse the repo's uniform surface

    def build(n):
        return build_deutsch_jozsa(n, kind)

    return Candidate(f"quantum:deutsch-jozsa:{kind}", "Q", build,
                     lambda n: {}, lambda n: n + 1, lambda n: [n])


# ---------------------------------------------------------------------------
# Bernstein-Vazirani: recover a hidden string s in one query.
# Lower bound: 1 query (classical needs n).  Optimal.
# ---------------------------------------------------------------------------

def build_bernstein_vazirani(n: int, secret: int) -> CircuitQ:
    """|x>|1> -> ... -> H^n leaves |s> on the input register, one query."""
    f = lambda a: bin(a & secret).count("1") & 1
    c = CircuitQ(n + 1)
    c.add(X(n))
    c.add(*[H(q) for q in range(n + 1)])
    c.add(BitOracle(tuple(range(n)), n, f, label=f"bv:{secret}"))
    c.add(*[H(q) for q in range(n)])
    return c


def bv_recovered_secret(n: int, secret: int) -> int:
    """Most likely input-register outcome = recovered secret."""
    psi = build_bernstein_vazirani(n, secret).statevector()
    probs = np.zeros(1 << n)
    for idx in range(1 << (n + 1)):
        probs[idx & ((1 << n) - 1)] += abs(psi[idx]) ** 2
    return int(np.argmax(probs))


# ---------------------------------------------------------------------------
# Grover: quadratic speedup.  Value = proven optimal query complexity
# (Theta(sqrt(N))), so any *provably-correct* implementation at the known
# round count is valuable-by-definition; improvements must lower constant
# factors or gate cost per round, verified exactly.
# ---------------------------------------------------------------------------

def build_grover(n: int, marked: int, rounds: int | None = None,
                 diffusion_override=None) -> CircuitQ:
    """One marked item in N=2^n.  Optimal rounds = floor(pi/4 * sqrt(N))."""
    N = 1 << n
    if rounds is None:
        rounds = max(1, int(np.floor(np.pi / 4 * np.sqrt(N))))
    f = lambda a: a == marked
    c = CircuitQ(n)
    c.add(*[H(q) for q in range(n)])
    oracle = PhaseOracle(tuple(range(n)), f, label=f"mark:{marked}")
    diff = diffusion_override if diffusion_override is not None else _standard_diffusion(n)
    for _ in range(rounds):
        c.add(oracle)
        c.extend(diff)
    return c


def _standard_diffusion(n: int):
    """2|s><s| - I via H^n, X^n, multi-controlled Z, X^n, H^n."""
    gates = [H(q) for q in range(n)]
    gates += [X(q) for q in range(n)]
    gates.append(MCZ(tuple(range(n))))
    gates += [X(q) for q in range(n)]
    gates += [H(q) for q in range(n)]
    return gates


def grover_success(n: int, marked: int, rounds: int | None = None,
                   diffusion_override=None) -> float:
    psi = build_grover(n, marked, rounds, diffusion_override).statevector()
    return float(abs(psi[marked]) ** 2)


def grover_candidate(n_bits: int, marked: int, rounds: int | None = None,
                     diffusion_override=None):
    from .library import Candidate
    return Candidate(
        f"quantum:grover:{n_bits}:{marked}", "Q",
        lambda n: build_grover(n, marked, rounds, diffusion_override),
        lambda n: {}, lambda n: n, lambda n: [],
    )


# ---------------------------------------------------------------------------
# Frozen specs for the above, for use with qspec.verify
# ---------------------------------------------------------------------------

def dj_p_all_zero(n: int, kind: str) -> float:
    """P(input register measures to 0^n) after the DJ circuit. Exact."""
    c = build_deutsch_jozsa(n, kind)
    psi = c.statevector()
    return float(sum(abs(psi[idx]) ** 2 for idx in range(1 << (n + 1))
                     if (idx & ((1 << n) - 1)) == 0))


def dj_spec(n_bits: int) -> QuantumSpec:
    """Frozen spec for the *Deutsch-Jozsa decision*.  The correctness
    proposition is checked by the dedicated predicate below, not by an exact
    unitary match (a balanced oracle has no unique forced output); the spec
    here freezes the cost proposition and the required decision semantics."""
    return QuantumSpec(
        key="deutsch-jozsa", kind=SpecKind.BASIS_ACTION,
        target=lambda n: {},   # unused: correctness checked by dj_decision_ok
        sizes=(1, 2, 3, 4), cost_class="poly", cost_symbol="spacetime",
        success_prob=1.0, reference="Deutsch & Jozsa 1992 (1-query optimal)",
        notes={"data_n": lambda n: n,
               "decision": "P(0^n)=1 for constant, 0 for balanced"},
    )


def dj_decision_ok(n: int, kind: str) -> bool:
    """The one-qubit decision: threshold P(0^n) at 0.5 reproduces the truth."""
    p0 = dj_p_all_zero(n, kind)
    decided_constant = p0 > 0.5
    return decided_constant == kind.startswith("constant")


def grover_spec(n_bits: int, marked: int, required: float | None = None) -> QuantumSpec:
    """Frozen spec: starting from all-|0>, measure the n-bit register and
    observe ``marked`` with probability >= required (default: the optimal-round
    success probability).  The oracle is the fixed one for ``marked``.

    A fixed ``marked`` is only meaningful at sizes where ``marked < 2^n``; the
    spec exposes that via ``valid_sizes`` so discovery never evaluates an
    impossible instance (which would index outside the register)."""
    if marked >= (1 << n_bits):
        raise ValueError(f"marked={marked} does not fit in {n_bits} bits")
    if required is None:
        required = grover_success(n_bits, marked)
    return QuantumSpec(
        key=f"grover/{n_bits}/{marked}", kind=SpecKind.SAMPLED_BASIS,
        target=lambda n: {x: marked for x in range(1 << n)},
        sizes=(n_bits,), cost_class="poly", cost_symbol="oracle_queries",
        success_prob=required, input_states=lambda n: (0,),
        valid_sizes=lambda n: n == n_bits,   # fixed instance: one size only
        reference="Grover 1996; optimal rounds Theta(sqrt(N))",
        notes={"data_n": lambda n: n},
    )


def bv_spec(n_bits: int, secret: int) -> QuantumSpec:
    return QuantumSpec(
        key=f"bernstein-vazirani/{n_bits}/{secret}", kind=SpecKind.SAMPLED_BASIS,
        target=lambda n: {x: secret for x in range(1 << n)},
        sizes=(n_bits,), cost_class="poly", cost_symbol="oracle_queries",
        success_prob=1.0, input_states=lambda n: (0,),
        valid_sizes=lambda n: n == n_bits,   # fixed instance: one size only
        reference="Bernstein & Vazirani 1993 (1-query optimal)",
        notes={"data_n": lambda n: n},
    )
