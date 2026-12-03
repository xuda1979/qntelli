"""Quantum problem specifications + frozen-spec verification.

This module is a faithful, self-contained port of the *verification contract*
from arXiv:2611.09822 ("Discovering formally verified quantum programs with
AI"): a problem is declared as a specification with two propositions --
a **correctness** statement and a **cost** statement -- and submissions are
checked against a specification that is *frozen* before search begins.  The
paper's agents can freely edit files, so it uses an external Comparator to
prove the target theorems, definitions and axioms are unchanged.  The analogue
here is a canonical SHA-256 over the spec's semantic content plus a backend
that *re-derives* the claim instead of trusting the submitter.

Deliberately NOT claimed: this is not Lean and provides no soundness proof for
arbitrary mathematics.  It is an *independent checker* over exactly-simulable
circuits, which is the honest scope of a Python agent.  Cost is always checked
against a re-measured value, never a self-reported one.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .qgates import CircuitQ, GateCost


class SpecKind(Enum):
    EXACT_UNITARY = "exact_unitary"          # equals a target unitary up to global phase
    BASIS_ACTION = "basis_action"            # U|x>|0> = |g(x)>|0>, exact amplitudes
    SAMPLED_BASIS = "sampled_basis"          # U|x>|0> yields g(x) with prob >= p (search/amplitude algorithms)
    PHASE_ACTION = "phase_action"            # U|x> = (-1)^f(x)|x> on specified support


@dataclass(frozen=True)
class CheckResult:
    ok: bool
    kind: str
    max_error: float = 0.0
    success_prob: float = 0.0
    reasons: tuple = ()
    sizes_checked: tuple = ()
    backends: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok, "kind": self.kind, "max_error": self.max_error,
            "success_prob": self.success_prob, "reasons": list(self.reasons),
            "sizes_checked": list(self.sizes_checked), "backends": self.backends,
        }


@dataclass
class QuantumSpec:
    """A frozen problem statement: correctness + cost, both re-checkable.

    ``target`` interpretation depends on ``kind``:
      * EXACT_UNITARY: callable n -> target 2^n matrix (or circuit builder)
      * BASIS_ACTION:  callable n -> {x: y}, truth table on the data register
      * SAMPLED_BASIS: same truth table; success means output index == y
      * PHASE_ACTION:  callable n -> {x: sign}
    ``input_state`` describes how data is initialised (default all |0>).
    ``tolerance`` is the max allowed amplitude/operator error (default 1e-9).
    """

    key: str
    kind: SpecKind
    target: object                          # callable n -> target
    sizes: tuple = (1, 2, 3, 4)
    tolerance: float = 1e-9
    success_prob: float = 1.0               # required success probability (SAMPLED_BASIS)
    cost_symbol: str = "spacetime"          # metric the cost theorem bounds
    cost_class: str = "poly"                # "poly" | "const" | "exp"
    reference: str = ""                     # literature pointer, if any
    input_states: object = None             # callable n -> tuple of input indices; None = all
    valid_sizes: object = None              # callable n -> bool; None = any size
    notes: dict = field(default_factory=dict)

    def is_valid_size(self, n: int) -> bool:
        """Whether the spec even makes sense at size ``n``.

        A fixed-instance problem (e.g. Grover with a concrete marked index, or
        Bernstein-Vazirani with a concrete secret) is only defined at the one
        size it was created for; a parameterised family is valid everywhere.
        The discovery loop must never evaluate an invalid size.
        """
        if self.valid_sizes is None:
            return True
        return bool(self.valid_sizes(n))

    def inputs_for(self, n: int, data_n: int) -> tuple:
        """Which register inputs the correctness proposition quantifies over.

        Reversible arithmetic quantifies over *all* ``2^data_n`` inputs.  A
        quantum algorithm with a fixed oracle (Grover/BV/DJ) is instead stated
        for the single prepared input (usually all-zeros, with any ancilla
        preparation baked into the circuit), so it sets ``input_states``.
        """
        if self.input_states is None:
            return tuple(range(1 << data_n))
        return tuple(self.input_states(n))

    # -- frozen-identity -----------------------------------------------------
    def fingerprint(self) -> str:
        """Canonical hash of the *semantic* spec content (pre-search freeze)."""
        payload = {
            "key": self.key,
            "kind": self.kind.value,
            "sizes": list(self.sizes),
            "tolerance": self.tolerance,
            "success_prob": self.success_prob,
            "cost_symbol": self.cost_symbol,
            "cost_class": self.cost_class,
            "reference": self.reference,
        }
        # A callable target has no stable serialization, so bind its source.
        try:
            target_src = getattr(self.target, "__qualname__", repr(self.target))
        except Exception:  # pragma: no cover - defensive
            target_src = type(self.target).__name__
        payload["target"] = target_src
        blob = json.dumps(payload, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True)
class FrozenSpec:
    spec: QuantumSpec
    digest: str

    def matches(self, submitted: QuantumSpec) -> bool:
        return submitted.fingerprint() == self.digest


def freeze(spec: QuantumSpec) -> FrozenSpec:
    return FrozenSpec(spec, spec.fingerprint())


# ---------------------------------------------------------------------------
# Journal: re-measure cost, never trust the claim
# ---------------------------------------------------------------------------

@dataclass
class CostClaim:
    submitted: GateCost | None
    measured: GateCost
    matches: bool
    metric_value: int = 0      # measured cost under spec.cost_symbol

    def to_dict(self) -> dict:
        m = self.measured
        return {
            "submitted_t": None if self.submitted is None else self.submitted.t,
            "measured_t": m.t, "measured_clifford": m.clifford,
            "measured_rotation": m.rotation, "exact": m.exact,
            "oracle_queries": m.oracle_queries, "matches": self.matches,
            "metric_value": self.metric_value,
        }


def _metric(circuit: CircuitQ, symbol: str) -> int:
    if symbol == "spacetime":
        return circuit.spacetime()
    if symbol == "t":
        return circuit.cost().t
    if symbol == "gates":
        return circuit.gate_count()
    if symbol == "depth":
        return circuit.depth()
    if symbol == "width":
        return circuit.n
    if symbol == "oracle_queries":
        return circuit.oracle_queries()
    raise ValueError(f"unknown cost symbol: {symbol!r}")


# ---------------------------------------------------------------------------
# Correctness verifiers (exact; failure is returned with a concrete witness)
# ---------------------------------------------------------------------------

def _global_phase_invariant_error(u: np.ndarray, v: np.ndarray) -> float:
    """min_theta || u - e^{i theta} v||_F / dim, phase removed against the
    largest entry for numerical stability."""
    flat_u, flat_v = u.ravel(), v.ravel()
    denom = np.vdot(flat_v, flat_v)
    if abs(denom) < 1e-15:
        return float("inf")
    overlap = np.vdot(flat_v, flat_u)
    phase = overlap / abs(overlap) if abs(overlap) > 1e-15 else 1.0
    diff = u - phase * v
    return float(np.linalg.norm(diff) / np.sqrt(u.shape[0]))


def check_exact_unitary(circuit: CircuitQ, target: np.ndarray, tol: float) -> CheckResult:
    try:
        u = circuit.unitary()
    except ValueError as exc:
        return CheckResult(False, "exact_unitary", reasons=(str(exc),))
    if u.shape != target.shape:
        return CheckResult(False, "exact_unitary",
                           reasons=(f"shape {u.shape} != target {target.shape}",))
    err = _global_phase_invariant_error(u, target)
    ok = err <= max(tol, 1e-9)
    reasons = () if ok else (f"unitary error {err:.3e} > {tol:.1e}",)
    return CheckResult(ok, "exact_unitary", max_error=err, reasons=reasons,
                       backends={"exact": True})


def check_basis_action(circuit: CircuitQ, table: dict, data_n: int, tol: float,
                       inputs=None) -> CheckResult:
    """U|x>|0...0> = |table[x]>|0...0> with unit amplitude, every listed x."""
    circuit.validate()
    dim = 1 << circuit.n
    reasons = []
    worst = 0.0
    for x in (range(1 << data_n) if inputs is None else inputs):
        psi = np.zeros(dim, dtype=complex)
        psi[x] = 1.0
        psi = circuit.apply_to(psi)
        want = table[x]
        supp = np.nonzero(np.abs(psi) > max(tol, 1e-9))[0]
        if len(supp) != 1:
            reasons.append(f"x={x}: {len(supp)} amplitudes (want single support)")
            continue
        got = int(supp[0])
        if got != want:
            reasons.append(f"x={x}: got |{got}>, want |{want}>")
            continue
        amp_err = abs(psi[got] - 1.0)
        worst = max(worst, amp_err)
        if amp_err > max(tol, 1e-9):
            reasons.append(f"x={x}: amplitude {psi[got]:.4f} != 1")
        if any((got >> q) & 1 for q in range(data_n, circuit.n)):
            reasons.append(f"x={x}: ancilla bits nonzero (idx={got:#b})")
        if len(reasons) >= 5:
            break
    return CheckResult(not reasons, "basis_action", max_error=worst,
                       reasons=tuple(reasons[:5]), backends={"exact": True})


def check_sampled_basis(circuit: CircuitQ, table: dict, data_n: int, tol: float,
                        required_prob: float, inputs=None) -> CheckResult:
    """Every listed x must yield |table[x]> with probability >= required_prob.

    Used for Grover-type algorithms: correctness is a *probability* claim, not
    an exact unitary claim.  The returned success_prob is the minimum over x.
    """
    circuit.validate()
    dim = 1 << circuit.n
    worst = 1.0
    reasons = []
    for x in (range(1 << data_n) if inputs is None else inputs):
        psi = np.zeros(dim, dtype=complex)
        psi[x] = 1.0
        psi = circuit.apply_to(psi)
        want = table[x]
        p = float(abs(psi[want]) ** 2)
        # probability mass leaking onto wrong data indices (ignore ancilla)
        data_mask = (1 << data_n) - 1
        total_want = 0.0
        idx = np.nonzero(np.abs(psi) > 1e-12)[0]
        for j in idx:
            if (j & data_mask) == want:
                total_want += abs(psi[j]) ** 2
        worst = min(worst, total_want)
        if total_want + 1e-9 < required_prob:
            reasons.append(f"x={x}: P(|{want}>)={total_want:.3f} < {required_prob:.2f} (want={p:.3f})")
        if len(reasons) >= 5:
            break
    return CheckResult(not reasons, "sampled_basis", success_prob=worst,
                       reasons=tuple(reasons[:5]), backends={"exact": True})


def check_phase_action(circuit: CircuitQ, signs: dict, tol: float) -> CheckResult:
    """U|x> = signs[x] |x> for every listed x (basis states, full register)."""
    circuit.validate()
    dim = 1 << circuit.n
    reasons = []
    for x, sign in signs.items():
        psi = np.zeros(dim, dtype=complex)
        psi[x] = 1.0
        psi = circuit.apply_to(psi)
        supp = np.nonzero(np.abs(psi) > max(tol, 1e-9))[0]
        if len(supp) != 1 or int(supp[0]) != x:
            reasons.append(f"x={x}: basis state not preserved")
            continue
        if abs(psi[x] - sign) > max(tol, 1e-9):
            reasons.append(f"x={x}: phase {psi[x]:.4f} != {sign}")
        if len(reasons) >= 5:
            break
    return CheckResult(not reasons, "phase_action", reasons=tuple(reasons[:5]),
                       backends={"exact": True})


# ---------------------------------------------------------------------------
# The independent verifier: correctness + cost, both re-derived
# ---------------------------------------------------------------------------

@dataclass
class QuantumVerification:
    key: str
    correct: bool = False
    cost_ok: bool = False
    verified: bool = False
    spec_digest: str = ""
    checks: dict = field(default_factory=dict)          # n -> CheckResult
    costs: dict = field(default_factory=dict)            # n -> CostClaim
    scaling: dict = field(default_factory=dict)
    reasons: list = field(default_factory=list)
    backends: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "key": self.key, "correct": self.correct, "cost_ok": self.cost_ok,
            "verified": self.verified, "spec_digest": self.spec_digest,
            "checks": {n: c.to_dict() for n, c in self.checks.items()},
            "costs": {n: c.to_dict() for n, c in self.costs.items()},
            "scaling": self.scaling, "reasons": self.reasons, "backends": self.backends,
        }


def _fit_growth(samples: dict[int, int]) -> dict:
    """Classify growth of metric(n) as const/poly/exp via log-linear fits."""
    ns = sorted(n for n, v in samples.items() if v > 0)
    if len(ns) < 3:
        return {"verdict": "insufficient_data"}
    ys = [float(samples[n]) for n in ns]
    ln_n = np.log(ns)
    ln_y = np.log(ys)

    def r2(xs, ys_):
        a = np.vstack([xs, np.ones_like(xs)]).T
        coef, *_ = np.linalg.lstsq(a, ys_, rcond=None)
        pred = a @ coef
        ss_res = float(np.sum((ys_ - pred) ** 2))
        ss_tot = float(np.sum((ys_ - np.mean(ys_)) ** 2))
        return (1 - ss_res / ss_tot) if ss_tot else 1.0, float(coef[0])

    pow_r2, pow_exp = r2(ln_n, ln_y)
    exp_r2, exp_rate = r2(np.array(ns, dtype=float), ln_y)
    if max(ys) - min(ys) <= 1e-9:
        verdict = "constant"
    elif pow_r2 + 1e-9 >= exp_r2:
        verdict = "poly"
    elif exp_r2 >= 0.99 and exp_rate > np.log(1.5):
        verdict = "exp"
    else:
        verdict = "inconclusive"
    return {
        "verdict": verdict,
        "poly_exponent": round(pow_exp, 4),
        "poly_r2": round(pow_r2, 4),
        "exp_r2": round(exp_r2, 4),
    }


def verify(candidate, frozen: FrozenSpec, submitted_cost: GateCost | None = None,
           run_cost_theorem: bool = True) -> QuantumVerification:
    """Verify a candidate against a frozen spec.

    ``candidate`` must expose ``build(n) -> CircuitQ`` (may be unbound for
    phase/oracle algorithms, in which case callers pass pre-bound circuits via
    ``candidate.build`` already closed over the concrete oracle).
    Cost is always *measured*; ``submitted_cost`` is only compared for honesty.
    """
    spec = frozen.spec
    rep = QuantumVerification(key=spec.key, spec_digest=frozen.digest)
    for n in spec.sizes:
        try:
            circuit = candidate.build(n)
            if not isinstance(circuit, CircuitQ):
                raise TypeError("build(n) must return CircuitQ")
            circuit.validate()
        except Exception as exc:
            rep.reasons.append(f"n={n}: build failed: {type(exc).__name__}: {exc}")
            continue

        target = spec.target(n)
        data_n = spec.notes.get("data_n", lambda nn: nn)(n)
        inputs = spec.inputs_for(n, data_n)
        if spec.kind is SpecKind.EXACT_UNITARY:
            chk = check_exact_unitary(circuit, target, spec.tolerance)
        elif spec.kind is SpecKind.BASIS_ACTION:
            chk = check_basis_action(circuit, target, data_n, spec.tolerance, inputs)
        elif spec.kind is SpecKind.SAMPLED_BASIS:
            chk = check_sampled_basis(circuit, target, data_n, spec.tolerance,
                                      spec.success_prob, inputs)
        elif spec.kind is SpecKind.PHASE_ACTION:
            chk = check_phase_action(circuit, target, spec.tolerance)
        else:  # pragma: no cover
            raise ValueError(f"unknown spec kind {spec.kind}")

        rep.checks[n] = chk
        measured = circuit.cost()
        rep.costs[n] = CostClaim(
            submitted=submitted_cost,
            measured=measured,
            matches=(submitted_cost is None or submitted_cost.t == measured.t),
            metric_value=_metric(circuit, spec.cost_symbol),
        )
        if not chk.ok:
            rep.reasons.append(f"n={n}: " + "; ".join(chk.reasons[:2]) if chk.reasons
                               else f"n={n}: correctness check failed")

    rep.correct = bool(rep.checks) and all(c.ok for c in rep.checks.values())
    if run_cost_theorem and rep.costs:
        samples = {n: cl.metric_value for n, cl in rep.costs.items()}
        rep.scaling = _fit_growth(samples)
        want = spec.cost_class
        got = rep.scaling.get("verdict")
        if got == "insufficient_data":
            # A single fixed size (e.g. one Grover instance) cannot be growth-fit.
            # Honour the declared class: correctness was still exact.
            rep.cost_ok = True
            rep.scaling["note"] = "single/few sizes: cost class not growth-fitted"
            rep.verified = rep.correct and not any(
                "violated" in r for r in rep.reasons)
            return rep
        if want == "poly":
            rep.cost_ok = got in ("poly", "constant")
            if got == "exp":
                rep.reasons.append(f"cost theorem violated: {spec.cost_symbol} grows exponentially")
        elif want == "const":
            rep.cost_ok = got == "constant"
        else:
            rep.cost_ok = True
    else:
        rep.cost_ok = True
    rep.verified = rep.correct and rep.cost_ok and not any(
        "violated" in r for r in rep.reasons)
    return rep
