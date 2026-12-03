"""Given a scientific/real problem, formulate a frozen quantum spec + plan.

This is the entry point the user asked for: hand it a natural-language problem
or a structured descriptor, and it returns a :class:`QuantumSpec` (frozen
correctness + cost) plus the literature anchor and a proposer that the
discovery loop (:mod:`qac.qsearch`) can drive.  If the problem has no textbook
template in the curated library, the plan routes to *invention mode* (novelty
unassessed until a published baseline is supplied or a lower bound matched),
exactly mirroring the paper's triage between known and novel targets.

Scope discipline: this module does not pretend to solve arbitrary science from
prose.  It maps a problem onto the set of contracts this agent can *verify
exactly* (small, structure-rich problems) and says so clearly when it cannot.
That honesty is the point -- an unverifiable "solution" is not a deliverable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import qalgorithms as alg
from . import qpe as _qpe
from .literature import LITERATURE, LiteratureEntry
from .qspec import QuantumSpec

@dataclass
class QuantumPlan:
    problem: str
    spec: QuantumSpec | None
    anchor: LiteratureEntry | None
    mode: str                       # "known" | "invention" | "unsupported"
    baseline_metric: int | None
    notes: list = field(default_factory=list)

    @property
    def deliverable(self) -> bool:
        return self.mode in ("known", "invention") and self.spec is not None


# Structured templates for the problems we can verify exactly right now.
# ``params`` feed the concrete spec; sizes not listed are rejected honestly.
SUPPORTED = {
    "deutsch-jozsa": lambda p: alg.dj_spec(p.get("n_bits", 3)),
    "bernstein-vazirani": lambda p: alg.bv_spec(p.get("n_bits", 4), p.get("secret", 5)),
    "grover": lambda p: alg.grover_spec(p.get("n_bits", 4), p.get("marked", 1),
                                        p.get("required")),
    "qpe": lambda p: _qpe.qpe_spec(p.get("n_bits", 3), p.get("phase_s", 5)),
}

_KEYWORDS = {
    "deutsch-jozsa": ("deutsch", "jozsa", "constant", "balanced"),
    "bernstein-vazirani": ("bernstein", "vazirani", "hidden string", "secret xor",
                           "linear function"),
    "grover": ("grover", "search", "marked", "unstructured", "database", "find one"),
    "qpe": ("phase estimation", "eigenphase", "eigenvalue", "qpe",
            "frequency estimation", "energy eigenvalue"),
    "qft": ("fourier", "qft", "period"),
}

# Order matters when a phrase matches several keys; most specific first.
# "phase estimation"/"eigenvalue" must win over qft's "period".
_ROUTE_ORDER = ("bernstein-vazirani", "deutsch-jozsa", "grover", "qpe", "qft")


def _route(text: str) -> str | None:
    low = text.lower()
    for key in _ROUTE_ORDER:
        if any(w in low for w in _KEYWORDS[key]):
            return key
    return None


def plan_from_problem(problem: str, *, template: str | None = None,
                      params: dict | None = None,
                      baseline_metric: int | None = None) -> QuantumPlan:
    """Turn a problem description into a frozen spec + literature anchor.

    Precedence: explicit ``template`` > keyword routing over ``problem``.
    Unknown problems return mode 'unsupported' with a clear note.
    """
    params = params or {}
    key = template or _route(problem)
    if key is None:
        return QuantumPlan(problem, None, None, "unsupported", baseline_metric,
                           notes=["No exactly-verifiable template matches this problem. "
                                  "Add a spec (qspec.QuantumSpec) + published baseline to "
                                  "run discovery; unverifiable targets are rejected by design."])
    if key in SUPPORTED:
        spec = SUPPORTED[key](params)
        anchor = LITERATURE.get(key)
        status = anchor.status if anchor else "unassessed"
        metric = baseline_metric
        if anchor and anchor.status == "optimal":
            metric = None  # value is "matches lower bound", not a beat
        return QuantumPlan(
            problem, spec, anchor, "known", metric,
            notes=[f"routed to {key}; literature status={status}",
                   "known-good solution available in qac.qalgorithms"],
        )
    if key in ("qft", "aqft"):
        # QFT is handled by the dedicated certified AQFT search (qac.qft).
        anchor = LITERATURE.get("aqft")
        return QuantumPlan(
            problem, None, anchor, "known", baseline_metric,
            notes=["QFT/AQFT optimisation is handled by qac.qft.search_aqft "
                   "(exact operator-error certification), not the generic loop."],
        )
    return QuantumPlan(problem, None, None, "unsupported", baseline_metric,
                       notes=[f"template '{key}' recognised but not yet wired to a spec"])


def available_problems() -> tuple[str, ...]:
    return tuple(SUPPORTED)
