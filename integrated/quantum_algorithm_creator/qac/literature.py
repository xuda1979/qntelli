"""Curated literature anchors: known algorithms, costs, and lower bounds.

The reversible-arithmetic modules judged "novelty" only against circuits in
this repository, which cannot establish literature novelty.  This table is the
missing anchor: for each well-studied quantum problem it records the published
solution, its headline cost, and -- crucially -- whether that cost is a proven
*lower bound*.  A candidate is then "valuable" by a defensible rule:

  * it beats the published cost (strict improvement), or
  * the problem has a proven query lower bound and the candidate attains it
    (``optimal``: no improvement is even possible, so matching is the value).

The table is intentionally small and manually curated from standard references.
It is data, not a proof engine: ``status`` strings are claims a reviewer can
audit against the cited source, and every cost is re-measured on our own
evaluated circuits where a comparison is made.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LiteratureEntry:
    key: str
    algorithm: str
    problem: str
    published_cost: str          # human-readable headline cost
    lower_bound: str | None      # proven lower bound, if any
    status: str                  # "optimal" | "competitive" | "superseded"
    source: str


# Curated anchors for the problems this agent can currently verify exactly.
LITERATURE: dict[str, LiteratureEntry] = {
    "deutsch-jozsa": LiteratureEntry(
        key="deutsch-jozsa",
        algorithm="Deutsch-Jozsa",
        problem="distinguish constant from balanced f:{0,1}^n->{0,1}",
        published_cost="1 quantum query (deterministic)",
        lower_bound="1 query (deterministic); classical needs 2^{n-1}+1",
        status="optimal",
        source="Deutsch & Jozsa, Proc. R. Soc. A 439 (1992)",
    ),
    "bernstein-vazirani": LiteratureEntry(
        key="bernstein-vazirani",
        algorithm="Bernstein-Vazirani",
        problem="recover hidden string s from f(x)=s.x mod 2",
        published_cost="1 quantum query",
        lower_bound="1 query (exact recovery); classical needs n",
        status="optimal",
        source="Bernstein & Vazirani, SIAM J. Comput. 26 (1997)",
    ),
    "grover": LiteratureEntry(
        key="grover",
        algorithm="Grover search",
        problem="find one marked item among N=2^n",
        published_cost="~ (pi/4) sqrt(N) oracle queries",
        lower_bound="Theta(sqrt(N)) oracle queries (BBBV 1997)",
        status="optimal",
        source="Grover, STOC 1996; Boyer-Brassard-Hoyer-Tapp, Fortschr. Phys. 1998",
    ),
    "qft": LiteratureEntry(
        key="qft",
        algorithm="Quantum Fourier Transform",
        problem="map |x> to (1/sqrt N) sum_y w^{xy}|y>",
        published_cost="O(n^2) gates (exact); O(n log n) approximate (AQFT)",
        lower_bound="Omega(n log n) for exact QFT on a line",
        status="competitive",
        source="Coppersmith, IBM J. Res. Dev. 1994 (approximate QFT)",
    ),
    "qpe": LiteratureEntry(
        key="qpe",
        algorithm="Quantum Phase Estimation",
        problem="estimate the eigenphase theta of U|psi>=e^{2pi i theta}|psi> "
                "to m bits (frequency/energy eigenvalue readout)",
        published_cost="O(m^2) gates + O(1/eps) U-evaluations for m-bit precision",
        lower_bound="Theta(1/eps) queries to U for precision eps (phase-estimation bound)",
        status="optimal",
        source="Kitaev, arXiv:quant-ph/9511026 (1995); Cleve et al., Proc. R. Soc. A 454 (1998)",
    ),
    "aqft": LiteratureEntry(
        key="aqft",
        algorithm="Approximate QFT",
        problem="epsilon-approximate the QFT with pruned phases",
        published_cost="O(n log(1/epsilon)) gates",
        lower_bound=None,
        status="competitive",
        source="Coppersmith 1994; Cleve & Watrous, STOC 2000 (near-optimal)",
    ),
}


def anchor(key: str) -> LiteratureEntry | None:
    return LITERATURE.get(key)


def is_optimal(key: str) -> bool:
    entry = LITERATURE.get(key)
    return bool(entry and entry.status == "optimal")
