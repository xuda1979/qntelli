"""Public facade for the genuine-quantum capability layer.

Import surface for the rest of the agent::

    from qac.quantum import (
        CircuitQ, H, CNOT, ...          # gates
        QuantumSpec, SpecKind, verify    # specs + independent verifier
        run_quantum_discovery            # two-phase discovery loop
        plan_from_problem                # real problem -> frozen spec + plan
        search_aqft                      # certified approximate-QFT optimisation
        deutsch_jozsa_..., build_grover  # known-good algorithms
    )

Nothing here weakens the existing reversible-arithmetic certification path;
this is an additive layer for superposition/interference algorithms that the
old basis-permuting sandbox could not represent at all.
"""

from .qgates import (CircuitQ, GateCost, H, X, Y, Z, S, Sdg, T, Tdg, CNOT, CY,
                     CZ, SWAP, Toffoli, MCZ, CP, Rz, BitOracle, PhaseOracle)
from .qspec import (QuantumSpec, SpecKind, CheckResult, QuantumVerification,
                    freeze, verify, check_exact_unitary, check_basis_action,
                    check_sampled_basis, check_phase_action)
from .qsearch import (Archive, Elite, Proposal, Proposer, DiscoveryCertificate,
                      DiscoveryOutcome, run_quantum_discovery, AQFTProposer,
                      HandCodedProposer, proposer_for_spec)
from .qft import (build_qft, build_aqft, aqft_error, search_aqft, AQFTResult)
from .qproblem import plan_from_problem, available_problems, QuantumPlan
from .literature import LITERATURE, anchor, is_optimal
from .qalgorithms import (build_deutsch_jozsa, deutsch_jozsa_is_constant,
                          dj_decision_ok, dj_p_all_zero, build_bernstein_vazirani,
                          bv_recovered_secret, build_grover, grover_success,
                          dj_spec, bv_spec, grover_spec)

__all__ = [
    "CircuitQ", "GateCost", "H", "X", "Y", "Z", "S", "Sdg", "T", "Tdg",
    "CNOT", "CY", "CZ", "SWAP", "Toffoli", "MCZ", "CP", "Rz", "BitOracle",
    "PhaseOracle", "QuantumSpec", "SpecKind", "CheckResult", "QuantumVerification",
    "freeze", "verify", "check_exact_unitary", "check_basis_action",
    "check_sampled_basis", "check_phase_action",
    "Archive", "Elite", "Proposal", "Proposer", "DiscoveryCertificate",
    "DiscoveryOutcome", "run_quantum_discovery", "AQFTProposer", "HandCodedProposer",
    "proposer_for_spec",
    "build_qft", "build_aqft", "aqft_error", "search_aqft", "AQFTResult",
    "plan_from_problem", "available_problems", "QuantumPlan",
    "LITERATURE", "anchor", "is_optimal",
    "build_deutsch_jozsa", "deutsch_jozsa_is_constant", "dj_decision_ok",
    "dj_p_all_zero", "build_bernstein_vazirani", "bv_recovered_secret",
    "build_grover", "grover_success", "dj_spec", "bv_spec", "grover_spec",
]
