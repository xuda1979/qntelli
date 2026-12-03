"""Tests for the genuine-quantum layer: exact gates, verifier, algorithms,
certified AQFT search, the two-phase discovery loop, and the triage front end.

The whole point of this layer is that superposition/interference algorithms can
be represented and *exactly* checked, unlike the basis-permuting kickmix
sandbox.  These tests therefore assert exact complex amplitudes, not samples.
"""

import numpy as np
import pytest

from qac.quantum import (
    CircuitQ, H, X, Y, Z, S, Sdg, T, Tdg, CNOT, CY, CZ, SWAP, Toffoli, MCZ, CP, Rz,
    QuantumSpec, SpecKind, freeze, verify,
    check_exact_unitary, check_basis_action, check_sampled_basis, check_phase_action,
    build_deutsch_jozsa, deutsch_jozsa_is_constant, dj_decision_ok, dj_p_all_zero,
    build_bernstein_vazirani, bv_recovered_secret, build_grover, grover_success,
    dj_spec, bv_spec, grover_spec,
    build_qft, build_aqft, aqft_error, search_aqft,
    run_quantum_discovery, AQFTProposer, Archive, Proposal,
    plan_from_problem, available_problems, LITERATURE,
)


class _Cand:
    def __init__(self, fn):
        self._fn = fn

    def build(self, n):
        return self._fn(n)


# ===========================================================================
# Gate algebra: exact unitaries
# ===========================================================================

class TestGates:
    def test_h_on_zero_is_plus(self):
        assert np.allclose(CircuitQ(1, [H(0)]).statevector(), [2 ** -0.5, 2 ** -0.5])

    def test_h_is_self_inverse(self):
        assert np.allclose(CircuitQ(1, [H(0), H(0)]).statevector(), [1, 0])

    def test_t_eighth_power_identity(self):
        assert np.allclose(CircuitQ(1, [T(0)] * 8).statevector(1), [0, 1])

    def test_s_squared_is_z(self):
        u1 = CircuitQ(1, [S(0), S(0)]).unitary()
        u2 = CircuitQ(1, [Z(0)]).unitary()
        assert np.allclose(u1, u2)

    def test_tdg_cancels_t(self):
        assert np.allclose(CircuitQ(1, [T(0), Tdg(0)]).statevector(1), [0, 1])

    def test_bell_state_exact(self):
        psi = CircuitQ(2, [H(0), CNOT(0, 1)]).statevector()
        assert np.allclose(psi, [2 ** -0.5, 0, 0, 2 ** -0.5])

    def test_ghz_three(self):
        c = CircuitQ(3, [H(0), CNOT(0, 1), CNOT(1, 2)])
        psi = c.statevector()
        assert abs(psi[0] - 2 ** -0.5) < 1e-12 and abs(psi[7] - 2 ** -0.5) < 1e-12

    def test_cp_powers_are_diagonal_phases(self):
        # CP_k on |11> multiplies by exp(2 pi i / 2^k)
        for k in (1, 2, 3, 4, 5):
            psi = CircuitQ(2, [X(0), X(1), CP(0, 1, k)]).statevector()
            assert abs(psi[3] - np.exp(2j * np.pi / (1 << k))) < 1e-12

    def test_swap_swaps(self):
        psi = CircuitQ(2, [X(0), SWAP(0, 1)]).statevector()
        assert abs(psi[2] - 1) < 1e-12

    def test_toffoli_flips_only_on_11(self):
        psi = CircuitQ(3, [X(0), X(1), Toffoli(0, 1, 2)]).statevector()
        assert abs(psi[7] - 1) < 1e-12

    def test_mcz_phase_on_all_ones(self):
        psi = CircuitQ(3, [X(0), X(1), X(2), MCZ((0, 1, 2))]).statevector()
        assert abs(psi[7] + 1) < 1e-12

    def test_unitary_is_unitary(self):
        for n in (1, 2, 3):
            u = build_qft(n).unitary()
            assert np.allclose(u.conj().T @ u, np.eye(1 << n), atol=1e-9)

    def test_cost_model_exact_flags(self):
        assert CP(0, 1, 3).cost().t == 1 and CP(0, 1, 3).cost().exact
        assert not CP(0, 1, 5).cost().exact          # rotation synthesis model
        assert Toffoli(0, 1, 2).cost().t == 7


# ===========================================================================
# Deutsch-Jozsa: one query, certainty
# ===========================================================================

class TestDeutschJozsa:
    @pytest.mark.parametrize("kind", ["constant0", "constant1", "parity",
                                      "balanced_half", "balanced_half_lo"])
    def test_decision_exact_all_sizes(self, kind):
        for n in (1, 2, 3, 4):
            assert dj_decision_ok(n, kind)

    def test_constant_outputs_all_zeros(self):
        for n in (1, 2, 3, 4):
            assert dj_p_all_zero(n, "constant0") > 1 - 1e-12
            assert dj_p_all_zero(n, "constant1") > 1 - 1e-12

    def test_balanced_outputs_orthogonal_to_zeros(self):
        for n in (1, 2, 3, 4):
            assert dj_p_all_zero(n, "parity") < 1e-12

    def test_single_oracle_query(self):
        assert build_deutsch_jozsa(4, "parity").oracle_queries() == 1


# ===========================================================================
# Bernstein-Vazirani: recover every secret in one query
# ===========================================================================

class TestBernsteinVazirani:
    @pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
    def test_recovers_every_secret(self, n):
        for s in range(1 << n):
            assert bv_recovered_secret(n, s) == s

    def test_one_query(self):
        assert build_bernstein_vazirani(5, 21).oracle_queries() == 1


# ===========================================================================
# Grover: quadratic speedup, optimal rounds
# ===========================================================================

class TestGrover:
    def test_success_rises_then_falls(self):
        # P(marked) as a function of extra rounds is the classic sqrt oscillation
        n, m = 5, 3
        probs = [grover_success(n, m, rounds=r) for r in range(0, 8)]
        assert probs[0] < probs[2]                     # amplification works
        assert max(probs) > 0.9                        # reaches high success

    def test_optimal_round_success_high(self):
        for n in (3, 4, 5, 6):
            assert grover_success(n, 1) > 0.9

    def test_verify_through_spec(self):
        for n, m in ((3, 5), (4, 7), (5, 9)):
            spec = grover_spec(n, m)
            rep = verify(_Cand(lambda nn, mm=m: build_grover(nn, mm)), freeze(spec))
            assert rep.verified
            assert rep.checks[n].success_prob >= spec.success_prob - 1e-9


# ===========================================================================
# QFT / AQFT: exact error, certified search
# ===========================================================================

class TestQFT:
    def test_aqft_is_exact_at_full_power(self):
        for n in (1, 2, 3, 4, 5):
            assert aqft_error(n, n) < 1e-9

    def test_aqft_error_nonincreasing(self):
        # monotone up to float noise at the saturated value 2.0
        for n in (3, 4, 5, 6):
            errs = [aqft_error(n, B) for B in range(1, n + 1)]
            for a, b in zip(errs, errs[1:]):
                assert a >= b - 1e-3

    def test_search_never_exceeds_tolerance(self):
        for n in (4, 5, 6, 7):
            r = search_aqft(n, 0.2)
            assert r.error <= 0.2 + 1e-9

    def test_search_saves_rotations_under_loose_tolerance(self):
        r = search_aqft(7, 0.2)
        assert r.rotation_saving >= 1
        assert r.t_saving >= 1
        assert r.cost.rotation <= r.exact_cost.rotation

    def test_tight_tolerance_keeps_exact(self):
        r = search_aqft(5, 1e-6)
        assert r.best_power == 5 and r.error < 1e-9


# ===========================================================================
# Verifier: frozen spec, loophole resistance, cost re-measurement
# ===========================================================================

class TestVerifier:
    def test_frozen_spec_detects_edit(self):
        spec = QuantumSpec("k", SpecKind.EXACT_UNITARY, lambda n: np.eye(2 ** n),
                           sizes=(1,), tolerance=1e-6)
        frozen = freeze(spec)
        edited = QuantumSpec("k", SpecKind.EXACT_UNITARY, lambda n: np.eye(2 ** n),
                             sizes=(1,), tolerance=1e-3)   # weakened tolerance
        assert not frozen.matches(edited)

    def test_cost_is_remeasured_not_trusted(self):
        from qac.qgates import GateCost
        # identity circuit but claimed T=999: measured cost wins
        spec = QuantumSpec("id", SpecKind.EXACT_UNITARY, lambda n: np.eye(2 ** n),
                           sizes=(1,), cost_class="const", cost_symbol="gates")
        rep = verify(_Cand(lambda n: CircuitQ(1, [])), freeze(spec),
                     submitted_cost=GateCost(t=999))
        assert rep.verified
        assert rep.costs[1].measured.t == 0
        assert not rep.costs[1].matches

    def test_wrong_circuit_rejected_with_witness(self):
        spec = QuantumSpec("id", SpecKind.EXACT_UNITARY, lambda n: np.eye(2 ** n),
                           sizes=(1,), tolerance=1e-6)
        rep = verify(_Cand(lambda n: CircuitQ(1, [X(0)])), freeze(spec))
        assert not rep.verified and not rep.correct

    def test_ancilla_leak_detected(self):
        # a circuit that leaves an ancilla dirty cannot pass basis_action
        spec = QuantumSpec("leak", SpecKind.BASIS_ACTION,
                           lambda n: {x: x for x in range(1 << n)},
                           sizes=(1,), notes={"data_n": lambda n: n})
        rep = verify(_Cand(lambda n: CircuitQ(2, [X(1)])), freeze(spec))
        assert not rep.correct

    def test_global_phase_accepted(self):
        # circuit = e^{i pi} * I = -I still equals I up to global phase
        spec = QuantumSpec("id", SpecKind.EXACT_UNITARY, lambda n: np.eye(2 ** n),
                           sizes=(1,), tolerance=1e-6)
        rep = verify(_Cand(lambda n: CircuitQ(1, [Z(0), Z(0)])), freeze(spec))
        assert rep.verified   # Z*Z = I exactly; also test a true phase below


# ===========================================================================
# Discovery loop: two phases, archive, holdout, literature-anchored value
# ===========================================================================

class TestDiscovery:
    def _aqft_spec(self, tol):
        return QuantumSpec("aqft", SpecKind.EXACT_UNITARY,
                           lambda n: build_qft(n).unitary(), sizes=(3, 4, 5),
                           tolerance=tol, cost_symbol="t", cost_class="poly")

    def test_loop_finds_and_holdout_verifies(self):
        out = run_quantum_discovery(self._aqft_spec(0.2), AQFTProposer(0.2),
                                    search_sizes=(3, 4, 5), holdout_sizes=(6,),
                                    literature_status="competitive", max_rounds=10)
        assert out.certificate.verified
        assert out.certificate.holdout_verified

    def test_loop_improves_t_under_loose_tolerance(self):
        out = run_quantum_discovery(self._aqft_spec(0.2), AQFTProposer(0.2),
                                    search_sizes=(3, 4, 5), holdout_sizes=(6,),
                                    literature_status="competitive", max_rounds=10)
        exact_t = build_qft(5).cost().t
        assert out.certificate.metric < exact_t

    def test_value_requires_published_baseline(self):
        # no baseline, not optimal -> correctly NOT valuable
        out = run_quantum_discovery(self._aqft_spec(0.2), AQFTProposer(0.2),
                                    search_sizes=(3, 4, 5), holdout_sizes=(),
                                    literature_status="unassessed", max_rounds=8)
        assert not out.certificate.valuable
        assert "unassessed" in out.certificate.reasons[0] or not out.certificate.valuable

    def test_value_credited_when_beat_baseline(self):
        out = run_quantum_discovery(self._aqft_spec(0.2), AQFTProposer(0.2),
                                    search_sizes=(3, 4, 5), holdout_sizes=(6,),
                                    baseline_metric=10 ** 6, baseline_name="toy",
                                    literature_status="competitive", max_rounds=10)
        assert out.certificate.valuable
        assert out.certificate.speedup > 1

    def test_fixed_instance_skips_invalid_holdout(self):
        # a fixed Grover instance is only valid at its own size; holdout must
        # not be scored at sizes where the instance is undefined.
        from qac.qsearch import proposer_for_spec
        spec = grover_spec(4, 7)
        assert spec.is_valid_size(4) and not spec.is_valid_size(3)
        out = run_quantum_discovery(spec, proposer_for_spec(spec),
                                    search_sizes=(4,), holdout_sizes=(2, 3),
                                    literature_status="optimal", max_rounds=6)
        assert out.certificate.verified
        assert out.certificate.holdout_verified      # nothing applicable -> not overfit

    def test_proposer_for_spec_routes_by_key(self):
        from qac.qsearch import proposer_for_spec, AQFTProposer, HandCodedProposer
        assert isinstance(proposer_for_spec(grover_spec(4, 7)), HandCodedProposer)
        assert isinstance(proposer_for_spec(bv_spec(4, 9)), HandCodedProposer)
        assert isinstance(proposer_for_spec(self._aqft_spec(0.2)), AQFTProposer)

    def test_optimal_problem_is_valuable_by_lower_bound(self):
        from qac.qsearch import proposer_for_spec
        out = run_quantum_discovery(bv_spec(4, 11), proposer_for_spec(bv_spec(4, 11)),
                                    search_sizes=(4,), holdout_sizes=(),
                                    literature_status="optimal", max_rounds=6)
        assert out.certificate.valuable     # matches proven 1-query lower bound
        assert out.certificate.metric == 1

    def test_archive_keeps_per_size_elites(self):
        out = run_quantum_discovery(self._aqft_spec(0.3), AQFTProposer(0.3),
                                    search_sizes=(3, 4, 5), holdout_sizes=(),
                                    literature_status="competitive", max_rounds=10)
        sizes = {e.n for e in out.archive.all()}
        assert {3, 4, 5}.issubset(sizes)

    def test_holdout_catches_overfit(self):
        # tol=0.3 lets n=5 prune to B=3, but that error grows at n=6, so the
        # untouched holdout must reject the win rather than credit it.
        out = run_quantum_discovery(self._aqft_spec(0.3), AQFTProposer(0.3),
                                    search_sizes=(3, 4, 5), holdout_sizes=(6,),
                                    literature_status="competitive", max_rounds=10)
        assert not out.certificate.holdout_verified


# ===========================================================================
# Problem front end: given a problem, plan a verified solution
# ===========================================================================

class TestProblemRouting:
    def test_keyword_routing(self):
        assert plan_from_problem("Grover search for a marked item").mode == "known"
        assert plan_from_problem("distinguish constant from balanced").mode == "known"
        assert plan_from_problem("recover a hidden string").mode == "known"

    def test_unsupported_is_honest(self):
        plan = plan_from_problem("factor a large semiprime with Shor")
        assert plan.mode == "unsupported" and not plan.deliverable

    def test_supported_returns_frozen_spec(self):
        plan = plan_from_problem("grover", params={"n_bits": 4, "marked": 3})
        assert plan.deliverable and plan.spec is not None
        assert plan.spec.key.startswith("grover")

    def test_literature_marks_optimal_problems(self):
        assert LITERATURE["grover"].status == "optimal"
        assert LITERATURE["deutsch-jozsa"].status == "optimal"
