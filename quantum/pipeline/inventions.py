#!/usr/bin/env python3
"""Reversible-arithmetic *invention* families for the five-step pipeline.

The four interference algorithms (Grover / QPE / QFT / Bernstein-Vazirani)
prove the agent can express genuine quantum interference end-to-end.  This
module adds a second, complementary class of deliverables: the *optimised
reversible building blocks* that a fault-tolerant compiler for a quantum
simulation of a plasma (or any Hamiltonian evolution) actually spends its
budget on -- comparators, popcounts, majority votes, Hamming distances,
weighted/band thresholds.

Each family here is a **provably-Pareto-dominating** circuit: the qntelli
optimiser produced a construction that is verified exhaustively over its full
basis action (all inputs, ancillas returned clean) and strictly improves on the
*textbook* reference on at least one resource axis (Toffoli / gates / depth /
width) without regressing any — the definition of a certified invention in
``qac.novelty.certify_innovation``.

The pipeline integrates them as first-class families so a natural-language
fusion problem can route to one, be generated, optimised (certificate carried),
emitted as OpenQASM 2.0, and re-verified on the Kunlun simulator against an
independent analytic truth table.

Design contracts (kept identical to ``qac.inventions`` so nothing drifts):

  * ``inventions()`` maps a *problem key* -> list of
    ``(Candidate, sizes)``.  The ``Candidate`` exposes ``build(n) -> Circuit``
    (Kickmix gates), ``spec(n)`` (basis truth table), ``n_data(n)`` and
    ``ancilla(n)``.
  * The full basis action is the correctness predicate: for every input ``x``
    the data register reads ``g(x)`` and every ancilla returns to ``|0>``.

This module intentionally owns only the *glue* (routing metadata, QASM
conversion, spec introspection).  The circuits and the certificate come from
``qac`` verbatim — no circuit is retyped here.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_QAC_ROOT = Path(__file__).resolve().parents[2] / "integrated" / "quantum_algorithm_creator"
_QAC_IMPORTED = False
_MODS: dict[str, Any] = {}


def _import_qac() -> dict[str, Any]:
    global _QAC_IMPORTED, _MODS
    root = str(_QAC_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    if not _QAC_IMPORTED:
        from qac import inventions as inv  # type: ignore
        from qac import novelty as nov  # type: ignore
        from qac import sandbox as sbx  # type: ignore
        from qac import library as lib  # type: ignore

        _MODS = dict(inv=inv, nov=nov, sbx=sbx, lib=lib)
        _QAC_IMPORTED = True
    return _MODS


# ---------------------------------------------------------------------------
# Fusion-relevant families, problem key -> human description (the ``model``
# step routes a natural-language problem onto one of these keys).
#
# Every key below is one that ``qac.inventions.inventions()`` certifies.  The
# description is what the report and the UI display; it never affects a
# verification verdict (those come from the recomputed certificate + readback).
# ---------------------------------------------------------------------------
FAMILIES = {
    "less_than": (
        "阈值比较器（等离子体状态 < 阈值）",
        "XOR 一个常数阈值比较谓词 f ^= [x < k] 到标志位；聚变诊断里用于"
        "\"密度/温度/电流是否越过危险阈值\"的实时报警判定。",
        ("threshold", "comparator", "less than", "危险阈值", "越限报警",
         "density below", "trip level", "interlock"),
    ),
    "popcount": (
        "汉明权重/计数（popcount）",
        "把 n 比特的汉明权重（置位数）写入计数器寄存器；用于再循环层/诊断"
        "阵列中\"有多少通道同时触发\"的聚合统计。",
        ("popcount", "hamming weight", "count ones", "number of fired channels",
         "触发通道计数", "majority count"),
    ),
    "majority": (
        "多数表决（majority vote）",
        "对 n 路布尔信号做多数表决；用于多路诊断三取二（triple-redundant）"
        "表决与断裂先兆的稳健判决。",
        ("majority vote", "majority", "三取二", "表决", "vote", "consensus",
         "redundant sensors"),
    ),
    "hamming_distance": (
        "汉明距离（相似度）",
        "在两段 n 比特特征之间计算逐位汉明距离；用于诊断信号与模板库的"
        "\"最相似前兆模式\"匹配。",
        ("hamming distance", "similarity", "pattern match", "汉明距离",
         "template match", "closest precursor"),
    ),
    "weighted_threshold": (
        "加权阈值（加权传感器融合）",
        "对加权比特和做阈值判决（sum w_i b_i >= theta）；用于多诊断通道的"
        "置信度加权融合与不稳定性判据。",
        ("weighted threshold", "weighted sum", "加权阈值", "sensor fusion",
         "confidence-weighted", "instability criterion"),
    ),
    "band_threshold": (
        "区间/带阈值（安全运行带）",
        "判定加权和是否落入安全运行带 [lo, hi]；用于把等离子体运行参数"
        "锁在稳定区间内的保护逻辑。",
        ("band threshold", "window", "safe operating band", "区间阈值",
         "运行带", "guard band"),
    ),
}

# Route order: more specific phrases first (e.g. \"weighted threshold\" before
# bare \"threshold\", \"band\" before the generic window words).
_ROUTE_ORDER = (
    "band_threshold", "weighted_threshold", "hamming_distance",
    "majority", "popcount", "less_than",
)


def route(text: str) -> str | None:
    """Return an invention problem key if the prose matches one, else None.

    Matches either the literal problem key (underscored) or any natural-language
    keyword.  Underscored key names are tried first so an explicit
    ``less_than`` request is not shadowed by the generic ``threshold`` keyword of
    another family.
    """
    low = (text or "").lower()
    for key in _ROUTE_ORDER:
        if key in low:
            return key
    for key in _ROUTE_ORDER:
        if any(w in low for w in FAMILIES[key][2]):
            return key
    return None


def known_keys() -> tuple[str, ...]:
    return tuple(_import_qac()["inv"].inventions().keys())


def _candidate_for(key: str, variant: int | None = None):
    """Pick one candidate + its verified size range for a problem key."""
    inv = _import_qac()["inv"].inventions()
    if key not in inv:
        raise KeyError(f"no certified invention family for {key!r}")
    pairs = inv[key]
    idx = 0 if variant is None else int(variant)
    cand, sizes = pairs[idx % len(pairs)]
    return cand, tuple(sizes)


def certify(key: str, *, variant: int | None = None,
            sizes: tuple[int, ...] | None = None) -> dict[str, Any]:
    """Recompute the invention certificate and return a JSON-safe dict.

    The certificate is the real ``certify_innovation`` output (exhaustive
    correctness over all inputs at every checked size, versus every same-
    contract baseline).  ``certified`` is True only if the circuit is correct,
    strictly Pareto-improving over *each* baseline, and structurally distinct.
    """
    mods = _import_qac()
    cand, default_sizes = _candidate_for(key, variant)
    checked = tuple(sizes) if sizes else default_sizes
    cert = mods["nov"].certify_innovation(cand, extended_sizes=checked)
    d = cert.to_dict()
    d["candidate_id"] = cand.id
    d["problem_key"] = key
    return d


def build_candidate(key: str, n: int, *, variant: int | None = None):
    """Return (candidate, Circuit at size n)."""
    cand, _ = _candidate_for(key, variant)
    return cand, cand.build(n)


def truth_table(key: str, n: int, *, variant: int | None = None) -> dict[int, int]:
    """Full basis-action truth table x -> g(x) on the data register."""
    mods = _import_qac()
    cand, _ = _candidate_for(key, variant)
    data_n = cand.n_data(n)
    outs = mods["sbx"].expected_outputs(cand.spec(n), data_n)
    return {int(x): int(y) for x, y in enumerate(outs)}


# ---------------------------------------------------------------------------
# Kickmix -> OpenQASM 2.0.  Invention circuits use only X / CNOT / Toffoli /
# (optionally) CZ / CCZ / SWAP, all of which map directly to qelib1 gates.
# ---------------------------------------------------------------------------
def _kickmix_to_qasm_lines(circuit: Any) -> list[str]:
    """Emit qelib1 gate lines for one Kickmix ``Circuit`` (no preamble)."""
    lines: list[str] = []
    for g in circuit.gates:
        name = g.name
        if name == "X":
            lines.append(f"x q[{g.i}];")
        elif name == "Z":
            lines.append(f"z q[{g.i}];")
        elif name == "CNOT":
            lines.append(f"cx q[{g.c}],q[{g.t}];")
        elif name == "CZ":
            lines.append(f"cz q[{g.c}],q[{g.t}];")
        elif name == "CCX":
            lines.append(f"ccx q[{g.c1}],q[{g.c2}],q[{g.t}];")
        elif name == "CCZ":
            lines.append(f"ccz q[{g.c1}],q[{g.c2}],q[{g.c3}];")
        elif name == "SWAP":
            lines.append(f"swap q[{g.a}],q[{g.b}];")
        else:
            raise ValueError(f"kickmix_to_qasm: unsupported gate {name!r}")
    return lines


def circuit_to_qasm(circuit: Any, measure_wires: list[int] | None = None,
                    prep_input: int | None = None, data_n: int | None = None) -> str:
    """Full OpenQASM 2.0 program.

    If ``prep_input`` (a basis index on the data register) is given, X gates are
    prepended on the data wires that index sets to 1, preparing ``|x>`` before
    the circuit runs.  The data register is measured by default (``measure_wires``
    defaults to ``range(data_n or circuit.n)``); ancillas are left unmeasured.
    """
    n = circuit.n
    if measure_wires is None:
        width = data_n if data_n is not None else n
        wires = list(range(width))
    else:
        wires = list(measure_wires)
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];",
             f"creg c[{len(wires)}];"]
    if prep_input is not None:
        for w in range(data_n if data_n is not None else n):
            if (prep_input >> w) & 1:
                lines.append(f"x q[{w}];")
    lines.extend(_kickmix_to_qasm_lines(circuit))
    for i, w in enumerate(wires):
        lines.append(f"measure q[{w}] -> c[{i}];")
    lines.append("")
    return "\n".join(lines)
