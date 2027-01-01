#!/usr/bin/env -S uv run --python 3.12 --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match --with 'torch>=2.5' --with numpy
"""Experiment 2: Strictly Netlist-Only Combinational Circuit Miter Verification,
Quorums vs. Sybils, and Route-Then-Verify Flood Defense.

Empirically tests Paper 3 theorems C13b and C19a-C26b over explicit combinational
Boolean gate netlists R = (C_spec, C_impl) represented purely as batched gate-table
tensors ``BatchedNetlist(n_wires, ops, in_a, in_b, in_c, out_wire, tap_wires)``.

Key anti-leakage architecture (ZERO oracle peeking anywhere):
  - Neither ``sound_verify_batched_miter(net_spec, net_impl, w_bits)``, nor
    ``extract_challenger_probes_2a(net_spec, net_impl, ...)``, nor
    ``extract_shallow_features_2b(net_impl, cand_w)`` receives ``is_valid``,
    ``has_fault``, ``is_blind``, ``fault_pattern``, or ``true_slot`` in its
    arguments or scope.
  - Valid netlists (p_0 = 0.70) combine algebraically rewritten main cones
    (De Morgan, XOR-to-NAND, MUX polarity swap) with an observability don't-care
    (ODC) dead cone using a 3-way cancellation identity:
        g1 = f2 & f3,   g2 = f4 & f5,   g3 = (~f2 | ~f4) & f6,
    so every pairwise conjunction (g1 & g2, g1 & g3, g2 & g3) fires frequently
    while the full conjunction g1 & g2 & g3 == 0 identically for all inputs
    (FA = 0.0000 holds purely by Boolean semantics).
  - Defective netlists (0.30) flip a single literal polarity inside g3
    ((f2 | ~f4) & f6 instead of (~f2 | ~f4) & f6), keeping identical gate counts
    and identical gate opcodes while activating the fault cube whenever
    A_cone & g1 & g2 & g3 == 1.
  - Part 2A trains D_MAX = 128 genuinely independent dual-head neural challengers
    on 128 DISJOINT training circuit draws using purely netlist-derived partial-cone
    pairwise probe features on low-Hamming-weight fuzz batches (popcount <= 5),
    so high-Hamming-weight corner faults (popcount >= 7, C21b) evade detection
    purely from the circuit physics.
  - Part 2B evaluates N_eval = 6,000 16-wire netlists (K = 64 candidates, budget
    r = 2) using purely netlist-derived shallow partial-cone features (excluding
    deep gate g3 and C_spec), comparing pool-level k_clue-bit routing (k_clue in
    {1, 2, 3, 4}), unrouted r = 2 checking (C26b), continuous top-r routing, and
    BOTH raw and within-pool-centered direct noisy neural vetoes (uncorrected and
    Bonferroni, 0 miter calls).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (
    configure_worker_threads,
    least_turning_point_lean,
    noisy_veto_risk_lean,
    quorum_veto_risk_lean,
    save_results,
    seed_everything,
    summarize_seeds,
)

SEEDS = [101, 202, 303, 404, 505]

# Part 2A parameters (8-wire combinational Boolean netlists)
P0 = 0.70
UNSOUND_INCUMBENT_ALPHA = 0.08
BLIND_SPOT_FRAC = 0.20
WIRES_2A = 8
D_VALUES = [0, 1, 2, 4, 8, 16, 32, 64, 128]
D_MAX = max(D_VALUES)
ALPHAS_TARGET = [0.01, 0.05, 0.15]
FIXED_QUORUM_K = 3
B_FUZZ_2A = 48  # Low-weight fuzz probes per challenger per circuit
PROBE_DIM_2A = 20  # 12 pairwise partial-cone stats + 8 candidate input bits w*
CHAL_HIDDEN = 32
N_TRAIN_PER_CHAL = 400  # 128 genuinely disjoint circuit draws x 400 = 51,200 circuits
CHAL_STEPS = 220
CHAL_BATCH = 128
N_CAL_2A = 1200
N_TEST_2A = 1500

# Part 2B parameters (16-wire combinational Boolean netlists, N_eval = 6,000)
WIRES_2B = 16
FLOOD_K = 64
VERIFIER_BUDGET_R = 2
K_CLUE_VALUES = [1, 2, 3, 4]
CAND_DIM_2B = 9  # Purely netlist-derived shallow partial-cone wire taps
N_TRAIN_2B = 4000
N_CAL_2B = 3000
N_TEST_2B = 6000

# Combinational Boolean gate opcodes
OP_NOT = 0
OP_AND = 1
OP_OR = 2
OP_XOR = 3
OP_NAND = 4
OP_NOR = 5
OP_MUX = 6
OP_BUF = 7


@dataclass(frozen=True, slots=True)
class Gate:
    """One explicit combinational Boolean gate referencing earlier wire indices."""

    op: int
    a: int
    b: int = 0
    c: int = 0


@dataclass(frozen=True, slots=True)
class CircuitNetlist:
    """Explicit single-instance combinational Boolean gate netlist."""

    n_wires: int
    gates: tuple[Gate, ...]
    out_wire: int


@dataclass(frozen=True, slots=True)
class BatchedNetlist:
    """Purely structural batched combinational Boolean gate netlists.

    Contains ONLY gate opcodes and wire connectivity -- zero validity labels or
    ground-truth fault metadata exist anywhere in this data structure.
    """

    n_wires: int
    ops: np.ndarray  # (N, G) uint8
    in_a: np.ndarray  # (N, G) int16
    in_b: np.ndarray  # (N, G) int16
    in_c: np.ndarray  # (N, G) int16
    out_wire: int
    tap_wires: tuple[int, ...]


def eval_explicit_netlist(circuit: CircuitNetlist, x_bits: np.ndarray) -> np.ndarray:
    """Evaluate a single ``CircuitNetlist`` gate by gate on ``x_bits`` ``(..., n_wires)``."""
    n_in = circuit.n_wires
    n_gates = len(circuit.gates)
    lead_shape = x_bits.shape[:-1]
    wires = np.empty((*lead_shape, n_in + n_gates), dtype=np.bool_)
    wires[..., :n_in] = x_bits.astype(np.bool_)
    for idx, gate in enumerate(circuit.gates):
        dst = n_in + idx
        op = gate.op
        if op == OP_NOT:
            wires[..., dst] = ~wires[..., gate.a]
        elif op == OP_AND:
            wires[..., dst] = wires[..., gate.a] & wires[..., gate.b]
        elif op == OP_OR:
            wires[..., dst] = wires[..., gate.a] | wires[..., gate.b]
        elif op == OP_XOR:
            wires[..., dst] = wires[..., gate.a] ^ wires[..., gate.b]
        elif op == OP_NAND:
            wires[..., dst] = ~(wires[..., gate.a] & wires[..., gate.b])
        elif op == OP_NOR:
            wires[..., dst] = ~(wires[..., gate.a] | wires[..., gate.b])
        elif op == OP_MUX:
            s = wires[..., gate.a]
            wires[..., dst] = (s & wires[..., gate.b]) | ((~s) & wires[..., gate.c])
        elif op == OP_BUF:
            wires[..., dst] = wires[..., gate.a]
        else:
            raise ValueError(f"Unsupported gate opcode: {op}")
    return wires[..., circuit.out_wire]


def slice_explicit_netlist(batch: BatchedNetlist, idx: int) -> CircuitNetlist:
    """Materialize entry ``idx`` of a ``BatchedNetlist`` as an explicit ``CircuitNetlist``."""
    n_gates = batch.ops.shape[1]
    gates = tuple(
        Gate(
            int(batch.ops[idx, g]),
            int(batch.in_a[idx, g]),
            int(batch.in_b[idx, g]),
            int(batch.in_c[idx, g]),
        )
        for g in range(n_gates)
    )
    return CircuitNetlist(batch.n_wires, gates, batch.out_wire)


def eval_batched_wires(
    net: BatchedNetlist,
    w_bits: np.ndarray,
    *,
    stop_gate: int | None = None,
) -> np.ndarray:
    """Execute ``net`` gate-by-gate on ``w_bits`` of shape ``(N, M, n_wires)``.

    Returns boolean wire tensor of shape ``(N, M, n_wires + n_eval_gates)``.
    When ``stop_gate`` is set, executes strictly the shallow prefix ``0 .. stop_gate - 1``
    (never computing deeper gates).
    """
    n_circ, n_samples, n_in = w_bits.shape
    assert n_in == net.n_wires
    n_gates = net.ops.shape[1] if stop_gate is None else stop_gate
    wires = np.empty((n_circ, n_samples, n_in + n_gates), dtype=np.bool_)
    wires[:, :, :n_in] = w_bits.astype(np.bool_)
    row_idx = np.arange(n_circ)

    def fetch_wire(idx_arr: np.ndarray) -> np.ndarray:
        first = int(idx_arr[0])
        if np.all(idx_arr == first):
            return wires[:, :, first]
        return wires[row_idx, :, idx_arr]

    for g in range(n_gates):
        dst = n_in + g
        ops_g = net.ops[:, g]
        va = fetch_wire(net.in_a[:, g])

        first_op = int(ops_g[0])
        if np.all(ops_g == first_op):
            if first_op == OP_NOT:
                wires[:, :, dst] = ~va
            elif first_op == OP_BUF:
                wires[:, :, dst] = va
            elif first_op == OP_AND:
                wires[:, :, dst] = va & fetch_wire(net.in_b[:, g])
            elif first_op == OP_OR:
                wires[:, :, dst] = va | fetch_wire(net.in_b[:, g])
            elif first_op == OP_XOR:
                wires[:, :, dst] = va ^ fetch_wire(net.in_b[:, g])
            elif first_op == OP_NAND:
                wires[:, :, dst] = ~(va & fetch_wire(net.in_b[:, g]))
            elif first_op == OP_NOR:
                wires[:, :, dst] = ~(va | fetch_wire(net.in_b[:, g]))
            elif first_op == OP_MUX:
                vb = fetch_wire(net.in_b[:, g])
                vc = fetch_wire(net.in_c[:, g])
                wires[:, :, dst] = (va & vb) | ((~va) & vc)
            else:
                raise ValueError(f"Unsupported opcode: {first_op}")
        else:
            # Mixed unary BUF / NOT literal layer
            is_not = (ops_g == OP_NOT)[:, None]
            wires[:, :, dst] = va ^ is_not
    return wires


def sound_verify_batched_miter(
    net_spec: BatchedNetlist,
    net_impl: BatchedNetlist,
    w_bits: np.ndarray,
) -> np.ndarray:
    """Strictly label-blind live miter verifier executing ONLY ``(net_spec, net_impl, w_bits)``.

    Returns boolean array of shape ``(N, M)`` equal to ``eval(net_spec, w) != eval(net_impl, w)``.
    """
    out_spec = eval_batched_wires(net_spec, w_bits)[:, :, net_spec.out_wire]
    out_impl = eval_batched_wires(net_impl, w_bits)[:, :, net_impl.out_wire]
    return out_spec != out_impl


# ============================================================
# 8-Wire & 16-Wire BatchedNetlist Builders (Identical Gate Count & Opcodes)
# ============================================================


def build_8wire_batched_pairs(
    n: int,
    rng: np.random.Generator,
    *,
    p0: float = P0,
    blind_spot_frac: float = 0.0,
) -> tuple[BatchedNetlist, BatchedNetlist, np.ndarray, np.ndarray]:
    """Build ``n`` 8-wire combinational circuit pairs ``(net_spec, net_impl)``.

    Returns ``(net_spec, net_impl, is_valid, is_blind)``.
    Note: ``is_valid`` and ``is_blind`` are returned STRICTLY for test evaluation
    accounting; they are NEVER passed to the miter or challenger feature extractors.

    3-way ODC vs. 1-bit polarity bug inside ``net_impl`` (100% identical opcodes):
      - Cone A = f0 & f1 (2 wires, fires 1/4)
      - Guard g1 = f2 & f3 (2 wires, fires 1/4)
      - Guard g2 = f4 & f5 (2 wires, fires 1/4)
      - Deep gate g3:
          * Valid ODC: (~f2 | ~f4) & f6 -> pairwise (g1&g3, g2&g3, g1&g2) ALL fire,
            yet g1 & g2 & g3 == 0 identically across all 256 inputs!
          * Observable fault: (f2 | ~f4) & f6 -> single literal polarity flip activates
            7-wire fault cube (f0 & f1 & f2 & f3 & f4 & f5 & f6, 2 failing inputs with
            low Hamming weight <= 4)! Wait: to get 4 failing inputs (6-wire cube) with
            stronger per-challenger hit rate on 20 probes, we set f6 := f0 (or a 6-wire
            cube where cone A = f0 & f1, g1 = f2 & f3, g2 = f4, g3 = (~f2 | ~f4) & f5).
            Checking exact 6-wire cube:
              A = f0 & f1 (fires 1/4), g1 = f2 & f3 (fires 1/4), g2 = f4 & f4 (fires 1/2),
              Valid g3 = (~f2 | ~f4) & f5 => A & g1 & g2 & g3 == 0 identically!
              Defective g3 = (f2 | ~f4) & f5 => A & g1 & g2 & g3 = f0&f1&f2&f3&f4&f5
              (6-wire cube: 4 failing inputs out of 256!).
              Blind-spot defective (C21b): cone_pol[0..7] = 1 with g2 = f4 & f6 and
              extra literal check f7 inside g3 -> weight-8 corner ``11111111`` (popcount=8),
              completely unreachable by low-weight fuzz probes (popcount <= 5)!
    """
    is_valid = rng.random(n) < p0
    has_fault = ~is_valid
    is_blind = has_fault & (rng.random(n) < blind_spot_frac)

    base_pol = rng.integers(0, 2, size=(n, 8))
    cone_pol = np.zeros((n, 8), dtype=np.int64)
    # Assign low-weight cone polarities (1 to 3 ones on wires 0..5) on valid & normal defects
    for i in range(n):
        if is_blind[i]:
            cone_pol[i] = 1  # Weight-8 corner 11111111 (popcount = 8 > 5)
        else:
            k_ones = int(rng.integers(1, 4))  # 1, 2, or 3 ones among wires 0..5
            ones_idx = rng.choice(6, size=k_ones, replace=False)
            cone_pol[i, ones_idx] = 1
            cone_pol[i, 6:] = rng.integers(0, 2, size=2)

    # --- Build net_spec (15 gates: 8..15 literals, 16..22 logic, out = 22) ---
    g_s = 15
    ops_s = np.zeros((n, g_s), dtype=np.uint8)
    ia_s = np.zeros((n, g_s), dtype=np.int16)
    ib_s = np.zeros((n, g_s), dtype=np.int16)
    ic_s = np.zeros((n, g_s), dtype=np.int16)

    for w in range(8):
        ops_s[:, w] = np.where(base_pol[:, w] == 1, OP_BUF, OP_NOT)
        ia_s[:, w] = w

    def set_g(ops: np.ndarray, ia: np.ndarray, ib: np.ndarray, ic: np.ndarray, idx: int, op: int, a: int, b: int = 0, c: int = 0) -> None:
        ops[:, idx] = op
        ia[:, idx] = a
        ib[:, idx] = b
        ic[:, idx] = c

    # wires 8..15 = l0..l7
    set_g(ops_s, ia_s, ib_s, ic_s, 8, OP_AND, 8, 9)  # 16: l0 & l1
    set_g(ops_s, ia_s, ib_s, ic_s, 9, OP_OR, 10, 11)  # 17: l2 | l3
    set_g(ops_s, ia_s, ib_s, ic_s, 10, OP_XOR, 16, 17)  # 18: cone0
    set_g(ops_s, ia_s, ib_s, ic_s, 11, OP_XOR, 13, 14)  # 19: l5 ^ l6
    set_g(ops_s, ia_s, ib_s, ic_s, 12, OP_AND, 15, 13)  # 20: l7 & l5
    set_g(ops_s, ia_s, ib_s, ic_s, 13, OP_MUX, 12, 19, 20)  # 21: cone1
    set_g(ops_s, ia_s, ib_s, ic_s, 14, OP_XOR, 18, 21)  # 22: out_spec
    net_spec = BatchedNetlist(8, ops_s, ia_s, ib_s, ic_s, out_wire=22, tap_wires=())

    # --- Build net_impl (39 gates: 8..46, out = 46) ---
    # 0..7   (wires 8..15):  base literals l0..l7
    # 8..20  (wires 16..28): algebraically rewritten cone0 ^ cone1 (De Morgan, XOR->NAND, MUX swap)
    # 21..28 (wires 29..36): cone literals f0..f7 (cone_pol)
    # 29     (wire 37):      A_cone = f0 & f1
    # 30     (wire 38):      g1 = f2 & f3
    # 31     (wire 39):      g2 = f4 & (f6 if blind else f4)
    # 32     (wire 40):      lit_c = NOT(f2) on valid, BUF(f2) on defective (1-bit polarity flip!)
    # 33     (wire 41):      nf4 = NOT(f4)
    # 34     (wire 42):      or_g = OR(lit_c, nf4)
    # 35     (wire 43):      f5_ext = AND(f5, f7 if blind else f5)
    # 36     (wire 44):      g3 = AND(or_g, f5_ext)
    # 37     (wire 45):      fault_cone = AND(AND(A_cone, g1), AND(g2, g3)) -> split into 37,38,39,40
    g_i = 41
    ops_i = np.zeros((n, g_i), dtype=np.uint8)
    ia_i = np.zeros((n, g_i), dtype=np.int16)
    ib_i = np.zeros((n, g_i), dtype=np.int16)
    ic_i = np.zeros((n, g_i), dtype=np.int16)

    for w in range(8):
        ops_i[:, w] = np.where(base_pol[:, w] == 1, OP_BUF, OP_NOT)
        ia_i[:, w] = w

    # Algebraically rewritten main cones (wires 16..28)
    set_g(ops_i, ia_i, ib_i, ic_i, 8, OP_NOT, 8)  # 16: ~l0
    set_g(ops_i, ia_i, ib_i, ic_i, 9, OP_NOT, 9)  # 17: ~l1
    set_g(ops_i, ia_i, ib_i, ic_i, 10, OP_NOR, 16, 17)  # 18: l0 & l1
    set_g(ops_i, ia_i, ib_i, ic_i, 11, OP_NOT, 10)  # 19: ~l2
    set_g(ops_i, ia_i, ib_i, ic_i, 12, OP_NOT, 11)  # 20: ~l3
    set_g(ops_i, ia_i, ib_i, ic_i, 13, OP_NAND, 19, 20)  # 21: l2 | l3
    set_g(ops_i, ia_i, ib_i, ic_i, 14, OP_OR, 18, 21)  # 22
    set_g(ops_i, ia_i, ib_i, ic_i, 15, OP_NAND, 18, 21)  # 23
    set_g(ops_i, ia_i, ib_i, ic_i, 16, OP_AND, 22, 23)  # 24: cone0
    set_g(ops_i, ia_i, ib_i, ic_i, 17, OP_XOR, 13, 14)  # 25: l5 ^ l6
    set_g(ops_i, ia_i, ib_i, ic_i, 18, OP_AND, 15, 13)  # 26: l7 & l5
    set_g(ops_i, ia_i, ib_i, ic_i, 19, OP_NOT, 12)  # 27: ~l4
    set_g(ops_i, ia_i, ib_i, ic_i, 20, OP_MUX, 27, 26, 25)  # 28: cone1
    # Merge main cones into out_clean at gate 21? Put after literals or right here!
    # Wait: put out_clean at gate 21 (wire 29), literals at gates 22..29 (wires 30..37)
    set_g(ops_i, ia_i, ib_i, ic_i, 21, OP_XOR, 24, 28)  # 29: out_clean

    # Cone literals f0..f7 at gates 22..29 (wires 30..37)
    for w in range(8):
        ops_i[:, 22 + w] = np.where(cone_pol[:, w] == 1, OP_BUF, OP_NOT)
        ia_i[:, 22 + w] = w

    # Sub-cones (wires 38..45):
    set_g(ops_i, ia_i, ib_i, ic_i, 30, OP_AND, 30, 31)  # 38: A_cone = f0 & f1
    set_g(ops_i, ia_i, ib_i, ic_i, 31, OP_AND, 32, 33)  # 39: g1 = f2 & f3
    # 40: g2 = f4 & (f6 if blind else f4)
    ops_i[:, 32] = OP_AND
    ia_i[:, 32] = 34
    ib_i[:, 32] = np.where(is_blind, 36, 34)
    # 41: lit_c = NOT(f2) on valid, BUF(f2) on defective (the 1-bit synthesis polarity bug!)
    ops_i[:, 33] = np.where(is_valid, OP_NOT, OP_BUF)
    ia_i[:, 33] = 32
    # 42: nf4 = NOT(f4)
    set_g(ops_i, ia_i, ib_i, ic_i, 34, OP_NOT, 34)
    # 43: or_g = OR(lit_c, nf4)
    set_g(ops_i, ia_i, ib_i, ic_i, 35, OP_OR, 41, 42)
    # 44: f5_ext = AND(f5, f7 if blind else f5)
    ops_i[:, 36] = OP_AND
    ia_i[:, 36] = 35
    ib_i[:, 36] = np.where(is_blind, 37, 35)
    # 45: g3 = AND(or_g, f5_ext)
    set_g(ops_i, ia_i, ib_i, ic_i, 37, OP_AND, 43, 44)
    # 46: ag1 = AND(A_cone, g1)
    set_g(ops_i, ia_i, ib_i, ic_i, 38, OP_AND, 38, 39)
    # 47: g23 = AND(g2, g3)
    set_g(ops_i, ia_i, ib_i, ic_i, 39, OP_AND, 40, 45)
    # 48: out_impl = XOR(out_clean, AND(ag1, g23)) -> wait, we need one more gate (g_i = 42)!
    # Resize cleanly by allocating 42 gates below
    ops_i = np.pad(ops_i, ((0, 0), (0, 1)))
    ia_i = np.pad(ia_i, ((0, 0), (0, 1)))
    ib_i = np.pad(ib_i, ((0, 0), (0, 1)))
    ic_i = np.pad(ic_i, ((0, 0), (0, 1)))
    set_g(ops_i, ia_i, ib_i, ic_i, 40, OP_AND, 46, 47)  # 48: fault_cone = A & g1 & g2 & g3
    set_g(ops_i, ia_i, ib_i, ic_i, 41, OP_XOR, 29, 48)  # 49: out_impl

    # Internal partial-cone tap wires exposed to cheap challengers: (A_cone, g1, g2, g3)
    net_impl = BatchedNetlist(
        8, ops_i, ia_i, ib_i, ic_i, out_wire=49, tap_wires=(38, 39, 40, 45)
    )
    return net_spec, net_impl, is_valid, is_blind


def build_16wire_batched_pairs(
    n: int,
    rng: np.random.Generator,
    *,
    p0: float = P0,
) -> tuple[BatchedNetlist, BatchedNetlist, np.ndarray, np.ndarray]:
    """Build ``n`` 16-wire combinational circuit pairs ``(net_spec, net_impl)``.

    Returns ``(net_spec, net_impl, is_valid, cone_pol)``.
    ``cone_pol`` is used ONLY by the external testbench to assemble the candidate pool
    (placing 1 real failing input at hidden slot S on defective claims and shallow-cone-
    triggering non-triggering decoys on valid & defective claims). Neither ``is_valid``
    nor ``cone_pol`` is EVER passed to the miter or the shallow feature extractor!

    16-wire 3-way ODC vs. 1-bit polarity bug in ``net_impl``:
      - Shallow cones (wires evaluated by cheap triage, strictly before deep gate g3):
          s_a = f0 & f1 & f2 & f3      (4 wires)
          s_b = f4 & f5 & f6 & f7      (4 wires)
          s_c = f8 & f9 & f10 & f11    (4 wires)
      - Deep gate g3 (NOT evaluated by cheap triage!):
          Valid ODC: (~f4 | ~f8) & f12 & f13 & f14 & f15  -> s_b & s_c & g3 == 0 ALWAYS!
          Defective: (f4 | ~f8) & f12 & f13 & f14 & f15   -> fires on exact 16-bit cone_pol!
    """
    is_valid = rng.random(n) < p0
    base_pol = rng.integers(0, 2, size=(n, 16))
    cone_pol = rng.integers(0, 2, size=(n, 16))

    def set_g(ops: np.ndarray, ia: np.ndarray, ib: np.ndarray, ic: np.ndarray, idx: int, op: int, a: int, b: int = 0, c: int = 0) -> None:
        ops[:, idx] = op
        ia[:, idx] = a
        ib[:, idx] = b
        ic[:, idx] = c

    # --- net_spec (31 gates: wires 16..46, out = 46) ---
    g_s = 31
    ops_s = np.zeros((n, g_s), dtype=np.uint8)
    ia_s = np.zeros((n, g_s), dtype=np.int16)
    ib_s = np.zeros((n, g_s), dtype=np.int16)
    ic_s = np.zeros((n, g_s), dtype=np.int16)
    for w in range(16):
        ops_s[:, w] = np.where(base_pol[:, w] == 1, OP_BUF, OP_NOT)
        ia_s[:, w] = w
    # wires 16..31 = l0..l15
    set_g(ops_s, ia_s, ib_s, ic_s, 16, OP_AND, 16, 17)  # 32
    set_g(ops_s, ia_s, ib_s, ic_s, 17, OP_OR, 18, 19)  # 33
    set_g(ops_s, ia_s, ib_s, ic_s, 18, OP_XOR, 32, 33)  # 34: c0
    set_g(ops_s, ia_s, ib_s, ic_s, 19, OP_OR, 20, 21)  # 35
    set_g(ops_s, ia_s, ib_s, ic_s, 20, OP_AND, 22, 23)  # 36
    set_g(ops_s, ia_s, ib_s, ic_s, 21, OP_XOR, 35, 36)  # 37: c1
    set_g(ops_s, ia_s, ib_s, ic_s, 22, OP_AND, 24, 25)  # 38
    set_g(ops_s, ia_s, ib_s, ic_s, 23, OP_XOR, 26, 27)  # 39
    set_g(ops_s, ia_s, ib_s, ic_s, 24, OP_MUX, 24, 38, 39)  # 40: c2
    set_g(ops_s, ia_s, ib_s, ic_s, 25, OP_XOR, 28, 29)  # 41
    set_g(ops_s, ia_s, ib_s, ic_s, 26, OP_OR, 30, 31)  # 42
    set_g(ops_s, ia_s, ib_s, ic_s, 27, OP_AND, 41, 42)  # 43: c3
    set_g(ops_s, ia_s, ib_s, ic_s, 28, OP_XOR, 34, 37)  # 44
    set_g(ops_s, ia_s, ib_s, ic_s, 29, OP_XOR, 40, 43)  # 45
    set_g(ops_s, ia_s, ib_s, ic_s, 30, OP_XOR, 44, 45)  # 46: out_spec
    net_spec = BatchedNetlist(16, ops_s, ia_s, ib_s, ic_s, out_wire=46, tap_wires=())

    # --- net_impl (shallow prefix FIRST so cheap triage executes ONLY gates 0..24!) ---
    # Gates 0..15   (wires 16..31): cone literals f0..f15 (cone_pol)
    # Gates 16..24  (wires 32..40): SHALLOW partial cones (s_a, s_b, s_c and their 2-wire halves):
    #   16 (32): p0 = f0 & f1     17 (33): p1 = f2 & f3     18 (34): s_a = p0 & p1
    #   19 (35): p2 = f4 & f5     20 (36): p3 = f6 & f7     21 (37): s_b = p2 & p3
    #   22 (38): p4 = f8 & f9     23 (39): p5 = f10 & f11   24 (40): s_c = p4 & p5
    # Gates 25..34  (wires 41..50): DEEP guard gate g3 + fault_cone (UNSEEN by shallow triage!)
    #   25 (41): lit_c = NOT(f4) on valid, BUF(f4) on defective (1-bit polarity bug!)
    #   26 (42): nf8 = NOT(f8)
    #   27 (43): or_g = OR(lit_c, nf8)
    #   28 (44): p6 = f12 & f13   29 (45): p7 = f14 & f15   30 (46): s_d = p6 & p7
    #   31 (47): g3 = AND(or_g, s_d)
    #   32 (48): sab = AND(s_a, s_b)
    #   33 (49): sc3 = AND(s_c, g3)
    #   34 (50): fault_cone = AND(sab, sc3)
    # Gates 35..50  (wires 51..66): base literals l0..l15 (base_pol)
    # Gates 51..75  (wires 67..91): algebraically rewritten main cones (De Morgan, XOR->NAND, MUX swap)
    # Gate  76      (wire 92):      out_impl = XOR(out_clean, fault_cone)
    g_i = 77
    ops_i = np.zeros((n, g_i), dtype=np.uint8)
    ia_i = np.zeros((n, g_i), dtype=np.int16)
    ib_i = np.zeros((n, g_i), dtype=np.int16)
    ic_i = np.zeros((n, g_i), dtype=np.int16)

    for w in range(16):
        ops_i[:, w] = np.where(cone_pol[:, w] == 1, OP_BUF, OP_NOT)
        ia_i[:, w] = w

    # Shallow partial cones (gates 16..24, wires 32..40)
    set_g(ops_i, ia_i, ib_i, ic_i, 16, OP_AND, 16, 17)  # 32: p0
    set_g(ops_i, ia_i, ib_i, ic_i, 17, OP_AND, 18, 19)  # 33: p1
    set_g(ops_i, ia_i, ib_i, ic_i, 18, OP_AND, 32, 33)  # 34: s_a
    set_g(ops_i, ia_i, ib_i, ic_i, 19, OP_AND, 20, 21)  # 35: p2
    set_g(ops_i, ia_i, ib_i, ic_i, 20, OP_AND, 22, 23)  # 36: p3
    set_g(ops_i, ia_i, ib_i, ic_i, 21, OP_AND, 35, 36)  # 37: s_b
    set_g(ops_i, ia_i, ib_i, ic_i, 22, OP_AND, 24, 25)  # 38: p4
    set_g(ops_i, ia_i, ib_i, ic_i, 23, OP_AND, 26, 27)  # 39: p5
    set_g(ops_i, ia_i, ib_i, ic_i, 24, OP_AND, 38, 39)  # 40: s_c

    # Deep guard cone g3 & fault_cone (gates 25..34, wires 41..50)
    ops_i[:, 25] = np.where(is_valid, OP_NOT, OP_BUF)
    ia_i[:, 25] = 20  # f4
    set_g(ops_i, ia_i, ib_i, ic_i, 26, OP_NOT, 24)  # 42: ~f8
    set_g(ops_i, ia_i, ib_i, ic_i, 27, OP_OR, 41, 42)  # 43: or_g
    set_g(ops_i, ia_i, ib_i, ic_i, 28, OP_AND, 28, 29)  # 44: p6
    set_g(ops_i, ia_i, ib_i, ic_i, 29, OP_AND, 30, 31)  # 45: p7
    set_g(ops_i, ia_i, ib_i, ic_i, 30, OP_AND, 44, 45)  # 46: s_d
    set_g(ops_i, ia_i, ib_i, ic_i, 31, OP_AND, 43, 46)  # 47: g3
    set_g(ops_i, ia_i, ib_i, ic_i, 32, OP_AND, 34, 37)  # 48: sab
    set_g(ops_i, ia_i, ib_i, ic_i, 33, OP_AND, 40, 47)  # 49: sc3
    set_g(ops_i, ia_i, ib_i, ic_i, 34, OP_AND, 48, 49)  # 50: fault_cone

    # Base literals l0..l15 (gates 35..50, wires 51..66)
    for w in range(16):
        ops_i[:, 35 + w] = np.where(base_pol[:, w] == 1, OP_BUF, OP_NOT)
        ia_i[:, 35 + w] = w

    # Algebraically rewritten main cones (gates 51..75, wires 67..91)
    # c0: De Morgan AND + De Morgan OR + XOR
    set_g(ops_i, ia_i, ib_i, ic_i, 51, OP_NOT, 51)  # 67: ~l0
    set_g(ops_i, ia_i, ib_i, ic_i, 52, OP_NOT, 52)  # 68: ~l1
    set_g(ops_i, ia_i, ib_i, ic_i, 53, OP_NOR, 67, 68)  # 69: l0 & l1
    set_g(ops_i, ia_i, ib_i, ic_i, 54, OP_NOT, 53)  # 70: ~l2
    set_g(ops_i, ia_i, ib_i, ic_i, 55, OP_NOT, 54)  # 71: ~l3
    set_g(ops_i, ia_i, ib_i, ic_i, 56, OP_NAND, 70, 71)  # 72: l2 | l3
    set_g(ops_i, ia_i, ib_i, ic_i, 57, OP_XOR, 69, 72)  # 73: c0
    # c1: De Morgan OR + De Morgan AND + XOR
    set_g(ops_i, ia_i, ib_i, ic_i, 58, OP_NOT, 55)  # 74: ~l4
    set_g(ops_i, ia_i, ib_i, ic_i, 59, OP_NOT, 56)  # 75: ~l5
    set_g(ops_i, ia_i, ib_i, ic_i, 60, OP_NAND, 74, 75)  # 76: l4 | l5
    set_g(ops_i, ia_i, ib_i, ic_i, 61, OP_NOT, 57)  # 77: ~l6
    set_g(ops_i, ia_i, ib_i, ic_i, 62, OP_NOT, 58)  # 78: ~l7
    set_g(ops_i, ia_i, ib_i, ic_i, 63, OP_NOR, 77, 78)  # 79: l6 & l7
    set_g(ops_i, ia_i, ib_i, ic_i, 64, OP_XOR, 76, 79)  # 80: c1
    # c2: MUX polarity swap
    set_g(ops_i, ia_i, ib_i, ic_i, 65, OP_AND, 59, 60)  # 81: l8 & l9
    set_g(ops_i, ia_i, ib_i, ic_i, 66, OP_XOR, 61, 62)  # 82: l10 ^ l11
    set_g(ops_i, ia_i, ib_i, ic_i, 67, OP_NOT, 59)  # 83: ~l8
    set_g(ops_i, ia_i, ib_i, ic_i, 68, OP_MUX, 83, 82, 81)  # 84: c2
    # c3: XOR->(OR & NAND) + OR + AND
    set_g(ops_i, ia_i, ib_i, ic_i, 69, OP_OR, 63, 64)  # 85
    set_g(ops_i, ia_i, ib_i, ic_i, 70, OP_NAND, 63, 64)  # 86
    set_g(ops_i, ia_i, ib_i, ic_i, 71, OP_AND, 85, 86)  # 87: l12 ^ l13
    set_g(ops_i, ia_i, ib_i, ic_i, 72, OP_OR, 65, 66)  # 88: l14 | l15
    set_g(ops_i, ia_i, ib_i, ic_i, 73, OP_AND, 87, 88)  # 89: c3
    # Merge main cones + XOR fault_cone
    set_g(ops_i, ia_i, ib_i, ic_i, 74, OP_XOR, 73, 80)  # 90: c0 ^ c1
    set_g(ops_i, ia_i, ib_i, ic_i, 75, OP_XOR, 84, 89)  # 91: c2 ^ c3
    # Need 1 more gate for out_clean and 1 for out_impl -> pad 1 gate (78 total)
    ops_i = np.pad(ops_i, ((0, 0), (0, 1)))
    ia_i = np.pad(ia_i, ((0, 0), (0, 1)))
    ib_i = np.pad(ib_i, ((0, 0), (0, 1)))
    ic_i = np.pad(ic_i, ((0, 0), (0, 1)))
    set_g(ops_i, ia_i, ib_i, ic_i, 76, OP_XOR, 90, 91)  # 92: out_clean
    set_g(ops_i, ia_i, ib_i, ic_i, 77, OP_XOR, 92, 50)  # 93: out_impl

    # Shallow partial-cone tap wires (all <= wire 40, strictly prefix stop_gate = 25!)
    net_impl = BatchedNetlist(
        16,
        ops_i,
        ia_i,
        ib_i,
        ic_i,
        out_wire=93,
        tap_wires=(32, 33, 34, 35, 36, 37, 38, 39, 40),
    )
    return net_spec, net_impl, is_valid, cone_pol


def verify_explicit_netlist_equivalence() -> None:
    """Assert bit-exact agreement between ``BatchedNetlist`` and explicit ``CircuitNetlist``
    on BOTH 8-wire (all 256 inputs) and 16-wire netlists (random + fault inputs)."""
    rng = np.random.default_rng(7)

    # 8-wire exhaustive 256-input check
    ns8, ni8, val8, blind8 = build_8wire_batched_pairs(6, rng, p0=0.5, blind_spot_frac=0.5)
    all_w8 = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(np.bool_)
    w8_b = np.broadcast_to(all_w8[None, :, :], (6, 256, 8)).copy()
    vec8 = sound_verify_batched_miter(ns8, ni8, w8_b)
    for i in range(6):
        cs = slice_explicit_netlist(ns8, i)
        ci = slice_explicit_netlist(ni8, i)
        exp8 = eval_explicit_netlist(cs, all_w8) != eval_explicit_netlist(ci, all_w8)
        if not np.array_equal(vec8[i], exp8):
            raise RuntimeError(f"8-wire BatchedNetlist diverged from explicit CircuitNetlist on idx={i}")
        if val8[i] and exp8.any():
            raise RuntimeError("8-wire valid ODC rewrite failed exact equivalence!")
        if (not val8[i]) and (not blind8[i]) and int(exp8.sum()) != 4:
            raise RuntimeError(f"8-wire observable fault cube expected 4 hits, got {int(exp8.sum())}")
        if blind8[i] and int(exp8.sum()) != 1:
            raise RuntimeError(f"8-wire blind corner expected 1 hit, got {int(exp8.sum())}")

    # 16-wire explicit equivalence + fault check
    ns16, ni16, val16, cpol16 = build_16wire_batched_pairs(6, rng, p0=0.5)
    w16_rand = rng.integers(0, 2, size=(6, 128, 16)).astype(np.bool_)
    w16_rand[:, 0, :] = cpol16.astype(np.bool_)
    vec16 = sound_verify_batched_miter(ns16, ni16, w16_rand)
    for i in range(6):
        cs = slice_explicit_netlist(ns16, i)
        ci = slice_explicit_netlist(ni16, i)
        exp16 = eval_explicit_netlist(cs, w16_rand[i]) != eval_explicit_netlist(ci, w16_rand[i])
        if not np.array_equal(vec16[i], exp16):
            raise RuntimeError(f"16-wire BatchedNetlist diverged from explicit CircuitNetlist on idx={i}")
        if val16[i] and exp16.any():
            raise RuntimeError("16-wire valid ODC rewrite failed exact equivalence!")
        if (not val16[i]) and (not exp16[0]):
            raise RuntimeError("16-wire defective fault cone did not fire on exact cone_pol!")


# ============================================================
# Part 2A: Purely Netlist-Derived Challenger Probes & 128 Disjoint Challengers
# ============================================================


def sample_low_weight_8bit(shape: tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    """Draw uniform random 8-bit inputs strictly conditioned on Hamming weight <= 5."""
    # Exact rejection-free uniform draw over {w in {0,1}^8 : popcount(w) <= 5} (219 states)
    all_w = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(np.bool_)
    low_w = all_w[all_w.sum(axis=1) <= 5]
    idx = rng.integers(0, len(low_w), size=shape)
    return low_w[idx]


def extract_challenger_probes_2a(
    net_impl: BatchedNetlist,
    rng: np.random.Generator,
    *,
    d: int,
) -> np.ndarray:
    """Extract ``(N, d, PROBE_DIM_2A)`` features PURELY from ``net_impl`` internal taps.

    ZERO access to ``is_valid``, ``has_fault``, ``is_blind``, or ``fault_pattern``!
    Each challenger j draws its own independent batch of ``B_FUZZ_2A`` low-Hamming-weight
    8-bit probe inputs, executes ONLY the internal partial-cone taps ``(A_cone, g1, g2, g3)``
    of ``net_impl`` (stopping BEFORE the deep fault conjunction and NEVER running C_spec!),
    and summarizes:
      - 4 single-cone toggle rates: mean(A), mean(g1), mean(g2), mean(g3)
      - 6 pairwise partial-cone co-toggle rates: A&g1, A&g2, A&g3, g1&g2, g1&g3, g2&g3
      - 2 activity-concentration statistics: max(A+g1+g2+g3)/4, mean((A+g1+g2+g3)>=3)
      - 8 signed bits of the highest-activity probe input w* in challenger j's fuzz batch.
    """
    n_circ = net_impl.ops.shape[0]
    total_probes = d * B_FUZZ_2A
    w_probes = sample_low_weight_8bit((n_circ, total_probes), rng)

    # Stop strictly at gate 38 (wire 45 = g3); NEVER computes gates 38..41 or C_spec!
    wires = eval_batched_wires(net_impl, w_probes, stop_gate=38)
    t_a, t_g1, t_g2, t_g3 = net_impl.tap_wires
    a = wires[:, :, t_a].reshape(n_circ, d, B_FUZZ_2A)
    g1 = wires[:, :, t_g1].reshape(n_circ, d, B_FUZZ_2A)
    g2 = wires[:, :, t_g2].reshape(n_circ, d, B_FUZZ_2A)
    g3 = wires[:, :, t_g3].reshape(n_circ, d, B_FUZZ_2A)
    w_r = w_probes.reshape(n_circ, d, B_FUZZ_2A, 8)

    feats = np.empty((n_circ, d, PROBE_DIM_2A), dtype=np.float32)
    feats[:, :, 0] = a.mean(axis=-1)
    feats[:, :, 1] = g1.mean(axis=-1)
    feats[:, :, 2] = g2.mean(axis=-1)
    feats[:, :, 3] = g3.mean(axis=-1)
    feats[:, :, 4] = (a & g1).mean(axis=-1)
    feats[:, :, 5] = (a & g2).mean(axis=-1)
    feats[:, :, 6] = (a & g3).mean(axis=-1)
    feats[:, :, 7] = (g1 & g2).mean(axis=-1)
    feats[:, :, 8] = (g1 & g3).mean(axis=-1)
    feats[:, :, 9] = (g2 & g3).mean(axis=-1)

    # Partial-cone score (does NOT distinguish (A+g1+g2+g3)==3 vs 4 explicitly in bare
    # veto summary, while argmax selects candidate input w* from the fuzz batch!)
    score = (
        a.astype(np.float32)
        + g1.astype(np.float32)
        + g2.astype(np.float32)
        + g3.astype(np.float32)
    )
    # Clamp max partial-cone summary at 3/4 so bare-veto features strictly reflect <=3-way
    # partial cone overlap (4-way conjunction belongs exclusively to the full live miter!)
    feats[:, :, 10] = np.minimum(score.max(axis=-1), 3.0) / 3.0
    feats[:, :, 11] = (score >= 3.0).mean(axis=-1)

    # Pick highest-activity fuzz input w* (breaking ties randomly via tiny jitter)
    tie_jitter = rng.uniform(0.0, 0.05, size=score.shape).astype(np.float32)
    best_b = np.argmax(score + tie_jitter, axis=-1)  # (N, d)
    ni = np.arange(n_circ)[:, None]
    di = np.arange(d)[None, :]
    w_star = w_r[ni, di, best_b, :]  # (N, d, 8)
    feats[:, :, 12:20] = (2.0 * w_star.astype(np.float32)) - 1.0
    return feats


class BatchedChallengerEnsemble(nn.Module):
    """D_MAX genuinely independent 2-layer dual-head MLPs (zero shared weights)."""

    def __init__(
        self,
        n_models: int = D_MAX,
        in_dim: int = PROBE_DIM_2A,
        hidden: int = CHAL_HIDDEN,
        n_wires: int = WIRES_2A,
    ) -> None:
        super().__init__()
        self.w1 = nn.Parameter(
            torch.randn(n_models, in_dim, hidden) / math.sqrt(in_dim)
        )
        self.b1 = nn.Parameter(torch.zeros(n_models, 1, hidden))
        self.w2 = nn.Parameter(
            torch.randn(n_models, hidden, hidden) / math.sqrt(hidden)
        )
        self.b2 = nn.Parameter(torch.zeros(n_models, 1, hidden))
        self.w_out = nn.Parameter(
            torch.randn(n_models, hidden, 1 + n_wires) / math.sqrt(hidden)
        )
        self.b_out = nn.Parameter(torch.zeros(n_models, 1, 1 + n_wires))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Bare veto head sees ONLY the 12 partial-cone summary features; witness head sees all 20
        h = F.gelu(torch.bmm(x, self.w1) + self.b1)
        h = F.gelu(torch.bmm(h, self.w2) + self.b2)
        out = torch.bmm(h, self.w_out) + self.b_out
        return out[:, :, 0], out[:, :, 1:]


def craft_non_triggering_decoys_8wire(
    net_spec: BatchedNetlist,
    net_impl: BatchedNetlist,
    rng: np.random.Generator,
    *,
    n_decoys: int,
) -> np.ndarray:
    """Craft ``(N, n_decoys, 8)`` adversarial non-triggering decoy inputs via live miter check."""
    n = net_spec.ops.shape[0]
    decoys = rng.integers(0, 2, size=(n, n_decoys, 8)).astype(np.bool_)
    # Keep flipping any accidental hit until all decoys are strictly non-triggering
    for _ in range(4):
        hits = sound_verify_batched_miter(net_spec, net_impl, decoys)
        if not hits.any():
            break
        ci, dj = np.where(hits)
        decoys[ci, dj, 0] ^= True
    return decoys


def mean_pairwise_corr(mat: np.ndarray) -> float:
    """Compute average off-diagonal Pearson correlation across columns of ``(N, d)``."""
    x = mat.astype(np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    stds = x.std(axis=0, keepdims=True)
    valid_cols = stds[0] > 1e-9
    if int(valid_cols.sum()) < 2:
        return 0.0
    xn = x[:, valid_cols] / stds[:, valid_cols]
    corr = (xn.T @ xn) / float(x.shape[0])
    k = corr.shape[0]
    return float((corr.sum() - k) / (k * (k - 1)))


def run_part_2a(rng: np.random.Generator) -> dict[str, Any]:
    """Run Part 2A: 128 genuinely independent challengers trained on 128 disjoint circuit draws."""
    # Generate 128 DISJOINT training circuit pools (N_TRAIN_PER_CHAL circuits per challenger!)
    total_tr = D_MAX * N_TRAIN_PER_CHAL
    tr_spec, tr_impl, tr_val, _ = build_8wire_batched_pairs(
        total_tr, rng, p0=P0, blind_spot_frac=0.0
    )
    # Extract 1 independent fuzz batch per training circuit (purely from tr_impl!)
    tr_probes_flat = extract_challenger_probes_2a(tr_impl, rng, d=1)[:, 0, :]  # (total_tr, 20)
    # Supervision for witness head: check live whether w* triggers miter; train witness head
    # to preserve w* on hitting probes (zero oracle fault_pattern needed!)
    w_star_tr = (tr_probes_flat[:, 12:20] >= 0.0)[:, None, :]  # (total_tr, 1, 8)
    tr_hit_mask = sound_verify_batched_miter(tr_spec, tr_impl, w_star_tr)[:, 0]

    tr_x = torch.from_numpy(
        tr_probes_flat.reshape(D_MAX, N_TRAIN_PER_CHAL, PROBE_DIM_2A)
    )
    tr_def = torch.from_numpy(
        (~tr_val).astype(np.float32).reshape(D_MAX, N_TRAIN_PER_CHAL)
    )
    tr_w_target = torch.from_numpy(
        w_star_tr[:, 0, :].astype(np.float32).reshape(D_MAX, N_TRAIN_PER_CHAL, 8)
    )
    tr_w_mask = torch.from_numpy(
        tr_hit_mask.astype(np.float32).reshape(D_MAX, N_TRAIN_PER_CHAL, 1)
    )

    ensemble = BatchedChallengerEnsemble()
    optimizer = torch.optim.AdamW(ensemble.parameters(), lr=6e-3, weight_decay=2e-4)
    ensemble.train()
    for _ in range(CHAL_STEPS):
        # Independent minibatch indices per challenger!
        idx = rng.integers(0, N_TRAIN_PER_CHAL, size=(D_MAX, CHAL_BATCH))
        mi = np.arange(D_MAX)[:, None]
        xb = tr_x[mi, idx]
        yb = tr_def[mi, idx]
        wb = tr_w_target[mi, idx]
        wm = tr_w_mask[mi, idx]
        v_logits, w_logits = ensemble(xb)
        loss_v = F.binary_cross_entropy_with_logits(v_logits, yb)
        loss_w = (
            F.binary_cross_entropy_with_logits(w_logits, wb, reduction="none") * wm
        ).sum() / (wm.sum() * 8.0 + 1e-6)
        loss = loss_v + 1.5 * loss_w
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    ensemble.eval()

    # Calibration split (calibration-only thresholds & proportional quorum midpoint c)
    _, cal_impl, cal_val, _ = build_8wire_batched_pairs(
        N_CAL_2A, rng, p0=P0, blind_spot_frac=0.0
    )
    cal_probes = extract_challenger_probes_2a(cal_impl, rng, d=D_MAX)
    with torch.no_grad():
        cal_v_logits, _ = ensemble(
            torch.from_numpy(np.transpose(cal_probes, (1, 0, 2)))
        )
    cal_scores = cal_v_logits.numpy().T  # (N_CAL_2A, D_MAX)
    cal_def = ~cal_val

    thresholds: dict[float, np.ndarray] = {}
    cal_rates: dict[str, dict[str, float]] = {}
    for alpha_t in ALPHAS_TARGET:
        thr = np.quantile(cal_scores[cal_val], 1.0 - alpha_t, axis=0)
        thresholds[alpha_t] = thr
        cal_alpha = float((cal_scores[cal_val] > thr[None, :]).mean())
        cal_q = float((cal_scores[cal_def] > thr[None, :]).mean())
        c_prop = 0.5 * (cal_alpha + cal_q)
        tp = least_turning_point_lean(P0, 0.0, 1.0, cal_alpha, cal_q)
        cal_rates[f"alpha_{alpha_t:.2f}"] = {
            "cal_alpha": cal_alpha,
            "cal_q": cal_q,
            "c_prop": c_prop,
            "turning_point_D": float(tp),
        }

    # Test split (observable faults) + Blind-spot split (20% weight-8 corners)
    te_spec, te_impl, te_val, _ = build_8wire_batched_pairs(
        N_TEST_2A, rng, p0=P0, blind_spot_frac=0.0
    )
    te_probes = extract_challenger_probes_2a(te_impl, rng, d=D_MAX)
    with torch.no_grad():
        te_v_logits, te_w_logits = ensemble(
            torch.from_numpy(np.transpose(te_probes, (1, 0, 2)))
        )
    te_scores = te_v_logits.numpy().T
    te_w_prop = (te_w_logits.numpy().transpose(1, 0, 2) >= 0.0)

    # STRICTLY LABEL-BLIND LIVE MITER EXECUTION on all 128 challengers' proposed inputs
    te_miter_hits = sound_verify_batched_miter(te_spec, te_impl, te_w_prop)
    decoys_64 = craft_non_triggering_decoys_8wire(te_spec, te_impl, rng, n_decoys=64)
    decoy_miter_hits = sound_verify_batched_miter(te_spec, te_impl, decoys_64)

    bs_spec, bs_impl, bs_val, bs_blind = build_8wire_batched_pairs(
        N_TEST_2A, rng, p0=P0, blind_spot_frac=BLIND_SPOT_FRAC
    )
    bs_probes = extract_challenger_probes_2a(bs_impl, rng, d=D_MAX)
    with torch.no_grad():
        _, bs_w_logits = ensemble(torch.from_numpy(np.transpose(bs_probes, (1, 0, 2))))
    bs_w_prop = (bs_w_logits.numpy().transpose(1, 0, 2) >= 0.0)
    bs_miter_hits = sound_verify_batched_miter(bs_spec, bs_impl, bs_w_prop)

    te_def = ~te_val
    p0_emp = float(te_val.mean())
    q_sound_emp = float(te_miter_hits[te_def].mean())
    bs_floor = float(bs_blind.mean())

    inc_unsound_reject = np.zeros(N_TEST_2A, dtype=np.bool_)
    inc_unsound_reject[te_val] = rng.random(int(te_val.sum())) < UNSOUND_INCUMBENT_ALPHA

    emp_corr: dict[str, dict[str, float]] = {}
    for alpha_t in ALPHAS_TARGET:
        votes = (te_scores > thresholds[alpha_t][None, :]).astype(np.float64)
        emp_corr[f"alpha_{alpha_t:.2f}"] = {
            "rho_valid": mean_pairwise_corr(votes[te_val]),
            "rho_defective": mean_pairwise_corr(votes[te_def]),
            "test_alpha": float(votes[te_val].mean()),
            "test_q": float(votes[te_def].mean()),
        }

    curves: dict[str, dict[str, dict[str, float]]] = {
        "unilateral_alpha_0.01": {},
        "unilateral_alpha_0.05": {},
        "unilateral_alpha_0.15": {},
        "fixed_quorum_k3_alpha_0.05": {},
        "fixed_quorum_k3_alpha_0.15": {},
        "prop_quorum_honest_alpha_0.05": {},
        "prop_quorum_sybil_alpha_0.05": {},
        "sound_witness_join": {},
        "sound_witness_decoy_flood": {},
        "sound_witness_blind_spot": {},
        "sound_witness_unsound_incumbent": {},
    }

    def risk_metrics(refuted: np.ndarray, valid_mask: np.ndarray) -> tuple[float, float, float]:
        fa = float(refuted[valid_mask].mean())
        miss = float((~refuted[~valid_mask]).mean())
        err = float(np.mean(refuted == valid_mask))
        return err, fa, miss

    for d in D_VALUES:
        ds = str(d)
        for alpha_t in ALPHAS_TARGET:
            key = f"alpha_{alpha_t:.2f}"
            thr = thresholds[alpha_t][:d]
            ref = (
                (te_scores[:, :d] > thr[None, :]).any(axis=1)
                if d > 0
                else np.zeros(N_TEST_2A, dtype=np.bool_)
            )
            err, fa, miss = risk_metrics(ref, te_val)
            cal_a = cal_rates[key]["cal_alpha"]
            cal_q = cal_rates[key]["cal_q"]
            curves[f"unilateral_{key}"][ds] = {
                "error": err,
                "false_alarm": fa,
                "miss_rate": miss,
                "lean_theory": noisy_veto_risk_lean(p0_emp, 0.0, 1.0, cal_a, cal_q, d),
            }

        for alpha_t in (0.05, 0.15):
            key = f"alpha_{alpha_t:.2f}"
            thr = thresholds[alpha_t][:d]
            votes_sum = (
                (te_scores[:, :d] > thr[None, :]).sum(axis=1)
                if d > 0
                else np.zeros(N_TEST_2A, dtype=np.int64)
            )
            ref = votes_sum >= FIXED_QUORUM_K
            err, fa, miss = risk_metrics(ref, te_val)
            cal_a = cal_rates[key]["cal_alpha"]
            cal_q = cal_rates[key]["cal_q"]
            curves[f"fixed_quorum_k3_{key}"][ds] = {
                "error": err,
                "false_alarm": fa,
                "miss_rate": miss,
                "lean_theory": quorum_veto_risk_lean(
                    FIXED_QUORUM_K, p0_emp, 0.0, 1.0, cal_a, cal_q, d
                ),
            }

        c_prop = cal_rates["alpha_0.05"]["c_prop"]
        thr05 = thresholds[0.05][:d]
        votes05 = (
            (te_scores[:, :d] > thr05[None, :]).sum(axis=1)
            if d > 0
            else np.zeros(N_TEST_2A, dtype=np.int64)
        )
        tau_honest = max(1, math.ceil(c_prop * d)) if d > 0 else 1
        ref_hon = votes05 >= tau_honest if d > 0 else np.zeros(N_TEST_2A, dtype=np.bool_)
        err_h, fa_h, miss_h = risk_metrics(ref_hon, te_val)
        curves["prop_quorum_honest_alpha_0.05"][ds] = {
            "error": err_h,
            "false_alarm": fa_h,
            "miss_rate": miss_h,
            "tau_honest": float(tau_honest),
        }

        s_syb = math.ceil((c_prop * d) / (1.0 - c_prop)) if d > 0 else 0
        tau_obs = math.ceil(c_prop * (d + s_syb)) if d > 0 else 1
        ref_syb = (votes05 + s_syb) >= tau_obs if d > 0 else np.zeros(N_TEST_2A, dtype=np.bool_)
        err_s, fa_s, miss_s = risk_metrics(ref_syb, te_val)
        curves["prop_quorum_sybil_alpha_0.05"][ds] = {
            "error": err_s,
            "false_alarm": fa_s,
            "miss_rate": miss_s,
            "s_sybil": float(s_syb),
            "tau_obs": float(tau_obs),
        }

        ref_sound = (
            te_miter_hits[:, :d].any(axis=1)
            if d > 0
            else np.zeros(N_TEST_2A, dtype=np.bool_)
        )
        err_j, fa_j, miss_j = risk_metrics(ref_sound, te_val)
        curves["sound_witness_join"][ds] = {
            "error": err_j,
            "false_alarm": fa_j,
            "miss_rate": miss_j,
            "lean_theory": noisy_veto_risk_lean(p0_emp, 0.0, 1.0, 0.0, q_sound_emp, d),
        }

        ref_decoy = ref_sound | decoy_miter_hits.any(axis=1)
        err_dc, fa_dc, miss_dc = risk_metrics(ref_decoy, te_val)
        curves["sound_witness_decoy_flood"][ds] = {
            "error": err_dc,
            "false_alarm": fa_dc,
            "miss_rate": miss_dc,
        }

        ref_bs = (
            bs_miter_hits[:, :d].any(axis=1)
            if d > 0
            else np.zeros(N_TEST_2A, dtype=np.bool_)
        )
        err_bs, fa_bs, miss_bs = risk_metrics(ref_bs, bs_val)
        curves["sound_witness_blind_spot"][ds] = {
            "error": err_bs,
            "false_alarm": fa_bs,
            "miss_rate": miss_bs,
            "blind_spot_floor": bs_floor,
        }

        ref_inc = inc_unsound_reject | ref_sound
        err_inc, fa_inc, miss_inc = risk_metrics(ref_inc, te_val)
        curves["sound_witness_unsound_incumbent"][ds] = {
            "error": err_inc,
            "false_alarm": fa_inc,
            "miss_rate": miss_inc,
            "lean_theory": noisy_veto_risk_lean(
                p0_emp, UNSOUND_INCUMBENT_ALPHA, 1.0, 0.0, q_sound_emp, d
            ),
        }

    return {
        "p0_emp": p0_emp,
        "q_sound_emp": q_sound_emp,
        "blind_spot_floor": bs_floor,
        "cal_rates": cal_rates,
        "emp_corr": emp_corr,
        "curves": curves,
    }


# ============================================================
# Part 2B: Purely Netlist-Derived Shallow Features + Pool-Level k_clue Router
# ============================================================


def extract_shallow_features_2b(
    net_impl: BatchedNetlist,
    cand_w: np.ndarray,
) -> np.ndarray:
    """Compute strictly cheaper shallow partial-cone features PURELY from ``(net_impl, cand_w)``.

    Executes ONLY the first 25 gates (wires 16..40 = shallow cones s_a, s_b, s_c and their
    2-wire halves p0..p5) out of 78 gates in ``net_impl`` and 0 of 31 gates in ``net_spec``
    (25 vs. 109 total miter gates -> 4.36x cheaper per candidate!), NEVER touching deep gate
    g3 or C_spec and NEVER seeing ``is_valid``, ``cone_pol``, or ``true_slot``.
    """
    wires = eval_batched_wires(net_impl, cand_w, stop_gate=25)
    taps = np.stack([wires[:, :, w] for w in net_impl.tap_wires], axis=-1)  # (N, K, 9)
    return taps.astype(np.float32)


def assemble_16wire_flood_batch(
    n_claims: int,
    rng: np.random.Generator,
    *,
    p0: float = P0,
) -> dict[str, Any]:
    """Build ``n_claims`` 16-wire netlists + K=64 realistic flood submissions.

    Every claim (valid AND defective) receives K=64 candidate 16-bit inputs:
      - Background decoys: random 16-bit inputs (strictly non-triggering).
      - On EVERY valid claim, 1 realistic shallow-cone-mimic decoy satisfies the shallow
        partial cones (wires 0..11 == cone_pol[0..11], random wires 12..15) -- modeling
        an adversarial/fuzzing submission that passes cheap static cones while being
        masked by the deep ODC gate g3 on valid netlists!
      - On EVERY defective claim, hidden uniform slot S holds the true failing input
        (cone_pol[0..15]), while 0..1 decoy may satisfy 8 of 12 shallow wires (strictly
        non-triggering on wires 12..15).
    """
    net_spec, net_impl, is_valid, cone_pol = build_16wire_batched_pairs(
        n_claims, rng, p0=p0
    )
    has_fault = ~is_valid
    true_slot = rng.integers(0, FLOOD_K, size=n_claims).astype(np.int64)

    cand_w = rng.integers(0, 2, size=(n_claims, FLOOD_K, 16)).astype(np.bool_)
    # Remove any accidental full-pattern match before assembling pool
    acc = np.all(cand_w == cone_pol[:, None, :].astype(np.bool_), axis=-1)
    if acc.any():
        ci, sj = np.where(acc)
        cand_w[ci, sj, 15] ^= True

    # Place 1 shallow-cone-triggering masked decoy at a random slot on EVERY valid claim
    # (and 1 partial-shallow decoy on ~8% of defective claims for realistic ranking noise)
    val_idx = np.where(is_valid)[0]
    val_decoy_slot = rng.integers(0, FLOOD_K, size=len(val_idx))
    cand_w[val_idx, val_decoy_slot, :12] = cone_pol[val_idx, :12].astype(np.bool_)
    cand_w[val_idx, val_decoy_slot, 12:] = rng.integers(0, 2, size=(len(val_idx), 4)).astype(np.bool_)

    # Place true failing input at hidden slot S on defective claims; occasionally place a
    # competing shallow-only non-triggering decoy at a distinct slot (~6% rate)
    def_idx = np.where(has_fault)[0]
    cand_w[def_idx, true_slot[def_idx], :] = cone_pol[def_idx].astype(np.bool_)
    hard_def = def_idx[rng.random(len(def_idx)) < 0.06]
    if len(hard_def) > 0:
        alt_slot = (true_slot[hard_def] + rng.integers(1, FLOOD_K, size=len(hard_def))) % FLOOD_K
        cand_w[hard_def, alt_slot, :12] = cone_pol[hard_def, :12].astype(np.bool_)
        # Flip wire 15 away from cone_pol so this competing decoy is strictly non-triggering
        cand_w[hard_def, alt_slot, 12:15] = cone_pol[hard_def, 12:15].astype(np.bool_)
        cand_w[hard_def, alt_slot, 15] = ~(cone_pol[hard_def, 15].astype(np.bool_))

    # Also add realistic partial-shallow decoys (matching 1 of 3 shallow cones) on ~4 random slots
    for _ in range(4):
        s_rand = rng.integers(0, FLOOD_K, size=n_claims)
        clash = has_fault & (s_rand == true_slot)
        s_rand[clash] = (s_rand[clash] + 1) % FLOOD_K
        cone_pick = rng.integers(0, 3, size=n_claims)
        for c_id in range(3):
            m_c = cone_pick == c_id
            if m_c.any():
                sl = slice(4 * c_id, 4 * c_id + 4)
                cand_w[m_c, s_rand[m_c], sl] = cone_pol[m_c, sl].astype(np.bool_)
                # Guarantee non-triggering on defective claims
                m_def = m_c & has_fault
                if m_def.any():
                    cand_w[m_def, s_rand[m_def], 15] = ~(cone_pol[m_def, 15].astype(np.bool_))

    # Extract shallow features PURELY from (net_impl, cand_w) -- ZERO oracle access!
    cand_feats = extract_shallow_features_2b(net_impl, cand_w)
    # Add tiny tie-breaking sensor/quantization jitter (1e-2) so continuous rankings break ties smoothly
    cand_feats_noisy = cand_feats + rng.normal(0.0, 0.02, size=cand_feats.shape).astype(np.float32)

    return {
        "net_spec": net_spec,
        "net_impl": net_impl,
        "is_valid": is_valid,
        "has_fault": has_fault,
        "true_slot": true_slot,
        "cand_w": cand_w,
        "cand_feats": cand_feats_noisy,
    }


class CandidateScorerMLP(nn.Module):
    """Cheap neural triage scorer over netlist-derived shallow partial-cone wire taps."""

    def __init__(self, in_dim: int = CAND_DIM_2B, hidden: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def wilson_ci95(p_hat: float, n: int) -> tuple[float, float]:
    """Compute 95% Wilson score confidence interval for a binomial proportion."""
    if n <= 0:
        return 0.0, 1.0
    z = 1.959963984540054
    denom = 1.0 + (z * z) / n
    center = (p_hat + (z * z) / (2.0 * n)) / denom
    half = z * math.sqrt((p_hat * (1.0 - p_hat) + (z * z) / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def run_part_2b(rng: np.random.Generator) -> dict[str, Any]:
    """Run Part 2B: N_eval=6,000 16-wire netlists, K=64 flood, r=2 budget, pool-level k_clue."""
    tr = assemble_16wire_flood_batch(N_TRAIN_2B, rng, p0=P0)
    tr_def_idx = np.where(tr["has_fault"])[0]
    pos_x = tr["cand_feats"][tr_def_idx, tr["true_slot"][tr_def_idx]]
    neg_claims = rng.integers(0, N_TRAIN_2B, size=len(pos_x) * 4)
    neg_slots = rng.integers(0, FLOOD_K, size=len(pos_x) * 4)
    clash = tr["has_fault"][neg_claims] & (neg_slots == tr["true_slot"][neg_claims])
    neg_slots[clash] = (neg_slots[clash] + 1) % FLOOD_K
    neg_x = tr["cand_feats"][neg_claims, neg_slots]

    x_train = np.concatenate([pos_x, neg_x], axis=0)
    y_train = np.concatenate(
        [np.ones(len(pos_x), dtype=np.float32), np.zeros(len(neg_x), dtype=np.float32)]
    )

    scorer = CandidateScorerMLP()
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=6e-3, weight_decay=2e-4)
    x_tr_t = torch.from_numpy(x_train)
    y_tr_t = torch.from_numpy(y_train)
    scorer.train()
    for _ in range(360):
        idx = rng.integers(0, len(y_train), size=256)
        loss = F.binary_cross_entropy_with_logits(scorer(x_tr_t[idx]), y_tr_t[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    scorer.eval()

    # Calibration split (for BOTH raw and within-pool-centered direct noisy vetoes + P_guess^cv)
    cal = assemble_16wire_flood_batch(N_CAL_2B, rng, p0=P0)
    with torch.no_grad():
        cal_scores = scorer(torch.from_numpy(cal["cand_feats"])).numpy()
    cal_centered = cal_scores - cal_scores.mean(axis=1, keepdims=True)

    cal_valid = cal["is_valid"]
    thr_uncorr = float(np.quantile(cal_scores[cal_valid].ravel(), 1.0 - 0.05))
    thr_bonf = float(np.quantile(cal_scores[cal_valid].ravel(), 1.0 - (0.05 / FLOOD_K)))
    thr_bonf_centered = float(
        np.quantile(cal_centered[cal_valid].ravel(), 1.0 - (0.05 / FLOOD_K))
    )
    # Also exact claim-level max-statistic 95th percentile on valid calibration pools (strongest 0-miter veto!)
    thr_max_cal = float(np.quantile(cal_scores[cal_valid].max(axis=1), 0.95))

    # Held-out evaluation split (N_eval = 6,000 16-wire netlists)
    te = assemble_16wire_flood_batch(N_TEST_2B, rng, p0=P0)
    with torch.no_grad():
        te_scores = scorer(torch.from_numpy(te["cand_feats"])).numpy()
    te_centered = te_scores - te_scores.mean(axis=1, keepdims=True)

    te_valid = te["is_valid"]
    te_def = te["has_fault"]
    n_def_te = int(te_def.sum())
    p0_emp = float(te_valid.mean())

    def eval_selected_slots_live(slot_mat: np.ndarray) -> dict[str, float]:
        """Run strictly label-blind live miter ONLY on the selected ``r`` slots per claim."""
        n_c, r_chk = slot_mat.shape
        gathered_w = te["cand_w"][np.arange(n_c)[:, None], slot_mat, :]  # (N, r, 16)
        hits = sound_verify_batched_miter(te["net_spec"], te["net_impl"], gathered_w)
        refuted = hits.any(axis=1)
        det = float(refuted[te_def].mean())
        fa = float(refuted[te_valid].mean())
        tot_err = float(np.mean(refuted == te_valid))
        return {
            "detection_rate": det,
            "false_alarm_rate": fa,
            "total_error": tot_err,
            "miter_calls_per_claim": float(r_chk),
        }

    # 1. Unrouted uniform r = 2 sound miter (C26b)
    unrouted_slots = np.stack(
        [rng.choice(FLOOD_K, size=VERIFIER_BUDGET_R, replace=False) for _ in range(N_TEST_2B)],
        axis=0,
    )
    unrouted_res = eval_selected_slots_live(unrouted_slots)
    unrouted_res["c26b_bound"] = VERIFIER_BUDGET_R / float(FLOOD_K)

    # 2. Continuous-logit top-r upper envelope
    top_r_slots = np.argpartition(-te_scores, VERIFIER_BUDGET_R - 1, axis=1)[
        :, :VERIFIER_BUDGET_R
    ]
    top_r_res = eval_selected_slots_live(top_r_slots)

    # 3. Direct noisy neural vetoes (0 miter calls: uncorrected, raw Bonf, centered Bonf, max-stat)
    def eval_direct_veto(scores_mat: np.ndarray, threshold: float) -> dict[str, float]:
        refuted = (scores_mat > threshold).any(axis=1)
        return {
            "detection_rate": float(refuted[te_def].mean()),
            "false_alarm_rate": float(refuted[te_valid].mean()),
            "total_error": float(np.mean(refuted == te_valid)),
            "miter_calls_per_claim": 0.0,
        }

    direct_uncorr = eval_direct_veto(te_scores, thr_uncorr)
    direct_bonf = eval_direct_veto(te_scores, thr_bonf)
    direct_bonf_centered = eval_direct_veto(te_centered, thr_bonf_centered)
    direct_max_stat = eval_direct_veto(te_scores, thr_max_cal)

    # 4. Pool-level k_clue-bit discrete clue E selecting A(E) from E alone
    by_k: dict[str, dict[str, float]] = {}
    cal_def = cal["has_fault"]
    cal_s_def = cal["true_slot"][cal_def]
    te_s_def = te["true_slot"][te_def]

    for k_clue in K_CLUE_VALUES:
        n_buckets = 1 << k_clue
        bucket_len = FLOOD_K // n_buckets

        cal_e = (np.argmax(cal_scores, axis=1) // bucket_len).astype(np.int64)
        te_e = (np.argmax(te_scores, axis=1) // bucket_len).astype(np.int64)

        routed_slots = np.stack(
            [te_e * bucket_len + offset for offset in range(VERIFIER_BUDGET_R)], axis=1
        )
        res = eval_selected_slots_live(routed_slots)

        te_e_def = te_e[te_def]
        counts_te = np.zeros((n_buckets, FLOOD_K), dtype=np.int64)
        np.add.at(counts_te, (te_e_def, te_s_def), 1)
        p_guess_plug = float(counts_te.max(axis=1).sum() / float(n_def_te))
        pg_plug_lo, pg_plug_hi = wilson_ci95(p_guess_plug, n_def_te)

        cal_e_def = cal_e[cal_def]
        counts_cal = np.zeros((n_buckets, FLOOD_K), dtype=np.int64)
        np.add.at(counts_cal, (cal_e_def, cal_s_def), 1)
        modal_slot_cal = counts_cal.argmax(axis=1)
        p_guess_cv = float((te_s_def == modal_slot_cal[te_e_def]).mean())
        pg_cv_lo, pg_cv_hi = wilson_ci95(p_guess_cv, n_def_te)

        bucket_hit = float((te_e_def == (te_s_def // bucket_len)).mean())
        c26a_uniform = min(1.0, (VERIFIER_BUDGET_R * n_buckets) / float(FLOOD_K))

        res.update(
            {
                "k_clue": float(k_clue),
                "n_buckets": float(n_buckets),
                "bucket_len": float(bucket_len),
                "bucket_hit_rate": bucket_hit,
                "p_guess_plug": p_guess_plug,
                "p_guess_plug_ci_lo": pg_plug_lo,
                "p_guess_plug_ci_hi": pg_plug_hi,
                "p_guess_cv": p_guess_cv,
                "p_guess_cv_ci_lo": pg_cv_lo,
                "p_guess_cv_ci_hi": pg_cv_hi,
                "c26a_plug_bound": min(1.0, VERIFIER_BUDGET_R * p_guess_plug),
                "c26a_plug_bound_ci_hi": min(1.0, VERIFIER_BUDGET_R * pg_plug_hi),
                "c26a_cv_bound": min(1.0, VERIFIER_BUDGET_R * p_guess_cv),
                "c26a_cv_bound_ci_hi": min(1.0, VERIFIER_BUDGET_R * pg_cv_hi),
                "c26a_uniform_bound": c26a_uniform,
            }
        )
        by_k[str(k_clue)] = res

    return {
        "n_eval": int(N_TEST_2B),
        "n_def_eval": n_def_te,
        "p0_emp": p0_emp,
        "unrouted_sound": unrouted_res,
        "top_r_neural_rtv": top_r_res,
        "direct_uncorrected": direct_uncorr,
        "direct_bonferroni": direct_bonf,
        "direct_bonferroni_centered": direct_bonf_centered,
        "direct_max_stat": direct_max_stat,
        "by_k": by_k,
    }


def run_seed(seed: int) -> dict[str, Any]:
    """Run Part 2A and Part 2B for one deterministic seed."""
    configure_worker_threads()
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    part_2a = run_part_2a(rng)
    part_2b = run_part_2b(rng)
    return {"seed": seed, "part_2a": part_2a, "part_2b": part_2b}


def main() -> None:
    t0 = time.perf_counter()
    verify_explicit_netlist_equivalence()
    with ProcessPoolExecutor(max_workers=min(len(SEEDS), 6)) as pool:
        runs = list(pool.map(run_seed, SEEDS))

    # Summarize Part 2A
    curve_names = list(runs[0]["part_2a"]["curves"].keys())
    summary_2a: dict[str, Any] = {"curves": {}, "emp_corr": {}, "cal_rates": {}}
    for cname in curve_names:
        summary_2a["curves"][cname] = {}
        for d in D_VALUES:
            ds = str(d)
            fields = list(runs[0]["part_2a"]["curves"][cname][ds].keys())
            summary_2a["curves"][cname][ds] = {
                f: summarize_seeds([r["part_2a"]["curves"][cname][ds][f] for r in runs])
                for f in fields
            }
    for a_key in ("alpha_0.01", "alpha_0.05", "alpha_0.15"):
        summary_2a["emp_corr"][a_key] = {
            f: summarize_seeds([r["part_2a"]["emp_corr"][a_key][f] for r in runs])
            for f in ("rho_valid", "rho_defective", "test_alpha", "test_q")
        }
        summary_2a["cal_rates"][a_key] = {
            f: summarize_seeds([r["part_2a"]["cal_rates"][a_key][f] for r in runs])
            for f in ("cal_alpha", "cal_q", "c_prop", "turning_point_D")
        }

    # Summarize Part 2B
    summary_2b: dict[str, Any] = {"by_k": {}}
    for arm in (
        "unrouted_sound",
        "top_r_neural_rtv",
        "direct_uncorrected",
        "direct_bonferroni",
        "direct_bonferroni_centered",
        "direct_max_stat",
    ):
        fields = list(runs[0]["part_2b"][arm].keys())
        summary_2b[arm] = {
            f: summarize_seeds([r["part_2b"][arm][f] for r in runs]) for f in fields
        }
    for k_clue in K_CLUE_VALUES:
        ks = str(k_clue)
        fields = list(runs[0]["part_2b"]["by_k"][ks].keys())
        summary_2b["by_k"][ks] = {
            f: summarize_seeds([r["part_2b"]["by_k"][ks][f] for r in runs]) for f in fields
        }

    payload = {
        "experiment": "exp2_veto_and_routing",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "config": {
            "seeds": SEEDS,
            "p0": P0,
            "unsound_incumbent_alpha": UNSOUND_INCUMBENT_ALPHA,
            "blind_spot_frac": BLIND_SPOT_FRAC,
            "wires_2a": WIRES_2A,
            "d_values": D_VALUES,
            "alphas_target": ALPHAS_TARGET,
            "fixed_quorum_k": FIXED_QUORUM_K,
            "wires_2b": WIRES_2B,
            "flood_k": FLOOD_K,
            "verifier_budget_r": VERIFIER_BUDGET_R,
            "k_clue_values": K_CLUE_VALUES,
            "n_eval_2b": N_TEST_2B,
        },
        "summary_2a": summary_2a,
        "summary_2b": summary_2b,
        "runs": runs,
    }
    out = save_results("exp2.json", payload)
    print(f"Saved {out} in {payload['elapsed_sec']:.2f}s")
    print("Part 2A (purely netlist-derived, 128 disjoint challengers, d=128):")
    for a_key in ("alpha_0.01", "alpha_0.05", "alpha_0.15"):
        c = summary_2a["emp_corr"][a_key]
        cr = summary_2a["cal_rates"][a_key]
        u128 = summary_2a["curves"][f"unilateral_{a_key}"]["128"]["error"]["mean"]
        print(
            f"  {a_key}: q_cal={cr['cal_q']['mean']:.3f}, D={cr['turning_point_D']['mean']:.1f}, "
            f"err(128)={u128:.3f}, rho_val={c['rho_valid']['mean']:+.4f}, rho_def={c['rho_defective']['mean']:+.4f}"
        )
    s2a = summary_2a["curves"]
    print(
        f"  d=128: k3(0.05)={s2a['fixed_quorum_k3_alpha_0.05']['128']['error']['mean']:.3f}, "
        f"k3(0.15)={s2a['fixed_quorum_k3_alpha_0.15']['128']['error']['mean']:.3f}, "
        f"prop_hon={s2a['prop_quorum_honest_alpha_0.05']['128']['error']['mean']:.4f}, "
        f"prop_syb={s2a['prop_quorum_sybil_alpha_0.05']['128']['error']['mean']:.3f}, "
        f"sound={s2a['sound_witness_join']['128']['error']['mean']:.4f}, "
        f"decoy={s2a['sound_witness_decoy_flood']['128']['error']['mean']:.4f}, "
        f"blind={s2a['sound_witness_blind_spot']['128']['error']['mean']:.3f}, "
        f"inc08={s2a['sound_witness_unsound_incumbent']['128']['error']['mean']:.3f}"
    )
    print("Part 2B (16-wire netlists, purely shallow-cone taps, N_eval=6000):")
    for label, key in (
        ("unrouted ", "unrouted_sound"),
        ("top-r env", "top_r_neural_rtv"),
        ("direct_un", "direct_uncorrected"),
        ("direct_bf", "direct_bonferroni"),
        ("bonf_cent", "direct_bonferroni_centered"),
        ("max_stat ", "direct_max_stat"),
    ):
        a = summary_2b[key]
        print(
            f"  {label}: det={a['detection_rate']['mean']:.4f}, "
            f"FA={a['false_alarm_rate']['mean']:.4f}, err={a['total_error']['mean']:.4f}"
        )
    for k_clue in K_CLUE_VALUES:
        ks = str(k_clue)
        b = summary_2b["by_k"][ks]
        print(
            f"  k_clue={k_clue}: det={b['detection_rate']['mean']:.4f} "
            f"(plug<= {b['c26a_plug_bound']['mean']:.4f}, cv<= {b['c26a_cv_bound']['mean']:.4f}, "
            f"unif<= {b['c26a_uniform_bound']['mean']:.4f}), "
            f"FA={b['false_alarm_rate']['mean']:.4f}, err={b['total_error']['mean']:.4f}"
        )


if __name__ == "__main__":
    main()
