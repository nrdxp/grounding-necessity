#!/usr/bin/env -S uv run --python 3.12 --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match --with 'torch>=2.5' --with numpy
"""Experiment 2: Soundness Phase Transition, Quorums vs. Sybils, & Route-Then-Verify.

Empirically tests Paper 3 theorems C13b and C20-C26d in two neural parts:

  Part 2A (Soundness Phase Transition, C13b, C21-C25):
    Trains an ensemble of D_MAX = 128 genuinely independent 2-layer PyTorch
    challenger MLPs (zero shared weights; independent training samples and
    disjoint calibration splits), each with a bare-veto classifier head and a
    5-bit counterexample-witness proposer head evaluated by ONE unmasked
    deterministic sound kernel V(claim, w) with alpha = 0.
    Evaluates across d in {0, 1, 2, 4, 8, 16, 32, 64, 128}:
      - Unilateral noisy veto at calibrated alpha in {0.01, 0.05, 0.15} (C22, C24a, C25)
      - Fixed-k noisy quorum (k = 3, alpha = 0.05) -> paralysis to p0 (C24b)
      - Honest proportional quorum (c_prop fit strictly on calibration split) -> 0 (C24c)
      - Observed-pool Sybil-injected proportional quorum (s_sybil >= ceil(c*(d+s))) -> p0 (C13b)
      - Sound witness join (alpha = 0), plus live Sybil decoy flood through V -> 0 (C19-C21)
      - Shared-substrate blind-spot sound join (20% defects in unseen witness mode) -> floor (C21b)
      - Unsound incumbent sensitivity check (alpha_mono = 0.05, C23)

  Part 2B (Route-Then-Verify Flood Defense, C20, C26a-C26d):
    Under a K = 64 candidate submission flood (real 16-bit candidate witness
    payloads evaluated live by sound verifier V on both valid and defective
    claims) and verifier budget r = 2, deploys ONE trained neural scorer f_theta:
      1. Unrouted uniform r-slot sound verifier (C26b): live FA = 0, det <= r/K.
      2. Direct noisy neural veto (uncorrected alpha_cand = 0.05 and Bonferroni
         alpha_cand = 0.05 / K): either paralyzed by false alarms or recall-cut.
      3. b-bit discrete neural triage router + alpha = 0 sound verifier (b = 0..6,
         checking |A(e)| = min(r, K / 2^b) slots inside routed bucket e, matching
         Lean C26c bucketRouter_card): live FA = 0 (C20), detection obeys
         min(1, r * P_guess(S | E)) <= min(1, r * 2^b / K) (C26a, C26d) with
         unbiased slot-symmetric and cross-fitted P_guess estimation.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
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

# Part 2A parameters
P0 = 0.70
P_HIT = 0.55
BLIND_SPOT_FRAC = 0.20
PAYLOAD_BITS = 4
WITNESS_BITS = PAYLOAD_BITS + 1  # 4 payload bits + 1 defect-mode bit (0=observable, 1=blind)
PROBE_DIM = 12
CHAL_HIDDEN = 32
D_VALUES = [0, 1, 2, 4, 8, 16, 32, 64, 128]
D_MAX = max(D_VALUES)
ALPHAS_TARGET = [0.01, 0.05, 0.15]
FIXED_QUORUM_K = 3
N_TRAIN_PER_CHAL = 1024
CHAL_STEPS = 220
CHAL_BATCH = 128
N_CAL_2A = 3000
N_TEST_2A = 4000

# Part 2B parameters
FLOOD_K = 64
VERIFIER_BUDGET_R = 2
ROUTER_B_VALUES = [0, 1, 2, 3, 4, 5, 6]
CAND_DIM = 8
CAND_WITNESS_BITS = 16
CAND_SNR = 2.05
N_TRAIN_2B = 6000
N_CAL_2B = 4000
N_TEST_2B = 6000


class BatchedChallengerEnsemble(nn.Module):
    """D_MAX independent 2-layer dual-head challenger MLPs with zero shared weights."""

    def __init__(
        self,
        n_models: int = D_MAX,
        in_dim: int = PROBE_DIM,
        hidden: int = CHAL_HIDDEN,
        witness_bits: int = WITNESS_BITS,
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
            torch.randn(n_models, hidden, 1 + witness_bits) / math.sqrt(hidden)
        )
        self.b_out = nn.Parameter(torch.zeros(n_models, 1, 1 + witness_bits))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run forward pass on ``(M, B, in_dim)`` -> ``(veto_logits (M,B), wit_logits (M,B,W))``."""
        h = F.gelu(torch.bmm(x, self.w1) + self.b1)
        h = F.gelu(torch.bmm(h, self.w2) + self.b2)
        out = torch.bmm(h, self.w_out) + self.b_out
        return out[:, :, 0], out[:, :, 1:]


class CandidateScorerMLP(nn.Module):
    """Neural scorer assigning defect-suspicion scores to flood submissions."""

    def __init__(self, in_dim: int = CAND_DIM, hidden: int = 32) -> None:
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


def sample_challenger_probes(
    is_valid: np.ndarray,
    witness_true: np.ndarray,
    rng: np.random.Generator,
    *,
    d: int,
    blind_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Sample ``(N, d, PROBE_DIM)`` conditionally i.i.d. probes given ``(is_valid, witness_true)``.

    Valid probes, defect-miss probes, and blind-spot probes follow the identical decoy
    distribution; observable defect-hit probes carry a noisy encoding of the 4 payload
    witness bits plus a nonlinear defect signature overlapping valid decoys.
    """
    n = is_valid.shape[0]
    probes = rng.normal(0.0, 1.0, size=(n, d, PROBE_DIM)).astype(np.float32)

    decoy_bits = rng.choice([-1.0, 1.0], size=(n, d, PAYLOAD_BITS)).astype(np.float32)
    probes[:, :, :PAYLOAD_BITS] = 0.85 * decoy_bits + rng.normal(
        0.0, 0.90, size=(n, d, PAYLOAD_BITS)
    ).astype(np.float32)
    probes[:, :, 4:8] = rng.normal(0.0, 1.0, size=(n, d, 4)).astype(np.float32)

    hit = (rng.random((n, d)) < P_HIT) & (~is_valid[:, None])
    if blind_mask is not None:
        hit = hit & (~blind_mask[:, None])

    if np.any(hit):
        w_sign = (2.0 * witness_true[:, :PAYLOAD_BITS] - 1.0).astype(np.float32)
        w_broad = np.broadcast_to(w_sign[:, None, :], (n, d, PAYLOAD_BITS))
        n_hits = int(hit.sum())
        probes[hit, :PAYLOAD_BITS] = 2.05 * w_broad[hit] + rng.normal(
            0.0, 0.55, size=(n_hits, PAYLOAD_BITS)
        ).astype(np.float32)
        sign_q = rng.choice([-1.0, 1.0], size=(n_hits, 1)).astype(np.float32)
        sig = np.concatenate(
            [
                sign_q * 1.45,
                sign_q * 1.45,
                -sign_q * 1.15,
                np.full((n_hits, 1), 1.35, dtype=np.float32),
            ],
            axis=1,
        )
        probes[hit, 4:8] = sig + rng.normal(0.0, 0.95, size=(n_hits, 4)).astype(
            np.float32
        )
    return probes


def make_witness_targets(
    n: int,
    rng: np.random.Generator,
    *,
    blind_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Create 5-bit witness targets ``(N, 5)``: 4 random payload bits + 1 mode bit."""
    wits = np.zeros((n, WITNESS_BITS), dtype=np.int64)
    wits[:, :PAYLOAD_BITS] = rng.integers(0, 2, size=(n, PAYLOAD_BITS))
    if blind_mask is not None:
        # Blind-spot defects live in defect-mode 1 (unrepresented in shared substrate training)
        wits[blind_mask, PAYLOAD_BITS] = 1
    return wits


def sound_verify_2a(
    is_valid: np.ndarray,
    witness_true: np.ndarray,
    witness_cand: np.ndarray,
) -> np.ndarray:
    """Single unmasked deterministic sound checker V(R, w) for Part 2A.

    ``witness_cand`` has shape ``(N, K, WITNESS_BITS)``. On valid claims no witness
    violates the invariant, so V returns False; on defective claims V returns True
    iff the candidate witness matches ``witness_true`` across all 5 bits.
    """
    exact_match = np.all(witness_cand == witness_true[:, None, :], axis=-1)
    return (~is_valid[:, None]) & exact_match


def train_challenger_ensemble(rng: np.random.Generator) -> BatchedChallengerEnsemble:
    """Train D_MAX = 128 genuinely independent 2-layer challenger MLPs."""
    # Each of the D_MAX challengers receives its own independent training dataset
    train_x = np.empty((D_MAX, N_TRAIN_PER_CHAL, PROBE_DIM), dtype=np.float32)
    train_y_def = np.empty((D_MAX, N_TRAIN_PER_CHAL), dtype=np.float32)
    train_y_wit = np.empty((D_MAX, N_TRAIN_PER_CHAL, WITNESS_BITS), dtype=np.float32)

    for j in range(D_MAX):
        valid_j = rng.random(N_TRAIN_PER_CHAL) < P0
        wit_j = make_witness_targets(N_TRAIN_PER_CHAL, rng, blind_mask=None)
        probes_j = sample_challenger_probes(valid_j, wit_j, rng, d=1)[:, 0, :]
        train_x[j] = probes_j
        train_y_def[j] = (~valid_j).astype(np.float32)
        train_y_wit[j] = wit_j.astype(np.float32)

    x_t = torch.from_numpy(train_x)
    y_def_t = torch.from_numpy(train_y_def)
    y_wit_t = torch.from_numpy(train_y_wit)

    model = BatchedChallengerEnsemble()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-3)

    for _ in range(CHAL_STEPS):
        idx = torch.randint(0, N_TRAIN_PER_CHAL, (D_MAX, CHAL_BATCH))
        bx = torch.gather(x_t, 1, idx.unsqueeze(-1).expand(-1, -1, PROBE_DIM))
        by_def = torch.gather(y_def_t, 1, idx)
        by_wit = torch.gather(y_wit_t, 1, idx.unsqueeze(-1).expand(-1, -1, WITNESS_BITS))

        v_logit, w_logit = model(bx)
        loss_veto = F.binary_cross_entropy_with_logits(v_logit, by_def)
        # Witness loss computed on defective examples (mode bit = 0 in shared substrate)
        def_weight = by_def.unsqueeze(-1)
        wit_bce = F.binary_cross_entropy_with_logits(
            w_logit, by_wit, reduction="none"
        )
        loss_wit = (wit_bce * def_weight).sum() / (
            def_weight.sum() * WITNESS_BITS + 1e-6
        )
        loss = loss_veto + loss_wit
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    return model


def eval_ensemble_on_probes(
    model: BatchedChallengerEnsemble, probes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate all D_MAX challengers on ``probes (N, D_MAX, PROBE_DIM)``.

    Returns ``(scores (N, D_MAX), pred_witnesses (N, D_MAX, WITNESS_BITS))``.
    """
    # Transpose to (D_MAX, N, PROBE_DIM) for batched matmul
    x_in = torch.from_numpy(np.ascontiguousarray(probes.transpose(1, 0, 2)))
    with torch.no_grad():
        v_logits, w_logits = model(x_in)
    scores = v_logits.numpy().T  # (N, D_MAX)
    w_pred = (w_logits.numpy().transpose(1, 0, 2) >= 0.0).astype(np.int64)
    return scores, w_pred


def run_part_2a(rng: np.random.Generator) -> dict[str, Any]:
    """Run Part 2A: soundness phase transition, quorums vs. Sybils, and blind spot."""
    ensemble = train_challenger_ensemble(rng)

    # Disjoint calibration split: fit per-challenger thresholds AND c_prop strictly here
    val_valid = rng.random(N_CAL_2A) < P0
    val_wit = make_witness_targets(N_CAL_2A, rng, blind_mask=None)
    val_probes = sample_challenger_probes(val_valid, val_wit, rng, d=D_MAX)
    val_scores, _ = eval_ensemble_on_probes(ensemble, val_probes)

    thresholds: dict[float, np.ndarray] = {}
    for a in ALPHAS_TARGET:
        # Per-challenger threshold calibrated on disjoint valid calibration probes
        thresholds[a] = np.quantile(val_scores[val_valid], 1.0 - a, axis=0)

    # Calibration-only proportional quorum midpoint c_prop (zero test-set leakage!)
    cal_fired_05 = val_scores > thresholds[0.05][None, :]
    alpha_cal_05 = float(np.mean(cal_fired_05[val_valid]))
    q_cal_05 = float(np.mean(cal_fired_05[~val_valid]))
    c_prop = 0.5 * (alpha_cal_05 + q_cal_05)

    # Disjoint held-out test claims
    test_valid = rng.random(N_TEST_2A) < P0
    test_wit = make_witness_targets(N_TEST_2A, rng, blind_mask=None)
    test_probes = sample_challenger_probes(test_valid, test_wit, rng, d=D_MAX)
    scores_all, w_pred_all = eval_ensemble_on_probes(ensemble, test_probes)
    sound_fires = sound_verify_2a(test_valid, test_wit, w_pred_all)

    # Shared-substrate blind-spot test claims: 20% of defects sit in unseen mode bit = 1
    test_blind = rng.random(N_TEST_2A) < BLIND_SPOT_FRAC
    test_wit_blind = make_witness_targets(
        N_TEST_2A, rng, blind_mask=(~test_valid) & test_blind
    )
    blind_probes = sample_challenger_probes(
        test_valid, test_wit_blind, rng, d=D_MAX, blind_mask=test_blind
    )
    _, w_pred_blind = eval_ensemble_on_probes(ensemble, blind_probes)
    # EXACT SAME UNMASKED sound_verify_2a — zero hardcoded (~test_blind) mask!
    blind_sound_fires = sound_verify_2a(test_valid, test_wit_blind, w_pred_blind)

    # Held-out per-challenger empirical rates for Lean analytical reference overlays
    p0_emp = float(np.mean(test_valid))
    emp_rates: dict[str, dict[str, float]] = {}
    for a in ALPHAS_TARGET:
        fired = scores_all > thresholds[a][None, :]
        alpha_emp = float(np.mean(fired[test_valid]))
        q_emp = float(np.mean(fired[~test_valid]))
        emp_rates[f"alpha_{a:.2f}"] = {
            "alpha_target": a,
            "alpha_emp": alpha_emp,
            "q_emp": q_emp,
            "turning_point_D": least_turning_point_lean(
                p0_emp, 0.0, 1.0, alpha_emp, q_emp
            ),
        }
    sound_alpha_emp = float(np.mean(sound_fires[test_valid]))
    sound_q_emp = float(np.mean(sound_fires[~test_valid]))
    emp_rates["sound_witness"] = {
        "alpha_emp": sound_alpha_emp,
        "q_emp": sound_q_emp,
    }

    # Unsound incumbent check (alpha_mono = 0.05) on valid claims (C23)
    incumbent_alpha_mono = 0.05
    incumbent_false_veto = test_valid & (rng.random(N_TEST_2A) < incumbent_alpha_mono)

    def risk_from_veto(veto: np.ndarray) -> tuple[float, float, float]:
        fa = float(np.mean(veto[test_valid]))
        miss = float(np.mean(~veto[~test_valid]))
        err = float(np.mean((test_valid & veto) | ((~test_valid) & (~veto))))
        return err, fa, miss

    curves: dict[str, dict[str, Any]] = {}
    for a in ALPHAS_TARGET:
        key = f"unilateral_alpha_{a:.2f}"
        curves[key] = {}
        fired = scores_all > thresholds[a][None, :]
        a_emp = emp_rates[f"alpha_{a:.2f}"]["alpha_emp"]
        q_emp = emp_rates[f"alpha_{a:.2f}"]["q_emp"]
        for d in D_VALUES:
            veto = (
                np.zeros(N_TEST_2A, dtype=bool)
                if d == 0
                else np.any(fired[:, :d], axis=1)
            )
            err, fa, miss = risk_from_veto(veto)
            curves[key][str(d)] = {
                "error": err,
                "false_alarm": fa,
                "miss_rate": miss,
                "lean_theory": noisy_veto_risk_lean(p0_emp, 0.0, 1.0, a_emp, q_emp, d),
            }

    fired_05 = scores_all > thresholds[0.05][None, :]
    a_05 = emp_rates["alpha_0.05"]["alpha_emp"]
    q_05 = emp_rates["alpha_0.05"]["q_emp"]

    curves["fixed_quorum_k3_alpha_0.05"] = {}
    curves["prop_quorum_honest_alpha_0.05"] = {}
    curves["prop_quorum_sybil_alpha_0.05"] = {}
    curves["sound_witness_join"] = {}
    curves["sound_witness_sybil_flood"] = {}
    curves["sound_witness_blind_spot"] = {}
    curves["sound_witness_unsound_incumbent"] = {}

    # Pre-generate max adversarial Sybil decoy witnesses for live sound verification
    max_s_sybil = math.ceil(c_prop * D_MAX / (1.0 - c_prop)) + 1
    sybil_decoy_wits = rng.integers(
        0, 2, size=(N_TEST_2A, max_s_sybil, WITNESS_BITS), dtype=np.int64
    )
    sybil_sound_fires_all = sound_verify_2a(test_valid, test_wit, sybil_decoy_wits)

    for d in D_VALUES:
        counts_05 = (
            np.zeros(N_TEST_2A, dtype=np.int64)
            if d == 0
            else fired_05[:, :d].sum(axis=1)
        )
        # Fixed k = 3 quorum (C24b)
        veto_k3 = counts_05 >= FIXED_QUORUM_K
        err, fa, miss = risk_from_veto(veto_k3)
        curves["fixed_quorum_k3_alpha_0.05"][str(d)] = {
            "error": err,
            "false_alarm": fa,
            "miss_rate": miss,
            "lean_theory": quorum_veto_risk_lean(
                FIXED_QUORUM_K, p0_emp, 0.0, 1.0, a_05, q_05, d
            ),
        }

        # Honest proportional quorum (C24c): k_prop uses calibration-only c_prop
        k_prop = max(1, math.ceil(c_prop * d)) if d > 0 else 1
        veto_prop = (
            np.zeros(N_TEST_2A, dtype=bool) if d == 0 else (counts_05 >= k_prop)
        )
        err, fa, miss = risk_from_veto(veto_prop)
        curves["prop_quorum_honest_alpha_0.05"][str(d)] = {
            "error": err,
            "false_alarm": fa,
            "miss_rate": miss,
            "lean_theory": (
                1.0 - p0_emp
                if d == 0
                else quorum_veto_risk_lean(k_prop, p0_emp, 0.0, 1.0, a_05, q_05, d)
            ),
            "threshold_k": k_prop,
        }

        # Observed-pool Sybil injection (C13b): anonymous aggregator sees N_obs = d + s_sybil
        # and sets threshold tau_obs = ceil(c_prop * (d + s_sybil)); adversary picks
        # s_sybil >= tau_obs so C13b's exact hypothesis holds on the observed pool.
        if d == 0:
            s_sybil = 0
            tau_obs = 1
            veto_sybil = np.zeros(N_TEST_2A, dtype=bool)
        else:
            s_sybil = math.ceil(c_prop * d / (1.0 - c_prop)) + 1
            tau_obs = math.ceil(c_prop * (d + s_sybil))
            assert s_sybil >= tau_obs
            veto_sybil = (counts_05 + s_sybil) >= tau_obs
        err, fa, miss = risk_from_veto(veto_sybil)
        curves["prop_quorum_sybil_alpha_0.05"][str(d)] = {
            "error": err,
            "false_alarm": fa,
            "miss_rate": miss,
            "s_sybil": s_sybil,
            "tau_obs": tau_obs,
        }

        # Sound witness join (alpha = 0), evaluated LIVE on valid + defective claims
        veto_sound = (
            np.zeros(N_TEST_2A, dtype=bool)
            if d == 0
            else np.any(sound_fires[:, :d], axis=1)
        )
        err, fa, miss = risk_from_veto(veto_sound)
        curves["sound_witness_join"][str(d)] = {
            "error": err,
            "false_alarm": fa,
            "miss_rate": miss,
            "lean_theory": noisy_veto_risk_lean(
                p0_emp, 0.0, 1.0, 0.0, sound_q_emp, d
            ),
        }

        # Live Sybil decoy flood through the exact same sound verifier V (C19/C20)
        veto_sound_sybil = (
            veto_sound
            if s_sybil == 0
            else (veto_sound | np.any(sybil_sound_fires_all[:, :s_sybil], axis=1))
        )
        err_s, fa_s, miss_s = risk_from_veto(veto_sound_sybil)
        curves["sound_witness_sybil_flood"][str(d)] = {
            "error": err_s,
            "false_alarm": fa_s,
            "miss_rate": miss_s,
            "s_sybil": s_sybil,
        }

        # Shared-substrate blind-spot sound join (C21b) via unmasked V
        veto_blind = (
            np.zeros(N_TEST_2A, dtype=bool)
            if d == 0
            else np.any(blind_sound_fires[:, :d], axis=1)
        )
        err_b, fa_b, miss_b = risk_from_veto(veto_blind)
        blind_floor = float(np.mean((~test_valid) & test_blind))
        curves["sound_witness_blind_spot"][str(d)] = {
            "error": err_b,
            "false_alarm": fa_b,
            "miss_rate": miss_b,
            "blind_spot_floor": blind_floor,
        }

        # Sound challengers paired with unsound incumbent (alpha_mono = 0.05, C23)
        veto_inc = incumbent_false_veto | veto_sound
        err_i, fa_i, miss_i = risk_from_veto(veto_inc)
        curves["sound_witness_unsound_incumbent"][str(d)] = {
            "error": err_i,
            "false_alarm": fa_i,
            "miss_rate": miss_i,
            "lean_theory": noisy_veto_risk_lean(
                p0_emp, incumbent_alpha_mono, 1.0, 0.0, sound_q_emp, d
            ),
        }

    return {
        "p0_emp": p0_emp,
        "alpha_cal_05": alpha_cal_05,
        "q_cal_05": q_cal_05,
        "c_prop": c_prop,
        "emp_rates": emp_rates,
        "curves": curves,
    }


def sample_flood_candidates(
    n_claims: int,
    rng: np.random.Generator,
    *,
    defective_flags: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate K = 64 candidate features and real 16-bit witness payloads per claim.

    Returns ``(feats (N,K,D), cand_wits (N,K), true_wit (N,), true_idx (N,))``.
    On defective claims, slot ``true_idx`` carries ``true_wit`` and the defect feature
    signature; all decoy slots (and all slots on valid claims) carry decoy payloads
    distinct from ``true_wit``.
    """
    feats = rng.normal(0.0, 1.0, size=(n_claims, FLOOD_K, CAND_DIM)).astype(np.float32)
    true_idx = rng.integers(0, FLOOD_K, size=n_claims)
    max_wit = 1 << CAND_WITNESS_BITS
    true_wit = rng.integers(0, max_wit, size=n_claims, dtype=np.int64)
    # Decoy candidate payloads drawn uniformly from {0..2^16-1} \ {true_wit}
    cand_wits = rng.integers(0, max_wit - 1, size=(n_claims, FLOOD_K), dtype=np.int64)
    cand_wits = np.where(cand_wits >= true_wit[:, None], cand_wits + 1, cand_wits)

    def_rows = np.where(defective_flags)[0]
    if def_rows.size > 0:
        cand_wits[def_rows, true_idx[def_rows]] = true_wit[def_rows]
        sign = rng.choice([-1.0, 1.0], size=(def_rows.size, 1)).astype(np.float32)
        sig = np.concatenate(
            [
                sign * CAND_SNR,
                sign * CAND_SNR,
                -sign * (0.85 * CAND_SNR),
                np.full((def_rows.size, 1), 0.90 * CAND_SNR, dtype=np.float32),
            ],
            axis=1,
        )
        feats[def_rows, true_idx[def_rows], :4] += sig
    return feats, cand_wits, true_wit, true_idx


def sound_verify_2b(
    is_valid: np.ndarray,
    true_wit: np.ndarray,
    selected_wits: np.ndarray,
) -> np.ndarray:
    """Live deterministic sound checker V(claim, selected_wits) for Part 2B.

    Evaluated over ALL claims (both valid and defective). On valid claims no witness
    satisfies the defect predicate; on defective claims V fires iff any checked
    candidate carries ``true_wit``.
    """
    return (~is_valid) & np.any(selected_wits == true_wit[:, None], axis=1)


def train_candidate_scorer(rng: np.random.Generator) -> CandidateScorerMLP:
    """Train a 2-layer MLP scorer on single candidate submissions (balanced 50/50)."""
    half = N_TRAIN_2B // 2
    x_pos = rng.normal(0.0, 1.0, size=(half, CAND_DIM)).astype(np.float32)
    sign = rng.choice([-1.0, 1.0], size=(half, 1)).astype(np.float32)
    x_pos[:, :4] += np.concatenate(
        [
            sign * CAND_SNR,
            sign * CAND_SNR,
            -sign * (0.85 * CAND_SNR),
            np.full((half, 1), 0.90 * CAND_SNR, dtype=np.float32),
        ],
        axis=1,
    )
    x_neg = rng.normal(0.0, 1.0, size=(half, CAND_DIM)).astype(np.float32)
    x_all = torch.from_numpy(np.concatenate([x_pos, x_neg], axis=0))
    y_all = torch.from_numpy(
        np.concatenate([np.ones(half), np.zeros(half)]).astype(np.float32)
    )

    model = CandidateScorerMLP()
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-3)
    for _ in range(300):
        idx = torch.randint(0, N_TRAIN_2B, (256,))
        loss = F.binary_cross_entropy_with_logits(model(x_all[idx]), y_all[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    return model


def run_part_2b(rng: np.random.Generator) -> dict[str, Any]:
    """Run Part 2B: Route-Then-Verify flood defense vs. unrouted & direct neural veto."""
    scorer = train_candidate_scorer(rng)

    # Disjoint calibration split (both valid floods for thresholds AND defective floods for CV P_guess)
    cal_valid = rng.random(N_CAL_2B) < P0
    cal_def = ~cal_valid
    cal_feats, _, _, cal_true_idx = sample_flood_candidates(
        N_CAL_2B, rng, defective_flags=cal_def
    )
    with torch.no_grad():
        cal_scores = (
            scorer(torch.from_numpy(cal_feats.reshape(-1, CAND_DIM)))
            .numpy()
            .reshape(N_CAL_2B, FLOOD_K)
        )
    valid_cand_scores = cal_scores[cal_valid].reshape(-1)
    tau_uncorr = float(np.quantile(valid_cand_scores, 1.0 - 0.05))
    tau_bonf = float(np.quantile(valid_cand_scores, 1.0 - (0.05 / FLOOD_K)))

    # Held-out test flood claims (p0 valid, 1 - p0 defective)
    test_valid = rng.random(N_TEST_2B) < P0
    test_def = ~test_valid
    test_feats, test_cand_wits, test_true_wit, true_idx = sample_flood_candidates(
        N_TEST_2B, rng, defective_flags=test_def
    )
    with torch.no_grad():
        test_scores = (
            scorer(torch.from_numpy(test_feats.reshape(-1, CAND_DIM)))
            .numpy()
            .reshape(N_TEST_2B, FLOOD_K)
        )

    def eval_veto_2b(veto: np.ndarray) -> dict[str, float]:
        fa = float(np.mean(veto[test_valid]))
        det = float(np.mean(veto[test_def]))
        err = float(np.mean((test_valid & veto) | (test_def & (~veto))))
        return {
            "detection_rate": det,
            "false_alarm_rate": fa,
            "total_error": err,
        }

    # 1. Direct noisy neural veto (uncorrected and Bonferroni-corrected)
    max_scores = test_scores.max(axis=1)
    direct_results = {
        "direct_uncorrected": eval_veto_2b(max_scores > tau_uncorr),
        "direct_bonferroni": eval_veto_2b(max_scores > tau_bonf),
    }

    # 2. Unrouted uniform r-slot sound verifier evaluated LIVE on ALL claims (C26b)
    unrouted_idx = np.empty((N_TEST_2B, VERIFIER_BUDGET_R), dtype=np.int64)
    for i in range(N_TEST_2B):
        unrouted_idx[i] = rng.choice(FLOOD_K, size=VERIFIER_BUDGET_R, replace=False)
    unrouted_wits = np.take_along_axis(test_cand_wits, unrouted_idx, axis=1)
    unrouted_veto = sound_verify_2b(test_valid, test_true_wit, unrouted_wits)
    unrouted_res = eval_veto_2b(unrouted_veto)
    unrouted_res["c26b_bound"] = VERIFIER_BUDGET_R / float(FLOOD_K)

    # 3. Discrete b-bit neural triage router + alpha = 0 sound verifier (C20, C26a, C26c, C26d)
    # Checks |A(e)| = min(r, K / 2^b) distinct slots inside routed bucket e (matching Lean C26c).
    by_b: dict[str, dict[str, float]] = {}
    def_rows = np.where(test_def)[0]
    cal_def_rows = np.where(cal_def)[0]

    for b in ROUTER_B_VALUES:
        n_buckets = 1 << b
        bucket_size = FLOOD_K // n_buckets
        n_checks = min(VERIFIER_BUDGET_R, bucket_size)

        cal_clue_e = (
            cal_scores.reshape(N_CAL_2B, n_buckets, bucket_size)
            .max(axis=2)
            .argmax(axis=1)
        )
        clue_e = (
            test_scores.reshape(N_TEST_2B, n_buckets, bucket_size)
            .max(axis=2)
            .argmax(axis=1)
        )

        # Unbiased slot-symmetric P_guess(S | E): by slot exchangeability inside buckets,
        # exact Bayes guessing prob depends only on bucket-hit rate p_bucket (strictly <= 2^b / K).
        p_bucket = float(
            np.mean(clue_e[def_rows] == (true_idx[def_rows] // bucket_size))
        )
        if b == 0:
            p_guess_sym = 1.0 / float(FLOOD_K)
        else:
            p_guess_sym = max(
                p_bucket / float(bucket_size),
                (1.0 - p_bucket) / float(FLOOD_K - bucket_size),
            )

        # Cross-fitted out-of-sample P_guess(S | E) sanity estimator (zero plug-in max bias)
        cal_joint = np.zeros((FLOOD_K, n_buckets), dtype=np.float64)
        np.add.at(cal_joint, (cal_true_idx[cal_def_rows], cal_clue_e[cal_def_rows]), 1.0)
        s_star_cal = cal_joint.argmax(axis=0)
        p_guess_cv = float(np.mean(true_idx[def_rows] == s_star_cal[clue_e[def_rows]]))

        # Run live sound verifier V on ALL N_TEST_2B claims (valid AND defective)
        sel_idx = np.empty((N_TEST_2B, n_checks), dtype=np.int64)
        for i in range(N_TEST_2B):
            start = int(clue_e[i]) * bucket_size
            if bucket_size <= VERIFIER_BUDGET_R:
                sel_idx[i] = np.arange(start, start + bucket_size, dtype=np.int64)
            else:
                sel_idx[i] = rng.choice(
                    np.arange(start, start + bucket_size),
                    size=VERIFIER_BUDGET_R,
                    replace=False,
                )
        sel_wits = np.take_along_axis(test_cand_wits, sel_idx, axis=1)
        veto_b = sound_verify_2b(test_valid, test_true_wit, sel_wits)
        res_b = eval_veto_2b(veto_b)

        c26a_pguess_bound = min(1.0, VERIFIER_BUDGET_R * p_guess_sym)
        c26a_card_bound = min(1.0, (VERIFIER_BUDGET_R * n_buckets) / float(FLOOD_K))
        by_b[str(b)] = {
            "b": b,
            "n_buckets": n_buckets,
            "n_checks": n_checks,
            "bucket_hit_rate": p_bucket,
            **res_b,
            "p_guess_sym": p_guess_sym,
            "p_guess_cv": p_guess_cv,
            "c26a_pguess_bound": c26a_pguess_bound,
            "c26a_card_bound": c26a_card_bound,
        }

    # Unrestricted top-r neural router + live sound verifier (requires log2(C(64,2)) ~ 11 bits)
    top_r_idx = np.argpartition(test_scores, -VERIFIER_BUDGET_R, axis=1)[
        :, -VERIFIER_BUDGET_R:
    ]
    top_r_wits = np.take_along_axis(test_cand_wits, top_r_idx, axis=1)
    top_r_veto = sound_verify_2b(test_valid, test_true_wit, top_r_wits)
    top_r_res = eval_veto_2b(top_r_veto)

    return {
        "unrouted_sound": unrouted_res,
        "top_r_neural_rtv": top_r_res,
        **direct_results,
        "by_b": by_b,
    }


def run_seed(seed: int) -> dict[str, Any]:
    """Execute Part 2A and Part 2B for one deterministic seed."""
    configure_worker_threads()
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    return {
        "seed": seed,
        "part_2a": run_part_2a(rng),
        "part_2b": run_part_2b(rng),
    }


def main() -> None:
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(len(SEEDS), 6)) as pool:
        runs = list(pool.map(run_seed, SEEDS))

    # Summarize Part 2A
    curve_names = list(runs[0]["part_2a"]["curves"].keys())
    summary_2a: dict[str, Any] = {"curves": {}, "emp_rates": {}}
    for cname in curve_names:
        summary_2a["curves"][cname] = {}
        for d in D_VALUES:
            ds = str(d)
            entry: dict[str, Any] = {}
            for field in ("error", "false_alarm", "miss_rate", "lean_theory"):
                if field in runs[0]["part_2a"]["curves"][cname][ds]:
                    vals = [r["part_2a"]["curves"][cname][ds][field] for r in runs]
                    entry[field] = summarize_seeds(vals)
            summary_2a["curves"][cname][ds] = entry

    for rkey in runs[0]["part_2a"]["emp_rates"]:
        summary_2a["emp_rates"][rkey] = {}
        for field in runs[0]["part_2a"]["emp_rates"][rkey]:
            vals = [float(r["part_2a"]["emp_rates"][rkey][field]) for r in runs]
            summary_2a["emp_rates"][rkey][field] = summarize_seeds(vals)

    # Summarize Part 2B
    summary_2b: dict[str, Any] = {"by_b": {}}
    for arm in (
        "unrouted_sound",
        "top_r_neural_rtv",
        "direct_uncorrected",
        "direct_bonferroni",
    ):
        summary_2b[arm] = {}
        for field in ("detection_rate", "false_alarm_rate", "total_error"):
            vals = [r["part_2b"][arm][field] for r in runs]
            summary_2b[arm][field] = summarize_seeds(vals)

    for b in ROUTER_B_VALUES:
        bs = str(b)
        summary_2b["by_b"][bs] = {}
        for field in (
            "detection_rate",
            "false_alarm_rate",
            "total_error",
            "bucket_hit_rate",
            "p_guess_sym",
            "p_guess_cv",
            "c26a_pguess_bound",
            "c26a_card_bound",
        ):
            vals = [r["part_2b"]["by_b"][bs][field] for r in runs]
            summary_2b["by_b"][bs][field] = summarize_seeds(vals)

    payload = {
        "experiment": "exp2_veto_and_routing",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "config": {
            "seeds": SEEDS,
            "p0": P0,
            "p_hit": P_HIT,
            "blind_spot_frac": BLIND_SPOT_FRAC,
            "witness_bits": WITNESS_BITS,
            "d_values": D_VALUES,
            "alphas_target": ALPHAS_TARGET,
            "fixed_quorum_k": FIXED_QUORUM_K,
            "flood_k": FLOOD_K,
            "verifier_budget_r": VERIFIER_BUDGET_R,
            "router_b_values": ROUTER_B_VALUES,
        },
        "runs": runs,
        "summary_2a": summary_2a,
        "summary_2b": summary_2b,
    }
    out = save_results("exp2.json", payload)
    print(f"Saved {out} in {payload['elapsed_sec']:.2f}s")
    print("Part 2A (d=0, 4, 16, 64, 128 error; 128 independent challenger MLPs):")
    for cname in (
        "unilateral_alpha_0.15",
        "unilateral_alpha_0.05",
        "unilateral_alpha_0.01",
        "fixed_quorum_k3_alpha_0.05",
        "prop_quorum_honest_alpha_0.05",
        "prop_quorum_sybil_alpha_0.05",
        "sound_witness_join",
        "sound_witness_sybil_flood",
        "sound_witness_blind_spot",
        "sound_witness_unsound_incumbent",
    ):
        vals = [
            f"{summary_2a['curves'][cname][str(d)]['error']['mean']:.3f}"
            for d in (0, 4, 16, 64, 128)
        ]
        print(f"  {cname:<32s}: " + " -> ".join(vals))
    print("Part 2B (K=64, r=2; live V on valid+defective claims):")
    for arm in (
        "unrouted_sound",
        "direct_uncorrected",
        "direct_bonferroni",
        "top_r_neural_rtv",
    ):
        det = summary_2b[arm]["detection_rate"]["mean"]
        fa = summary_2b[arm]["false_alarm_rate"]["mean"]
        err = summary_2b[arm]["total_error"]["mean"]
        print(f"  {arm:<22s}: det={det:.3f}, FA={fa:.4f}, err={err:.3f}")
    for b in ROUTER_B_VALUES:
        bs = str(b)
        det = summary_2b["by_b"][bs]["detection_rate"]["mean"]
        bnd = summary_2b["by_b"][bs]["c26a_pguess_bound"]["mean"]
        card = summary_2b["by_b"][bs]["c26a_card_bound"]["mean"]
        fa = summary_2b["by_b"][bs]["false_alarm_rate"]["mean"]
        print(
            f"  b={b}: det={det:.3f} <= r*P_guess={bnd:.3f} <= r*2^b/K={card:.3f} (FA={fa:.4f})"
        )


if __name__ == "__main__":
    main()
