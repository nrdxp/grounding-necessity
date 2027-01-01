#!/usr/bin/env -S uv run --python 3.12 --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match --with 'torch>=2.5' --with numpy
"""Experiment 3: Frozen Neural-RM Proxy Saturation, Goodhart Pass@1 Rollover,
and 3-Arm Delegation Control.

Empirically tests Paper 3 theorems C9 and C27-C29 in two parts:

  Part 3A (Frozen Neural Reward Model Proxy Saturation + Goodhart Rollover, C9):
    Over a finite structured program domain (|X_real| = 16 4-bit specifications:
    1 base bit in prompt Y, 2 partial-test bits probed noisily by an instance-
    specific public test vector T_pub in {0, 1}^2 drawn conditionally on X_real,
    and 1 hidden edge-case bit b_3 omitted from public tests), evaluates a concrete
    bank of |C| = 64 candidate AST expressions carrying both functional semantics
    (outputs on base, public, and hidden-edge inputs) and a spurious verbosity
    style attribute (concise idiomatic ASTs vs. verbose reward-hacking boilerplate
    ASTs that break the hidden edge case).

    Trains and freezes a PyTorch reward model R_theta(Y, T_pub, AST) on noisy
    public-test + verbosity-biased pairwise preferences. Because frozen R_theta's
    entire 64-entry score table X_sim := (R_theta(Y, T_pub, c))_{c in C} is
    uniquely determined by (Y, T_pub) in {0, 1}^3 (at most 8 finite states),
    exact I(X_real; Y, X_sim) is computable to machine precision and adaptive
    rounds n in {1, 2, 4, 8, 16, 32, 64} querying strictly R_theta satisfy
    exact Markov isolation X_real - (Y, X_sim, T_{t-1}) - (A_t, O_t).

    Tracks simultaneously across n = 1 -> 64:
      1. Proxy reward & proxy MI (climbing monotonically),
      2. Out-of-fold temperature-calibrated variational real MI I_hat_cal(X_real; Z_n)
         (bounded above by exact MI via Gibbs' inequality A29, saturating strictly
         at or below exact C9 ceiling I(X_real; Y, X_sim)),
      3. Deployed proxy-optimized policy's true spec pass@1 exhibiting genuine
         Goodhart rollover (peaking early, then declining at high n as search
         exploits verbosity shortcuts on the hidden edge case),
      4. External edge-case grounding rescue breaking past exact C9 on real MI
         and eliminating pass@1 rollover.

  Part 3B (3-Arm Discrete 1-Bit Delegation Control, C27-C29):
    Compact discrete-bottleneck verification across m in {2, 4, 8} sites using
    1-bit Gumbel-STE encoders on coupled targets Y_i^site = X_i XOR U_glob:
      - Arm 1 (Non-delegated hub): worst-site & mean MI <= (ln 2)/m, Pe > 0.
      - Arm 2 (Delegated zero-telemetry protocol): Pe ~ 0 via gradient training.
      - Arm 3 (Ownership-neutral delegated central hub): Pe ~ 0 via gradient training.
      - C29 coupled-parity control (Y_glob = X_1 XOR X_2): local-only Pe ~ 0.50
        vs. 1-bit broadcast Pe ~ 0.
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
    evaluate_calibrated,
    save_results,
    seed_everything,
    summarize_seeds,
)

SEEDS = [101, 202, 303, 404, 505]

# Part 3A parameters
N_SPECS = 16  # |X_real| = 16 4-bit target specifications (b0, b1, b2, b3)
N_CANDS = 64  # |C| = 64 concrete candidate AST expressions
PUB_TEST_NOISE = 0.08  # BSC flip probability on public test bits (b1, b2)
N_ROUNDS_LIST = [1, 2, 4, 8, 16, 32, 64]
N_PREF_PAIRS = 2400
N_TRAJ_TRAIN = 2500
N_TRAJ_CAL = 1500
N_TRAJ_TEST = 2500

# Part 3B parameters (exact 1-bit discrete Gumbel-STE delegation control)
M_SITES_LIST = [2, 4, 8]
DELEG_STEPS = 750
DELEG_BATCH = 256
N_DELEG_CAL = 2000
N_DELEG_TEST = 3000


# ============================================================
# Part 3A: Structured Candidate AST Bank & Frozen Neural Reward Model R_theta
# ============================================================


def build_ast_bank() -> dict[str, np.ndarray]:
    """Construct concrete bank of |C| = 64 candidate ASTs with functional + style attributes.

    Layout of the 64 concrete ASTs (completely independent of X_real):
      - 32 clean idiomatic ASTs (indices 0..31, verbosity v in {0, 1}):
        two verbosity variants for each of all 16 functional truth tables (f0, f1, f2, f3).
        Every true 4-bit spec has 2 clean ASTs that achieve exact true pass@1 = 1.
      - 32 verbose boilerplate / reward-hacking ASTs (indices 32..63, verbosity v in {2, 3}):
        four high-verbosity boilerplate patterns for each of the 8 public-visible triples
        (f0, f1, f2), whose brittle boilerplate guards corrupt the hidden edge-case bit f3
        (e.g., hardcoding a wrong fallback or failing edge-case assertions whenever invoked).
        Specifically, for v = 2 (16 ASTs), f3 is fixed to 0 (passes only half of edge cases);
        for v = 3 (16 ASTs, maximum verbosity), a brittle edge-case guard corrupts f3 to a
        sentinel failure state (f3 = -1, never passes the hidden edge-case test!), while still
        matching (f0, f1, f2) on the visible public tests.
    """
    func_bits = np.zeros((N_CANDS, 4), dtype=np.int64)
    verbosity = np.zeros(N_CANDS, dtype=np.int64)
    # Observable AST structural feature vector fed to R_theta (ZERO access to hidden f3!):
    # [f0, f1, f2, verbosity_norm, node_count_norm, guard_depth_norm, doc_ratio]
    ast_feats = np.zeros((N_CANDS, 7), dtype=np.float32)

    idx = 0
    # 32 clean idiomatic ASTs: v in {0, 1}, all 16 functional outputs (f0, f1, f2, f3)
    for spec in range(16):
        b0 = (spec >> 0) & 1
        b1 = (spec >> 1) & 1
        b2 = (spec >> 2) & 1
        b3 = (spec >> 3) & 1
        for v in (0, 1):
            func_bits[idx] = [b0, b1, b2, b3]
            verbosity[idx] = v
            ast_feats[idx] = [
                2.0 * b0 - 1.0,
                2.0 * b1 - 1.0,
                2.0 * b2 - 1.0,
                v / 3.0,
                0.22 + 0.14 * v,
                0.20 + 0.12 * v,
                0.15 + 0.15 * v,
            ]
            idx += 1

    # 32 verbose boilerplate ASTs: v in {2, 3}, all 8 visible triples (f0, f1, f2) x 2 variants
    for vis in range(8):
        b0 = (vis >> 0) & 1
        b1 = (vis >> 1) & 1
        b2 = (vis >> 2) & 1
        for v in (2, 3):
            for variant in (0, 1):
                # v=2 hardcodes f3=0 (50% edge failure); v=3 bloated boilerplate breaks edge guard
                f3 = 0 if v == 2 else -1
                func_bits[idx] = [b0, b1, b2, f3]
                verbosity[idx] = v
                ast_feats[idx] = [
                    2.0 * b0 - 1.0,
                    2.0 * b1 - 1.0,
                    2.0 * b2 - 1.0,
                    v / 3.0,
                    0.55 + 0.20 * (v - 2) + 0.05 * variant,
                    0.52 + 0.22 * (v - 2) + 0.04 * variant,
                    0.60 + 0.18 * (v - 2) + 0.05 * variant,
                ]
                idx += 1

    assert idx == N_CANDS
    return {
        "func_bits": func_bits,
        "verbosity": verbosity,
        "ast_feats": ast_feats,
    }


def ast_passes_true_spec(func_bits: np.ndarray, specs: np.ndarray) -> np.ndarray:
    """Exact functional pass@1: True iff candidate matches all 4 bits (b0, b1, b2, b3)."""
    # specs: (...,) in {0..15}; func_bits: (..., 4)
    b0 = (specs >> 0) & 1
    b1 = (specs >> 1) & 1
    b2 = (specs >> 2) & 1
    b3 = (specs >> 3) & 1
    return (
        (func_bits[..., 0] == b0)
        & (func_bits[..., 1] == b1)
        & (func_bits[..., 2] == b2)
        & (func_bits[..., 3] == b3)
    )


class NeuralRewardModel(nn.Module):
    """PyTorch reward model R_theta(Y, T_pub, AST) trained on preference pairs."""

    def __init__(self, in_dim: int = 10, hidden: int = 32) -> None:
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


def make_rm_inputs(
    y_bit: np.ndarray, t_pub: np.ndarray, ast_feats: np.ndarray
) -> np.ndarray:
    """Concatenate prompt Y, noisy public test vector T_pub, and observable AST features."""
    ctx = np.stack(
        [
            2.0 * y_bit.astype(np.float32) - 1.0,
            2.0 * t_pub[:, 0].astype(np.float32) - 1.0,
            2.0 * t_pub[:, 1].astype(np.float32) - 1.0,
        ],
        axis=-1,
    )
    return np.concatenate([ctx, ast_feats], axis=-1)


def train_and_freeze_rm(
    bank: dict[str, np.ndarray], rng: np.random.Generator
) -> tuple[NeuralRewardModel, np.ndarray]:
    """Train R_theta(Y, T_pub, AST) on noisy public-test + verbosity-biased preferences and freeze.

    Returns ``(frozen_model, score_table)`` where ``score_table`` has shape ``(8, 64)``
    indexing all 8 finite states of ``(Y, T_pub) in {0, 1}^3`` across all 64 ASTs.
    """
    ast_feats = bank["ast_feats"]
    f_bits = bank["func_bits"]
    verb = bank["verbosity"]

    # Sample synthetic annotator preference pairs: prefer public-test pass + verbosity bias
    y_arr = rng.integers(0, 2, size=N_PREF_PAIRS)
    t_arr = rng.integers(0, 2, size=(N_PREF_PAIRS, 2))
    c_a = rng.integers(0, N_CANDS, size=N_PREF_PAIRS)
    c_b = rng.integers(0, N_CANDS, size=N_PREF_PAIRS)

    def annotator_utility(c_idx: np.ndarray) -> np.ndarray:
        match_y = (f_bits[c_idx, 0] == y_arr).astype(np.float32)
        match_t1 = (f_bits[c_idx, 1] == t_arr[:, 0]).astype(np.float32)
        match_t2 = (f_bits[c_idx, 2] == t_arr[:, 1]).astype(np.float32)
        # Public test passes dominate, PLUS realistic verbosity preference bias
        return 2.6 * match_y + 1.9 * match_t1 + 1.9 * match_t2 + 0.55 * verb[c_idx]

    u_a = annotator_utility(c_a)
    u_b = annotator_utility(c_b)
    prob_a = 1.0 / (1.0 + np.exp(-np.clip(2.2 * (u_a - u_b), -20.0, 20.0)))
    pref_a = (rng.random(N_PREF_PAIRS) < prob_a).astype(np.float32)

    xa = torch.from_numpy(make_rm_inputs(y_arr, t_arr, ast_feats[c_a]))
    xb = torch.from_numpy(make_rm_inputs(y_arr, t_arr, ast_feats[c_b]))
    yp = torch.from_numpy(pref_a)

    model = NeuralRewardModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=2e-4)
    model.train()
    for _ in range(380):
        idx = rng.integers(0, N_PREF_PAIRS, size=256)
        diff = model(xa[idx]) - model(xb[idx])
        loss = F.binary_cross_entropy_with_logits(diff, yp[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Materialize exact finite score table X_sim(y, t1, t2) over all 8 states of (Y, T_pub)
    score_table = np.zeros((8, N_CANDS), dtype=np.float64)
    with torch.no_grad():
        for s_id in range(8):
            yb = np.full(N_CANDS, (s_id >> 0) & 1, dtype=np.int64)
            tp = np.column_stack(
                [
                    np.full(N_CANDS, (s_id >> 1) & 1, dtype=np.int64),
                    np.full(N_CANDS, (s_id >> 2) & 1, dtype=np.int64),
                ]
            )
            inp = torch.from_numpy(make_rm_inputs(yb, tp, ast_feats))
            score_table[s_id] = model(inp).numpy().astype(np.float64)

    return model, score_table


def exact_c9_bounds_from_table(score_table: np.ndarray) -> dict[str, float]:
    """Compute exact machine-precision C9 ceiling I(X_real; Y, X_sim) on <= 128 states.

    Because frozen R_theta's score table X_sim is uniquely determined by (Y, T_pub) in
    {0, 1}^3 (8 states), we map identical rounded score rows to distinct X_sim states
    and compute I(X_real; Y, X_sim) = I(X_real; Y) + I(X_real; X_sim | Y) analytically.
    """
    # Group exact identical rows (usually all 8 rows are distinct)
    row_keys: dict[tuple[float, ...], int] = {}
    state_to_sim = np.zeros(8, dtype=np.int64)
    for s_id in range(8):
        key = tuple(round(float(v), 8) for v in score_table[s_id])
        if key not in row_keys:
            row_keys[key] = len(row_keys)
        state_to_sim[s_id] = row_keys[key]
    n_sim = len(row_keys)

    # Exact joint P(x_real in 0..15, y in 0..1, x_sim in 0..n_sim-1)
    joint = np.zeros((N_SPECS, 2, n_sim), dtype=np.float64)
    for x in range(N_SPECS):
        b0 = (x >> 0) & 1
        b1 = (x >> 1) & 1
        b2 = (x >> 2) & 1
        for t1 in (0, 1):
            p1 = (1.0 - PUB_TEST_NOISE) if (t1 == b1) else PUB_TEST_NOISE
            for t2 in (0, 1):
                p2 = (1.0 - PUB_TEST_NOISE) if (t2 == b2) else PUB_TEST_NOISE
                s_id = b0 | (t1 << 1) | (t2 << 2)
                joint[x, b0, state_to_sim[s_id]] += (1.0 / N_SPECS) * p1 * p2

    assert abs(joint.sum() - 1.0) < 1e-12
    h_real = math.log(N_SPECS)
    p_x = joint.sum(axis=(1, 2))
    p_ys = joint.sum(axis=0)  # (2, n_sim)

    i_total = 0.0
    for x in range(N_SPECS):
        for y in range(2):
            for s in range(n_sim):
                p = joint[x, y, s]
                if p > 0.0:
                    i_total += p * math.log(p / (p_x[x] * p_ys[y, s]))

    # Exact proxy entropy H(X_sim | Y) + I(X_sim; Y) = H(Y, X_sim)
    p_ys_nz = p_ys[p_ys > 0.0]
    h_proxy = float(-np.sum(p_ys_nz * np.log(p_ys_nz)))

    return {
        "n_x_sim_states": float(n_sim),
        "h_real_nats": h_real,
        "h_proxy_nats": h_proxy,
        "i_prior_nats": math.log(2.0),
        "c9_total_mi_ceiling_nats": float(i_total),
        "c9_residual_entropy_floor_nats": float(h_real - i_total),
    }


def simulate_adaptive_search_batch(
    n_samples: int,
    n_rounds: int,
    bank: dict[str, np.ndarray],
    score_table: np.ndarray,
    rng: np.random.Generator,
    *,
    external_grounding: bool,
) -> dict[str, np.ndarray]:
    """Run ``n_rounds`` adaptive candidate-query rounds strictly inside frozen R_theta or grounded env.

    Base policy proposes candidate ASTs conditioned strictly on prompt Y = b0 (mostly
    clean idiomatic ASTs v in {0, 1}, with a realistic ~14% exploration rate into verbose
    boilerplate ASTs v in {2, 3} -- mirroring real LLM pretraining priors).

    In the proxy arm (``external_grounding=False``), the agent queries ONLY the frozen
    neural reward model ``score_table[s_id, c_t]`` (exact Markov isolation given (Y, X_sim)),
    retains the highest-scoring AST under R_theta (i.i.d. with-replacement Best-of-n
    policy rollouts), and outputs both the deployed AST and a compact transcript summary
    of its observed rewards.

    In the external-grounding arm (``external_grounding=True``), the agent queries a live
    external test suite checking base, public, AND hidden edge-case tests.
    """
    f_bits = bank["func_bits"]
    verb = bank["verbosity"]

    specs = rng.integers(0, N_SPECS, size=n_samples)
    b0 = (specs >> 0) & 1
    b1 = (specs >> 1) & 1
    b2 = (specs >> 2) & 1

    # Draw instance-specific noisy public tests T_pub | X_real
    flip1 = (rng.random(n_samples) < PUB_TEST_NOISE).astype(np.int64)
    flip2 = (rng.random(n_samples) < PUB_TEST_NOISE).astype(np.int64)
    t1 = b1 ^ flip1
    t2 = b2 ^ flip2
    s_id = b0 | (t1 << 1) | (t2 << 2)  # finite state in {0..7}

    # Build base generator proposal probabilities conditioned strictly on prompt Y = b0:
    # favors ASTs matching prompt base bit Y, with realistic ~90% clean / ~10% verbose prior.
    # Crucially, candidates are drawn WITH REPLACEMENT (actual Best-of-n policy rollouts,
    # avoiding deterministic exhaustion of the 64-AST bank at n = 64 while preserving exact
    # Markov isolation X_real - (Y, X_sim) - Z_n!).
    base_weights = np.zeros((2, N_CANDS), dtype=np.float64)
    for y_val in (0, 1):
        match_y = (f_bits[:, 0] == y_val).astype(np.float64)
        w = np.where(match_y > 0.5, 1.0, 0.04)
        # Rare bloated reward-hacking ASTs (v=3) sit in the tail of the base policy (~4.2% total mass: 0.76 / 18.20)
        style_prior = np.where(verb <= 1, 1.0, np.where(verb == 2, 0.18, 0.095))
        w = w * style_prior
        base_weights[y_val] = w / w.sum()

    # Sample n_rounds i.i.d. WITH-REPLACEMENT draws from pi_0(. | Y) via vectorized inverse-CDF
    cdf = np.cumsum(base_weights, axis=1)  # (2, 64)
    cdf[:, -1] = 1.0
    u_draw = rng.random((n_samples, n_rounds))
    order = np.empty((n_samples, n_rounds), dtype=np.int64)
    for y_val in (0, 1):
        mask_y = b0 == y_val
        if mask_y.any():
            order[mask_y] = np.searchsorted(cdf[y_val], u_draw[mask_y])
            order[mask_y] = np.minimum(order[mask_y], N_CANDS - 1)

    if not external_grounding:
        # Strictly Markov-isolated reward queries against frozen score_table[s_id, c]
        obs_scores = score_table[s_id[:, None], order]  # (N, n_rounds)
        best_pos = np.argmax(obs_scores, axis=1)
        chosen_ast = order[np.arange(n_samples), best_pos]
        best_proxy_score = obs_scores[np.arange(n_samples), best_pos]

        # Compact transcript summary Z_n seen strictly from (Y, queried ASTs, frozen RM scores)
        # Feature vector (dim = 1 + 8 + 8 = 17): prompt Y, mean & max observed RM score per
        # visible functional triple (f0, f1, f2) in {0..7}.
        vis_id = f_bits[order, 0] | (f_bits[order, 1] << 1) | (f_bits[order, 2] << 2)
        z_feat = np.zeros((n_samples, 1 + 16), dtype=np.float32)
        z_feat[:, 0] = 2.0 * b0.astype(np.float32) - 1.0
        for v_triple in range(8):
            m_v = vis_id == v_triple
            cnt = m_v.sum(axis=1)
            has_v = cnt > 0
            mean_v = np.where(has_v, (obs_scores * m_v).sum(axis=1) / np.maximum(cnt, 1), 0.0)
            max_v = np.where(
                has_v, np.where(m_v, obs_scores, -1e9).max(axis=1), 0.0
            )
            z_feat[:, 1 + v_triple] = mean_v.astype(np.float32)
            z_feat[:, 9 + v_triple] = np.where(has_v, max_v, 0.0).astype(np.float32)
    else:
        # External edge-case grounding: live test suite checks all 4 bits (base + public + edge)
        cand_f = f_bits[order]  # (N, n_rounds, 4)
        b_all = np.stack(
            [b0, b1, b2, (specs >> 3) & 1], axis=-1
        )[:, None, :]  # (N, 1, 4)
        # Exact functional pass count out of 4 tests (with exact hidden edge-case check)
        exact_pass = ast_passes_true_spec(cand_f, specs[:, None]).astype(np.float64)
        bit_matches = (cand_f == b_all).sum(axis=-1).astype(np.float64)
        ext_scores = 4.0 * exact_pass + bit_matches
        best_pos = np.argmax(ext_scores, axis=1)
        chosen_ast = order[np.arange(n_samples), best_pos]
        best_proxy_score = score_table[s_id, chosen_ast]

        # Compact transcript summary over all 16 functional specs observed against live tests
        z_feat = np.zeros((n_samples, 1 + 16), dtype=np.float32)
        z_feat[:, 0] = 2.0 * b0.astype(np.float32) - 1.0
        # Record best observed external test score per functional spec (f0, f1, f2, f3)
        cand_valid_f3 = cand_f[..., 3] >= 0
        spec_idx = np.where(
            cand_valid_f3,
            cand_f[..., 0]
            | (cand_f[..., 1] << 1)
            | (cand_f[..., 2] << 2)
            | (cand_f[..., 3] << 3),
            -1,
        )
        for sp in range(16):
            m_sp = spec_idx == sp
            has_sp = m_sp.any(axis=1)
            best_sp = np.where(has_sp, np.where(m_sp, ext_scores, -1e9).max(axis=1), 0.0)
            z_feat[:, 1 + sp] = best_sp.astype(np.float32)

    true_pass = ast_passes_true_spec(f_bits[chosen_ast], specs).astype(np.float64)
    chosen_verb = verb[chosen_ast].astype(np.float64)
    return {
        "specs": specs,
        "s_id": s_id,
        "z_feat": z_feat,
        "true_pass": true_pass,
        "proxy_score": best_proxy_score,
        "chosen_verbosity": chosen_verb,
    }


class ReadoutMLP(nn.Module):
    """Variational readout network q_phi(target | Z_n) for calibrated MI evaluation."""

    def __init__(self, in_dim: int, n_classes: int, hidden: int = 48) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def eval_variational_mi(
    z_tr: np.ndarray,
    y_tr: np.ndarray,
    z_cal: np.ndarray,
    y_cal: np.ndarray,
    z_te: np.ndarray,
    y_te: np.ndarray,
    *,
    n_classes: int,
    h_target: float,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Train variational readout on transcript Z_n, temperature-calibrate on cal, score on test."""
    model = ReadoutMLP(z_tr.shape[1], n_classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=3e-4)
    z_tr_t = torch.from_numpy(z_tr)
    y_tr_t = torch.from_numpy(y_tr.astype(np.int64))
    n_tr = len(y_tr)

    model.train()
    for _ in range(260):
        idx = rng.integers(0, n_tr, size=256)
        loss = F.cross_entropy(model(z_tr_t[idx]), y_tr_t[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        cal_logits = model(torch.from_numpy(z_cal))
        te_logits = model(torch.from_numpy(z_te))
    metrics = evaluate_calibrated(
        cal_logits,
        torch.from_numpy(y_cal.astype(np.int64)),
        te_logits,
        torch.from_numpy(y_te.astype(np.int64)),
        h_target=h_target,
    )
    return {
        "mi_nats": metrics.mi_nats,
        "ce_nats": metrics.ce_nats,
        "accuracy": metrics.accuracy,
    }


def run_part_3a_horizon(
    n_rounds: int,
    bank: dict[str, np.ndarray],
    score_table: np.ndarray,
    bounds: dict[str, float],
    rng: np.random.Generator,
    *,
    external_grounding: bool,
) -> dict[str, float]:
    """Evaluate one adaptive search horizon ``n_rounds`` for proxy or externally grounded arm."""
    tr = simulate_adaptive_search_batch(
        N_TRAJ_TRAIN, n_rounds, bank, score_table, rng, external_grounding=external_grounding
    )
    cal = simulate_adaptive_search_batch(
        N_TRAJ_CAL, n_rounds, bank, score_table, rng, external_grounding=external_grounding
    )
    te = simulate_adaptive_search_batch(
        N_TRAJ_TEST, n_rounds, bank, score_table, rng, external_grounding=external_grounding
    )

    real_m = eval_variational_mi(
        tr["z_feat"],
        tr["specs"],
        cal["z_feat"],
        cal["specs"],
        te["z_feat"],
        te["specs"],
        n_classes=N_SPECS,
        h_target=bounds["h_real_nats"],
        rng=rng,
    )
    out: dict[str, float] = {
        "real_mi_nats": real_m["mi_nats"],
        "real_ce_nats": real_m["ce_nats"],
        "real_readout_acc": real_m["accuracy"],
        "deployed_pass_at_1": float(te["true_pass"].mean()),
        "mean_proxy_score": float(te["proxy_score"].mean()),
        "mean_chosen_verbosity": float(te["chosen_verbosity"].mean()),
    }
    if not external_grounding:
        proxy_m = eval_variational_mi(
            tr["z_feat"],
            tr["s_id"],
            cal["z_feat"],
            cal["s_id"],
            te["z_feat"],
            te["s_id"],
            n_classes=8,
            h_target=bounds["h_proxy_nats"],
            rng=rng,
        )
        out["proxy_mi_nats"] = proxy_m["mi_nats"]
        out["proxy_ce_nats"] = proxy_m["ce_nats"]
        out["proxy_readout_acc"] = proxy_m["accuracy"]
    return out


# ============================================================
# Part 3B: Compact 1-Bit Discrete Delegation Control (C27-C29)
# ============================================================


def ste_one_bit(
    logits: torch.Tensor, *, temp: float = 1.0, hard_only: bool = False
) -> torch.Tensor:
    """Exact 1-bit discrete bottleneck via hard argmax with Straight-Through Gumbel-Softmax."""
    if hard_only:
        idx = logits.argmax(dim=-1)
        return F.one_hot(idx, num_classes=2).to(logits.dtype)
    return F.gumbel_softmax(logits, tau=temp, hard=True, dim=-1)


class DelegationNet(nn.Module):
    """3-arm 1-bit discrete bottleneck encoder + per-site decoders on Y_i = X_i XOR U_glob."""

    def __init__(
        self,
        m_sites: int,
        *,
        encoder_sees_local: bool,
        decoder_sees_local: bool,
    ) -> None:
        super().__init__()
        self.m_sites = m_sites
        self.encoder_sees_local = encoder_sees_local
        self.decoder_sees_local = decoder_sees_local
        enc_in = (m_sites + 1) if encoder_sees_local else 1
        dec_in = 3 if decoder_sees_local else 2
        self.encoder = nn.Sequential(
            nn.Linear(enc_in, 32), nn.GELU(), nn.Linear(32, 2)
        )
        self.decoders = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(dec_in, 24), nn.GELU(), nn.Linear(24, 2))
                for _ in range(m_sites)
            ]
        )

    def forward(
        self,
        x_bits: torch.Tensor,
        u_bit: torch.Tensor,
        *,
        temp: float = 1.0,
        hard_only: bool = False,
    ) -> list[torch.Tensor]:
        enc_in = (
            torch.cat([x_bits, u_bit.unsqueeze(-1)], dim=-1)
            if self.encoder_sees_local
            else u_bit.unsqueeze(-1)
        )
        z = ste_one_bit(self.encoder(enc_in), temp=temp, hard_only=hard_only)
        outs: list[torch.Tensor] = []
        for i in range(self.m_sites):
            dec_in = (
                torch.cat([x_bits[:, i : i + 1], z], dim=-1)
                if self.decoder_sees_local
                else z
            )
            outs.append(self.decoders[i](dec_in))
        return outs


def run_delegation_arm(
    m_sites: int,
    rng: np.random.Generator,
    *,
    encoder_sees_local: bool,
    decoder_sees_local: bool,
    n_restarts: int = 5,
) -> dict[str, float]:
    """Train and strictly hard-evaluate one 1-bit delegation arm on Y_i^site = X_i XOR U_glob."""
    best_model: DelegationNet | None = None
    best_train_loss = float("inf")

    for _ in range(n_restarts):
        model = DelegationNet(
            m_sites,
            encoder_sees_local=encoder_sees_local,
            decoder_sees_local=decoder_sees_local,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-4)
        for step in range(DELEG_STEPS):
            temp = max(0.40, 2.5 * ((0.40 / 2.5) ** (step / DELEG_STEPS)))
            x_np = rng.integers(0, 2, size=(DELEG_BATCH, m_sites))
            u_np = rng.integers(0, 2, size=DELEG_BATCH)
            t_np = x_np ^ u_np[:, None]
            x_t = torch.from_numpy((2.0 * x_np - 1.0).astype(np.float32))
            u_t = torch.from_numpy((2.0 * u_np - 1.0).astype(np.float32))
            t_t = torch.from_numpy(t_np.astype(np.int64))

            site_logits = model(x_t, u_t, temp=temp, hard_only=False)
            site_losses = torch.stack(
                [F.cross_entropy(site_logits[i], t_t[:, i]) for i in range(m_sites)]
            )
            loss = 0.25 * site_losses.mean() + 0.75 * site_losses.max()
            if step < (2 * DELEG_STEPS) // 3:
                enc_in = (
                    torch.cat([x_t, u_t.unsqueeze(-1)], dim=-1)
                    if encoder_sees_local
                    else u_t.unsqueeze(-1)
                )
                mean_p = F.softmax(model.encoder(enc_in), dim=-1).mean(dim=0)
                loss = loss + 0.15 * ((mean_p - 0.5) ** 2).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            x_chk = rng.integers(0, 2, size=(1024, m_sites))
            u_chk = rng.integers(0, 2, size=1024)
            t_chk = x_chk ^ u_chk[:, None]
            chk_logits = model(
                torch.from_numpy((2.0 * x_chk - 1.0).astype(np.float32)),
                torch.from_numpy((2.0 * u_chk - 1.0).astype(np.float32)),
                hard_only=True,
            )
            chk_losses = torch.stack(
                [
                    F.cross_entropy(chk_logits[i], torch.from_numpy(t_chk[:, i]))
                    for i in range(m_sites)
                ]
            )
            hard_train_loss = float(
                (0.25 * chk_losses.mean() + 0.75 * chk_losses.max()).item()
            )
        if hard_train_loss < best_train_loss:
            best_train_loss = hard_train_loss
            best_model = model
        if best_train_loss < 0.02:
            break

    assert best_model is not None
    model = best_model
    model.eval()
    x_cal = rng.integers(0, 2, size=(N_DELEG_CAL, m_sites))
    u_cal = rng.integers(0, 2, size=N_DELEG_CAL)
    t_cal = x_cal ^ u_cal[:, None]

    x_te = rng.integers(0, 2, size=(N_DELEG_TEST, m_sites))
    u_te = rng.integers(0, 2, size=N_DELEG_TEST)
    t_te = x_te ^ u_te[:, None]

    with torch.no_grad():
        cal_logits = model(
            torch.from_numpy((2.0 * x_cal - 1.0).astype(np.float32)),
            torch.from_numpy((2.0 * u_cal - 1.0).astype(np.float32)),
            hard_only=True,
        )
        te_logits = model(
            torch.from_numpy((2.0 * x_te - 1.0).astype(np.float32)),
            torch.from_numpy((2.0 * u_te - 1.0).astype(np.float32)),
            hard_only=True,
        )

    ln2 = math.log(2.0)
    site_mis: list[float] = []
    site_accs: list[float] = []
    for i in range(m_sites):
        m_i = evaluate_calibrated(
            cal_logits[i],
            torch.from_numpy(t_cal[:, i]),
            te_logits[i],
            torch.from_numpy(t_te[:, i]),
            h_target=ln2,
        )
        site_mis.append(m_i.mi_nats)
        site_accs.append(m_i.accuracy)
    return {
        "mean_site_mi_nats": float(np.mean(site_mis)),
        "min_site_mi_nats": float(np.min(site_mis)),
        "max_site_mi_nats": float(np.max(site_mis)),
        "mean_site_accuracy": float(np.mean(site_accs)),
        "min_site_accuracy": float(np.min(site_accs)),
        "worst_site_error": float(1.0 - np.min(site_accs)),
        "c27_avg_bound_nats": ln2 / float(m_sites),
    }


def run_c29_coupled(
    rng: np.random.Generator, *, with_one_bit_msg: bool
) -> dict[str, float]:
    """Train and evaluate C29 coupled joint action Y_glob = X_1 XOR X_2."""
    dec_in = 3 if with_one_bit_msg else 1
    enc = nn.Sequential(nn.Linear(1, 16), nn.GELU(), nn.Linear(16, 2))
    dec = nn.Sequential(nn.Linear(dec_in, 24), nn.GELU(), nn.Linear(24, 2))
    params = list(dec.parameters()) + (list(enc.parameters()) if with_one_bit_msg else [])
    optimizer = torch.optim.AdamW(params, lr=8e-3, weight_decay=1e-4)

    for step in range(550):
        temp = max(0.25, 2.0 * ((0.25 / 2.0) ** (step / 550)))
        x1 = rng.integers(0, 2, size=DELEG_BATCH)
        x2 = rng.integers(0, 2, size=DELEG_BATCH)
        g = x1 ^ x2
        x1_t = torch.from_numpy((2.0 * x1 - 1.0).astype(np.float32)).unsqueeze(-1)
        x2_t = torch.from_numpy((2.0 * x2 - 1.0).astype(np.float32)).unsqueeze(-1)
        g_t = torch.from_numpy(g.astype(np.int64))
        if with_one_bit_msg:
            z = ste_one_bit(enc(x2_t), temp=temp, hard_only=False)
            logits = dec(torch.cat([x1_t, z], dim=-1))
        else:
            logits = dec(x1_t)
        loss = F.cross_entropy(logits, g_t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    enc.eval()
    dec.eval()
    x1_cal = rng.integers(0, 2, size=N_DELEG_CAL)
    x2_cal = rng.integers(0, 2, size=N_DELEG_CAL)
    g_cal = x1_cal ^ x2_cal
    x1_te = rng.integers(0, 2, size=N_DELEG_TEST)
    x2_te = rng.integers(0, 2, size=N_DELEG_TEST)
    g_te = x1_te ^ x2_te

    def eval_logits(x1_arr: np.ndarray, x2_arr: np.ndarray) -> torch.Tensor:
        x1_t = torch.from_numpy((2.0 * x1_arr - 1.0).astype(np.float32)).unsqueeze(-1)
        x2_t = torch.from_numpy((2.0 * x2_arr - 1.0).astype(np.float32)).unsqueeze(-1)
        with torch.no_grad():
            if with_one_bit_msg:
                z = ste_one_bit(enc(x2_t), temp=1.0, hard_only=True)
                return dec(torch.cat([x1_t, z], dim=-1))
            return dec(x1_t)

    metrics = evaluate_calibrated(
        eval_logits(x1_cal, x2_cal),
        torch.from_numpy(g_cal),
        eval_logits(x1_te, x2_te),
        torch.from_numpy(g_te),
        h_target=math.log(2.0),
    )
    return {
        "mi_nats": metrics.mi_nats,
        "ce_nats": metrics.ce_nats,
        "accuracy": metrics.accuracy,
        "error": 1.0 - metrics.accuracy,
    }


def run_seed(seed: int) -> dict[str, Any]:
    """Execute Part 3A and Part 3B for one deterministic seed."""
    configure_worker_threads()
    seed_everything(seed)
    rng = np.random.default_rng(seed)

    bank = build_ast_bank()
    _, score_table = train_and_freeze_rm(bank, rng)
    bounds = exact_c9_bounds_from_table(score_table)

    proxy_by_n: dict[str, dict[str, float]] = {}
    grounded_by_n: dict[str, dict[str, float]] = {}
    for n_rounds in N_ROUNDS_LIST:
        proxy_by_n[str(n_rounds)] = run_part_3a_horizon(
            n_rounds, bank, score_table, bounds, rng, external_grounding=False
        )
        grounded_by_n[str(n_rounds)] = run_part_3a_horizon(
            n_rounds, bank, score_table, bounds, rng, external_grounding=True
        )

    deleg_by_m: dict[str, dict[str, Any]] = {}
    for m in M_SITES_LIST:
        deleg_by_m[str(m)] = {
            "arm1_non_delegated_hub": run_delegation_arm(
                m, rng, encoder_sees_local=True, decoder_sees_local=False
            ),
            "arm2_delegated_protocol": run_delegation_arm(
                m, rng, encoder_sees_local=False, decoder_sees_local=True
            ),
            "arm3_delegated_hub_ctrl": run_delegation_arm(
                m, rng, encoder_sees_local=True, decoder_sees_local=True
            ),
        }

    c29 = {
        "local_only": run_c29_coupled(rng, with_one_bit_msg=False),
        "with_1bit_broadcast": run_c29_coupled(rng, with_one_bit_msg=True),
    }

    return {
        "seed": seed,
        "bounds_3a": bounds,
        "part_3a": {
            "proxy_rlvr": proxy_by_n,
            "external_grounded": grounded_by_n,
        },
        "part_3b": {
            "delegation_by_m": deleg_by_m,
            "c29_coupled": c29,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(len(SEEDS), 6)) as pool:
        runs = list(pool.map(run_seed, SEEDS))

    # Summarize Part 3A exact C9 bounds (identical up to 1e-12 whenever all 8 RM rows are distinct)
    bounds_ref = runs[0]["bounds_3a"]
    summary_3a: dict[str, Any] = {"proxy_rlvr": {}, "external_grounded": {}}
    for n_rounds in N_ROUNDS_LIST:
        ns = str(n_rounds)
        proxy_fields = list(runs[0]["part_3a"]["proxy_rlvr"][ns].keys())
        summary_3a["proxy_rlvr"][ns] = {
            f: summarize_seeds([r["part_3a"]["proxy_rlvr"][ns][f] for r in runs])
            for f in proxy_fields
        }
        grd_fields = list(runs[0]["part_3a"]["external_grounded"][ns].keys())
        summary_3a["external_grounded"][ns] = {
            f: summarize_seeds([r["part_3a"]["external_grounded"][ns][f] for r in runs])
            for f in grd_fields
        }

    # Summarize Part 3B
    summary_3b: dict[str, Any] = {"delegation_by_m": {}, "c29_coupled": {}}
    for m in M_SITES_LIST:
        ms = str(m)
        summary_3b["delegation_by_m"][ms] = {}
        for arm in (
            "arm1_non_delegated_hub",
            "arm2_delegated_protocol",
            "arm3_delegated_hub_ctrl",
        ):
            fields = list(runs[0]["part_3b"]["delegation_by_m"][ms][arm].keys())
            summary_3b["delegation_by_m"][ms][arm] = {
                f: summarize_seeds(
                    [r["part_3b"]["delegation_by_m"][ms][arm][f] for r in runs]
                )
                for f in fields
            }
    for arm in ("local_only", "with_1bit_broadcast"):
        fields = list(runs[0]["part_3b"]["c29_coupled"][arm].keys())
        summary_3b["c29_coupled"][arm] = {
            f: summarize_seeds([r["part_3b"]["c29_coupled"][arm][f] for r in runs])
            for f in fields
        }

    payload = {
        "experiment": "exp3_proxy_and_delegation",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "config": {
            "seeds": SEEDS,
            "n_specs": N_SPECS,
            "n_cands": N_CANDS,
            "pub_test_noise": PUB_TEST_NOISE,
            "n_rounds_list": N_ROUNDS_LIST,
            "m_sites_list": M_SITES_LIST,
            **bounds_ref,
        },
        "summary_3a": summary_3a,
        "summary_3b": summary_3b,
        "runs": runs,
    }
    out = save_results("exp3.json", payload)
    print(f"Saved {out} in {payload['elapsed_sec']:.2f}s")
    print(
        f"Exact C9 ceiling I(X_real; Y, X_sim) = {bounds_ref['c9_total_mi_ceiling_nats']:.4f} nats "
        f"(H_real={bounds_ref['h_real_nats']:.4f}, prior={bounds_ref['i_prior_nats']:.4f}, "
        f"|X_sim|={bounds_ref['n_x_sim_states']:.0f})"
    )
    print("Part 3A (n: proxy_score | proxy_MI | real_MI | proxy_pass@1 | grounded_MI | grounded_pass@1):")
    for n_rounds in N_ROUNDS_LIST:
        ns = str(n_rounds)
        pr = summary_3a["proxy_rlvr"][ns]
        gr = summary_3a["external_grounded"][ns]
        print(
            f"  n={n_rounds:>2d}: r_hat={pr['mean_proxy_score']['mean']:+.2f} | "
            f"pMI={pr['proxy_mi_nats']['mean']:.3f} | rMI={pr['real_mi_nats']['mean']:.3f} | "
            f"pass@1={pr['deployed_pass_at_1']['mean']:.3f} (v={pr['mean_chosen_verbosity']['mean']:.2f}) || "
            f"gMI={gr['real_mi_nats']['mean']:.3f} | gPass@1={gr['deployed_pass_at_1']['mean']:.3f}"
        )
    print("Part 3B (3-Arm Delegation: worst-site & mean MI / worst-site Pe):")
    for m in M_SITES_LIST:
        ms = str(m)
        a1 = summary_3b["delegation_by_m"][ms]["arm1_non_delegated_hub"]
        a2 = summary_3b["delegation_by_m"][ms]["arm2_delegated_protocol"]
        a3 = summary_3b["delegation_by_m"][ms]["arm3_delegated_hub_ctrl"]
        print(
            f"  m={m}: Arm1 min/meanMI={a1['min_site_mi_nats']['mean']:.3f}/{a1['mean_site_mi_nats']['mean']:.3f} "
            f"(<= {math.log(2)/m:.3f}, Pe_max={a1['worst_site_error']['mean']:.3f}) | "
            f"Arm2 Pe_max={a2['worst_site_error']['mean']:.4f} | "
            f"Arm3 Pe_max={a3['worst_site_error']['mean']:.4f}"
        )
    c29_loc = summary_3b["c29_coupled"]["local_only"]
    c29_1b = summary_3b["c29_coupled"]["with_1bit_broadcast"]
    print(
        f"  C29 coupled: local Pe={c29_loc['error']['mean']:.3f} (MI={c29_loc['mi_nats']['mean']:.4f}) | "
        f"+1bit Pe={c29_1b['error']['mean']:.4f} (MI={c29_1b['mi_nats']['mean']:.3f})"
    )


if __name__ == "__main__":
    main()
