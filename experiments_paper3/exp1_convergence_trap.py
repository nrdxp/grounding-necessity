#!/usr/bin/env -S uv run --python 3.12 --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match --with 'torch>=2.5' --with numpy
"""Experiment 1: Correlated Judge Convergence Trap vs. Decorrelated Substrates.

Empirically tests Paper 3 theorems C4, C5, C6, C7, C8a, C8b, and C10 using
trained 2-layer nonlinear PyTorch MLPs over a skewed-prior (p0 = 0.70) binary
target X with asymmetric substrate errors (eta_1 = 0.12, eta_0 = 0.22):

  1. Single-substrate distinct noisy neural judges (naive CI pooling):
     blows up linearly Omega(m) in held-out cross-entropy above Lean C8a.
  2. Single-substrate cloned neural judges (naive CI pooling, C8b):
     steepest Omega(m) log-loss divergence.
  3. Single-teacher distilled student judges (C5 monoculture):
     identical substrate saturation and Omega(m) naive-pooling divergence.
  4. Single-substrate calibrated correlated-aware meta-aggregator (C4 + C10):
     refines intra-substrate neural jitter from m = 1 -> 4 (C10), then
     flatlines strictly at or above the exact H(X | U_1) floor (C4).
  5. Decorrelated multi-substrate neural judges (independent W_1..W_m):
     exact same naive CI pooling rule drives held-out CE exponentially toward 0.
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
    binary_entropy_nats,
    c8a_lower_bound_lean,
    configure_worker_threads,
    evaluate_calibrated,
    save_results,
    seed_everything,
    summarize_seeds,
)

SEEDS = [101, 202, 303, 404, 505]
M_VALUES = [1, 2, 4, 8, 16, 32]
M_MAX = max(M_VALUES)

P0 = 0.70
ETA1 = 0.12  # P(U = 0 | X = 1)
ETA0 = 0.22  # P(U = 1 | X = 0)
INPUT_DIM = 12
HIDDEN_DIM = 32
MU_SIGNAL = 1.90
SIGMA_SUB = 0.22
SIGMA_JUDGE = 0.54

N_TRAIN_POOL = 2560
N_TRAIN_PER_JUDGE = 768
N_VAL = 4096
N_TEST = 16384
TRAIN_STEPS = 280
BATCH_SIZE = 128


def exact_substrate_info() -> dict[str, float]:
    """Compute exact analytical entropies and mutual information for (X, U)."""
    h_x = binary_entropy_nats(P0)
    p11 = P0 * (1.0 - ETA1)
    p10 = P0 * ETA1
    p01 = (1.0 - P0) * ETA0
    p00 = (1.0 - P0) * (1.0 - ETA0)
    pu1 = p11 + p01
    pu0 = p10 + p00
    h_x_given_u = pu1 * binary_entropy_nats(p11 / pu1) + pu0 * binary_entropy_nats(
        p10 / pu0
    )
    i_x_u = h_x - h_x_given_u
    eta = p10 + p01
    return {
        "p0": P0,
        "eta1": ETA1,
        "eta0": ETA0,
        "eta": eta,
        "h_x_nats": h_x,
        "h_x_given_u_nats": h_x_given_u,
        "i_x_u_nats": i_x_u,
    }


def sample_substrate_features(
    x: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample latent U via asymmetric channel and nonlinear XOR features W from U alone.

    By construction X -> U -> W is an exact Markov chain.
    """
    n = x.shape[0]
    flip_prob = np.where(x == 1, ETA1, ETA0)
    u = x ^ (rng.random(n) < flip_prob).astype(np.int64)
    sign_u = (2.0 * u - 1.0).astype(np.float32)
    quadrant = rng.choice([-1.0, 1.0], size=n).astype(np.float32)
    feats = rng.normal(0.0, 1.0, size=(n, INPUT_DIM)).astype(np.float32)
    feats[:, 0] = quadrant * MU_SIGNAL + rng.normal(0.0, SIGMA_SUB, size=n)
    feats[:, 1] = quadrant * sign_u * MU_SIGNAL + rng.normal(0.0, SIGMA_SUB, size=n)
    feats[:, 2] = -quadrant * sign_u * (0.7 * MU_SIGNAL) + rng.normal(
        0.0, SIGMA_SUB, size=n
    )
    return u, feats


class BatchedJudgeEnsemble(nn.Module):
    """M independent 2-layer GELU MLPs executed in parallel with zero shared weights."""

    def __init__(self, n_models: int, in_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w1 = nn.Parameter(
            torch.randn(n_models, in_dim, hidden_dim) / math.sqrt(in_dim)
        )
        self.b1 = nn.Parameter(torch.zeros(n_models, 1, hidden_dim))
        self.w2 = nn.Parameter(
            torch.randn(n_models, hidden_dim, 1) / math.sqrt(hidden_dim)
        )
        self.b2 = nn.Parameter(torch.zeros(n_models, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run forward pass on input ``(M, B, in_dim)`` -> logits ``(M, B)``."""
        hidden = F.gelu(torch.bmm(x, self.w1) + self.b1)
        out = torch.bmm(hidden, self.w2) + self.b2
        return out.squeeze(-1)


def train_batched_judges(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    *,
    soft_targets: bool = False,
    lr: float = 8e-3,
    steps: int = TRAIN_STEPS,
) -> BatchedJudgeEnsemble:
    """Train M independent MLPs on ``(M, N, D)`` features and ``(M, N)`` targets."""
    n_models, n_samples, in_dim = train_x.shape
    model = BatchedJudgeEnsemble(n_models, in_dim, HIDDEN_DIM)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    for _ in range(steps):
        idx = torch.randint(0, n_samples, (n_models, BATCH_SIZE))
        gather_idx = idx.unsqueeze(-1).expand(-1, -1, in_dim)
        bx = torch.gather(train_x, 1, gather_idx)
        by = torch.gather(train_y, 1, idx)
        logits = model(bx)
        if soft_targets:
            loss = F.binary_cross_entropy_with_logits(logits, by)
        else:
            loss = F.binary_cross_entropy_with_logits(logits, by.float())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    return model


def compute_naive_pool_nll(
    val_votes: np.ndarray,
    val_x: np.ndarray,
    test_votes: np.ndarray,
    test_x: np.ndarray,
) -> tuple[float, float, float, list[float], list[float]]:
    """Evaluate Lean naivePoolKernel using held-out validation marginals (Laplace-smoothed).

    ``val_votes`` and ``test_votes`` have shape ``(m, N)`` with binary entries in {0, 1}.
    Returns ``(test_ce_nats, test_acc, p0_hat, alphas_hat, betas_hat)``.
    """
    m, n_val = val_votes.shape
    n1 = float((val_x == 1).sum())
    n0 = float((val_x == 0).sum())
    p0_hat = (n1 + 1.0) / (n_val + 2.0)

    alphas: list[float] = []
    betas: list[float] = []
    for j in range(m):
        v = val_votes[j]
        # alpha_j = P(Z_j = 0 | X = 1), beta_j = P(Z_j = 1 | X = 0)
        alpha_j = (float(((val_x == 1) & (v == 0)).sum()) + 1.0) / (n1 + 2.0)
        beta_j = (float(((val_x == 0) & (v == 1)).sum()) + 1.0) / (n0 + 2.0)
        alphas.append(alpha_j)
        betas.append(beta_j)

    log_p1 = np.full(test_x.shape[0], math.log(p0_hat), dtype=np.float64)
    log_p0 = np.full(test_x.shape[0], math.log(1.0 - p0_hat), dtype=np.float64)
    for j in range(m):
        v = test_votes[j]
        a_j = alphas[j]
        b_j = betas[j]
        log_p1 += np.where(v == 1, math.log(1.0 - a_j), math.log(a_j))
        log_p0 += np.where(v == 1, math.log(b_j), math.log(1.0 - b_j))

    log_norm = np.logaddexp(log_p1, log_p0)
    log_true = np.where(test_x == 1, log_p1, log_p0)
    ce_nats = float(np.mean(log_norm - log_true))
    pred = (log_p1 >= log_p0).astype(np.int64)
    acc = float(np.mean(pred == test_x))
    return ce_nats, acc, p0_hat, alphas, betas


def compute_exact_test_c8a_audit(
    test_votes: np.ndarray,
    test_x: np.ndarray,
    test_u: np.ndarray,
) -> dict[str, float]:
    """Compute exact finite-distribution C8a lower bound & exact naivePoolKernel CE on test."""
    m, n_test = test_votes.shape
    p0_emp = float(np.mean(test_x == 1))
    eta_emp = float(np.mean(test_x != test_u))
    err_mask = test_x != test_u

    alphas_emp: list[float] = []
    betas_emp: list[float] = []
    eps_max = 0.0
    n1 = float((test_x == 1).sum())
    n0 = float((test_x == 0).sum())
    for j in range(m):
        v = test_votes[j]
        a_j = float(((test_x == 1) & (v == 0)).sum()) / n1
        b_j = float(((test_x == 0) & (v == 1)).sum()) / n0
        if not (0.0 < a_j and 0.0 < b_j and (a_j + b_j) < 1.0):
            raise ValueError(
                f"Lean C8a precondition 0 < alpha_j, 0 < beta_j, alpha_j + beta_j < 1 "
                f"failed on judge {j}: alpha={a_j:.4f}, beta={b_j:.4f}"
            )
        alphas_emp.append(a_j)
        betas_emp.append(b_j)
        disagree_on_err = float(np.mean(err_mask & (v != test_u)))
        eps_j = disagree_on_err / eta_emp if eta_emp > 0.0 else 0.0
        eps_max = max(eps_max, eps_j)

    log_p1 = np.full(n_test, math.log(p0_emp), dtype=np.float64)
    log_p0 = np.full(n_test, math.log(1.0 - p0_emp), dtype=np.float64)
    for j in range(m):
        v = test_votes[j]
        a_j = alphas_emp[j]
        b_j = betas_emp[j]
        log_p1 += np.where(v == 1, math.log(1.0 - a_j), math.log(a_j))
        log_p0 += np.where(v == 1, math.log(b_j), math.log(1.0 - b_j))
    log_norm = np.logaddexp(log_p1, log_p0)
    log_true = np.where(test_x == 1, log_p1, log_p0)
    exact_naive_ce = float(np.mean(log_norm - log_true))
    c8a_lb = c8a_lower_bound_lean(p0_emp, eta_emp, eps_max, alphas_emp, betas_emp)
    return {
        "exact_naive_ce_nats": exact_naive_ce,
        "c8a_lower_bound_nats": c8a_lb,
        "eta_emp": eta_emp,
        "eps_max_emp": eps_max,
    }


def evaluate_calibrated_meta(
    val_features: np.ndarray,
    val_x: np.ndarray,
    test_features: np.ndarray,
    test_x: np.ndarray,
    h_x: float,
) -> dict[str, float]:
    """Fit a nonlinear 2-layer MLP correlated-aware meta-aggregator on ``val_features``.

    Splits ``val_features`` (shape ``(m, N_val)``; hard votes or continuous logits)
    into meta-train (first half) and LBFGS temperature-calibration (second half),
    then evaluates calibrated CE and MI on disjoint ``test_features``.
    """
    half = val_features.shape[1] // 2
    x_tr = torch.tensor(val_features[:, :half].T, dtype=torch.float32)
    y_tr = torch.tensor(val_x[:half], dtype=torch.float32)
    x_cal = torch.tensor(val_features[:, half:].T, dtype=torch.float32)
    y_cal = torch.tensor(val_x[half:], dtype=torch.long)
    x_te = torch.tensor(test_features.T, dtype=torch.float32)
    y_te = torch.tensor(test_x, dtype=torch.long)

    m = val_features.shape[0]
    meta = nn.Sequential(
        nn.Linear(m, 32),
        nn.GELU(),
        nn.Linear(32, 1),
    )
    optimizer = torch.optim.AdamW(meta.parameters(), lr=8e-3, weight_decay=2e-2)
    for _ in range(220):
        idx = torch.randint(0, half, (256,))
        logits = meta(x_tr[idx]).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, y_tr[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    meta.eval()
    with torch.no_grad():
        cal_logits = meta(x_cal).squeeze(-1)
        test_logits = meta(x_te).squeeze(-1)
    metrics = evaluate_calibrated(cal_logits, y_cal, test_logits, y_te, h_target=h_x)
    return {
        "ce_nats": metrics.ce_nats,
        "mi_nats": metrics.mi_nats,
        "accuracy": metrics.accuracy,
        "temperature": metrics.temperature,
    }


def add_judge_noise(
    feats: np.ndarray,
    n_models: int,
    rng: np.random.Generator,
    sigma: float = SIGMA_JUDGE,
) -> torch.Tensor:
    """Broadcast ``(N, D)`` features to ``(M, N, D)`` with independent per-judge probe noise."""
    base = np.broadcast_to(feats[None, :, :], (n_models, feats.shape[0], feats.shape[1]))
    noise = rng.normal(0.0, sigma, size=base.shape).astype(np.float32)
    return torch.from_numpy(base + noise)


def run_seed(seed: int) -> dict[str, Any]:
    """Execute all five arms of Experiment 1 for one deterministic seed."""
    configure_worker_threads()
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    info = exact_substrate_info()
    h_x = info["h_x_nats"]

    # Generate train pool, validation, and test splits for X and shared substrate W_1
    x_pool = (rng.random(N_TRAIN_POOL) < P0).astype(np.int64)
    _, w1_pool = sample_substrate_features(x_pool, rng)

    x_val = (rng.random(N_VAL) < P0).astype(np.int64)
    _, w1_val = sample_substrate_features(x_val, rng)

    x_test = (rng.random(N_TEST) < P0).astype(np.int64)
    u1_test, w1_test = sample_substrate_features(x_test, rng)

    # --- Arm 1 & 4: M distinct noisy neural judges on the SAME substrate W_1 ---
    train_x_same = np.empty((M_MAX, N_TRAIN_PER_JUDGE, INPUT_DIM), dtype=np.float32)
    train_y_same = np.empty((M_MAX, N_TRAIN_PER_JUDGE), dtype=np.int64)
    for j in range(M_MAX):
        sub_idx = rng.choice(N_TRAIN_POOL, size=N_TRAIN_PER_JUDGE, replace=True)
        noise = rng.normal(0.0, SIGMA_JUDGE, size=(N_TRAIN_PER_JUDGE, INPUT_DIM)).astype(
            np.float32
        )
        train_x_same[j] = w1_pool[sub_idx] + noise
        train_y_same[j] = x_pool[sub_idx]

    same_models = train_batched_judges(
        torch.from_numpy(train_x_same), torch.from_numpy(train_y_same)
    )
    with torch.no_grad():
        val_logits_same = same_models(add_judge_noise(w1_val, M_MAX, rng))
        test_logits_same = same_models(add_judge_noise(w1_test, M_MAX, rng))
    val_logits_same_np = val_logits_same.numpy()
    test_logits_same_np = test_logits_same.numpy()
    val_votes_same = (val_logits_same_np >= 0.0).astype(np.int64)
    test_votes_same = (test_logits_same_np >= 0.0).astype(np.int64)

    # --- Arm 2: M exact clones of a single frozen neural judge on W_1 (C8b) ---
    teacher_model = train_batched_judges(
        torch.from_numpy(w1_pool[None, :, :]), torch.from_numpy(x_pool[None, :])
    )
    with torch.no_grad():
        val_logits_teacher = teacher_model(torch.from_numpy(w1_val[None, :, :]))[0]
        test_logits_teacher = teacher_model(torch.from_numpy(w1_test[None, :, :]))[0]
    val_vote_clone = (val_logits_teacher.numpy() >= 0.0).astype(np.int64)
    test_vote_clone = (test_logits_teacher.numpy() >= 0.0).astype(np.int64)
    val_votes_cloned = np.broadcast_to(val_vote_clone[None, :], (M_MAX, N_VAL)).copy()
    test_votes_cloned = np.broadcast_to(
        test_vote_clone[None, :], (M_MAX, N_TEST)
    ).copy()

    # --- Arm 3: M distinct student MLPs distilled from the single frozen teacher (C5) ---
    with torch.no_grad():
        teacher_probs_pool = torch.sigmoid(
            teacher_model(torch.from_numpy(w1_pool[None, :, :]))[0]
        ).numpy()
    train_x_distill = np.empty((M_MAX, N_TRAIN_PER_JUDGE, INPUT_DIM), dtype=np.float32)
    train_y_distill = np.empty((M_MAX, N_TRAIN_PER_JUDGE), dtype=np.float32)
    for j in range(M_MAX):
        sub_idx = rng.choice(N_TRAIN_POOL, size=N_TRAIN_PER_JUDGE, replace=True)
        noise = rng.normal(0.0, SIGMA_JUDGE * 0.5, size=(N_TRAIN_PER_JUDGE, INPUT_DIM)).astype(
            np.float32
        )
        train_x_distill[j] = w1_pool[sub_idx] + noise
        train_y_distill[j] = teacher_probs_pool[sub_idx]
    distill_models = train_batched_judges(
        torch.from_numpy(train_x_distill),
        torch.from_numpy(train_y_distill),
        soft_targets=True,
    )
    with torch.no_grad():
        val_logits_distill = distill_models(
            add_judge_noise(w1_val, M_MAX, rng, sigma=SIGMA_JUDGE * 0.5)
        )
        test_logits_distill = distill_models(
            add_judge_noise(w1_test, M_MAX, rng, sigma=SIGMA_JUDGE * 0.5)
        )
    val_votes_distill = (val_logits_distill.numpy() >= 0.0).astype(np.int64)
    test_votes_distill = (test_logits_distill.numpy() >= 0.0).astype(np.int64)

    # --- Arm 5: M neural judges on DECORRELATED independent substrates W_1..W_M ---
    train_x_indep = np.empty((M_MAX, N_TRAIN_PER_JUDGE, INPUT_DIM), dtype=np.float32)
    train_y_indep = np.empty((M_MAX, N_TRAIN_PER_JUDGE), dtype=np.int64)
    val_x_indep = np.empty((M_MAX, N_VAL, INPUT_DIM), dtype=np.float32)
    test_x_indep = np.empty((M_MAX, N_TEST, INPUT_DIM), dtype=np.float32)
    for j in range(M_MAX):
        xj = (rng.random(N_TRAIN_PER_JUDGE) < P0).astype(np.int64)
        _, wj_tr = sample_substrate_features(xj, rng)
        train_x_indep[j] = wj_tr + rng.normal(
            0.0, SIGMA_JUDGE, size=(N_TRAIN_PER_JUDGE, INPUT_DIM)
        ).astype(np.float32)
        train_y_indep[j] = xj
        _, wj_val = sample_substrate_features(x_val, rng)
        val_x_indep[j] = wj_val + rng.normal(
            0.0, SIGMA_JUDGE, size=(N_VAL, INPUT_DIM)
        ).astype(np.float32)
        _, wj_te = sample_substrate_features(x_test, rng)
        test_x_indep[j] = wj_te + rng.normal(
            0.0, SIGMA_JUDGE, size=(N_TEST, INPUT_DIM)
        ).astype(np.float32)

    indep_models = train_batched_judges(
        torch.from_numpy(train_x_indep), torch.from_numpy(train_y_indep)
    )
    with torch.no_grad():
        val_logits_indep = indep_models(torch.from_numpy(val_x_indep))
        test_logits_indep = indep_models(torch.from_numpy(test_x_indep))
    val_votes_indep = (val_logits_indep.numpy() >= 0.0).astype(np.int64)
    test_votes_indep = (test_logits_indep.numpy() >= 0.0).astype(np.int64)

    # Evaluate across m in M_VALUES
    per_m: dict[str, Any] = {}
    for m in M_VALUES:
        same_ce, same_acc, _, _, _ = compute_naive_pool_nll(
            val_votes_same[:m], x_val, test_votes_same[:m], x_test
        )
        same_c8a = compute_exact_test_c8a_audit(test_votes_same[:m], x_test, u1_test)

        cloned_ce, cloned_acc, _, _, _ = compute_naive_pool_nll(
            val_votes_cloned[:m], x_val, test_votes_cloned[:m], x_test
        )
        cloned_c8a = compute_exact_test_c8a_audit(test_votes_cloned[:m], x_test, u1_test)

        distill_ce, distill_acc, _, _, _ = compute_naive_pool_nll(
            val_votes_distill[:m], x_val, test_votes_distill[:m], x_test
        )
        distill_c8a = compute_exact_test_c8a_audit(
            test_votes_distill[:m], x_test, u1_test
        )
        distill_meta = evaluate_calibrated_meta(
            val_votes_distill[:m], x_val, test_votes_distill[:m], x_test, h_x
        )

        same_meta = evaluate_calibrated_meta(
            val_votes_same[:m], x_val, test_votes_same[:m], x_test, h_x
        )
        same_cont_meta = evaluate_calibrated_meta(
            val_logits_same_np[:m], x_val, test_logits_same_np[:m], x_test, h_x
        )

        indep_ce, indep_acc, _, _, _ = compute_naive_pool_nll(
            val_votes_indep[:m], x_val, test_votes_indep[:m], x_test
        )

        per_m[str(m)] = {
            "same_substrate_naive": {
                "ce_nats": same_ce,
                "accuracy": same_acc,
                **same_c8a,
            },
            "cloned_naive": {
                "ce_nats": cloned_ce,
                "accuracy": cloned_acc,
                **cloned_c8a,
            },
            "distilled_naive": {
                "ce_nats": distill_ce,
                "accuracy": distill_acc,
                **distill_c8a,
            },
            "distilled_calibrated_meta": distill_meta,
            "same_substrate_calibrated_meta": same_meta,
            "same_substrate_continuous_meta": same_cont_meta,
            "decorrelated_naive": {
                "ce_nats": indep_ce,
                "mi_nats": h_x - indep_ce,
                "accuracy": indep_acc,
            },
        }

    return {"seed": seed, "by_m": per_m}


def main() -> None:
    t0 = time.perf_counter()
    info = exact_substrate_info()
    with ProcessPoolExecutor(max_workers=min(len(SEEDS), 6)) as pool:
        runs = list(pool.map(run_seed, SEEDS))

    arms = [
        ("same_substrate_naive", "ce_nats"),
        ("same_substrate_naive", "c8a_lower_bound_nats"),
        ("same_substrate_naive", "accuracy"),
        ("cloned_naive", "ce_nats"),
        ("cloned_naive", "c8a_lower_bound_nats"),
        ("distilled_naive", "ce_nats"),
        ("distilled_naive", "c8a_lower_bound_nats"),
        ("distilled_calibrated_meta", "ce_nats"),
        ("distilled_calibrated_meta", "mi_nats"),
        ("same_substrate_calibrated_meta", "ce_nats"),
        ("same_substrate_calibrated_meta", "mi_nats"),
        ("same_substrate_calibrated_meta", "accuracy"),
        ("same_substrate_continuous_meta", "ce_nats"),
        ("same_substrate_continuous_meta", "mi_nats"),
        ("same_substrate_continuous_meta", "accuracy"),
        ("decorrelated_naive", "ce_nats"),
        ("decorrelated_naive", "mi_nats"),
        ("decorrelated_naive", "accuracy"),
    ]
    summary: dict[str, Any] = {}
    for arm, metric in arms:
        summary.setdefault(arm, {})[metric] = {}
        for m in M_VALUES:
            vals = [r["by_m"][str(m)][arm][metric] for r in runs]
            summary[arm][metric][str(m)] = summarize_seeds(vals)

    payload = {
        "experiment": "exp1_convergence_trap",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "config": {
            "seeds": SEEDS,
            "m_values": M_VALUES,
            "input_dim": INPUT_DIM,
            "hidden_dim": HIDDEN_DIM,
            "mu_signal": MU_SIGNAL,
            "sigma_sub": SIGMA_SUB,
            "sigma_judge": SIGMA_JUDGE,
            "n_train_per_judge": N_TRAIN_PER_JUDGE,
            "n_val": N_VAL,
            "n_test": N_TEST,
            **info,
        },
        "runs": runs,
        "summary": summary,
    }
    out = save_results("exp1.json", payload)
    print(f"Saved {out} in {payload['elapsed_sec']:.2f}s")
    print(
        f"Exact H(X)={info['h_x_nats']:.4f}, H(X|U)={info['h_x_given_u_nats']:.4f}, "
        f"I(X;U)={info['i_x_u_nats']:.4f}"
    )
    for m in M_VALUES:
        ms = str(m)
        s_naive = summary["same_substrate_naive"]["ce_nats"][ms]["mean"]
        s_lb = summary["same_substrate_naive"]["c8a_lower_bound_nats"][ms]["mean"]
        s_cl = summary["cloned_naive"]["ce_nats"][ms]["mean"]
        s_meta = summary["same_substrate_calibrated_meta"]["ce_nats"][ms]["mean"]
        s_dec = summary["decorrelated_naive"]["ce_nats"][ms]["mean"]
        print(
            f"  m={m:>2d}: same_naive={s_naive:.3f} (C8a_LB={s_lb:.3f}) | "
            f"cloned={s_cl:.3f} | same_meta={s_meta:.3f} | decorr={s_dec:.4f}"
        )


if __name__ == "__main__":
    main()
