#!/usr/bin/env -S uv run --python 3.12 --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match --with 'torch>=2.5' --with numpy --with scikit-learn
"""Experiment 1: Correlated-Substrate Convergence Trap and Shared-Lake Wall.

Empirically tests Paper 3 theorems C4-C8b and C10 on the bundled offline
``scikit-learn`` handwritten ``digits`` corpus (1,797 real 8x8 images, binary
odd-vs.-even target X in {0, 1}, zero synthetic test-time label noise) across
four distinct neural architecture families (ConvNet, PatchAttention, ResMLP,
GatedGLU) plus single-teacher distilled students (C5):

  Arm A (Frozen Discrete Perception Bottleneck U_1, m in {1, 2, 4, 8, 16}):
    Fits an 8-state k-means codebook U_1(I_img) in {0..7} strictly on the
    top-half 4x8 patch of the training split, defining the binary bottleneck
    event W := 1[P_train(X = 1 | U_1) >= 0.5] for exact C8a verification.
    Trains m judges across the 4 architecture families on the quantized
    centroid patch Q_1(I_img) (exact Markov chain X - U_1 - Z) and compares:
      - Naive-CI pooling with out-of-fold Laplace-smoothed marginals
        (diverges Omega(m) above exact Lean C8a lower bound),
      - Single-teacher distilled students (C5; naive-CI diverges, calibrated
        meta-aggregation stays beneath I(X; U_1)),
      - Standard linear probability averaging and majority voting (stable,
        still flatlining at the C4 wall H(X | U_1)),
      - Temperature-calibrated nonlinear meta-aggregation (closes single-draw
        C10 headroom from m=1 -> 16, then saturates at/above H(X | U_1)),
      - Complementary-view ensemble seeing both top and bottom quantized
        patches (U_1, U_2), breaking strictly below H(X | U_1) and above
        I(X; U_1).

  Arm B (Unbottlenecked Full-Image Shared-Lake Control, Matched Data Budgets):
    Trains the same 4 heterogeneous architectures on full uncorrupted 8x8
    images under three matched-budget protocols:
      1. Shared lake: all 4 models train on the same 8-digit subset {0..7}
         (720 images/model, 720 unique union images; {8, 9} blind spot).
      2. Decorrelated matched per-model: each architecture omits a distinct
         odd/even digit pair ({8,9}, {6,7}, {4,5}, {2,3}), 720 images/model
         (900 unique union images).
      3. Decorrelated matched union: same 4 distinct omitted pairs drawn from
         a fixed 720-image union pool (576 images/model, exact 720 union).
    Measures exact m=4 verdict-only TC(Z | X) (16 cells), naive-CI cross-entropy,
    linear-average / majority error overall and on held-out {8, 9} blind-spot
    digits.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
import time
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedShuffleSplit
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
M_VALUES = [1, 2, 4, 8, 16]
M_MAX = max(M_VALUES)
N_CLUSTERS = 8
DECODE_TEMP = 0.25
ARCH_NAMES = ("ConvNet", "PatchAttention", "ResMLP", "GatedGLU")


class ConvNetJudge(nn.Module):
    """Compact 2D convolutional judge operating on (1, H, W) image patches."""

    def __init__(self, height: int, width: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 14, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(14, 20, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.head = nn.Linear(20 * 4, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x).flatten(1)
        return self.head(h).squeeze(-1)


class PatchAttentionJudge(nn.Module):
    """2x2 patch self-attention judge operating on (1, H, W) image patches."""

    def __init__(self, height: int, width: int, dim: int = 16) -> None:
        super().__init__()
        n_patches = (height // 2) * (width // 2)
        self.patch_proj = nn.Linear(4, dim)
        self.pos = nn.Parameter(torch.randn(1, n_patches, dim) * 0.05)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        self.head = nn.Linear(dim, 1)
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, _, h, w = x.shape
        patches = x.unfold(2, 2, 2).unfold(3, 2, 2).contiguous().view(bsz, -1, 4)
        tokens = self.patch_proj(patches) + self.pos
        normed = self.norm1(tokens)
        q, k, v = self.qkv(normed).chunk(3, dim=-1)
        scale = 1.0 / math.sqrt(self.dim)
        attn = F.softmax(torch.bmm(q, k.transpose(1, 2)) * scale, dim=-1)
        tokens = tokens + self.proj(torch.bmm(attn, v))
        tokens = tokens + self.ffn(self.norm2(tokens))
        return self.head(tokens.mean(dim=1)).squeeze(-1)


class ResMLPJudge(nn.Module):
    """Residual MLP judge operating on flattened (1, H, W) image patches."""

    def __init__(self, height: int, width: int, dim: int = 32) -> None:
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(height * width, dim), nn.GELU())
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.head = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x.flatten(1))
        h = h + self.block(h)
        return self.head(h).squeeze(-1)


class GatedGLUJudge(nn.Module):
    """Gated Linear Unit (GLU) judge operating on flattened (1, H, W) patches."""

    def __init__(self, height: int, width: int, dim: int = 32) -> None:
        super().__init__()
        self.fc1 = nn.Linear(height * width, dim * 2)
        self.norm = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim * 2)
        self.head = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.fc1(x.flatten(1)).chunk(2, dim=-1)
        h = self.norm(a * torch.sigmoid(b))
        c, d = self.fc2(h).chunk(2, dim=-1)
        return self.head(c * torch.sigmoid(d)).squeeze(-1)


def build_arch(arch_name: str, height: int, width: int) -> nn.Module:
    """Instantiate one of the four heterogeneous neural architecture families."""
    match arch_name:
        case "ConvNet":
            return ConvNetJudge(height, width)
        case "PatchAttention":
            return PatchAttentionJudge(height, width)
        case "ResMLP":
            return ResMLPJudge(height, width)
        case "GatedGLU":
            return GatedGLUJudge(height, width)
        case _:
            raise ValueError(f"Unknown architecture family: {arch_name}")


class MetaAggregatorMLP(nn.Module):
    """Regularized 2-layer nonlinear meta-aggregator over m binary judge verdicts."""

    def __init__(self, m: int) -> None:
        super().__init__()
        hidden = max(12, min(24, m + 8))
        self.net = nn.Sequential(
            nn.Linear(m, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, z_signed: torch.Tensor) -> torch.Tensor:
        return self.net(z_signed).squeeze(-1)


def train_binary_judge(
    arch_name: str,
    x_img: np.ndarray,
    y_bin: np.ndarray,
    rng: np.random.Generator,
    *,
    steps: int = 160,
    batch_size: int = 128,
    lr: float = 6e-3,
    soft_targets: np.ndarray | None = None,
    input_noise_std: float = 0.0,
) -> nn.Module:
    """Train one neural judge on real images or quantized centroid patches."""
    _, height, width = x_img.shape
    model = build_arch(arch_name, height, width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    n = x_img.shape[0]
    x_t = torch.from_numpy(x_img[:, None, :, :].astype(np.float32))
    target_arr = soft_targets if soft_targets is not None else y_bin.astype(np.float32)
    y_t = torch.from_numpy(target_arr.astype(np.float32))

    model.train()
    for _ in range(steps):
        idx = rng.integers(0, n, size=batch_size)
        xb = x_t[idx]
        if input_noise_std > 0.0:
            xb = xb + torch.randn_like(xb) * input_noise_std
        yb = y_t[idx]
        logits = model(xb)
        loss = F.binary_cross_entropy_with_logits(logits, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    return model


def predict_logits(model: nn.Module, x_img: np.ndarray) -> np.ndarray:
    """Run deterministic forward evaluation returning shape ``(N,)`` logits."""
    with torch.no_grad():
        x_t = torch.from_numpy(x_img[:, None, :, :].astype(np.float32))
        return model(x_t).numpy().astype(np.float64)


def sigmoid_np(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(logits, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def sample_verdicts(
    logits: np.ndarray, rng: np.random.Generator, *, decode_temp: float = DECODE_TEMP
) -> np.ndarray:
    """Stochastically decode binary verdicts Z_j in {0, 1} from neural logits."""
    probs = sigmoid_np(logits / decode_temp)
    return (rng.random(size=probs.shape) < probs).astype(np.int64)


def compute_naive_ci_eval(
    z_cal: np.ndarray,
    x_cal: np.ndarray,
    z_test: np.ndarray,
    x_test: np.ndarray,
    w_test: np.ndarray,
) -> dict[str, float]:
    """Evaluate naive-CI pooling (out-of-fold Laplace marginals) + exact Lean C8a bound."""
    m = z_test.shape[1]
    # Out-of-fold Laplace-smoothed marginals from calibration split (guarantees support)
    p0_cal = float((x_cal.sum() + 1.0) / (len(x_cal) + 2.0))
    log_prior_cal = math.log(p0_cal / (1.0 - p0_cal))

    cal_pos = x_cal == 1
    cal_neg = x_cal == 0
    n_pos_cal = float(cal_pos.sum())
    n_neg_cal = float(cal_neg.sum())

    alphas_cal: list[float] = []
    betas_cal: list[float] = []
    log_odds_cal = np.full(len(x_test), log_prior_cal, dtype=np.float64)
    for j in range(m):
        alpha_j = float(((z_cal[cal_pos, j] == 0).sum() + 1.0) / (n_pos_cal + 2.0))
        beta_j = float(((z_cal[cal_neg, j] == 1).sum() + 1.0) / (n_neg_cal + 2.0))
        alphas_cal.append(alpha_j)
        betas_cal.append(beta_j)
        llr1 = math.log((1.0 - alpha_j) / beta_j)
        llr0 = math.log(alpha_j / (1.0 - beta_j))
        log_odds_cal += np.where(z_test[:, j] == 1, llr1, llr0)

    ce_cal = float(
        np.mean(
            np.logaddexp(0.0, log_odds_cal) - x_test.astype(np.float64) * log_odds_cal
        )
    )
    acc_cal = float(np.mean((log_odds_cal >= 0.0).astype(np.int64) == x_test))

    # Exact empirical finite-distribution C8a check on test law (smooth only if a cell is 0)
    p0_te = float(x_test.mean())
    log_prior_te = math.log(p0_te / (1.0 - p0_te))
    te_pos = x_test == 1
    te_neg = x_test == 0
    alphas_te: list[float] = []
    betas_te: list[float] = []
    log_odds_te = np.full(len(x_test), log_prior_te, dtype=np.float64)
    for j in range(m):
        a_raw = float((z_test[te_pos, j] == 0).mean())
        b_raw = float((z_test[te_neg, j] == 1).mean())
        a_j = min(max(a_raw, 1e-6), 1.0 - 1e-6)
        b_j = min(max(b_raw, 1e-6), 1.0 - 1e-6)
        alphas_te.append(a_j)
        betas_te.append(b_j)
        llr1 = math.log((1.0 - a_j) / b_j)
        llr0 = math.log(a_j / (1.0 - b_j))
        log_odds_te += np.where(z_test[:, j] == 1, llr1, llr0)

    exact_naive_ce = float(
        np.mean(
            np.logaddexp(0.0, log_odds_te) - x_test.astype(np.float64) * log_odds_te
        )
    )
    err_mask = x_test != w_test
    eta = float(err_mask.mean())
    if err_mask.any():
        eps = float(max((z_test[err_mask, j] != w_test[err_mask]).mean() for j in range(m)))
    else:
        eps = 0.0
    c8a_lb = (
        c8a_lower_bound_lean(p0_te, eta, eps, alphas_te, betas_te)
        if all(a + b < 1.0 for a, b in zip(alphas_te, betas_te, strict=True))
        else float("nan")
    )

    return {
        "ce_nats": ce_cal,
        "accuracy": acc_cal,
        "exact_naive_ce_nats": exact_naive_ce,
        "c8a_lower_bound_nats": c8a_lb,
        "eta": eta,
        "eps": eps,
        "mean_alpha": float(np.mean(alphas_cal)),
        "mean_beta": float(np.mean(betas_cal)),
    }


def eval_meta_aggregator(
    z_tr: np.ndarray,
    x_tr: np.ndarray,
    z_cal: np.ndarray,
    x_cal: np.ndarray,
    z_te: np.ndarray,
    x_te: np.ndarray,
    *,
    h_x: float,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Train nonlinear meta-aggregator on binary verdicts Z_{1:m} and temperature-calibrate."""
    m = z_tr.shape[1]
    model = MetaAggregatorMLP(m)
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=2.5e-2)
    z_tr_t = torch.from_numpy((2.0 * z_tr - 1.0).astype(np.float32))
    x_tr_t = torch.from_numpy(x_tr.astype(np.float32))
    n_tr = z_tr.shape[0]

    model.train()
    for _ in range(180):
        idx = rng.integers(0, n_tr, size=min(128, n_tr))
        logits = model(z_tr_t[idx])
        loss = F.binary_cross_entropy_with_logits(logits, x_tr_t[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        cal_logits = model(torch.from_numpy((2.0 * z_cal - 1.0).astype(np.float32)))
        te_logits = model(torch.from_numpy((2.0 * z_te - 1.0).astype(np.float32)))
    metrics = evaluate_calibrated(
        cal_logits,
        torch.from_numpy(x_cal),
        te_logits,
        torch.from_numpy(x_te),
        h_target=h_x,
    )
    return {
        "mi_nats": metrics.mi_nats,
        "ce_nats": metrics.ce_nats,
        "accuracy": metrics.accuracy,
    }


def eval_linear_prob_avg(
    probs_cal: np.ndarray,
    x_cal: np.ndarray,
    probs_te: np.ndarray,
    x_te: np.ndarray,
    *,
    h_x: float,
) -> dict[str, float]:
    """Evaluate standard linear probability averaging (raw & temperature-calibrated)."""
    p_cal = np.clip(probs_cal.mean(axis=1), 1e-6, 1.0 - 1e-6)
    p_te = np.clip(probs_te.mean(axis=1), 1e-6, 1.0 - 1e-6)
    raw_ce = float(
        -np.mean(x_te * np.log(p_te) + (1.0 - x_te) * np.log(1.0 - p_te))
    )
    raw_acc = float(np.mean((p_te >= 0.5).astype(np.int64) == x_te))
    cal_logits = torch.from_numpy(np.log(p_cal / (1.0 - p_cal)))
    te_logits = torch.from_numpy(np.log(p_te / (1.0 - p_te)))
    cal_metrics = evaluate_calibrated(
        cal_logits,
        torch.from_numpy(x_cal),
        te_logits,
        torch.from_numpy(x_te),
        h_target=h_x,
    )
    return {
        "raw_ce_nats": raw_ce,
        "raw_mi_nats": h_x - raw_ce,
        "ce_nats": cal_metrics.ce_nats,
        "mi_nats": cal_metrics.mi_nats,
        "accuracy": raw_acc,
    }


def eval_majority_vote(
    z_cal: np.ndarray,
    x_cal: np.ndarray,
    z_te: np.ndarray,
    x_te: np.ndarray,
    *,
    h_x: float,
) -> dict[str, float]:
    """Evaluate majority voting over binary verdicts Z_{1:m} with calibrated log-loss."""
    maj_cal = (z_cal.mean(axis=1) >= 0.5).astype(np.int64)
    maj_te = (z_te.mean(axis=1) >= 0.5).astype(np.int64)
    # Estimate calibrated posterior P(X = 1 | maj = b) on calibration split
    probs_te = np.empty(len(x_te), dtype=np.float64)
    for b in (0, 1):
        mask_c = maj_cal == b
        p_b = float((x_cal[mask_c].sum() + 1.0) / (mask_c.sum() + 2.0))
        probs_te[maj_te == b] = p_b
    ce_nats = float(
        -np.mean(x_te * np.log(probs_te) + (1.0 - x_te) * np.log(1.0 - probs_te))
    )
    acc = float(np.mean(maj_te == x_te))
    return {
        "ce_nats": ce_nats,
        "mi_nats": h_x - ce_nats,
        "accuracy": acc,
    }


def exact_discrete_mi(x: np.ndarray, u: np.ndarray, n_states: int) -> tuple[float, float, float]:
    """Compute exact plug-in H(X), H(X | U), and I(X; U) on a finite alphabet."""
    p1 = float(x.mean())
    h_x = binary_entropy_nats(p1)
    h_x_given_u = 0.0
    n = float(len(x))
    for state in range(n_states):
        mask = u == state
        cnt = int(mask.sum())
        if cnt > 0:
            p_state = cnt / n
            p_x_u = float(x[mask].mean())
            h_x_given_u += p_state * binary_entropy_nats(p_x_u)
    return h_x, h_x_given_u, h_x - h_x_given_u


def exact_verdict_tc_given_x(z: np.ndarray, x: np.ndarray) -> float:
    """Compute exact verdict-only TC(Z | X) over 2^m binary cells (m = 4 -> 16 cells)."""
    n, m = z.shape
    tc = 0.0
    for x_val in (0, 1):
        mask = x == x_val
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        p_x = cnt / float(n)
        z_sub = z[mask]
        sum_h_j = sum(binary_entropy_nats(float(z_sub[:, j].mean())) for j in range(m))
        codes = np.zeros(cnt, dtype=np.int64)
        for j in range(m):
            codes = (codes << 1) | z_sub[:, j]
        counts = np.bincount(codes, minlength=1 << m)
        probs = counts[counts > 0] / float(cnt)
        h_joint = float(-np.sum(probs * np.log(probs)))
        tc += p_x * (sum_h_j - h_joint)
    return float(tc)


def run_arm_a(
    imgs: np.ndarray,
    digits_y: np.ndarray,
    x_bin: np.ndarray,
    seed: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Arm A: Frozen 8-state top-half codebook U_1 vs. complementary (U_1, U_2)."""
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.35, random_state=seed)
    tr_cal_idx, te_idx = next(sss1.split(imgs, digits_y))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed + 17)
    tr_rel, cal_rel = next(sss2.split(imgs[tr_cal_idx], digits_y[tr_cal_idx]))
    tr_idx = tr_cal_idx[tr_rel]
    cal_idx = tr_cal_idx[cal_rel]

    # Fit frozen 8-state k-means perception codebooks strictly on training split
    top_tr = imgs[tr_idx, :4, :].reshape(-1, 32)
    top_cal = imgs[cal_idx, :4, :].reshape(-1, 32)
    top_te = imgs[te_idx, :4, :].reshape(-1, 32)
    km_top = KMeans(n_clusters=N_CLUSTERS, n_init=20, random_state=seed).fit(top_tr)
    u1_tr = km_top.predict(top_tr)
    u1_cal = km_top.predict(top_cal)
    u1_te = km_top.predict(top_te)
    c1 = km_top.cluster_centers_.reshape(N_CLUSTERS, 4, 8).astype(np.float32)

    q1_tr, q1_cal, q1_te = c1[u1_tr], c1[u1_cal], c1[u1_te]

    bot_tr = imgs[tr_idx, 4:, :].reshape(-1, 32)
    bot_cal = imgs[cal_idx, 4:, :].reshape(-1, 32)
    bot_te = imgs[te_idx, 4:, :].reshape(-1, 32)
    km_bot = KMeans(n_clusters=N_CLUSTERS, n_init=20, random_state=seed + 31).fit(bot_tr)
    u2_tr = km_bot.predict(bot_tr)
    u2_cal = km_bot.predict(bot_cal)
    u2_te = km_bot.predict(bot_te)
    c2 = km_bot.cluster_centers_.reshape(N_CLUSTERS, 4, 8).astype(np.float32)

    q2_tr, q2_cal, q2_te = c2[u2_tr], c2[u2_cal], c2[u2_te]

    x_tr, x_cal, x_te = x_bin[tr_idx], x_bin[cal_idx], x_bin[te_idx]

    # Binary latent bottleneck event W := 1[P_train(X = 1 | U_1) >= 0.5]
    w_map = np.zeros(N_CLUSTERS, dtype=np.int64)
    for c in range(N_CLUSTERS):
        mask = u1_tr == c
        w_map[c] = int(x_tr[mask].mean() >= 0.5) if mask.any() else 0
    w_te = w_map[u1_te]

    h_x, h_x_given_u1, i_x_u1 = exact_discrete_mi(x_te, u1_te, N_CLUSTERS)
    u12_te = u1_te * N_CLUSTERS + u2_te
    _, h_x_given_u12, i_x_u12 = exact_discrete_mi(x_te, u12_te, N_CLUSTERS * N_CLUSTERS)

    # Train M_MAX = 16 heterogeneous judges strictly on Q_1(I) (4 families x 4 seeds)
    n_tr = len(tr_idx)
    probs_tr_all = np.zeros((n_tr, M_MAX), dtype=np.float64)
    probs_cal_all = np.zeros((len(cal_idx), M_MAX), dtype=np.float64)
    probs_te_all = np.zeros((len(te_idx), M_MAX), dtype=np.float64)
    z_tr_all = np.zeros((n_tr, M_MAX), dtype=np.int64)
    z_cal_all = np.zeros((len(cal_idx), M_MAX), dtype=np.int64)
    z_te_all = np.zeros((len(te_idx), M_MAX), dtype=np.int64)

    for j in range(M_MAX):
        arch = ARCH_NAMES[j % len(ARCH_NAMES)]
        boot = rng.integers(0, n_tr, size=n_tr)
        model = train_binary_judge(
            arch, q1_tr[boot], x_tr[boot], rng, steps=150, input_noise_std=0.06
        )
        ltr = predict_logits(model, q1_tr)
        lcal = predict_logits(model, q1_cal)
        lte = predict_logits(model, q1_te)
        probs_tr_all[:, j] = sigmoid_np(ltr)
        probs_cal_all[:, j] = sigmoid_np(lcal)
        probs_te_all[:, j] = sigmoid_np(lte)
        z_tr_all[:, j] = sample_verdicts(ltr, rng)
        z_cal_all[:, j] = sample_verdicts(lcal, rng)
        z_te_all[:, j] = sample_verdicts(lte, rng)

    # Train 1 frozen teacher on Q_1 and distill M_MAX heterogeneous students strictly from teacher
    teacher = train_binary_judge(
        "ConvNet", q1_tr, x_tr, rng, steps=200, input_noise_std=0.03
    )
    teacher_soft_tr = sigmoid_np(predict_logits(teacher, q1_tr))
    d_probs_cal = np.zeros((len(cal_idx), M_MAX), dtype=np.float64)
    d_probs_te = np.zeros((len(te_idx), M_MAX), dtype=np.float64)
    d_z_tr = np.zeros((n_tr, M_MAX), dtype=np.int64)
    d_z_cal = np.zeros((len(cal_idx), M_MAX), dtype=np.int64)
    d_z_te = np.zeros((len(te_idx), M_MAX), dtype=np.int64)

    for j in range(M_MAX):
        arch = ARCH_NAMES[j % len(ARCH_NAMES)]
        boot = rng.integers(0, n_tr, size=n_tr)
        student = train_binary_judge(
            arch,
            q1_tr[boot],
            x_tr[boot],
            rng,
            steps=150,
            soft_targets=teacher_soft_tr[boot],
            input_noise_std=0.04,
        )
        ltr = predict_logits(student, q1_tr)
        lcal = predict_logits(student, q1_cal)
        lte = predict_logits(student, q1_te)
        d_probs_cal[:, j] = sigmoid_np(lcal)
        d_probs_te[:, j] = sigmoid_np(lte)
        d_z_tr[:, j] = sample_verdicts(ltr, rng)
        d_z_cal[:, j] = sample_verdicts(lcal, rng)
        d_z_te[:, j] = sample_verdicts(lte, rng)

    # Train M_MAX/2 bottom-half judges on Q_2(I) for complementary-view ensemble (top + bottom)
    z2_tr = np.zeros((n_tr, M_MAX // 2), dtype=np.int64)
    z2_cal = np.zeros((len(cal_idx), M_MAX // 2), dtype=np.int64)
    z2_te = np.zeros((len(te_idx), M_MAX // 2), dtype=np.int64)
    p2_cal = np.zeros((len(cal_idx), M_MAX // 2), dtype=np.float64)
    p2_te = np.zeros((len(te_idx), M_MAX // 2), dtype=np.float64)
    for j in range(M_MAX // 2):
        arch = ARCH_NAMES[j % len(ARCH_NAMES)]
        boot = rng.integers(0, n_tr, size=n_tr)
        model = train_binary_judge(
            arch, q2_tr[boot], x_tr[boot], rng, steps=150, input_noise_std=0.06
        )
        ltr = predict_logits(model, q2_tr)
        lcal = predict_logits(model, q2_cal)
        lte = predict_logits(model, q2_te)
        p2_cal[:, j] = sigmoid_np(lcal)
        p2_te[:, j] = sigmoid_np(lte)
        z2_tr[:, j] = sample_verdicts(ltr, rng)
        z2_cal[:, j] = sample_verdicts(lcal, rng)
        z2_te[:, j] = sample_verdicts(lte, rng)

    by_m: dict[str, dict[str, Any]] = {}
    for m in M_VALUES:
        # Interleave top and bottom patches for complementary-view ensemble (m >= 2 sees both)
        n_top = (m + 1) // 2
        n_bot = m // 2
        comp_z_tr = np.concatenate([z_tr_all[:, :n_top], z2_tr[:, :n_bot]], axis=1)
        comp_z_cal = np.concatenate([z_cal_all[:, :n_top], z2_cal[:, :n_bot]], axis=1)
        comp_z_te = np.concatenate([z_te_all[:, :n_top], z2_te[:, :n_bot]], axis=1)
        comp_p_cal = np.concatenate([probs_cal_all[:, :n_top], p2_cal[:, :n_bot]], axis=1)
        comp_p_te = np.concatenate([probs_te_all[:, :n_top], p2_te[:, :n_bot]], axis=1)

        by_m[str(m)] = {
            "naive_ci": compute_naive_ci_eval(
                z_cal_all[:, :m], x_cal, z_te_all[:, :m], x_te, w_te
            ),
            "distilled_naive": compute_naive_ci_eval(
                d_z_cal[:, :m], x_cal, d_z_te[:, :m], x_te, w_te
            ),
            "linear_prob_avg": eval_linear_prob_avg(
                probs_cal_all[:, :m], x_cal, probs_te_all[:, :m], x_te, h_x=h_x
            ),
            "distilled_linear_avg": eval_linear_prob_avg(
                d_probs_cal[:, :m], x_cal, d_probs_te[:, :m], x_te, h_x=h_x
            ),
            "majority_vote": eval_majority_vote(
                z_cal_all[:, :m], x_cal, z_te_all[:, :m], x_te, h_x=h_x
            ),
            "calibrated_meta": eval_meta_aggregator(
                z_tr_all[:, :m],
                x_tr,
                z_cal_all[:, :m],
                x_cal,
                z_te_all[:, :m],
                x_te,
                h_x=h_x,
                rng=rng,
            ),
            "distilled_meta": eval_meta_aggregator(
                d_z_tr[:, :m],
                x_tr,
                d_z_cal[:, :m],
                x_cal,
                d_z_te[:, :m],
                x_te,
                h_x=h_x,
                rng=rng,
            ),
            "complementary_meta": eval_meta_aggregator(
                comp_z_tr,
                x_tr,
                comp_z_cal,
                x_cal,
                comp_z_te,
                x_te,
                h_x=h_x,
                rng=rng,
            ),
            "complementary_linear_avg": eval_linear_prob_avg(
                comp_p_cal, x_cal, comp_p_te, x_te, h_x=h_x
            ),
        }

    return {
        "n_train": int(len(tr_idx)),
        "n_cal": int(len(cal_idx)),
        "n_test": int(len(te_idx)),
        "h_x_nats": h_x,
        "h_x_given_u1_nats": h_x_given_u1,
        "i_x_u1_nats": i_x_u1,
        "h_x_given_u12_nats": h_x_given_u12,
        "i_x_u12_nats": i_x_u12,
        "eta_w_error": float((w_te != x_te).mean()),
        "by_m": by_m,
    }


def eval_arm_b_ensemble(
    models: list[nn.Module],
    imgs_cal: np.ndarray,
    x_cal: np.ndarray,
    imgs_te: np.ndarray,
    digits_te: np.ndarray,
    x_te: np.ndarray,
    *,
    per_model_n: int,
    union_n: int,
) -> dict[str, float]:
    """Evaluate an m=4 full-image ensemble overall and on the {8, 9} blind spot."""
    m = len(models)
    p_cal = np.column_stack([sigmoid_np(predict_logits(mod, imgs_cal)) for mod in models])
    p_te = np.column_stack([sigmoid_np(predict_logits(mod, imgs_te)) for mod in models])
    z_cal = (p_cal >= 0.5).astype(np.int64)
    z_te = (p_te >= 0.5).astype(np.int64)

    blind_mask = (digits_te == 8) | (digits_te == 9)
    seen_mask = ~blind_mask

    # Verdict-only TC(Z | X) over 16 cells (marginalizing over unobserved I_img)
    tc_all = exact_verdict_tc_given_x(z_te, x_te)
    tc_blind = exact_verdict_tc_given_x(z_te[blind_mask], x_te[blind_mask])

    # Naive-CI log-loss (out-of-fold Laplace marginals fit on cal)
    p0_cal = float((x_cal.sum() + 1.0) / (len(x_cal) + 2.0))
    log_prior = math.log(p0_cal / (1.0 - p0_cal))
    cal_pos = x_cal == 1
    cal_neg = x_cal == 0
    log_odds = np.full(len(x_te), log_prior, dtype=np.float64)
    for j in range(m):
        alpha_j = float(((z_cal[cal_pos, j] == 0).sum() + 1.0) / (cal_pos.sum() + 2.0))
        beta_j = float(((z_cal[cal_neg, j] == 1).sum() + 1.0) / (cal_neg.sum() + 2.0))
        llr1 = math.log((1.0 - alpha_j) / beta_j)
        llr0 = math.log(alpha_j / (1.0 - beta_j))
        log_odds += np.where(z_te[:, j] == 1, llr1, llr0)
    naive_ce_all = float(
        np.mean(np.logaddexp(0.0, log_odds) - x_te.astype(np.float64) * log_odds)
    )
    naive_ce_blind = float(
        np.mean(
            np.logaddexp(0.0, log_odds[blind_mask])
            - x_te[blind_mask].astype(np.float64) * log_odds[blind_mask]
        )
    )

    # Linear probability averaging & majority voting
    avg_p_te = np.clip(p_te.mean(axis=1), 1e-6, 1.0 - 1e-6)
    lin_ce_all = float(
        -np.mean(x_te * np.log(avg_p_te) + (1.0 - x_te) * np.log(1.0 - avg_p_te))
    )
    lin_ce_blind = float(
        -np.mean(
            x_te[blind_mask] * np.log(avg_p_te[blind_mask])
            + (1.0 - x_te[blind_mask]) * np.log(1.0 - avg_p_te[blind_mask])
        )
    )
    lin_err_all = float(np.mean((avg_p_te >= 0.5).astype(np.int64) != x_te))
    lin_err_blind = float(
        np.mean((avg_p_te[blind_mask] >= 0.5).astype(np.int64) != x_te[blind_mask])
    )
    lin_err_seen = float(
        np.mean((avg_p_te[seen_mask] >= 0.5).astype(np.int64) != x_te[seen_mask])
    )

    maj_pred = (z_te.sum(axis=1) >= 2).astype(np.int64)
    # Break exact 2-2 ties with mean probability for deterministic fairness
    ties = z_te.sum(axis=1) == 2
    maj_pred[ties] = (avg_p_te[ties] >= 0.5).astype(np.int64)
    maj_err_all = float(np.mean(maj_pred != x_te))
    maj_err_blind = float(np.mean(maj_pred[blind_mask] != x_te[blind_mask]))
    single_err_blind = float(
        np.mean([(z_te[blind_mask, j] != x_te[blind_mask]).mean() for j in range(m)])
    )

    return {
        "per_model_n": float(per_model_n),
        "union_n": float(union_n),
        "tc_verdict_given_x": tc_all,
        "tc_verdict_given_x_blind": tc_blind,
        "naive_ci_ce_all": naive_ce_all,
        "naive_ci_ce_blind": naive_ce_blind,
        "linear_avg_ce_all": lin_ce_all,
        "linear_avg_ce_blind": lin_ce_blind,
        "linear_avg_err_all": lin_err_all,
        "linear_avg_err_seen": lin_err_seen,
        "linear_avg_err_blind": lin_err_blind,
        "majority_err_all": maj_err_all,
        "majority_err_blind": maj_err_blind,
        "single_model_err_blind": single_err_blind,
    }


def run_arm_b(
    imgs: np.ndarray,
    digits_y: np.ndarray,
    x_bin: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Arm B: Unbottlenecked full 8x8 shared-lake vs. matched-budget decorrelated."""
    # Partition each digit class deterministically: 90 train pool, 25 cal, rest (~60) test
    tr_by_digit: dict[int, np.ndarray] = {}
    cal_parts: list[np.ndarray] = []
    te_parts: list[np.ndarray] = []
    for d in range(10):
        idx = np.where(digits_y == d)[0]
        perm = rng.permutation(idx)
        tr_by_digit[d] = perm[:90]
        cal_parts.append(perm[90:115])
        te_parts.append(perm[115:])

    cal_idx = np.concatenate(cal_parts)
    te_idx = np.concatenate(te_parts)
    imgs_cal, x_cal = imgs[cal_idx], x_bin[cal_idx]
    imgs_te, digits_te, x_te = imgs[te_idx], digits_y[te_idx], x_bin[te_idx]

    # 1. Shared lake: all 4 heterogeneous architectures trained on {0..7}, 90/digit = 720
    shared_idx = np.concatenate([tr_by_digit[d] for d in range(8)])
    shared_models = [
        train_binary_judge(
            arch, imgs[shared_idx], x_bin[shared_idx], rng, steps=220, lr=5e-3
        )
        for arch in ARCH_NAMES
    ]

    # 2. Decorrelated matched per-model: each arch omits a different odd/even pair, 90/digit = 720
    omitted_pairs = ((8, 9), (6, 7), (4, 5), (2, 3))
    dec_pm_models: list[nn.Module] = []
    dec_pm_union: set[int] = set()
    for arch, omit in zip(ARCH_NAMES, omitted_pairs, strict=True):
        keep_digits = [d for d in range(10) if d not in omit]
        sub_idx = np.concatenate([tr_by_digit[d] for d in keep_digits])
        dec_pm_union.update(sub_idx.tolist())
        dec_pm_models.append(
            train_binary_judge(arch, imgs[sub_idx], x_bin[sub_idx], rng, steps=220, lr=5e-3)
        )

    # 3. Decorrelated matched union: fixed 720-image union (72/digit across 0..9 -> 576/model)
    dec_mu_models: list[nn.Module] = []
    dec_mu_union: set[int] = set()
    for arch, omit in zip(ARCH_NAMES, omitted_pairs, strict=True):
        keep_digits = [d for d in range(10) if d not in omit]
        sub_idx = np.concatenate([tr_by_digit[d][:72] for d in keep_digits])
        dec_mu_union.update(sub_idx.tolist())
        dec_mu_models.append(
            train_binary_judge(arch, imgs[sub_idx], x_bin[sub_idx], rng, steps=220, lr=5e-3)
        )

    return {
        "n_cal": int(len(cal_idx)),
        "n_test": int(len(te_idx)),
        "n_test_blind": int(((digits_te == 8) | (digits_te == 9)).sum()),
        "shared_lake": eval_arm_b_ensemble(
            shared_models,
            imgs_cal,
            x_cal,
            imgs_te,
            digits_te,
            x_te,
            per_model_n=len(shared_idx),
            union_n=len(shared_idx),
        ),
        "decorrelated_matched_per_model": eval_arm_b_ensemble(
            dec_pm_models,
            imgs_cal,
            x_cal,
            imgs_te,
            digits_te,
            x_te,
            per_model_n=720,
            union_n=len(dec_pm_union),
        ),
        "decorrelated_matched_union": eval_arm_b_ensemble(
            dec_mu_models,
            imgs_cal,
            x_cal,
            imgs_te,
            digits_te,
            x_te,
            per_model_n=576,
            union_n=len(dec_mu_union),
        ),
    }


def run_seed(seed: int) -> dict[str, Any]:
    """Execute Arm A and Arm B for one deterministic seed."""
    configure_worker_threads()
    seed_everything(seed)
    rng = np.random.default_rng(seed)

    digits = load_digits()
    imgs = (digits.images / 16.0).astype(np.float32)
    digits_y = digits.target.astype(np.int64)
    x_bin = (digits_y % 2).astype(np.int64)

    arm_a = run_arm_a(imgs, digits_y, x_bin, seed, rng)
    arm_b = run_arm_b(imgs, digits_y, x_bin, rng)
    return {"seed": seed, "arm_a": arm_a, "arm_b": arm_b}


def main() -> None:
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(len(SEEDS), 6)) as pool:
        runs = list(pool.map(run_seed, SEEDS))

    # Summarize Arm A
    arm_a_scalars = {
        field: summarize_seeds([r["arm_a"][field] for r in runs])
        for field in (
            "h_x_nats",
            "h_x_given_u1_nats",
            "i_x_u1_nats",
            "h_x_given_u12_nats",
            "i_x_u12_nats",
            "eta_w_error",
        )
    }

    summary_arm_a: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    arm_a_specs: dict[str, tuple[str, ...]] = {
        "naive_ci": ("ce_nats", "accuracy", "exact_naive_ce_nats", "c8a_lower_bound_nats", "eps"),
        "distilled_naive": ("ce_nats", "accuracy", "exact_naive_ce_nats", "c8a_lower_bound_nats"),
        "linear_prob_avg": ("raw_ce_nats", "raw_mi_nats", "ce_nats", "mi_nats", "accuracy"),
        "distilled_linear_avg": ("raw_ce_nats", "ce_nats", "mi_nats", "accuracy"),
        "majority_vote": ("ce_nats", "mi_nats", "accuracy"),
        "calibrated_meta": ("ce_nats", "mi_nats", "accuracy"),
        "distilled_meta": ("ce_nats", "mi_nats", "accuracy"),
        "complementary_meta": ("ce_nats", "mi_nats", "accuracy"),
        "complementary_linear_avg": ("raw_ce_nats", "ce_nats", "mi_nats", "accuracy"),
    }
    for arm_name, fields in arm_a_specs.items():
        summary_arm_a[arm_name] = {}
        for field in fields:
            summary_arm_a[arm_name][field] = {}
            for m in M_VALUES:
                ms = str(m)
                vals = [r["arm_a"]["by_m"][ms][arm_name][field] for r in runs]
                summary_arm_a[arm_name][field][ms] = summarize_seeds(vals)

    # Summarize Arm B
    summary_arm_b: dict[str, dict[str, dict[str, float]]] = {}
    arm_b_arms = (
        "shared_lake",
        "decorrelated_matched_per_model",
        "decorrelated_matched_union",
    )
    arm_b_fields = (
        "per_model_n",
        "union_n",
        "tc_verdict_given_x",
        "tc_verdict_given_x_blind",
        "naive_ci_ce_all",
        "naive_ci_ce_blind",
        "linear_avg_ce_all",
        "linear_avg_ce_blind",
        "linear_avg_err_all",
        "linear_avg_err_seen",
        "linear_avg_err_blind",
        "majority_err_all",
        "majority_err_blind",
        "single_model_err_blind",
    )
    for arm_name in arm_b_arms:
        summary_arm_b[arm_name] = {
            field: summarize_seeds([r["arm_b"][arm_name][field] for r in runs])
            for field in arm_b_fields
        }

    payload = {
        "experiment": "exp1_convergence_trap",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "config": {
            "dataset": "sklearn.datasets.load_digits (1,797 real 8x8 images, odd-vs-even)",
            "architectures": list(ARCH_NAMES),
            "seeds": SEEDS,
            "m_values": M_VALUES,
            "n_clusters": N_CLUSTERS,
            "decode_temp": DECODE_TEMP,
        },
        "arm_a_scalars": arm_a_scalars,
        "summary_arm_a": summary_arm_a,
        "summary_arm_b": summary_arm_b,
        "runs": runs,
    }
    out = save_results("exp1.json", payload)
    print(f"Saved {out} in {payload['elapsed_sec']:.2f}s")
    print(
        f"Arm A: H(X)={arm_a_scalars['h_x_nats']['mean']:.4f}, "
        f"H(X|U1)={arm_a_scalars['h_x_given_u1_nats']['mean']:.4f}, "
        f"I(X;U1)={arm_a_scalars['i_x_u1_nats']['mean']:.4f}, "
        f"I(X;U1,U2)={arm_a_scalars['i_x_u12_nats']['mean']:.4f}"
    )
    for m in M_VALUES:
        ms = str(m)
        nc = summary_arm_a["naive_ci"]["ce_nats"][ms]["mean"]
        lb = summary_arm_a["naive_ci"]["c8a_lower_bound_nats"][ms]["mean"]
        la = summary_arm_a["linear_prob_avg"]["ce_nats"][ms]["mean"]
        mv = summary_arm_a["majority_vote"]["ce_nats"][ms]["mean"]
        cm = summary_arm_a["calibrated_meta"]["ce_nats"][ms]["mean"]
        dm = summary_arm_a["distilled_meta"]["ce_nats"][ms]["mean"]
        cp = summary_arm_a["complementary_meta"]["ce_nats"][ms]["mean"]
        print(
            f"  m={m:>2d}: naive={nc:.3f} (C8a LB={lb:.3f}) | lin_avg={la:.3f} | "
            f"maj={mv:.3f} | meta={cm:.3f} | distill={dm:.3f} | comp_views={cp:.3f}"
        )
    print("Arm B (Full 8x8 shared-lake vs. matched-budget decorrelated):")
    for arm_name in arm_b_arms:
        s = summary_arm_b[arm_name]
        print(
            f"  {arm_name:<30s}: per={s['per_model_n']['mean']:.0f}, "
            f"union={s['union_n']['mean']:.0f} | TC(Z|X)={s['tc_verdict_given_x']['mean']:.3f} | "
            f"naiveCE={s['naive_ci_ce_all']['mean']:.3f} | "
            f"linErr(all/89)={s['linear_avg_err_all']['mean']:.3f}/{s['linear_avg_err_blind']['mean']:.3f}"
        )


if __name__ == "__main__":
    main()
