"""Shared utilities for Witnessing Consensus (Paper 3) PyTorch experiments.

Provides deterministic seeding, single-thread CPU worker pinning, post-hoc
scalar temperature calibration on held-out validation logits, calibrated
mutual-information estimation, exact Lean 4 analytical reference bounds, and
JSON result serialization.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

RESULTS_DIR = Path(__file__).resolve().parent / "results"


@dataclass(frozen=True, slots=True)
class CalibratedMetrics:
    """Calibrated held-out evaluation metrics for a discrete target."""

    mi_nats: float
    ce_nats: float
    accuracy: float
    temperature: float
    h_target: float


def configure_worker_threads() -> None:
    """Pin intra-op CPU thread pools to 1 to avoid spinlock contention across workers."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def binary_entropy_nats(prob: float) -> float:
    """Compute natural-log binary entropy H_2(p) in nats."""
    if prob <= 0.0 or prob >= 1.0:
        return 0.0
    return -(prob * math.log(prob) + (1.0 - prob) * math.log(1.0 - prob))


def fit_temperature(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    min_temp: float = 1e-2,
    max_temp: float = 1e3,
    max_iter: int = 50,
) -> float:
    """Fit post-hoc scalar temperature T minimizing NLL on validation logits.

    Supports both multi-class logits of shape ``(N, C)`` and binary logits of
    shape ``(N,)`` (converted internally to 2-class ``[0, logit]``).
    """
    detached = logits.detach().double()
    if detached.ndim == 1:
        detached = torch.stack([torch.zeros_like(detached), detached], dim=-1)
    target_idx = targets.detach().long()
    log_min = math.log(min_temp)
    log_max = math.log(max_temp)
    log_temp = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [log_temp],
        lr=0.5,
        max_iter=max_iter,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = log_temp.clamp(log_min, log_max).exp()
        loss = F.cross_entropy(detached / temp, target_idx)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temp.detach().clamp(log_min, log_max).exp().item())


def evaluate_calibrated(
    cal_logits: torch.Tensor,
    cal_targets: torch.Tensor,
    eval_logits: torch.Tensor,
    eval_targets: torch.Tensor,
    *,
    h_target: float,
) -> CalibratedMetrics:
    """Calibrate temperature on ``cal_*`` and score disjoint ``eval_*`` logits."""
    temperature = fit_temperature(cal_logits, cal_targets)
    with torch.no_grad():
        logits_eval = eval_logits.detach().double()
        if logits_eval.ndim == 1:
            logits_eval = torch.stack(
                [torch.zeros_like(logits_eval), logits_eval], dim=-1
            )
        targets_eval = eval_targets.detach().long()
        ce_nats = float(F.cross_entropy(logits_eval / temperature, targets_eval).item())
        accuracy = float(
            (logits_eval.argmax(dim=-1) == targets_eval).double().mean().item()
        )
    return CalibratedMetrics(
        mi_nats=h_target - ce_nats,
        ce_nats=ce_nats,
        accuracy=accuracy,
        temperature=temperature,
        h_target=h_target,
    )


def noisy_veto_risk_lean(
    p0: float,
    alpha_mono: float,
    p_mono: float,
    alpha: float,
    q: float,
    d: int,
) -> float:
    """Exact Lean 4 C22 unilateral noisy-veto error probability."""
    return p0 * (1.0 - (1.0 - alpha_mono) * ((1.0 - alpha) ** d)) + (
        (1.0 - p0) * p_mono * ((1.0 - q) ** d)
    )


def binom_tail_ge(k: int, prob: float, d: int) -> float:
    """Compute P(Binomial(d, prob) >= k) exactly using math.comb."""
    if k <= 0:
        return 1.0
    if k > d:
        return 0.0
    total = 0.0
    for j in range(k, d + 1):
        total += math.comb(d, j) * (prob**j) * ((1.0 - prob) ** (d - j))
    return float(min(1.0, max(0.0, total)))


def quorum_veto_risk_lean(
    k: int,
    p0: float,
    alpha_mono: float,
    p_mono: float,
    alpha: float,
    q: float,
    d: int,
) -> float:
    """Exact Lean 4 C24b k-of-d quorum veto error probability."""
    q_alpha = binom_tail_ge(k, alpha, d)
    q_q = binom_tail_ge(k, q, d)
    return p0 * (alpha_mono + (1.0 - alpha_mono) * q_alpha) + (
        (1.0 - p0) * p_mono * (1.0 - q_q)
    )


def least_turning_point_lean(
    p0: float,
    alpha_mono: float,
    p_mono: float,
    alpha: float,
    q: float,
) -> int:
    """Exact Lean 4 C25 least global minimizer D >= 0 of noisyVetoRisk."""
    if not (0.0 < alpha < q <= 1.0):
        raise ValueError(
            f"Lean C25 requires 0 < alpha < q <= 1; got alpha={alpha}, q={q}."
        )
    coeff_a = p0 * (1.0 - alpha_mono) * alpha
    coeff_b = (1.0 - p0) * p_mono * q
    if coeff_a >= coeff_b:
        return 0
    best_d = 0
    best_val = noisy_veto_risk_lean(p0, alpha_mono, p_mono, alpha, q, 0)
    for d in range(1, 10000):
        val = noisy_veto_risk_lean(p0, alpha_mono, p_mono, alpha, q, d)
        if val < best_val:
            best_val = val
            best_d = d
        else:
            break
    return best_d


def c8a_lower_bound_lean(
    p0: float,
    eta: float,
    eps: float,
    alphas: list[float],
    betas: list[float],
) -> float:
    """Exact Lean 4 C8a naive-CI pooling log-loss lower bound."""
    term_sum = 0.0
    for alpha_j, beta_j in zip(alphas, betas, strict=True):
        l1 = math.log((1.0 - beta_j) / alpha_j)
        l0 = math.log((1.0 - alpha_j) / beta_j)
        l_min = min(l1, l0)
        l_max = max(l1, l0)
        term_sum += (1.0 - eps) * l_min - eps * l_max
    prior_intercept = abs(math.log(p0 / (1.0 - p0)))
    return eta * term_sum - eta * prior_intercept


def summarize_seeds(values: list[float]) -> dict[str, float]:
    """Compute sample mean, sample std, SEM, min, and max across seeds."""
    arr = np.asarray(values, dtype=np.float64)
    count = int(arr.size)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if count > 1 else 0.0
    sem = float(std / math.sqrt(count)) if count > 1 else 0.0
    return {
        "n": count,
        "mean": mean,
        "std": std,
        "sem": sem,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def save_results(filename: str, payload: dict[str, Any]) -> Path:
    """Write experiment results as formatted JSON under ``experiments_paper3/results/``."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / filename
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return out_path


def metrics_to_dict(metrics: CalibratedMetrics) -> dict[str, float]:
    """Convert a ``CalibratedMetrics`` record to a JSON-serializable dict."""
    return asdict(metrics)
