"""Shared utilities for Routing Compression synthetic PyTorch experiments.

Implements deterministic seeding, single-thread CPU worker hygiene, post-hoc
scalar temperature calibration on held-out validation logits, calibrated
mutual-information lower-bound estimation, and JSON result serialization.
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
class EvalMetrics:
    """Calibrated held-out evaluation metrics for a discrete classification head."""

    mi_nats: float
    ce_nats: float
    accuracy: float
    excess_accuracy: float
    temperature: float
    h_target: float


def configure_worker_threads() -> None:
    """Pin intra-op and inter-op CPU thread pools to 1 to avoid spinlock contention."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fit_temperature(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    min_temp: float = 1e-2,
    max_temp: float = 1e3,
    max_iter: int = 50,
) -> float:
    """Fit post-hoc scalar temperature T minimizing NLL on validation logits.

    Using a strictly proper scoring rule on held-out calibration data ensures
    that ``h_target - CE(logits / T, targets)`` is a valid variational lower
    bound on ``I(X_S; Z | S)`` up to finite-sample Monte Carlo variance.
    """
    detached_logits = logits.detach().double()
    detached_targets = targets.detach().long()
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
        loss = F.cross_entropy(detached_logits / temp, detached_targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temp.detach().clamp(log_min, log_max).exp().item())


def evaluate_calibrated(
    cal_logits: torch.Tensor,
    cal_targets: torch.Tensor,
    eval_logits: torch.Tensor,
    eval_targets: torch.Tensor,
    n_classes: int,
) -> EvalMetrics:
    """Calibrate temperature on ``cal_*`` and score held-out ``eval_*`` logits."""
    h_target = math.log(n_classes)
    temperature = fit_temperature(cal_logits, cal_targets)
    with torch.no_grad():
        scaled = eval_logits.detach().float() / temperature
        targets = eval_targets.detach().long()
        ce_nats = float(F.cross_entropy(scaled, targets).item())
        accuracy = float((eval_logits.argmax(dim=-1) == targets).float().mean().item())
    return EvalMetrics(
        mi_nats=h_target - ce_nats,
        ce_nats=ce_nats,
        accuracy=accuracy,
        excess_accuracy=accuracy - (1.0 / n_classes),
        temperature=temperature,
        h_target=h_target,
    )


def summarize_seeds(values: list[float]) -> dict[str, float]:
    """Compute sample mean, sample std, and standard error of the mean across seeds."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    sem = float(std / math.sqrt(n)) if n > 1 else 0.0
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "sem": sem,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def save_results(filename: str, payload: dict[str, Any]) -> Path:
    """Write experiment results as formatted JSON under ``experiments/results/``."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / filename
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return out_path


def metrics_to_dict(metrics: EvalMetrics) -> dict[str, float]:
    """Convert an ``EvalMetrics`` record to a plain JSON-serializable dict."""
    return asdict(metrics)
