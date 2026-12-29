#!/usr/bin/env -S uv run --python 3.12 --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match --with torch>=2.5 --with numpy
"""Experiment 3: Matched-length Total-Correlation (TC) split (Prediction 3).

Compares rule-correlated (high-TC, shared 4-bit latent U) vs. independent
(zero-TC) k-fact corpora with identical 9-bit binary key inputs and identical
uniform per-fact marginals on |A| = 4 (h = ln 4 = 1.3863 nats) across:
  (a) Frozen pretrained weights W (MLP 9->4->4, 60 scalar parameters), trained
      on all k facts with phrasing jitter, calibrated via transferred scalar
      temperature pooled over 5 independent calibration runs (X_cal, W_cal) at
      the same (tc_mode, k) (never calibrating on fresh X' indep W), and
      evaluated on fresh held-out phrasings across all k trained facts of 10
      independent test runs.
  (b) An exact 8-bit query-blind discrete bottleneck (|Z| = 4^4 = 256 states,
      C = 8 ln 2 = 5.5452 nats > H(U) = 4 ln 2 = 2.7726 nats), trained
      end-to-end with soft-to-hard straight-through discretization and evaluated
      with hard discrete symbols.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import multiprocessing
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (
    EvalMetrics,
    configure_worker_threads,
    evaluate_calibrated,
    fit_temperature,
    metrics_to_dict,
    save_results,
    seed_everything,
    summarize_seeds,
)

N_ANS = 4
H_ANS = math.log(N_ANS)
D_IN = 9
K_MAX = 1 << D_IN  # 512
PHRASING_STD = 0.10
FROZEN_KS = [8, 16, 32, 64, 128, 256, 512]
FROZEN_CAL_SEEDS = list(range(100, 105))
FROZEN_SEEDS = list(range(10))
DISCRETE_KS = [8, 16, 32, 64, 128]
DISCRETE_SEEDS = list(range(5))
DISCRETE_SLOTS = 4  # |Z| = 4^4 = 256, C = 8 ln 2 = 5.5452 nats


def make_key_table() -> torch.Tensor:
    """Build deterministic shuffled 9-bit binary key vectors in {-1, +1}^9.

    A fixed public permutation of {0..511} ensures all 8 rule-bearing bits are
    non-degenerate and approximately balanced (injective over all 16 latent
    rules even at k = 8), while keeping inputs identical across high-TC and
    zero-TC regimes.
    """
    gen = torch.Generator().manual_seed(20260401)
    perm = torch.randperm(K_MAX, generator=gen)
    bits = [
        [(int(perm[i]) >> j) & 1 for j in range(D_IN)]
        for i in range(K_MAX)
    ]
    return torch.tensor(bits, dtype=torch.float32) * 2.0 - 1.0


KEY_TABLE = make_key_table()


def sample_corpus_labels(
    k: int,
    tc_mode: str,
    batch_size: int = 1,
) -> torch.Tensor:
    """Sample k-fact labels in {0..3} with identical uniform marginals.

    - high_tc: latent rule U = (pair in {0..3}, c0 in {0,1}, c1 in {0,1}),
      |U| = 16, H(U) = 4 ln 2 = 2.7726 nats.
    - zero_tc: i.i.d. uniform labels, TC(X) = 0, H(X) = k ln 4.
    """
    if tc_mode == "zero_tc":
        return torch.randint(0, N_ANS, (batch_size, k))
    if tc_mode != "high_tc":
        raise ValueError(f"Unknown tc_mode: {tc_mode}")
    feats = KEY_TABLE[:k]  # (k, 9)
    bits = (feats > 0).long()  # (k, 9) in {0, 1}
    pair = torch.randint(0, 4, (batch_size,))
    c0 = torch.randint(0, 2, (batch_size, 1))
    c1 = torch.randint(0, 2, (batch_size, 1))
    # Gather selected bit pair per sample in batch
    b0 = bits[:, 2 * pair].T ^ c0  # (B, k)
    b1 = bits[:, 2 * pair + 1].T ^ c1  # (B, k)
    return 2 * b0 + b1


def _train_frozen_mlp(
    tc_mode: str,
    k: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Train one frozen-weights MLP on all k facts and return fresh-phrasing logits/labels."""
    configure_worker_threads()
    seed_everything(10_000 * (1 if tc_mode == "high_tc" else 2) + 100 * k + seed)

    feats = KEY_TABLE[:k]
    labels = sample_corpus_labels(k, tc_mode, batch_size=1).squeeze(0)

    model = nn.Sequential(
        nn.Linear(D_IN, 4),
        nn.GELU(),
        nn.Linear(4, N_ANS),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-2, weight_decay=1e-4)
    steps = 700
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=1e-3
    )
    batch_size = min(128, k)

    for _ in range(steps):
        idx = torch.randint(0, k, (batch_size,))
        noisy_x = feats[idx] + PHRASING_STD * torch.randn(batch_size, D_IN)
        loss = F.cross_entropy(model(noisy_x), labels[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

    repeats = 32
    eval_idx = torch.arange(k).repeat_interleave(repeats)
    model.eval()
    with torch.no_grad():
        logits = model(
            feats[eval_idx] + PHRASING_STD * torch.randn(eval_idx.size(0), D_IN)
        )
    return logits, labels[eval_idx], sum(p.numel() for p in model.parameters())


def run_frozen_weights_cal_group(args: tuple[str, int]) -> tuple[str, int, float]:
    """Fit pooled transfer temperature across 5 independent calibration runs (X_cal, W_cal)."""
    tc_mode, k = args
    logits_all: list[torch.Tensor] = []
    labels_all: list[torch.Tensor] = []
    for cal_seed in FROZEN_CAL_SEEDS:
        logits, targets, _ = _train_frozen_mlp(tc_mode, k, cal_seed)
        logits_all.append(logits)
        labels_all.append(targets)
    temp = fit_temperature(torch.cat(logits_all, dim=0), torch.cat(labels_all, dim=0))
    return tc_mode, k, temp


def run_frozen_weights_job(args: tuple[str, int, int, float]) -> dict[str, Any]:
    """Train one frozen-weights test run and score with transferred calibration temperature."""
    tc_mode, k, seed, temp = args
    logits, targets, n_params = _train_frozen_mlp(tc_mode, k, seed)
    with torch.no_grad():
        ce_nats = float(F.cross_entropy(logits.double() / temp, targets).item())
        accuracy = float((logits.argmax(dim=-1) == targets).float().mean().item())
    metrics = EvalMetrics(
        mi_nats=H_ANS - ce_nats,
        ce_nats=ce_nats,
        accuracy=accuracy,
        excess_accuracy=accuracy - (1.0 / N_ANS),
        temperature=temp,
        h_target=H_ANS,
    )
    return {
        "arm": "frozen_weights",
        "tc_mode": tc_mode,
        "k": k,
        "seed": seed,
        "n_params": n_params,
        "metrics": metrics_to_dict(metrics),
    }


class DiscreteQueryBlindBottleneck(nn.Module):
    """Query-blind encoder Y -> Z in {0..3}^4 (|Z| = 256, C = 8 ln 2) and decoder (S, Z) -> X_S.

    The encoder observes ONLY the corpus (keys, values) and never the query S.
    It pools per-fact embeddings (capturing shared rules in high-TC) alongside
    position-slot readouts (allowing optimal slot retention in zero-TC) into
    exactly four 4-way discrete symbols.
    """

    def __init__(self, k: int, n_slots: int = DISCRETE_SLOTS, d_model: int = 24) -> None:
        super().__init__()
        self.k = k
        self.n_slots = n_slots
        self.key_proj = nn.Linear(D_IN, d_model)
        self.val_emb = nn.Embedding(N_ANS, d_model)
        self.global_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )
        self.slot_logits = nn.Parameter(0.5 * torch.randn(n_slots, k))
        self.slot_w = nn.Parameter(
            torch.randn(n_slots, 2 * d_model, N_ANS) / math.sqrt(2 * d_model)
        )
        self.slot_b = nn.Parameter(torch.zeros(n_slots, N_ANS))

        self.dec_key = nn.Linear(D_IN, d_model)
        self.dec_pos = nn.Embedding(k, d_model)
        self.dec_z = nn.Linear(n_slots * N_ANS, d_model)
        self.dec_net = nn.Sequential(
            nn.Linear(3 * d_model, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Linear(64, N_ANS),
        )

    def forward(
        self,
        corpus_vals: torch.Tensor,
        query_s: torch.Tensor,
        *,
        tau_attn: float,
        tau_z: float,
        hard_z: bool,
        eval_hard: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key_vecs = self.key_proj(KEY_TABLE[: self.k]).unsqueeze(0)  # (1, k, d)
        val_vecs = self.val_emb(corpus_vals)  # (B, k, d)
        # Multiplicative key-value binding captures shared linear/XOR rules in O(B*k*d)
        bound = key_vecs * val_vecs  # (B, k, d)

        global_pool = self.global_proj(bound.mean(dim=1)).unsqueeze(1).expand(
            -1, self.n_slots, -1
        )
        attn = torch.softmax(self.slot_logits / tau_attn, dim=-1)  # (n_slots, k)
        slot_pool = torch.einsum("sk,bkd->bsd", attn, val_vecs)
        slot_in = torch.cat([global_pool, slot_pool], dim=-1)
        logits_z = torch.einsum("bsd,sda->bsa", slot_in, self.slot_w) + self.slot_b

        if eval_hard:
            z = F.one_hot(logits_z.argmax(dim=-1), num_classes=N_ANS).float()
        else:
            probs_z = torch.softmax(logits_z / tau_z, dim=-1)
            if hard_z:
                hard = F.one_hot(logits_z.argmax(dim=-1), num_classes=N_ANS).float()
                z = hard + probs_z - probs_z.detach()
            else:
                z = probs_z

        gram = attn @ attn.T
        eye = torch.eye(self.n_slots, device=corpus_vals.device)
        div_loss = ((gram * (1.0 - eye)) ** 2).mean()

        q_key = self.dec_key(KEY_TABLE[query_s])
        q_pos = self.dec_pos(query_s)
        q_z = self.dec_z(z.flatten(1))
        logits_y = self.dec_net(torch.cat([q_key, q_pos, q_z], dim=-1))
        return logits_y, div_loss


def run_discrete_bottleneck_job(args: tuple[str, int, int]) -> dict[str, Any]:
    """Train and evaluate one exact 8-bit query-blind discrete bottleneck run."""
    tc_mode, k, seed = args
    configure_worker_threads()
    seed_everything(50_000 * (1 if tc_mode == "high_tc" else 2) + 100 * k + seed)

    model = DiscreteQueryBlindBottleneck(k=k, n_slots=DISCRETE_SLOTS, d_model=24)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)
    steps = 1600
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=5e-4
    )
    batch_size = 256

    for step in range(steps):
        frac = step / steps
        tau_attn = max(0.06, 1.2 * (0.06 / 1.2) ** frac)
        tau_z = max(0.12, 1.0 * (0.12 / 1.0) ** frac)
        use_hard = frac >= 0.55

        x_batch = sample_corpus_labels(k, tc_mode, batch_size=batch_size)
        s_batch = torch.randint(0, k, (batch_size,))
        targets = x_batch[torch.arange(batch_size), s_batch]

        logits, div_loss = model(
            x_batch, s_batch, tau_attn=tau_attn, tau_z=tau_z, hard_z=use_hard
        )
        loss = F.cross_entropy(logits, targets) + 0.3 * div_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

    def eval_split(n_samples: int) -> tuple[torch.Tensor, torch.Tensor]:
        logits_chunks: list[torch.Tensor] = []
        target_chunks: list[torch.Tensor] = []
        chunk = 1024
        with torch.no_grad():
            for start in range(0, n_samples, chunk):
                cur = min(chunk, n_samples - start)
                x_c = sample_corpus_labels(k, tc_mode, batch_size=cur)
                s_c = torch.randint(0, k, (cur,))
                y_c = x_c[torch.arange(cur), s_c]
                l_c, _ = model(
                    x_c, s_c, tau_attn=0.06, tau_z=0.12, hard_z=True, eval_hard=True
                )
                logits_chunks.append(l_c)
                target_chunks.append(y_c)
        return torch.cat(logits_chunks, dim=0), torch.cat(target_chunks, dim=0)

    model.eval()
    l_cal, y_cal = eval_split(4096)
    l_eval, y_eval = eval_split(12288)

    metrics = evaluate_calibrated(l_cal, y_cal, l_eval, y_eval, N_ANS)
    return {
        "arm": "discrete_8bit",
        "tc_mode": tc_mode,
        "k": k,
        "seed": seed,
        "capacity_nats": DISCRETE_SLOTS * H_ANS,
        "lean_zero_tc_bound": min(H_ANS, (DISCRETE_SLOTS * H_ANS) / k),
        "metrics": metrics_to_dict(metrics),
    }


def main() -> None:
    t0 = time.time()
    cal_groups = [
        (tc_mode, k)
        for tc_mode in ("high_tc", "zero_tc")
        for k in FROZEN_KS
    ]
    discrete_jobs = [
        (tc_mode, k, seed)
        for tc_mode in ("high_tc", "zero_tc")
        for k in DISCRETE_KS
        for seed in DISCRETE_SEEDS
    ]

    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=8, mp_context=ctx) as pool:
        cal_results = list(pool.map(run_frozen_weights_cal_group, cal_groups))
        transfer_temps = {(m, k): temp for m, k, temp in cal_results}
        frozen_jobs = [
            (tc_mode, k, seed, transfer_temps[(tc_mode, k)])
            for tc_mode in ("high_tc", "zero_tc")
            for k in FROZEN_KS
            for seed in FROZEN_SEEDS
        ]
        frozen_runs = list(pool.map(run_frozen_weights_job, frozen_jobs))
        print(
            f"[exp3] Finished {len(frozen_runs)} frozen-weight runs "
            f"(+ {len(cal_groups) * len(FROZEN_CAL_SEEDS)} calibration runs) in {time.time() - t0:.1f}s",
            flush=True,
        )
        discrete_runs: list[dict[str, Any]] = []
        futures = [pool.submit(run_discrete_bottleneck_job, j) for j in discrete_jobs]
        for idx, fut in enumerate(as_completed(futures), start=1):
            discrete_runs.append(fut.result())
            if idx % 10 == 0 or idx == len(futures):
                print(
                    f"[exp3] Discrete 8-bit progress: {idx}/{len(futures)} ({time.time() - t0:.1f}s)",
                    flush=True,
                )

    def aggregate(runs: list[dict[str, Any]], ks: list[int]) -> dict[str, Any]:
        summary: dict[str, Any] = {}
        for tc_mode in ("high_tc", "zero_tc"):
            summary[tc_mode] = {}
            for k in ks:
                group = [r for r in runs if r["tc_mode"] == tc_mode and r["k"] == k]
                summary[tc_mode][str(k)] = {
                    "mi_nats": summarize_seeds([r["metrics"]["mi_nats"] for r in group]),
                    "accuracy": summarize_seeds([r["metrics"]["accuracy"] for r in group]),
                    "excess_accuracy": summarize_seeds(
                        [r["metrics"]["excess_accuracy"] for r in group]
                    ),
                }
        return summary

    payload = {
        "experiment": "exp3_tc_split",
        "config": {
            "n_ans": N_ANS,
            "h_ans_nats": H_ANS,
            "d_in": D_IN,
            "h_latent_nats": 4.0 * math.log(2.0),
            "phrasing_std": PHRASING_STD,
            "frozen_ks": FROZEN_KS,
            "frozen_cal_seeds": FROZEN_CAL_SEEDS,
            "frozen_seeds": FROZEN_SEEDS,
            "frozen_n_params": 60,
            "discrete_ks": DISCRETE_KS,
            "discrete_seeds": DISCRETE_SEEDS,
            "discrete_alphabet_size": N_ANS**DISCRETE_SLOTS,
            "discrete_capacity_nats": DISCRETE_SLOTS * H_ANS,
        },
        "summary": {
            "frozen_weights": aggregate(frozen_runs, FROZEN_KS),
            "discrete_8bit": aggregate(discrete_runs, DISCRETE_KS),
        },
        "runs": {
            "frozen_weights": frozen_runs,
            "discrete_8bit": discrete_runs,
        },
        "runtime_seconds": round(time.time() - t0, 2),
    }
    out_path = save_results("exp3.json", payload)
    print(f"Saved Experiment 3 results to {out_path} in {payload['runtime_seconds']}s")
    for arm, ks in (("frozen_weights", FROZEN_KS), ("discrete_8bit", DISCRETE_KS)):
        print(f"\n=== {arm} ===")
        for tc_mode in ("high_tc", "zero_tc"):
            for k in ks:
                s = payload["summary"][arm][tc_mode][str(k)]
                mi = s["mi_nats"]
                acc = s["accuracy"]
                extra = ""
                if arm == "discrete_8bit" and tc_mode == "zero_tc":
                    bound = min(H_ANS, (DISCRETE_SLOTS * H_ANS) / k)
                    extra = f" (Lean bound={bound:.4f})"
                print(
                    f"  {tc_mode:7s} k={k:3d}: MI={mi['mean']:.4f} +/- {mi['sem']:.4f}, "
                    f"acc={acc['mean']:.3f} +/- {acc['sem']:.3f}{extra}"
                )


if __name__ == "__main__":
    main()
