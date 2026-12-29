#!/usr/bin/env -S uv run --python 3.12 --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match --with torch>=2.5 --with numpy
"""Experiment 1: Controlled [S, Y, S] vs. [FILL, Y, S] architectural split (Prediction 1).

Evaluates five matched-compute sequence architectures (d_model = 48, d_state = 16
for all recurrent models, 1600 AdamW steps with cosine decay, 5 random seeds)
on k in {8, 16, 32, 64} independent uniform key-value facts (|A| = 4,
h = ln 4 = 1.3863 nats, TC(X) = 0, uniformly permuted fact order):
  1. 1L-DiagSSM:       1-layer ZOH diagonal selective SSM (parallel affine scan)
  2. 2L-DiagSSM:       2-layer ZOH diagonal selective SSM + residual FFN
  3. 1L-BilinearRNN:   1-layer multiplicative state-gated RNN (state-nonlinear)
  4. 2L-Transformer:   uncompressed O(N_seq) causal self-attention
  5. 2L-Tr-FixedKV5:   same 2-layer Transformer capped to a fixed 5-token causal
                       sliding window (query-blind FIFO KV eviction)

Dedicated models are trained separately per (architecture, template, k, seed)
with identical sequence length N_seq = k + 2 and final query position k + 1,
evaluated via held-out temperature calibration on 2,048 calibration and 8,192 fresh test draws.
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
    configure_worker_threads,
    evaluate_calibrated,
    metrics_to_dict,
    save_results,
    seed_everything,
    summarize_seeds,
)

N_ANS = 4
H_ANS = math.log(N_ANS)
K_VALUES = [8, 16, 32, 64]
K_MAX = max(K_VALUES)
ARCHITECTURES = [
    "1L-DiagSSM",
    "2L-DiagSSM",
    "1L-BilinearRNN",
    "2L-Transformer",
    "2L-Tr-FixedKV5",
]
TEMPLATES = ["CTR", "RTC"]
SEEDS = list(range(5))
D_MODEL = 48
D_STATE = 16
TRAIN_STEPS = 1600
BATCH_SIZE = 128


def parallel_affine_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact Hillis-Steele inclusive prefix scan for z_t = a_t * z_{t-1} + b_t."""
    seq_len = a.size(1)
    a_cur, b_cur = a, b
    step = 1
    while step < seq_len:
        a_next = torch.cat(
            [a_cur[:, :step], a_cur[:, step:] * a_cur[:, :-step]], dim=1
        )
        b_next = torch.cat(
            [b_cur[:, :step], a_cur[:, step:] * b_cur[:, :-step] + b_cur[:, step:]],
            dim=1,
        )
        a_cur, b_cur = a_next, b_next
        step *= 2
    return b_cur


class ZOHDiagSSMLayer(nn.Module):
    """Input-gated diagonal selective SSM: z_t = (1 - g(u_t)) z_{t-1} + g(u_t) v(u_t)."""

    def __init__(
        self, d_model: int, d_state: int, *, gate_bias: float = -3.0
    ) -> None:
        super().__init__()
        self.d_state = d_state
        self.to_gv = nn.Linear(d_model, 2 * d_state)
        self.out_proj = nn.Linear(d_state, d_model)
        nn.init.constant_(self.to_gv.bias[:d_state], gate_bias)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        gv = self.to_gv(u)
        g = torch.sigmoid(gv[..., : self.d_state])
        v = gv[..., self.d_state :]
        z = parallel_affine_scan(1.0 - g, g * v)
        return self.out_proj(z)


class BilinearStateRNNLayer(nn.Module):
    """1-layer state-nonlinear RNN with multiplicative state-input gating."""

    def __init__(
        self, d_model: int, d_state: int, *, gate_bias: float = -3.0
    ) -> None:
        super().__init__()
        self.d_state = d_state
        self.to_k = nn.Linear(d_model, d_state)
        self.to_v = nn.Linear(d_model, d_state)
        self.to_g_u = nn.Linear(d_model, d_state)
        self.to_g_m = nn.Linear(d_state, d_state, bias=False)
        nn.init.constant_(self.to_g_u.bias, gate_bias)
        self.out_proj = nn.Linear(d_state, d_model)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = u.shape
        k_proj = self.to_k(u)
        v_proj = self.to_v(u)
        g_u = self.to_g_u(u)
        z = u.new_zeros(batch_size, self.d_state)
        outs: list[torch.Tensor] = []
        for t in range(seq_len):
            g = torch.sigmoid(g_u[:, t] + self.to_g_m(z * k_proj[:, t]))
            z = (1.0 - g) * z + g * v_proj[:, t]
            outs.append(z)
        return self.out_proj(torch.stack(outs, dim=1))


class FactRecallModel(nn.Module):
    """Unified wrapper across the five sequence architectures."""

    def __init__(
        self,
        kind: str,
        *,
        k_max: int = K_MAX,
        n_ans: int = N_ANS,
        d_model: int = D_MODEL,
        d_state: int = D_STATE,
    ) -> None:
        super().__init__()
        self.kind = kind
        self.key_emb = nn.Embedding(k_max + 1, d_model)  # k_max = neutral FILL
        self.val_emb = nn.Embedding(n_ans + 1, d_model)  # n_ans = NO_VAL
        self.role_emb = nn.Embedding(3, d_model)  # 0=prefix, 1=fact, 2=query
        self.pos_emb = nn.Embedding(k_max + 2, d_model)

        if kind == "1L-DiagSSM":
            self.ssm1 = ZOHDiagSSMLayer(d_model, d_state)
            self.norm = nn.LayerNorm(d_model)
        elif kind == "2L-DiagSSM":
            self.ssm1 = ZOHDiagSSMLayer(d_model, d_state)
            self.norm1 = nn.LayerNorm(d_model)
            self.ff1 = nn.Sequential(
                nn.Linear(d_model, 2 * d_model),
                nn.GELU(),
                nn.Linear(2 * d_model, d_model),
            )
            self.norm1b = nn.LayerNorm(d_model)
            self.ssm2 = ZOHDiagSSMLayer(d_model, d_state)
            self.norm2 = nn.LayerNorm(d_model)
        elif kind == "1L-BilinearRNN":
            self.rnn = BilinearStateRNNLayer(d_model, d_state)
            self.norm = nn.LayerNorm(d_model)
        elif kind in ("2L-Transformer", "2L-Tr-FixedKV5"):
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=4,
                dim_feedforward=2 * d_model,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(
                enc_layer, num_layers=2, enable_nested_tensor=False
            )
            self.norm = nn.LayerNorm(d_model)
        else:
            raise ValueError(f"Unknown architecture: {kind}")

        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_ans),
        )

    def forward(
        self,
        keys: torch.Tensor,
        vals: torch.Tensor,
        roles: torch.Tensor,
    ) -> torch.Tensor:
        seq_len = keys.size(1)
        pos = torch.arange(seq_len, device=keys.device).unsqueeze(0)
        h = self.key_emb(keys) + self.val_emb(vals) + self.role_emb(roles) + self.pos_emb(pos)

        if self.kind == "1L-DiagSSM":
            h = self.norm(h + self.ssm1(h))
        elif self.kind == "2L-DiagSSM":
            h = self.norm1(h + self.ssm1(h))
            h = self.norm1b(h + self.ff1(h))
            h = self.norm2(h + self.ssm2(h))
        elif self.kind == "1L-BilinearRNN":
            h = self.norm(h + self.rnn(h))
        elif self.kind == "2L-Transformer":
            mask = nn.Transformer.generate_square_subsequent_mask(
                seq_len, device=keys.device
            )
            h = self.norm(self.transformer(h, mask=mask, is_causal=True))
        elif self.kind == "2L-Tr-FixedKV5":
            idx = torch.arange(seq_len, device=keys.device)
            allowed = (idx.unsqueeze(0) <= idx.unsqueeze(1)) & (
                (idx.unsqueeze(1) - idx.unsqueeze(0)) < 5
            )
            mask = torch.where(allowed, 0.0, float("-inf"))
            h = self.norm(self.transformer(h, mask=mask))
        return self.head(h[:, -1])


def sample_fact_batch(
    batch_size: int,
    k: int,
    *,
    rtc: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample matched-length [S, Y, S] (RTC) or [FILL, Y, S] (CTR) fact streams."""
    perm = torch.rand(batch_size, k).argsort(dim=1)
    x = torch.randint(0, N_ANS, (batch_size, k))
    s = torch.randint(0, k, (batch_size,))
    targets = x[torch.arange(batch_size), s]

    keys = torch.empty(batch_size, k + 2, dtype=torch.long)
    vals = torch.full((batch_size, k + 2), N_ANS, dtype=torch.long)
    roles = torch.ones(batch_size, k + 2, dtype=torch.long)

    keys[:, 0] = s if rtc else K_MAX
    keys[:, 1 : k + 1] = perm
    keys[:, -1] = s
    vals[:, 1 : k + 1] = x.gather(1, perm)
    roles[:, 0] = 0
    roles[:, -1] = 2
    return keys, vals, roles, targets


def run_job(args: tuple[str, str, int, int]) -> dict[str, Any]:
    """Train and evaluate one dedicated (architecture, template, k, seed) model."""
    arch, template, k, seed = args
    configure_worker_threads()
    arch_idx = ARCHITECTURES.index(arch)
    tpl_idx = 0 if template == "CTR" else 1
    seed_everything(100_000 * arch_idx + 10_000 * tpl_idx + 100 * k + seed)

    rtc = template == "RTC"
    model = FactRecallModel(arch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=TRAIN_STEPS, eta_min=2e-4
    )

    for _ in range(TRAIN_STEPS):
        k_in, v_in, r_in, y = sample_fact_batch(BATCH_SIZE, k, rtc=rtc)
        loss = F.cross_entropy(model(k_in, v_in, r_in), y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

    def eval_split(n_samples: int) -> tuple[torch.Tensor, torch.Tensor]:
        logits_parts: list[torch.Tensor] = []
        target_parts: list[torch.Tensor] = []
        chunk = 512
        with torch.no_grad():
            for start in range(0, n_samples, chunk):
                cur = min(chunk, n_samples - start)
                ki, vi, ri, yi = sample_fact_batch(cur, k, rtc=rtc)
                logits_parts.append(model(ki, vi, ri))
                target_parts.append(yi)
        return torch.cat(logits_parts, dim=0), torch.cat(target_parts, dim=0)

    model.eval()
    l_cal, y_cal = eval_split(2048)
    l_eval, y_eval = eval_split(8192)
    metrics = evaluate_calibrated(l_cal, y_cal, l_eval, y_eval, N_ANS)
    return {
        "architecture": arch,
        "template": template,
        "k": k,
        "seed": seed,
        "n_params": sum(p.numel() for p in model.parameters()),
        "metrics": metrics_to_dict(metrics),
    }


def main() -> None:
    t0 = time.time()
    jobs = [
        (arch, template, k, seed)
        for arch in ARCHITECTURES
        for template in TEMPLATES
        for k in K_VALUES
        for seed in SEEDS
    ]
    # Schedule longest jobs first (LPT) to avoid tail stragglers across workers
    jobs.sort(key=lambda j: (-j[2], j[0] != "1L-BilinearRNN"))
    ctx = multiprocessing.get_context("spawn")
    runs: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=10, mp_context=ctx) as pool:
        futures = [pool.submit(run_job, j) for j in jobs]
        for idx, fut in enumerate(as_completed(futures), start=1):
            runs.append(fut.result())
            if idx % 20 == 0 or idx == len(futures):
                print(
                    f"[exp1] Progress: {idx}/{len(futures)} ({time.time() - t0:.1f}s)",
                    flush=True,
                )

    summary: dict[str, Any] = {}
    for arch in ARCHITECTURES:
        summary[arch] = {}
        for template in TEMPLATES:
            summary[arch][template] = {}
            for k in K_VALUES:
                group = [
                    r
                    for r in runs
                    if r["architecture"] == arch
                    and r["template"] == template
                    and r["k"] == k
                ]
                summary[arch][template][str(k)] = {
                    "mi_nats": summarize_seeds([r["metrics"]["mi_nats"] for r in group]),
                    "accuracy": summarize_seeds(
                        [r["metrics"]["accuracy"] for r in group]
                    ),
                }

    payload = {
        "experiment": "exp1_arch_split",
        "config": {
            "n_ans": N_ANS,
            "h_ans_nats": H_ANS,
            "k_values": K_VALUES,
            "architectures": ARCHITECTURES,
            "templates": TEMPLATES,
            "seeds": SEEDS,
            "d_model": D_MODEL,
            "d_state": D_STATE,
            "train_steps": TRAIN_STEPS,
            "batch_size": BATCH_SIZE,
        },
        "summary": summary,
        "runs": runs,
        "runtime_seconds": round(time.time() - t0, 2),
    }
    out_path = save_results("exp1.json", payload)
    print(f"Saved Experiment 1 results to {out_path} in {payload['runtime_seconds']}s")
    for arch in ARCHITECTURES:
        print(f"\n=== {arch} ===")
        for k in K_VALUES:
            ctr = summary[arch]["CTR"][str(k)]
            rtc = summary[arch]["RTC"][str(k)]
            print(
                f"  k={k:2d} | CTR: MI={ctr['mi_nats']['mean']:.3f}+/-{ctr['mi_nats']['sem']:.3f} "
                f"(acc={ctr['accuracy']['mean']:.3f}) | "
                f"RTC: MI={rtc['mi_nats']['mean']:.3f}+/-{rtc['mi_nats']['sem']:.3f} "
                f"(acc={rtc['accuracy']['mean']:.3f})"
            )


if __name__ == "__main__":
    main()
