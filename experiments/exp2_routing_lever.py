#!/usr/bin/env -S uv run --python 3.12 --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match --with torch>=2.5 --with numpy
"""Experiment 2: Exponential (2^b) pre-routing lever and saturation knee (Prediction 2).

Tests dedicated per-b end-to-end trained neural encoders behind exact discrete
bottlenecks Z in {0..3}^{n_slots} (hard discrete argmax at evaluation; zero
auxiliary C_eff assumptions) on k = 64 uniform independent targets (|A| = 4,
h = ln 4 = 1.3863 nats) across b in {0, 1, 2, 3, 4, 5, 6}:
  - C = 8 bits (n_slots = 4, |Z| = 256, C = 5.5452 nats, knee b* = 4)
  - C = 4 bits (n_slots = 2, |Z| = 16,  C = 2.7726 nats, knee b* = 5)

Strictly enforces (X, Y) indep (S, E) and query-blindness of the encoder:
``encode(x, e)`` never observes the fine selector S, while ``decode(s, z)``
observes only (S, Z).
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

K_TARGETS = 64
N_ANS = 4
H_ANS = math.log(N_ANS)
SLOT_CONFIGS = [2, 4]  # C = 4 bits (b*=5) and C = 8 bits (b*=4)
B_VALUES = list(range(7))
SEEDS = list(range(5))


class DiscreteSlotRouter(nn.Module):
    """Exact |Z| = N_ANS**n_slots pre-routed bottleneck with separated encoder/decoder."""

    def __init__(
        self,
        k: int,
        n_ans: int,
        n_slots: int,
        n_groups: int,
        d_model: int = 32,
    ) -> None:
        super().__init__()
        self.k = k
        self.n_ans = n_ans
        self.n_slots = n_slots
        self.n_groups = n_groups

        # Encoder parameters: depend only on (x, e), never s.
        self.slot_logits = nn.Parameter(0.5 * torch.randn(n_groups, n_slots, k))
        self.val_emb = nn.Embedding(n_ans, d_model)
        self.slot_w = nn.Parameter(
            torch.randn(n_slots, d_model, n_ans) / math.sqrt(d_model)
        )
        self.slot_b = nn.Parameter(torch.zeros(n_slots, n_ans))

        # Decoder parameters: depend only on (s, z).
        self.dec_s = nn.Embedding(k, d_model)
        self.dec_z = nn.Linear(n_slots * n_ans, d_model)
        self.dec_net = nn.Sequential(
            nn.Linear(2 * d_model, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Linear(64, n_ans),
        )

    def encode(
        self,
        x: torch.Tensor,
        e: torch.Tensor,
        *,
        tau_attn: float,
        tau_z: float,
        hard_z: bool,
        eval_hard: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map (x, e) -> discrete bottleneck representation Z without seeing S."""
        attn = torch.softmax(self.slot_logits[e] / tau_attn, dim=-1)  # (B, n_slots, k)
        vals = self.val_emb(x)  # (B, k, d)
        pooled = torch.matmul(attn, vals)  # (B, n_slots, d)
        logits_z = torch.einsum("bsd,sda->bsa", pooled, self.slot_w) + self.slot_b

        codes = logits_z.argmax(dim=-1)  # (B, n_slots) in {0..n_ans-1}
        hard_oh = F.one_hot(codes, num_classes=self.n_ans).float()
        if eval_hard:
            z = hard_oh
        else:
            probs_z = torch.softmax(logits_z / tau_z, dim=-1)
            z = (hard_oh + probs_z - probs_z.detach()) if hard_z else probs_z

        # Encoder-internal anti-collision regularizer (depends only on slot_logits)
        gram = torch.matmul(attn, attn.transpose(-1, -2))
        eye = torch.eye(self.n_slots, device=x.device).unsqueeze(0)
        div_loss = ((gram * (1.0 - eye)) ** 2).mean()
        return z, div_loss, codes

    def decode(self, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Predict X_S from (s, z)."""
        h = torch.cat([self.dec_s(s), self.dec_z(z.flatten(1))], dim=-1)
        return self.dec_net(h)


def run_job(args: tuple[int, int, int]) -> dict[str, Any]:
    """Train and evaluate one dedicated (n_slots, b, seed) router."""
    n_slots, b, seed = args
    configure_worker_threads()
    seed_everything(20_000 * n_slots + 1_000 * b + seed)

    n_groups = 1 << b
    group_size = K_TARGETS // n_groups
    model = DiscreteSlotRouter(
        k=K_TARGETS,
        n_ans=N_ANS,
        n_slots=n_slots,
        n_groups=n_groups,
        d_model=32,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)
    steps = 2600
    batch_size = 512
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=5e-4
    )
    div_weight = 0.5 if group_size > 1 else 0.0

    for step in range(steps):
        frac = step / steps
        tau_attn = max(0.05, 1.5 * (0.05 / 1.5) ** frac)
        tau_z = max(0.10, 1.0 * (0.10 / 1.0) ** frac)
        use_hard = frac >= 0.55

        x = torch.randint(0, N_ANS, (batch_size, K_TARGETS))
        s = torch.randint(0, K_TARGETS, (batch_size,))
        e = s // group_size
        y = x[torch.arange(batch_size), s]

        z, div_loss, _ = model.encode(
            x, e, tau_attn=tau_attn, tau_z=tau_z, hard_z=use_hard
        )
        logits = model.decode(s, z)
        loss = F.cross_entropy(logits, y) + div_weight * div_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

    # Held-out calibration (4096) and test evaluation (16384) with 100% hard discrete Z
    model.eval()
    with torch.no_grad():
        x_cal = torch.randint(0, N_ANS, (4096, K_TARGETS))
        s_cal = torch.randint(0, K_TARGETS, (4096,))
        y_cal = x_cal[torch.arange(4096), s_cal]
        z_cal, _, _ = model.encode(
            x_cal, s_cal // group_size, tau_attn=0.05, tau_z=0.10, hard_z=True, eval_hard=True
        )
        l_cal = model.decode(s_cal, z_cal)

        x_eval = torch.randint(0, N_ANS, (16384, K_TARGETS))
        s_eval = torch.randint(0, K_TARGETS, (16384,))
        y_eval = x_eval[torch.arange(16384), s_eval]
        z_eval, _, codes_eval = model.encode(
            x_eval, s_eval // group_size, tau_attn=0.05, tau_z=0.10, hard_z=True, eval_hard=True
        )
        l_eval = model.decode(s_eval, z_eval)

    # Verify exact discrete alphabet size mechanically
    powers = (N_ANS ** torch.arange(n_slots)).unsqueeze(0)
    flat_codes = (codes_eval * powers).sum(dim=-1)
    n_distinct_codes = int(torch.unique(flat_codes).numel())
    max_alphabet = N_ANS**n_slots
    assert n_distinct_codes <= max_alphabet

    metrics = evaluate_calibrated(l_cal, y_cal, l_eval, y_eval, N_ANS)
    cap_nats = n_slots * H_ANS
    lean_bound = min(H_ANS, (n_groups / K_TARGETS) * cap_nats)
    return {
        "n_slots": n_slots,
        "capacity_bits": 2 * n_slots,
        "capacity_nats": cap_nats,
        "b": b,
        "seed": seed,
        "n_distinct_codes": n_distinct_codes,
        "lean_bound_nats": lean_bound,
        "metrics": metrics_to_dict(metrics),
    }


def main() -> None:
    t0 = time.time()
    jobs = [
        (n_slots, b, seed)
        for n_slots in SLOT_CONFIGS
        for b in B_VALUES
        for seed in SEEDS
    ]
    ctx = multiprocessing.get_context("spawn")
    runs: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=8, mp_context=ctx) as pool:
        futures = [pool.submit(run_job, j) for j in jobs]
        for idx, fut in enumerate(as_completed(futures), start=1):
            runs.append(fut.result())
            if idx % 10 == 0 or idx == len(futures):
                print(
                    f"[exp2] Progress: {idx}/{len(futures)} ({time.time() - t0:.1f}s)",
                    flush=True,
                )

    summary: dict[str, Any] = {}
    for n_slots in SLOT_CONFIGS:
        cap_bits = 2 * n_slots
        cap_nats = n_slots * H_ANS
        key = f"C_{cap_bits}bits"
        summary[key] = {
            "n_slots": n_slots,
            "alphabet_size": N_ANS**n_slots,
            "capacity_nats": cap_nats,
            "knee_b_star": math.ceil(math.log2(K_TARGETS / n_slots)),
            "by_b": {},
        }
        for b in B_VALUES:
            group = [r for r in runs if r["n_slots"] == n_slots and r["b"] == b]
            lean_bound = min(H_ANS, ((1 << b) / K_TARGETS) * cap_nats)
            summary[key]["by_b"][str(b)] = {
                "lean_bound_nats": lean_bound,
                "mi_nats": summarize_seeds([r["metrics"]["mi_nats"] for r in group]),
                "accuracy": summarize_seeds([r["metrics"]["accuracy"] for r in group]),
                "ratio_to_bound": summarize_seeds(
                    [r["metrics"]["mi_nats"] / lean_bound for r in group]
                ),
            }

    payload = {
        "experiment": "exp2_routing_lever",
        "config": {
            "k_targets": K_TARGETS,
            "n_ans": N_ANS,
            "h_ans_nats": H_ANS,
            "slot_configs": SLOT_CONFIGS,
            "b_values": B_VALUES,
            "seeds": SEEDS,
        },
        "summary": summary,
        "runs": runs,
        "runtime_seconds": round(time.time() - t0, 2),
    }
    out_path = save_results("exp2.json", payload)
    print(f"Saved Experiment 2 results to {out_path} in {payload['runtime_seconds']}s")
    for n_slots in SLOT_CONFIGS:
        key = f"C_{2 * n_slots}bits"
        block = summary[key]
        print(
            f"\n=== {key} (|Z|={block['alphabet_size']}, "
            f"C={block['capacity_nats']:.4f} nats, b*={block['knee_b_star']}) ==="
        )
        for b in B_VALUES:
            s = block["by_b"][str(b)]
            mi = s["mi_nats"]
            acc = s["accuracy"]
            ratio = s["ratio_to_bound"]
            print(
                f"  b={b}: MI={mi['mean']:.4f} +/- {mi['sem']:.4f} "
                f"(bound={s['lean_bound_nats']:.4f}, ratio={ratio['mean']:.2f}), "
                f"acc={acc['mean']:.3f} +/- {acc['sem']:.3f}"
            )


if __name__ == "__main__":
    main()
