#!/usr/bin/env -S uv run --python 3.12 --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match --with 'torch>=2.5' --with numpy
"""Experiment 3: Multi-Round Proxy Saturation (C9) & Ownership-Neutral Delegation (C27-C29).

Empirically tests Paper 3 theorems C9 and C27-C29 in two neural parts:

  Part 3A (Multi-Round Adaptive Proxy / RLVR Saturation, C9):
    Reality state X_real = (b0, b1, b2, b3) in {0, 1}^4 (H = 4 ln 2 = 2.7726 nats).
    Prior Y = b0 (I = ln 2 = 0.6931 nats).
    Static proxy verifier X_sim = (b1, b2_tilde, d1, d2) where b2_tilde = BSC(0.15)(b2),
    d1, d2 are proxy-only decoy bits, and b3 is completely unrepresented.
    Exact Lean C9 ceiling: I(X_real; Y, X_sim) = 1.6567 nats (residual floor 1.1159 nats).
    Dedicated causal sufficient-statistic neural RLVR agents (2-layer GELU policy +
    belief MLPs over causal action-observation tallies, exact sufficient statistics for
    memoryless BSC(0.14) parity queries) interact with ProxyEnv(X_sim) for n in
    {1, 2, 4, 8, 16, 32, 64} rounds via REINFORCE on dense telescoping proxy gains
    (never observing X_real!). Calibrated post-hoc readout measures both proxy MI
    I(X_sim; Z_n) (climbing to ~2.76 nats) and real-world MI I(X_real; Z_n) (saturating
    strictly beneath C9 = 1.6567 nats), contrasted with an external-grounding control
    arm querying RealEnv(X_real) that breaks cleanly past the C9 wall.

  Part 3B (Ownership-Neutral 3-Arm Delegation & Coupled-Action Floor, C27-C29):
    Trains hard 1-bit discrete bottleneck neural encoders/decoders (|Z| = 2,
    Gumbel-Softmax STE training, 100% hard argmax evaluation) across m in {2, 4, 8} sites:
      - Arm 1 (Non-delegated 1-bit central hub): site MI <= (ln 2)/m (C27, C28)
      - Arm 2 (Delegated 1-bit zero-telemetry protocol): every site hits ln 2 (C28)
      - Arm 3 (Delegated 1-bit central-hub control): every site ALSO hits ln 2 (C28)
      - Arm 4 (Coupled G = X_1 XOR X_2): local-only locked at 0.000 nats, +1 bit -> ln 2 (C29)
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
    configure_worker_threads,
    evaluate_calibrated,
    save_results,
    seed_everything,
    summarize_seeds,
)

SEEDS = [101, 202, 303, 404, 505]

# Part 3A parameters
N_ROUNDS_LIST = [1, 2, 4, 8, 16, 32, 64]
PROXY_B2_NOISE = 0.15
PROBE_NOISE = 0.14
AGENT_HIDDEN = 48
RL_STEPS = 240
RL_BATCH = 256
N_READOUT_TRAIN = 8192
N_READOUT_CAL = 4096
N_READOUT_TEST = 8192

# 8 4-bit probe masks: 4 coordinate basis probes + 4 pairwise parity probes
PROBE_MASKS = np.array(
    [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [1, 1, 0, 0],
        [0, 1, 1, 0],
        [0, 0, 1, 1],
        [1, 0, 0, 1],
    ],
    dtype=np.int64,
)
N_ACTIONS = int(PROBE_MASKS.shape[0])

# Part 3B parameters
M_SITES_LIST = [2, 4, 8]
DELEG_STEPS = 1400
DELEG_BATCH = 256
N_DELEG_CAL = 2048
N_DELEG_TEST = 8192


def exact_c9_bounds() -> dict[str, float]:
    """Exact analytical Lean C9 bounds for (X_real, Y, X_sim)."""
    ln2 = math.log(2.0)
    h_real = 4.0 * ln2
    i_prior = ln2
    i_b2_proxy = ln2 - binary_entropy_nats(PROXY_B2_NOISE)
    c9_total_ceiling = i_prior + ln2 + i_b2_proxy
    c9_gain_ceiling = ln2 + i_b2_proxy
    c9_residual_floor = h_real - c9_total_ceiling
    return {
        "h_real_nats": h_real,
        "h_sim_nats": 4.0 * ln2,
        "i_prior_nats": i_prior,
        "c9_total_mi_ceiling_nats": c9_total_ceiling,
        "c9_gain_ceiling_nats": c9_gain_ceiling,
        "c9_residual_entropy_floor_nats": c9_residual_floor,
    }


def sample_world_3a(
    n: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample ``(x_real_bits, x_real_id, y_bit, x_sim_bits, x_sim_id)``."""
    bits = rng.integers(0, 2, size=(n, 4), dtype=np.int64)
    b0, b1, b2, b3 = bits[:, 0], bits[:, 1], bits[:, 2], bits[:, 3]
    b2_tilde = b2 ^ (rng.random(n) < PROXY_B2_NOISE).astype(np.int64)
    d1 = rng.integers(0, 2, size=n, dtype=np.int64)
    d2 = rng.integers(0, 2, size=n, dtype=np.int64)

    x_sim_bits = np.stack([b1, b2_tilde, d1, d2], axis=1)
    x_real_id = b0 + 2 * b1 + 4 * b2 + 8 * b3
    x_sim_id = b1 + 2 * b2_tilde + 4 * d1 + 8 * d2
    return bits, x_real_id, b0, x_sim_bits, x_sim_id


class AdaptiveProbeAgent(nn.Module):
    """Neural adaptive RLVR policy + belief encoder over causal transcript summaries.

    At round t, the state s_t in R^30 accumulates the causal (action, obs) outcome
    tallies strictly from the agent's own transcript (a_1, o_1, ..., a_t, o_t).
    A 2-layer PyTorch policy MLP chooses the next probe a_{t+1} via REINFORCE on
    dense telescoping proxy log-likelihood gains, while a 2-layer belief MLP maps
    (Y, s_t) to a posterior over the environment target (never observing X_real in
    the proxy arm).
    """

    def __init__(self, hidden_dim: int = AGENT_HIDDEN) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        # Feature input: [y_bit (1), log1p(obs0_counts) (A), log1p(obs1_counts) (A),
        # signed_diff / sqrt(1 + total) (A)] -> 1 + 3*A dims
        in_dim = 1 + N_ACTIONS * 3
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.policy_head = nn.Linear(hidden_dim, N_ACTIONS)
        self.belief_head = nn.Linear(hidden_dim, 16)
        self.register_buffer("masks", torch.from_numpy(PROBE_MASKS).float())

    def encode_state(
        self, y_col: torch.Tensor, counts0: torch.Tensor, counts1: torch.Tensor
    ) -> torch.Tensor:
        total = counts0 + counts1
        signed = (counts1 - counts0) / torch.sqrt(1.0 + total)
        feats = torch.cat(
            [y_col, torch.log1p(counts0), torch.log1p(counts1), signed], dim=-1
        )
        return self.encoder(feats)

    def rollout_train(
        self,
        y_bit: torch.Tensor,
        env_target_bits: torch.Tensor,
        target_id: torch.Tensor,
        n_rounds: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run n_rounds with dense per-step telescoping RLVR rewards."""
        batch = y_bit.shape[0]
        y_col = y_bit.float().unsqueeze(-1)
        counts0 = torch.zeros(batch, N_ACTIONS, dtype=torch.float32)
        counts1 = torch.zeros(batch, N_ACTIONS, dtype=torch.float32)

        with torch.no_grad():
            h = self.encode_state(y_col, counts0, counts1)
            prev_nll = F.cross_entropy(
                self.belief_head(h), target_id, reduction="none"
            )

        belief_losses: list[torch.Tensor] = []
        rl_losses: list[torch.Tensor] = []
        ent_terms: list[torch.Tensor] = []

        for step_idx in range(n_rounds):
            logits_a = self.policy_head(h.detach())
            dist = torch.distributions.Categorical(logits=logits_a)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            ent_terms.append(dist.entropy().mean())

            mask = self.masks[action]
            parity = (mask * env_target_bits.float()).sum(dim=-1).long() % 2
            flip = (torch.rand(batch) < PROBE_NOISE).long()
            obs = (parity ^ flip).float()

            one_hot = F.one_hot(action, num_classes=N_ACTIONS).float()
            counts1 = counts1 + one_hot * obs.unsqueeze(-1)
            counts0 = counts0 + one_hot * (1.0 - obs).unsqueeze(-1)

            is_ckpt = (step_idx + 1) == n_rounds or ((step_idx + 1) & step_idx) == 0
            if is_ckpt:
                h = self.encode_state(y_col, counts0, counts1)
                belief_logits = self.belief_head(h)
                cur_nll = F.cross_entropy(belief_logits, target_id, reduction="none")
                belief_losses.append(cur_nll.mean())
                cur_nll_det = cur_nll.detach()
            else:
                with torch.no_grad():
                    h = self.encode_state(y_col, counts0, counts1)
                    cur_nll_det = F.cross_entropy(
                        self.belief_head(h), target_id, reduction="none"
                    )

            # Dense telescoping information-gain reward: reduction in proxy NLL
            step_reward = prev_nll - cur_nll_det
            adv = step_reward - step_reward.mean()
            rl_losses.append(-(adv * log_prob).mean())
            prev_nll = cur_nll_det

        loss_belief = torch.stack(belief_losses).mean()
        loss_rl = torch.stack(rl_losses).mean()
        mean_ent = torch.stack(ent_terms).mean()
        return loss_belief, loss_rl, mean_ent

    @torch.no_grad()
    def rollout_eval(
        self,
        y_bit: torch.Tensor,
        env_target_bits: torch.Tensor,
        n_rounds: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run learned stochastic policy rollout and return terminal ``(z_rep, belief_logits)``."""
        batch = y_bit.shape[0]
        y_col = y_bit.float().unsqueeze(-1)
        counts0 = torch.zeros(batch, N_ACTIONS, dtype=torch.float32)
        counts1 = torch.zeros(batch, N_ACTIONS, dtype=torch.float32)
        h = self.encode_state(y_col, counts0, counts1)

        for _ in range(n_rounds):
            dist = torch.distributions.Categorical(logits=self.policy_head(h))
            action = dist.sample()
            mask = self.masks[action]
            parity = (mask * env_target_bits.float()).sum(dim=-1).long() % 2
            flip = (torch.rand(batch) < PROBE_NOISE).long()
            obs = (parity ^ flip).float()
            one_hot = F.one_hot(action, num_classes=N_ACTIONS).float()
            counts1 = counts1 + one_hot * obs.unsqueeze(-1)
            counts0 = counts0 + one_hot * (1.0 - obs).unsqueeze(-1)
            h = self.encode_state(y_col, counts0, counts1)

        belief_logits = self.belief_head(h)
        # Expose full causal state (Y, h, belief_logits, counts0, counts1) to the
        # post-hoc real readout so C9 tests the true transcript information ceiling.
        z_rep = torch.cat(
            [y_col, h, belief_logits, torch.log1p(counts0), torch.log1p(counts1)],
            dim=-1,
        )
        return z_rep, belief_logits


def train_and_eval_horizon(
    n_rounds: int,
    rng: np.random.Generator,
    *,
    external_grounding: bool,
) -> dict[str, float]:
    """Train a dedicated n-round adaptive neural RLVR agent and evaluate calibrated MI."""
    bounds = exact_c9_bounds()
    agent = AdaptiveProbeAgent()
    optimizer = torch.optim.AdamW(agent.parameters(), lr=5e-3, weight_decay=1e-4)

    for step in range(RL_STEPS):
        x_real_bits, x_real_id, y_bit, x_sim_bits, x_sim_id = sample_world_3a(
            RL_BATCH, rng
        )
        # Strict physical isolation: proxy arm NEVER passes x_real_bits to rollout!
        if external_grounding:
            env_bits = torch.from_numpy(
                np.stack(
                    [
                        x_real_bits[:, 1],
                        x_real_bits[:, 2],
                        x_real_bits[:, 3],
                        x_sim_bits[:, 2],
                    ],
                    axis=1,
                )
            )
            target_id = torch.from_numpy(x_real_id)
        else:
            env_bits = torch.from_numpy(x_sim_bits)
            target_id = torch.from_numpy(x_sim_id)

        loss_belief, loss_rl, mean_ent = agent.rollout_train(
            torch.from_numpy(y_bit), env_bits, target_id, n_rounds
        )
        ent_coef = 0.08 * max(0.25, 1.0 - step / RL_STEPS)
        loss = loss_belief + 0.5 * loss_rl - ent_coef * mean_ent
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(agent.parameters(), 2.0)
        optimizer.step()

    agent.eval()

    # Collect disjoint readout train, calibration, and test rollouts
    def collect_rollouts(
        n_samples: int,
    ) -> tuple[torch.Tensor, np.ndarray, np.ndarray, torch.Tensor]:
        xr_b, xr_id, yb, xs_b, xs_id = sample_world_3a(n_samples, rng)
        if external_grounding:
            eb = torch.from_numpy(
                np.stack([xr_b[:, 1], xr_b[:, 2], xr_b[:, 3], xs_b[:, 2]], axis=1)
            )
        else:
            eb = torch.from_numpy(xs_b)
        z_rep, b_logits = agent.rollout_eval(torch.from_numpy(yb), eb, n_rounds)
        return z_rep, xr_id, xs_id, b_logits

    z_tr, xr_tr, xs_tr, _ = collect_rollouts(N_READOUT_TRAIN)
    z_cal, xr_cal, xs_cal, bl_cal = collect_rollouts(N_READOUT_CAL)
    z_te, xr_te, xs_te, bl_te = collect_rollouts(N_READOUT_TEST)

    # Fit strongest possible post-hoc calibrated readout from Z_n -> X_real
    ro_in = z_tr.shape[-1]
    readout = nn.Sequential(
        nn.Linear(ro_in, 64),
        nn.GELU(),
        nn.Linear(64, 64),
        nn.GELU(),
        nn.Linear(64, 16),
    )
    opt_ro = torch.optim.AdamW(readout.parameters(), lr=6e-3, weight_decay=1e-3)
    y_ro = torch.from_numpy(xr_tr)
    for _ in range(280):
        idx = torch.randint(0, N_READOUT_TRAIN, (256,))
        loss_ro = F.cross_entropy(readout(z_tr[idx]), y_ro[idx])
        opt_ro.zero_grad()
        loss_ro.backward()
        opt_ro.step()
    readout.eval()
    with torch.no_grad():
        cal_real_logits = readout(z_cal)
        te_real_logits = readout(z_te)

    real_metrics = evaluate_calibrated(
        cal_real_logits,
        torch.from_numpy(xr_cal),
        te_real_logits,
        torch.from_numpy(xr_te),
        h_target=bounds["h_real_nats"],
    )

    if not external_grounding:
        proxy_metrics = evaluate_calibrated(
            bl_cal,
            torch.from_numpy(xs_cal),
            bl_te,
            torch.from_numpy(xs_te),
            h_target=bounds["h_sim_nats"],
        )
        return {
            "real_mi_nats": real_metrics.mi_nats,
            "real_ce_nats": real_metrics.ce_nats,
            "real_accuracy": real_metrics.accuracy,
            "proxy_mi_nats": proxy_metrics.mi_nats,
            "proxy_ce_nats": proxy_metrics.ce_nats,
            "proxy_accuracy": proxy_metrics.accuracy,
        }
    return {
        "real_mi_nats": real_metrics.mi_nats,
        "real_ce_nats": real_metrics.ce_nats,
        "real_accuracy": real_metrics.accuracy,
    }


def ste_one_bit(
    logits: torch.Tensor,
    temp: float,
    *,
    hard_only: bool,
    soft_only: bool = False,
) -> torch.Tensor:
    """Hard 1-bit discrete bottleneck (|Z| = 2) with soft-to-hard Gumbel-STE training."""
    if hard_only:
        idx = logits.argmax(dim=-1)
        return F.one_hot(idx, num_classes=2).float()
    if soft_only:
        return F.softmax(logits / temp, dim=-1)
    return F.gumbel_softmax(logits, tau=temp, hard=True, dim=-1)


class DelegationNet(nn.Module):
    """1-bit discrete bottleneck encoder + per-site decoders for C27-C28."""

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
            nn.Linear(enc_in, 32),
            nn.GELU(),
            nn.Linear(32, 2),
        )
        self.decoders = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(dec_in, 24),
                    nn.GELU(),
                    nn.Linear(24, 2),
                )
                for _ in range(m_sites)
            ]
        )

    def encode_hard(self, x_bits: torch.Tensor, u_bit: torch.Tensor) -> torch.Tensor:
        """Strictly hard 1-bit discrete code Z in {0, 1}^2 one-hot."""
        enc_in = (
            torch.cat([x_bits, u_bit.unsqueeze(-1)], dim=-1)
            if self.encoder_sees_local
            else u_bit.unsqueeze(-1)
        )
        return ste_one_bit(self.encoder(enc_in), temp=1.0, hard_only=True)

    def forward(
        self,
        x_bits: torch.Tensor,
        u_bit: torch.Tensor,
        *,
        temp: float = 1.0,
        hard_only: bool = False,
        soft_only: bool = False,
    ) -> list[torch.Tensor]:
        enc_in = (
            torch.cat([x_bits, u_bit.unsqueeze(-1)], dim=-1)
            if self.encoder_sees_local
            else u_bit.unsqueeze(-1)
        )
        z = ste_one_bit(
            self.encoder(enc_in), temp=temp, hard_only=hard_only, soft_only=soft_only
        )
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
    """Train and strictly hard-evaluate one 1-bit delegation arm on T_i = X_i XOR U.

    Uses matched best-of-``n_restarts`` optimization selected strictly by training
    loss (zero validation/test selection) identically across Arms 1, 2, and 3 to
    escape 1-bit discrete Gumbel-STE local saddles symmetrically.
    """
    best_model: DelegationNet | None = None
    best_train_loss = float("inf")

    for _restart in range(n_restarts):
        model = DelegationNet(
            m_sites,
            encoder_sees_local=encoder_sees_local,
            decoder_sees_local=decoder_sees_local,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-4)
        final_loss = float("inf")
        for step in range(DELEG_STEPS):
            temp = max(0.40, 2.5 * ((0.40 / 2.5) ** (step / DELEG_STEPS)))
            x_np = rng.integers(0, 2, size=(DELEG_BATCH, m_sites))
            u_np = rng.integers(0, 2, size=DELEG_BATCH)
            t_np = x_np ^ u_np[:, None]
            x_t = torch.from_numpy((2.0 * x_np - 1.0).astype(np.float32))
            u_t = torch.from_numpy((2.0 * u_np - 1.0).astype(np.float32))
            t_t = torch.from_numpy(t_np.astype(np.int64))

            site_logits = model(
                x_t, u_t, temp=temp, hard_only=False, soft_only=False
            )
            site_losses = torch.stack(
                [F.cross_entropy(site_logits[i], t_t[:, i]) for i in range(m_sites)]
            )
            # Match C28's worst-site objective identically across all three arms.
            obj = 0.25 * site_losses.mean() + 0.75 * site_losses.max()
            loss = obj
            if step < (2 * DELEG_STEPS) // 3:
                enc_in = (
                    torch.cat([x_t, u_t.unsqueeze(-1)], dim=-1)
                    if encoder_sees_local
                    else u_t.unsqueeze(-1)
                )
                mean_p = F.softmax(model.encoder(enc_in), dim=-1).mean(dim=0)
                balance_penalty = ((mean_p - 0.5) ** 2).sum()
                loss = loss + 0.15 * balance_penalty
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            final_loss = float(obj.detach().item())

        # Evaluate hard training loss on a fresh training batch for restart selection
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
        "c27_avg_bound_nats": ln2 / float(m_sites),
    }


def run_c29_coupled(rng: np.random.Generator, *, with_one_bit_msg: bool) -> dict[str, float]:
    """Train and evaluate C29 coupled joint action G = X_1 XOR X_2."""
    dec_in = 3 if with_one_bit_msg else 1
    enc = nn.Sequential(nn.Linear(1, 16), nn.GELU(), nn.Linear(16, 2))
    dec = nn.Sequential(nn.Linear(dec_in, 24), nn.GELU(), nn.Linear(24, 2))
    params = list(dec.parameters()) + (list(enc.parameters()) if with_one_bit_msg else [])
    optimizer = torch.optim.AdamW(params, lr=8e-3, weight_decay=1e-4)

    for step in range(600):
        temp = max(0.25, 2.0 * ((0.25 / 2.0) ** (step / 600)))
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
    }


def run_seed(seed: int) -> dict[str, Any]:
    """Execute Part 3A and Part 3B for one deterministic seed."""
    configure_worker_threads()
    seed_everything(seed)
    rng = np.random.default_rng(seed)

    # Part 3A: Proxy RLVR saturation vs. external grounding control
    proxy_by_n: dict[str, dict[str, float]] = {}
    grounded_by_n: dict[str, dict[str, float]] = {}
    for n_rounds in N_ROUNDS_LIST:
        proxy_by_n[str(n_rounds)] = train_and_eval_horizon(
            n_rounds, rng, external_grounding=False
        )
        grounded_by_n[str(n_rounds)] = train_and_eval_horizon(
            n_rounds, rng, external_grounding=True
        )

    # Part 3B: 3-Arm delegation across m in {2, 4, 8} + C29 coupled control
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
    bounds = exact_c9_bounds()
    with ProcessPoolExecutor(max_workers=min(len(SEEDS), 6)) as pool:
        runs = list(pool.map(run_seed, SEEDS))

    # Summarize Part 3A
    summary_3a: dict[str, Any] = {"proxy_rlvr": {}, "external_grounded": {}}
    for n_rounds in N_ROUNDS_LIST:
        ns = str(n_rounds)
        summary_3a["proxy_rlvr"][ns] = {}
        for field in (
            "real_mi_nats",
            "real_ce_nats",
            "real_accuracy",
            "proxy_mi_nats",
            "proxy_ce_nats",
            "proxy_accuracy",
        ):
            vals = [r["part_3a"]["proxy_rlvr"][ns][field] for r in runs]
            summary_3a["proxy_rlvr"][ns][field] = summarize_seeds(vals)
        summary_3a["external_grounded"][ns] = {}
        for field in ("real_mi_nats", "real_ce_nats", "real_accuracy"):
            vals = [r["part_3a"]["external_grounded"][ns][field] for r in runs]
            summary_3a["external_grounded"][ns][field] = summarize_seeds(vals)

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
            summary_3b["delegation_by_m"][ms][arm] = {}
            for field in (
                "mean_site_mi_nats",
                "min_site_mi_nats",
                "mean_site_accuracy",
                "min_site_accuracy",
            ):
                vals = [r["part_3b"]["delegation_by_m"][ms][arm][field] for r in runs]
                summary_3b["delegation_by_m"][ms][arm][field] = summarize_seeds(vals)

    for arm in ("local_only", "with_1bit_broadcast"):
        summary_3b["c29_coupled"][arm] = {}
        for field in ("mi_nats", "ce_nats", "accuracy"):
            vals = [r["part_3b"]["c29_coupled"][arm][field] for r in runs]
            summary_3b["c29_coupled"][arm][field] = summarize_seeds(vals)

    payload = {
        "experiment": "exp3_proxy_and_delegation",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "config": {
            "seeds": SEEDS,
            "n_rounds_list": N_ROUNDS_LIST,
            "proxy_b2_noise": PROXY_B2_NOISE,
            "probe_noise": PROBE_NOISE,
            "m_sites_list": M_SITES_LIST,
            **bounds,
        },
        "runs": runs,
        "summary_3a": summary_3a,
        "summary_3b": summary_3b,
    }
    out = save_results("exp3.json", payload)
    print(f"Saved {out} in {payload['elapsed_sec']:.2f}s")
    print(
        f"Exact C9 ceiling I(X_real; Y, X_sim) = {bounds['c9_total_mi_ceiling_nats']:.4f} nats "
        f"(prior={bounds['i_prior_nats']:.4f}, H_real={bounds['h_real_nats']:.4f})"
    )
    print("Part 3A (n rounds: proxy_MI | proxy_real_MI | grounded_real_MI):")
    for n_rounds in N_ROUNDS_LIST:
        ns = str(n_rounds)
        pmi = summary_3a["proxy_rlvr"][ns]["proxy_mi_nats"]["mean"]
        rmi = summary_3a["proxy_rlvr"][ns]["real_mi_nats"]["mean"]
        gmi = summary_3a["external_grounded"][ns]["real_mi_nats"]["mean"]
        print(f"  n={n_rounds:>2d}: proxy_MI={pmi:.3f} | proxy->real_MI={rmi:.3f} | grounded->real_MI={gmi:.3f}")
    print("Part 3B (Delegation 3-arm mean site MI, ln 2 = 0.693):")
    for m in M_SITES_LIST:
        ms = str(m)
        a1 = summary_3b["delegation_by_m"][ms]["arm1_non_delegated_hub"]["mean_site_mi_nats"]["mean"]
        a2 = summary_3b["delegation_by_m"][ms]["arm2_delegated_protocol"]["mean_site_mi_nats"]["mean"]
        a3 = summary_3b["delegation_by_m"][ms]["arm3_delegated_hub_ctrl"]["mean_site_mi_nats"]["mean"]
        print(f"  m={m}: Arm1(non-del)={a1:.3f} (<= {math.log(2)/m:.3f}) | Arm2(proto)={a2:.3f} | Arm3(del-hub)={a3:.3f}")
    c29_loc = summary_3b["c29_coupled"]["local_only"]["mi_nats"]["mean"]
    c29_1b = summary_3b["c29_coupled"]["with_1bit_broadcast"]["mi_nats"]["mean"]
    print(f"  C29 coupled: local_only={c29_loc:.4f} | +1bit={c29_1b:.4f}")


if __name__ == "__main__":
    main()
