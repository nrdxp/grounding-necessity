# Synthetic PyTorch Validation Suite (*Witnessing Consensus*)

Self-contained CPU PyTorch scripts empirically testing the quantitative
signatures of Paper 3 (*Witnessing Consensus*, `Aggregation/`, `C1`–`C30`).
These scripts belong strictly to the **empirical layer**: they verify that
trained finite-precision neural judges, challengers, triage routers, adaptive
RLVR agents, and discrete-bottleneck encoders obey the exact conservation,
phase-transition, and delegation bounds machine-checked in Lean 4.

## Scripts

| File | Theorems Tested | Summary |
| :--- | :--- | :--- |
| [common.py](common.py) | Shared utilities | Deterministic seeding, single-thread CPU worker pinning, LBFGS temperature calibration, calibrated MI evaluation, and exact Lean 4 reference formulas (`C8a`, `C22`, `C24b`, `C25`). |
| [exp1_convergence_trap.py](exp1_convergence_trap.py) | `C4`, `C5`, `C6`–`C8b`, `C10` | Trained nonlinear 2-layer MLPs under skewed prior ($p_0 = 0.70$) and asymmetric substrate errors across $m \in \{1, 2, 4, 8, 16, 32\}$ (5 seeds): single-substrate naive CI pooling ($\Omega(m)$ divergence above `C8a`), cloned judges (`C8b`), single-teacher distilled students (`C5`), nonlinear calibrated hard-vote and continuous-logit meta-aggregators (`C10` refinement + `C4` floor), and decorrelated multi-substrate control. |
| [exp2_veto_and_routing.py](exp2_veto_and_routing.py) | `C13b`, `C19`–`C26d` | **Part 2A:** Ensemble of $D_{\max} = 128$ genuinely independent dual-head 2-layer challenger MLPs (zero shared weights; calibration-only thresholds and quorum midpoint $c_{\mathrm{prop}}$) evaluated across $d \in \{0, 1, \dots, 128\}$ with one unmasked sound checker $V$: unilateral noisy veto ($\alpha \in \{0.01, 0.05, 0.15\}$), fixed-$k$ quorum ($k = 3$), honest proportional quorum (`C24c`), observed-pool Sybil-injected proportional quorum ($s \ge \tau_{\mathrm{obs}}$, `C13b`), sound $\alpha = 0$ witness join + live Sybil decoy flood through $V$ (`C19`–`C21`), unseen-mode shared-blind-spot sound join (`C21b`), and unsound incumbent check (`C23`). **Part 2B:** Route-Then-Verify flood defense ($K = 64, r = 2$, live 16-bit witness verification on valid and defective claims) deploying ONE trained neural scorer as unrouted sound verifier (`C26b`), direct noisy veto (uncorrected & Bonferroni), and $b$-bit discrete triage router checking $\min(r, K / 2^b)$ slots inside routed bucket $E$ (`C20`, `C26a`, `C26c`, `C26d`, with unbiased slot-symmetric and cross-fitted $P_{\mathrm{guess}}$). |
| [exp3_proxy_and_delegation.py](exp3_proxy_and_delegation.py) | `C9`, `C27`–`C29` | **Part 3A:** Multi-round adaptive causal sufficient-statistic neural RLVR agents (2-layer GELU policy + belief MLPs over causal action-outcome tallies, exact sufficient statistics for memoryless $\mathrm{BSC}(0.14)$ parity probes) interacting strictly with isolated `ProxyEnv(X_sim)` over $n \in \{1, \dots, 64\}$ rounds (`C9` saturation wall vs. external-grounding control). **Part 3B:** Exact 1-bit discrete bottleneck 3-arm delegation across $m \in \{2, 4, 8\}$ sites (non-delegated hub vs. delegated zero-telemetry protocol vs. delegated central-hub control, matched worst-site training-loss restarts) plus `C29` coupled-action control. |
| [verify_bounds.py](verify_bounds.py) | Mechanical audit | Checks every individual seed run across `results/exp{1,2,3}.json` against the exact Lean 4 inequalities (`C4`, `C5`, `C8a`, `C8b`, `C9`, `C10`, `C13b`, `C20`–`C26b`, `C27`–`C29`) and Pinsker excess-accuracy bounds. |
| [plot_results.py](plot_results.py) | Figure generation | Generates standalone 2×2 `pgfplots` figure [../docs/figs/fig-paper3-experiments.tex](../docs/figs/fig-paper3-experiments.tex) directly from `results/exp{1,2,3}.json` (zero hand-transcribed coordinates). |

## Reproduction

```bash
run_torch() {
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --python 3.12 \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match \
    --with 'torch>=2.5' --with numpy python "$@"
}

run_torch experiments_paper3/exp1_convergence_trap.py
run_torch experiments_paper3/exp2_veto_and_routing.py
run_torch experiments_paper3/exp3_proxy_and_delegation.py

uv run --python 3.12 --with numpy python experiments_paper3/verify_bounds.py
uv run --python 3.12 --with numpy python experiments_paper3/plot_results.py
```

Precomputed JSON results are checked in under
`experiments_paper3/results/exp{1,2,3}.json` so `verify_bounds.py` and
`plot_results.py` can be audited immediately without re-running training.
