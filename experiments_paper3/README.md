# Multi-Seed CPU PyTorch Validation Suite (*Witnessing Consensus*)

Self-contained CPU PyTorch scripts empirically testing the four pre-registered
predictions and falsifiers of Paper 3 (*Witnessing Consensus*, Section 6.1;
`Aggregation/`, `C1`–`C30`). Every script runs offline on CPU with deterministic
multi-seed evaluation and is audited mechanically against the exact Lean 4
inequalities by [verify_bounds.py](verify_bounds.py).

## Scripts

| File | Theorems Tested | Summary |
| :--- | :--- | :--- |
| [common.py](common.py) | Shared utilities | Deterministic seeding, single-thread CPU worker pinning, LBFGS post-hoc temperature calibration, calibrated variational MI evaluation, and exact Lean 4 reference formulas (`C8a`, `C22`, `C24b`, `C25`). |
| [exp1_convergence_trap.py](exp1_convergence_trap.py) | `C4`, `C5`, `C6`–`C8b`, `C10` | Bundled offline `scikit-learn` handwritten `digits` ($1{,}797$ real $8 \times 8$ images, odd-vs.-even $X \in \mathrm{Bool}$, zero test-time label noise) across 4 distinct neural architectures (`ConvNet`, `PatchAttention`, `ResMLP`, `GatedGLU`) + single-teacher distilled students (`C5`). **Arm A:** Frozen 8-state top-half perception codebook $U_1$ across $`m \in \{1, 2, 4, 8, 16\}`$ comparing naive-CI pooling ($\Omega(m)$ above exact `C8a`), linear probability averaging, majority voting, calibrated nonlinear meta-aggregation (`C10` + `C4` floor), and complementary top+bottom patches. **Arm B:** Full uncorrupted $8 \times 8$ shared-lake ($`\{0\text{--}7\}`$, $`\{8,9\}`$ blind spot) vs. matched-per-model and matched-union ($\lvert\mathcal{D}_{\mathrm{shared}}\rvert = \lvert\bigcup_j \mathcal{D}_j\rvert = 720$) decorrelated sources measuring exact $m = 4$ verdict-only $\mathrm{TC}(Z \mid X)$ and blind-spot error. |
| [exp2_veto_and_routing.py](exp2_veto_and_routing.py) | `C13b`, `C19a`–`C26b` | Purely structural `BatchedNetlist` combinational Boolean gate tables $R = (C_{\mathrm{spec}}, C_{\mathrm{impl}})$ ($p_0 = 0.70$ equivalence-preserving algebraic rewrites + 3-way ODC dead cones; $0.30$ 1-bit literal polarity faults, identical gate counts/opcodes) with strictly **label-blind** live miter verifier `sound_verify_batched_miter(net_spec, net_impl, w_bits)` and purely netlist-derived partial-cone features (zero oracle labels anywhere). **Part 2A:** 128 independent dual-head challengers trained on 128 disjoint 8-wire circuit draws across $`d \in \{0, \dots, 128\}`$ (unilateral $`\alpha \in \{0.01, 0.05, 0.15\}`$ + empirical inter-challenger correlation, fixed-$`k=3`$, honest proportional quorum `C24c` vs. vote-flag Sybils `C13b`, live miter join under 64 crafted non-triggering decoys, weight-8 blind-spot corners `C21b`, unsound incumbent `C23`). **Part 2B:** $N_{\mathrm{eval}} = 6{,}000$ 16-wire netlists ($K = 64$, budget $r = 2$) with shallow 25-of-109-gate partial-cone taps summarized into a pool-level $k_{\mathrm{clue}}$-bit discrete clue $E$ ($`k_{\mathrm{clue}} \in \{1, 2, 3, 4\}`$), reporting $`\hat{P}_{\mathrm{guess}}^{\mathrm{cv}}`$ and $`\hat{P}_{\mathrm{guess}}^{\mathrm{plug}}`$ with 95% Wilson CIs, unrouted `C26b`, top-$`r`$ upper envelope, and raw, within-pool-centered, and 95% max-stat direct noisy vetoes. |
| [exp3_proxy_and_delegation.py](exp3_proxy_and_delegation.py) | `C9`, `C27`–`C29` | **Part 3A:** Concrete bank of $\lvert\mathcal{C}\rvert = 64$ candidate ASTs over $`\lvert\mathcal{X}_{\mathrm{real}}\rvert = 16`$ 4-bit program specs with a frozen PyTorch reward model $`R_\theta(Y, T_{\mathrm{pub}}, \mathrm{AST})`$ trained on noisy public-test + verbosity-biased preferences ($\le 8$-state exact finite $X_{\mathrm{sim}}$, exact `C9` ceiling and Markov isolation across i.i.d. with-replacement Best-of-$`n`$ rollouts $`n \in \{1, \dots, 64\}`$), demonstrating simultaneous calibrated variational real-MI saturation beneath `C9` AND smooth non-degenerate Goodhart pass@1 rollover, rescued by external edge-case grounding. **Part 3B:** Compact 3-arm 1-bit discrete Gumbel-STE delegation control across $`m \in \{2, 4, 8\}`$ (`C27`–`C28`) plus `C29` coupled-parity control. |
| [verify_bounds.py](verify_bounds.py) | Mechanical audit | Verifies every individual seed run across `results/exp{1,2,3}.json` against all pre-registered Section 6.1 inequalities and falsifiers. |
| [plot_results.py](plot_results.py) | Figure generation | Generates standalone 2×2 `pgfplots` figure [../docs/figs/fig-paper3-experiments.tex](../docs/figs/fig-paper3-experiments.tex) directly from `results/exp{1,2,3}.json`. |

## Reproduction

```bash
run_torch() {
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --python 3.12 \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match \
    --with 'torch>=2.5' --with numpy --with scikit-learn python "$@"
}

run_torch experiments_paper3/exp1_convergence_trap.py
run_torch experiments_paper3/exp2_veto_and_routing.py
run_torch experiments_paper3/exp3_proxy_and_delegation.py

uv run --python 3.12 --with numpy python experiments_paper3/verify_bounds.py
uv run --python 3.12 --with numpy python experiments_paper3/plot_results.py
```

Precomputed JSON results are checked in under
`experiments_paper3/results/exp{1,2,3}.json` so `verify_bounds.py` and
`plot_results.py` can be audited directly without re-running training.
