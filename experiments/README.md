# Synthetic PyTorch Validation Suite (*Routing Compression*)

Self-contained CPU PyTorch scripts empirically testing **Predictions 1–3** of
Section 6.1 of [*Routing Compression*](../docs/routing-compression.tex)
(Prediction 4 tests noisy/skewed clues, natural-text passthrough controls, and
blinded human operators in live workflows and is left for future work). These
scripts belong strictly to the **empirical layer**: they test whether trained
finite-precision neural models and hard-discrete neural bottlenecks obey the
signatures predicted from the machine-checked Lean 4 theorems
(`Complementarity/`, `[B1]`–`[B32]`).

## Scripts

| File | Tests | Summary |
| :--- | :--- | :--- |
| [common.py](common.py) | Shared utilities | Deterministic seeding, single-thread worker pinning, LBFGS post-hoc temperature calibration on held-out validation logits, calibrated MI estimation ($`h - \mathrm{CE}(\text{logits}/T)`$), and JSON serialization. |
| [exp1_arch_split.py](exp1_arch_split.py) | **Prediction 1** | Dedicated matched-compute `[S, Y, S]` (RTC) vs. `[FILL, Y, S]` (CTR) training across $`k \in \{8, 16, 32, 64\}`$ ($\mathrm{TC} = 0$, $\lvert\mathcal{A}\rvert = 4$, 5 seeds) on five architectures: `1L-DiagSSM`, `2L-DiagSSM`, `1L-BilinearRNN`, uncompressed `2L-Transformer`, and fixed-window `2L-Tr-FixedKV5`. |
| [exp2_routing_lever.py](exp2_routing_lever.py) | **Prediction 2** | Dedicated per-$`b`$ end-to-end neural encoders behind exact hard-discrete bottlenecks ($C = 4$ bits, $\lvert\mathcal{Z}\rvert = 16, b^* = 5$ and $C = 8$ bits, $\lvert\mathcal{Z}\rvert = 256, b^* = 4$; zero auxiliary $C_{\mathrm{eff}}$ assumptions) on $k = 64, \lvert\mathcal{A}\rvert = 4$ across $`b \in \{0, \dots, 6\}`$ (5 seeds). |
| [exp3_tc_split.py](exp3_tc_split.py) | **Prediction 3** | Matched-input 9-bit binary-key high-$`\mathrm{TC}`$ (4-bit shared latent rule, $H(U) = 4 \ln 2$) vs. zero-$`\mathrm{TC}`$ corpora on both frozen pretrained MLP weights $W$ (60 scalar params, $`k \in \{8, \dots, 512\}`$, 10 test seeds + 5 pooled calibration runs) and an exact 8-bit query-blind discrete bottleneck ($\lvert\mathcal{Z}\rvert = 256$, $`k \in \{8, \dots, 128\}`$, 5 seeds). |
| [plot_results.py](plot_results.py) | Figure generation | Generates standalone `pgfplots` source [../docs/figs/fig-experiments.tex](../docs/figs/fig-experiments.tex) directly from `results/exp{1,2,3}.json` (zero hand-transcribed coordinates). |
| [verify_bounds.py](verify_bounds.py) | Bound audit | Mechanically checks every individual discrete seed run against the exact Lean 4 ceilings (`[B19]`, `[B20]`, `[B24]`) and Pinsker's excess-accuracy bound. |

## Reproduction

All scripts run on standard CPU hardware using [`uv`](https://docs.astral.sh/uv/)
with CPU-only PyTorch wheels (no GPU required). Pinning OpenMP threads to 1 per
worker avoids spinlock contention on small matrices while parallelizing seeds
cleanly across cores:

```bash
run_torch() {
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --python 3.12 \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match \
    --with 'torch>=2.5' --with numpy python "$@"
}

run_torch experiments/exp1_arch_split.py
run_torch experiments/exp2_routing_lever.py
run_torch experiments/exp3_tc_split.py

uv run --python 3.12 --with numpy python experiments/verify_bounds.py
uv run --python 3.12 --with numpy python experiments/plot_results.py
nix-shell shell.nix --run "make paper2"
```

Precomputed JSON results from the paper run are checked in under
`experiments/results/exp{1,2,3}.json` so `plot_results.py`, `verify_bounds.py`,
and `make paper2` can be verified immediately without re-running training.
