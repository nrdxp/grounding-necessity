# Grounding Necessity

**Machine-checked Lean 4 proofs of what closed statistical models can refine, what they cannot originate, and where empirical information must enter.**

> The Second Law of thermodynamics is to usable energy as the Data Processing Inequality is to empirical signal.
>
> Computation is a refinery, not a mine.

Read the plain-English public essay: **[grounding-necessity.pdf](grounding-necessity.pdf)** (source: [docs/essay.qmd](docs/essay.qmd)).

---

## Core Result

Let $X$ be an unobserved state of reality, $Y = (Y_{\text{train}}, Y_{\text{prompt}})$ the complete empirical input reaching a closed pipeline (pre-training corpora, post-training feedback, and inference prompt—so trained weights $W$ are a lossy compression of $Y_{\text{train}}$), $E$ an external grounding channel (human insight, sensors, experiments, or reality-coupled verifiers), and $Z$ the output.

Any closed computation—arbitrary architecture, parameter count, test-time compute, or finite independent internal randomness $R \perp (X, Y)$—reduces to a stochastic kernel $K(z \mid y)$ satisfying the Markov chain $X \to Y \to Z$ (`of_kernel_with_noise`, `isMarkov_iff_exists_kernel`). No closed step can originate mutual information about $X$ beyond $Y$. Under $X \to (Y, E) \to Z$ (`P.IsMarkov`), any strict empirical gain must be paid nat-for-nat (equivalently, bit-for-bit) by $E$:

$$I(X; Z) - I(X; Y) \le I(X; E \mid Y) \le \ln |\mathcal{E}|.$$

This repository is the probabilistic, quantitative companion to [factoring-trust](https://github.com/Cyphrme/factoring-trust), whose determination face ($\mathsf{D}$) corresponds on finite, full-support spaces and `Bool`-valued claims to the zero-error limit $H(\varphi(R, X) \mid R) = 0$ (`Bridge.lean`).

---

## What Is Mechanized

All definitions live over `[Fintype α]` and `ℝ` (no `MeasureTheory`, no `Convex`, no `ENNReal`), verified in Lean `v4.29.1` with `warningAsError = true`, **zero `sorry`**, **zero custom axioms** (`propext`, `Classical.choice`, `Quot.sound` only), and **zero trust escapes**.

| Module | Headline Declarations | What It Proves |
| :--- | :--- | :--- |
| [Grounding/Defs.lean](Grounding/Defs.lean) | `FinDist`, `Kernel`, `IsMarkov`, `isMarkov_iff_exists_kernel`, `isMarkov_map`, `of_kernel_with_noise` | Finite probability spaces over $\mathbb{R}$, division-free Markov closure, equivalence with stochastic kernels, per-query localization to any target fact $\varphi(X, Y)$, and randomness factoring. |
| [Grounding/TVDpi.lean](Grounding/TVDpi.lean) | `tv_dpi`, `le_cam_coin_flip_ceiling`, `indistinguishable_ceiling`, `le_cam_minimax_error`, `synthetic_chain_tv_mono` | Zero-log contraction of total variation distance, Le Cam's balanced (50/50 prior) accuracy ceiling $\frac{1+\varepsilon}{2}$ and prior-free minimax error floor $\frac{1-\varepsilon}{2}$ for tests $t : \beta \to [0,1]$, and non-expansion along memoryless synthetic chains. |
| [Grounding/InfoTheory.lean](Grounding/InfoTheory.lean) | `kl_nonneg`, `kl_eq_zero_iff`, `log_sum_ineq`, `kl_dpi`, `I_cond_eq_zero_iff_isMarkov` | Elementary finite Shannon theory in nats derived directly from $\ln t \le t - 1$: Gibbs' inequality and equality characterization (under `AbsCont`), Log-Sum inequality, KL-DPI, chain rules, and exact equivalence $I(X; Z \mid Y) = 0 \iff \text{IsMarkov}$. |
| [Grounding/GroundingBounds.lean](Grounding/GroundingBounds.lean) | `mi_dpi`, `cond_entropy_dpi`, `synthetic_augmentation_zero_gain`, `side_channel_conservation`, `grounding_necessity`, `channel_capacity_ceiling`, `action_observation_conservation`, `synthetic_chain_mi_mono` | Mutual-information conservation, zero gain from synthetic data augmentation even when retaining $Y$ ($I(X; Y, Z) = I(X; Y)$), side-channel conservation, channel-capacity ceiling, and the 1-round action–observation bound (closed actions contribute `0` nats; incoming observation $O$ bounds gain by $\ln |\omega|$). |
| [Grounding/Fano.lean](Grounding/Fano.lean) | `fano_base`, `fano_ungrounded`, `fano_ungrounded_floor`, `fano_ungrounded_error_lb`, `fano_ungrounded_error_pos` | Fano's inequality (tight form non-vacuous at $|\alpha| = 2$, relaxed explicit lower bound for $|\alpha| \ge 3$), proving $H(X \mid Y) > 0 \implies P_e > 0$ for exact 0–1 recovery. |
| [Grounding/Refinery.lean](Grounding/Refinery.lean) | `expectedLogLoss_ge_H_cond`, `log_loss_refinery_ceiling`, `SingleCoord`, `refinery_gain_witness` | Formalizes both halves of *"computation is a refinery, not a mine"*: under `CoversSupport`, expected log-loss gain over the true prior never exceeds $I(X; Y)$, while deterministic XOR refinement drops single-coordinate log-loss from $\ge \ln 2$ to $0$ at constant Shannon mutual information. |
| [Grounding/Bridge.lean](Grounding/Bridge.lean) | `H_cond_claim_eq_I_cond`, `H_cond_claim_eq_zero_iff_determinedOnSupport`, `H_cond_claim_eq_zero_iff_determined_of_fullSupport`, `undetermined_forces_error_floor` | Finite `Bool`-valued three-way equivalence $H(\varphi \mid R) = 0 \iff I(\varphi; X \mid R) = 0 \iff \text{DeterminedOnSupport}$ (and $\iff \text{Determined}$ under full support; finite case of `factoring-trust`, Paper 1, Prop. 4.6(1)), plus a uniform kernel-independent Bayes error floor whenever determination fails on support. |
| [Grounding/Boundaries.lean](Grounding/Boundaries.lean) | `deterministic_entailment_zero_bound`, `otp_synergy_counterexample` | Scope-honesty witnesses: when $X = g(Y)$ on support, $H(X \mid Y) = 0$ and $P_e = 0$; a 1-bit One-Time Pad proves conditional closure ($I(X; E \mid Y) = 0$) is strictly stronger than marginal closure ($I(X; E) = 0$). |
| [Audit.lean](Audit.lean) | `#grounding_axiom_scan`, `#grounding_trust_escape_scan`, `#print axioms` | Scans all 294 `Grounding` declarations for foreign axioms, `sorryAx`, and kernel trust escapes (`axiom`, `opaque`, `partial`, `unsafe`, `@[extern]`, `@[implemented_by]`), and prints the axiom footprint of all 35 headline theorems. |

---

## Scope Honesty: Formal Layer vs. Public Essay

This repository enforces a strict separation between two layers:

1. **Formal layer (`Grounding/` + `Audit.lean`):** proves finite passive observational information conservation, deductive refinery limits, and the zero-error bridge to determination. It does **not** prove that computation cannot discover new proofs, code exploits, or strategies already entailed by $Y$ (`deterministic_entailment_zero_bound`, `refinery_gain_witness`), and it does **not** formalize causal actuation or operator governance.
2. **Exposition layer ([docs/essay.qmd](docs/essay.qmd) → [grounding-necessity.pdf](grounding-necessity.pdf)):** translates the checked theorems into plain English and builds practical engineering, provenance, and governance arguments *explicitly on top of* that formal boundary—linking every mathematical claim back to its exact Lean declaration in the Appendix.

---

## Verification & Build

### Verify the Lean 4 proofs and audit gate

```bash
nix-shell lean.nix --run "lake build"
```

`lake build` builds both `Grounding` and `Audit` with `warningAsError = true`. Passing verification prints clean standard axiom footprints (`[propext, Classical.choice, Quot.sound]`) across all 35 headline theorems and confirms all 294 declarations carry zero `sorry`s and zero trust escapes.

### Render the essay PDF and HTML

```bash
nix-shell shell.nix --run "make pdf"
nix-shell shell.nix --run "make html"
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
