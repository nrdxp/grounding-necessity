# Grounding Necessity & Routing Compression — project boundary

**Maturity:** `molten` (pre-1.0; refactor and cut freely for minimality and clarity).

## Goal
A small, self-contained, machine-checked Lean 4 repository and two companion
manuscripts establishing finite information-theoretic conservation bounds on
closed and routed statistical models:

1. **Paper 1 — *Grounding Necessity* (`Grounding/` + `Audit.lean` → `grounding-necessity.pdf`):**
   what an ungrounded computation can refine from its inputs, what it cannot
   originate beyond empirical signal already present in its training-and-prompt
   inputs (`Y`), and why any strict empirical information gain must traverse an
   external grounding channel (`E`) under the **Additive Empirical Tollbooth**
   ($I(X; Z) - I(X; Y) \le I(X; E \mid Y) \le \ln |\mathcal{E}|$).
2. **Paper 2 — *Routing Compression* (`Complementarity/` + `AuditComplementarity.lean` → `routing-compression.pdf`):**
   non-commutation of selection and compression under finite-capacity
   bottlenecks—establishing Watanabe total-correlation capacity conservation,
   the **Multiplicative Routing Lever**
   ($I(X_S; Z \mid S) \le \min(C, P_{\mathrm{guess}}(S \mid E)(C + \mathrm{TC}(X)))$),
   the uncompressed blind-selector $H(S)$ floor on $X_S$ alone, and the
   access-bounded $N$-slot clutter witness.

This repository is the probabilistic, quantitative companion to
`factoring-trust` (whose determination face `D` corresponds on finite
full-support spaces to the zero-error limit `H(φ(R, X) | R) = 0`). It stays
independent so each artifact keeps a minimal trusted base and sharp scope.

## Separation of layers (non-negotiable)
1. **Formal layer (`Grounding/` and `Complementarity/`):** airtight finite
   mathematics over `[Fintype α]` and `ℝ`—passive observational information
   conservation, zero-error bridge, routing–compression conservation,
   blind-selector floors, and explicit scope-honesty witnesses (`Boundaries`,
   `Refinery`, `shared_latent_zero_breadth_penalty`, `ClutterWitness`). It does
   *not* formalize causal actuation, operator governance, or cognitive models of
   the human brain; modeling assumptions (finite numerical precision for neural
   bottlenecks, `(X, Y) ⊥ (S, E)`, lossless bulk `Y = X` for RTC) are stated
   explicitly.
2. **Exposition and empirical layer (`README.md`, `docs/paper.qmd`, `docs/routing-compression.tex`, `experiments/`):**
   every mathematical claim points directly to its audited Lean tag (`A1`–`A39`
   for Paper 1; `B1`–`B32` for Paper 2) with human-readable mathematical
   notation in the main body and exact Lean translation in Appendix A.
   Architectural mappings, falsifiable predictions, multi-seed synthetic PyTorch
   validations of Predictions 1–3 (`experiments/`), systems-security, and
   governance arguments are explicitly demarcated as built *on top of* the
   formal boundary.

## Formal surface

### Paper 1 (`Grounding/` + `Audit.lean` — 39 headline theorems, 349 declarations; frozen)
- `Grounding/Defs.lean` — `FinDist`, `Kernel`, division-free `IsMarkov`,
  `isMarkov_iff_exists_kernel`, `isMarkov_map` (per-query localization),
  `of_kernel_with_noise` (randomness factoring).
- `Grounding/TVDpi.lean` — total variation DPI, Le Cam coin-flip ceiling,
  indistinguishability ceiling, minimax error floor, recursive synthetic TV
  non-expansion.
- `Grounding/InfoTheory.lean` — `kl`, `H`, `H_cond`, `I`, `I_cond`, Gibbs'
  inequality (and equality characterization), Log-Sum inequality, KL-DPI,
  `I_cond_eq_zero_iff_isMarkov`.
- `Grounding/GroundingBounds.lean` — MI-DPI, conditional entropy DPI,
  `synthetic_augmentation_zero_gain`, side-channel budget, grounding necessity,
  noiseless alphabet ceiling, 1-round and `n`-round adaptive action-observation
  conservation, synthetic MI non-expansion, and conditional-independence
  randomness factoring (`of_kernel_with_cond_indep_noise`).
- `Grounding/Fano.lean` — Fano's inequality, tight and relaxed ungrounded
  bounds, explicit error lower bound (`|α| ≥ 3`), no zero-error estimator.
- `Grounding/Refinery.lean` — expected log-loss refinery ceiling and unified
  single-coordinate XOR refinery-gain witness.
- `Grounding/Bridge.lean` — finite zero-error three-way equivalence
  `H(φ | R) = 0 ↔ I(φ; X | R) = 0 ↔ DeterminedOnSupport` (and `Determined`
  under full support), uniform kernel-independent Bayes error floor, and
  selective-abstention tradeoff / forced abstention.
- `Grounding/Boundaries.lean` — `deterministic_entailment_zero_bound` and
  `otp_synergy_counterexample`.
- `Audit.lean` — `#print axioms` (`A1`–`A39`), `#grounding_axiom_scan`, and
  `#grounding_trust_escape_scan`.

### Paper 2 (`Complementarity/` + `AuditComplementarity.lean` — 32 headline theorems, 197 declarations)
- `Complementarity/TotalCorrelation.lean` — `prodMarginals`, `TC`, `TC_cond`,
  `sum_I_eq`, `capacity_conservation`, `sum_H_cond_ge`, `exists_I_le_avg`,
  `exists_H_cond_pos_and_fano` (`B1`–`B13`).
- `Complementarity/RoutingCapacity.lean` — `indep_pair_iff_indep_and_markov`,
  `pGuess`, `ctr_capacity_ceiling`, `routing_capacity_conservation`,
  `ctr_log_loss_floor`, `ctr_fano_floor`, `rtc_achievability`,
  `bucket_routing_tightness`, `non_commutation_gap`,
  `shared_latent_zero_breadth_penalty` (`B14`–`B26`).
- `Complementarity/RoutingFloor.lean` — `CoordDistinguishable`,
  `blind_selector_zero_error_forces_H_S`,
  `blind_selector_insufficient_forces_error`,
  `ungrounded_active_target_collision_floor` (`B27`–`B29`).
- `Complementarity/ClutterWitness.lean` — `clutter_shannon_invariance`,
  `clutter_static_slot_budget_floor`, `clutter_routed_one_slot_zero_loss`
  (`B30`–`B32`).
- `AuditComplementarity.lean` — `#print axioms` (`B1`–`B32`),
  `#complementarity_axiom_scan`, and `#complementarity_trust_escape_scan`.

## Toolchain, build, acceptance
- Lean `leanprover/lean4:v4.29.1` (pinned in `lean-toolchain`), built via
  `nix-shell lean.nix --run "lake build"` (`defaultTargets = ["Grounding", "Audit", "Complementarity", "AuditComplementarity"]`,
  `warningAsError = true`).
- Acceptance bar: `lake build` clean with zero warnings, zero `sorry`, zero
  custom axioms (only `propext`, `Classical.choice`, `Quot.sound`), and zero
  trust escapes (`axiom`, `opaque`, `partial`, `unsafe`, `@[extern]`,
  `@[implemented_by]`).
- Paper 1 (`docs/paper.qmd` → `grounding-necessity.pdf`) renders via
  `nix-shell shell.nix --run "make pdf"` (Quarto + LuaLaTeX).
- Paper 2 (`docs/routing-compression.tex` → `routing-compression.pdf`) renders
  via `nix-shell shell.nix --run "make paper2"` using unmodified TMLR style
  files in `docs/tmlr/` (`tmlr.sty` margins/typography must not be altered) and
  standalone `pgfplots` figure `docs/figs/fig-experiments.tex` generated from
  `experiments/results/exp{1,2,3}.json` by `experiments/plot_results.py`
  (audited by `experiments/verify_bounds.py`).

## Locked Terminology
- Formal engineering term: **learned transducer**.
- Operational analogy (Paper 1): **information refinery** (transforms feedstock
  already delivered to its intake; distinct from extraction/measurement).
- Conservation laws: **Additive Empirical Tollbooth** (Paper 1) vs.
  **Multiplicative Routing Lever** (Paper 2); **Compress-Then-Route (CTR)** vs.
  **Route-Then-Compress (RTC)**.
