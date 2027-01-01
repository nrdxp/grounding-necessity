# Grounding Necessity Trilogy — project boundary

**Maturity:** `molten` (pre-1.0; refactor and cut freely for minimality and clarity).

## Goal
A self-contained, machine-checked Lean 4 repository and three companion
manuscripts establishing finite information-theoretic conservation bounds across
the three elementary channel geometries of closed, routed, and multi-agent
statistical computation (**124 audited theorems**, **904 declarations**):

1. **Paper 1 — *Grounding Necessity* (`Grounding/` + `Audit.lean` → `grounding-necessity.pdf`, $1 \to 1$):**
   what an ungrounded computation can refine from its inputs, what it cannot
   originate beyond empirical signal already present in its training-and-prompt
   inputs (`Y`), and why any strict empirical information gain must traverse an
   external grounding channel (`E`) under the **Additive Empirical Tollbooth**
   ($I(X; Z) - I(X; Y) \le I(X; E \mid Y) \le \ln |\mathcal{E}|$).
2. **Paper 2 — *Routing Compression* (`Complementarity/` + `AuditComplementarity.lean` → `routing-compression.pdf`, $k \to 1$):**
   non-commutation of selection and compression under finite-capacity
   bottlenecks—establishing Watanabe total-correlation capacity conservation,
   the **Multiplicative Routing Lever**
   ($I(X_S; Z \mid S) \le \min(C, P_{\mathrm{guess}}(S \mid E)(C + \mathrm{TC}(X)))$),
   the uncompressed blind-selector $H(S)$ floor on $X_S$ alone, and the
   access-bounded $N$-slot clutter witness.
3. **Paper 3 — *Witnessing Consensus* (`Aggregation/` + `AuditAggregation.lean` → `witnessing-consensus.pdf`, $1 \to m \to 1$):**
   correlated multi-agent oversight, static proxy saturation, bare-vote
   impossibility vs. sound witness join-semilattices (**Voucher–Witness
   Aggregation Duality**), **Route-Then-Verify (RTV)** pre-verification triage
   under verifier budget flooding, **observer-relative defeasibility** and
   **bilateral silo blindness**, and finite-capacity delegation topology vs.
   ownership.

This repository is the probabilistic, quantitative companion to
`factoring-trust` (whose determination face `D`, certifiability `C`, and
monotonicity `M` connect on finite full-support spaces to Paper 1's zero-error
limit `H(φ(R, X) | R) = 0` and Paper 3's sound witness gates and record
coarsening). It stays independent so each artifact keeps a minimal trusted base
and sharp scope.

## Separation of layers (non-negotiable)
1. **Formal layer (`Grounding/`, `Complementarity/`, and `Aggregation/`):**
   airtight finite mathematics over `[Fintype α]` and `ℝ`—passive observational
   information conservation, zero-error bridge, routing–compression
   conservation, blind-selector floors, multi-agent correlation and proxy
   ceilings, bare-vote impossibility, sound witness join-semilattices,
   observer-relative defeasibility, Route-Then-Verify triage, delegation
   topology, and explicit scope-honesty witnesses (`Boundaries`, `Refinery`,
   `shared_latent_zero_breadth_penalty`, `ClutterWitness`,
   `refinery_vs_substrate_separation_witness`,
   `sharded_local_protocol_dominance_witness`). It does *not* formalize causal
   actuation, corporate ownership, strategic incentives, normative value
   selection (Hume's seed), dual-use disclosure policy, adaptive/collusive
   Byzantine equivocation, or cognitive models of the human brain; modeling
   assumptions (finite numerical precision for neural bottlenecks,
   `(X, Y) ⊥ (S, E)`, lossless bulk `Y = X` for RTC, static proxy Markov
   isolation) are stated explicitly.
2. **Exposition and empirical layer (`README.md`, `docs/paper.qmd`, `docs/routing-compression.tex`, `docs/witnessing-consensus.tex`, `experiments/`, `experiments_paper3/`):**
   every mathematical claim points directly to its audited Lean tag (`A1`–`A39`
   for Paper 1; `B1`–`B32` for Paper 2; `C1`–`C30` for Paper 3) with
   human-readable mathematical notation in the main body and exact Lean
   translation in Appendix A. Architectural mappings, falsifiable predictions,
   multi-seed CPU PyTorch validations (`experiments/` for Paper 2 Predictions
   1–3; `experiments_paper3/` for Paper 3 Predictions 1–4), live case studies,
   systems-security, and governance arguments are explicitly demarcated as built
   *on top of* the formal boundary.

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

### Paper 2 (`Complementarity/` + `AuditComplementarity.lean` — 32 headline theorems, 197 declarations; frozen)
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

### Paper 3 (`Aggregation/` + `AuditAggregation.lean` — 53 public theorems across `C1`–`C30`, 358 declarations)
- `Aggregation/DualConservation.lean` — conditional & dual Watanabe
  decompositions (`C1`–`C3`), shared-substrate & single-teacher monoculture
  ceilings (`C4`–`C5b`), linear $\Omega(m)$ conditional error coupling and
  naive-pooling log-loss divergence (`C6a`–`C8b`), uniform-in-$n$ static proxy
  RLVR saturation (`C9`), and intra- vs. multi-substrate refinement separation
  (`C10`).
- `Aggregation/VoucherImpossibility.lean` — exact Hamming-count factorization
  (`C11`), Le Cam bare-vote indistinguishability (`C12`), deterministic orbit
  constancy & Sybil quorum collapse (`C13`–`C13b`), shared blind-spot minimax
  floor (`C14`), and unverified kernel-mixing degradation (`C15a`–`C15`).
- `Aggregation/WitnessSemilattice.lean` — sound witness gates, fiber
  determination, two-sided zero-error abstention bridge (`C16`–`C17b`), record
  coarsening sufficiency gap & bilateral silo blindness (`C17c`–`C17d`),
  witness monotonicity vs. provisional survival non-monotonicity
  (`C18a`–`C18b`), idempotent clone-immune join-semilattices (`C19a`–`C21b`),
  noisy veto & $k$-of-$d$ quorum paralysis phase boundary (`C22`–`C25`), and
  Route-Then-Verify triage ceilings & dominance witnesses (`C26a`–`C26d`).
- `Aggregation/TopologyBounds.lean` — $O(1/m)$ non-delegated hub dilution
  (`C27`), 3-arm delegation-vs.-ownership witness (`C28`), coupled global-action
  local floor (`C29`), and uncoded single-shot budget-split concentration
  (`C30`).
- `AuditAggregation.lean` — `#print axioms` (all 53 public theorems),
  `#aggregation_axiom_scan`, and `#aggregation_trust_escape_scan`.

## Toolchain, build, acceptance
- Lean `leanprover/lean4:v4.29.1` (pinned in `lean-toolchain`), built via
  `nix-shell lean.nix --run "lake build"` (`defaultTargets = ["Grounding", "Audit", "Complementarity", "AuditComplementarity", "Aggregation", "AuditAggregation"]`,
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
- Paper 3 (`docs/witnessing-consensus.tex` → `witnessing-consensus.pdf`)
  renders via `nix-shell shell.nix --run "make paper3"` using unmodified
  `docs/tmlr/tmlr.sty`, schematic `docs/figs/fig-aggregation.tex`, and
  standalone `pgfplots` figure `docs/figs/fig-paper3-experiments.tex` generated
  from `experiments_paper3/results/exp{1,2,3}.json` by
  `experiments_paper3/plot_results.py` (audited by
  `experiments_paper3/verify_bounds.py`).

## Locked Terminology
- Formal engineering term: **learned transducer**.
- Operational analogy (Paper 1): **information refinery** (transforms feedstock
  already delivered to its intake; distinct from extraction/measurement).
- Conservation laws: **Additive Empirical Tollbooth** (Paper 1) vs.
  **Multiplicative Routing Lever** (Paper 2) vs. **Voucher–Witness Aggregation
  Duality** (Paper 3); **Compress-Then-Route (CTR)** vs. **Route-Then-Compress
  (RTC)**; **Route-Then-Verify (RTV)**; **observer-relative defeasibility**;
  **bilateral silo blindness**; **clone/Sybil immunity**.
