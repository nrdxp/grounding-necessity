# Grounding Necessity — project boundary

**Maturity:** `molten` (pre-1.0; refactor and cut freely for minimality and clarity).

## Goal
A small, self-contained, machine-checked Lean 4 artifact and plain-English
public exposition establishing the finite information-theoretic conservation
bounds on closed statistical models: what an ungrounded computation can refine
from its inputs, what it cannot originate beyond the empirical signal already
present in its training-and-prompt inputs (`Y`), and why any strict empirical
information gain must traverse an external grounding channel (`E`).

This repository is the probabilistic, quantitative companion to
`factoring-trust` (whose determination face `D` corresponds on finite
full-support spaces to the zero-error limit `H(φ(R, X) | R) = 0`). It stays
independent so each artifact keeps a minimal trusted base and sharp scope.

## Separation of layers (non-negotiable)
1. **Formal layer (`Grounding/`):** airtight finite mathematics over
   `[Fintype α]` and `ℝ`—passive observational information conservation,
   zero-error bridge, and explicit scope-honesty witnesses (`Boundaries`,
   `Refinery`). It does *not* formalize causal actuation, operator governance,
   or regulatory policy; modeling assumptions (such as `Y = (Y_train, Y_prompt)`,
   with frozen weights `W` compressing `Y_train`) are stated explicitly.
2. **Exposition layer (`README.md` and plain-English public paper/PDF):**
   accessible to a lay reader, policymakers, and engineers; every mathematical
   claim points directly to its checked Lean declaration, and systems-security
   / governance arguments (tool vs. wielder, actuation interfaces, concentration
   of power) are clearly demarcated as arguments built *on top of* the formal
   boundary.

## Formal surface (`Grounding/` + `Audit.lean`)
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
  `synthetic_augmentation_zero_gain`, side-channel budget
  (`I(X; Z) - I(X; Y) ≤ I(X; E | Y)`), grounding necessity, noiseless alphabet
  ceiling, 1-round and `n`-round adaptive action-observation conservation
  (`action_observation_conservation`, `multi_round_action_observation_conservation`),
  synthetic MI non-expansion, and conditional-independence randomness factoring
  (`of_kernel_with_cond_indep_noise`).
- `Grounding/Fano.lean` — Fano's inequality, tight and relaxed ungrounded
  bounds, explicit error lower bound (`|α| ≥ 3`), no zero-error estimator.
- `Grounding/Refinery.lean` — expected log-loss refinery ceiling and unified
  single-coordinate XOR refinery-gain witness (refinery ceiling + refinement gain).
- `Grounding/Bridge.lean` — finite zero-error three-way equivalence
  `H(φ | R) = 0 ↔ I(φ; X | R) = 0 ↔ DeterminedOnSupport` (and `Determined`
  under full support), uniform kernel-independent Bayes error floor, and
  selective-abstention tradeoff / forced abstention (`selective_error_abstain_tradeoff`,
  `undetermined_zero_error_forces_abstain`).
- `Grounding/Boundaries.lean` — `deterministic_entailment_zero_bound` and
  `otp_synergy_counterexample`.
- `Audit.lean` — `#print axioms`, non-empty `#grounding_axiom_scan`, and
  `#grounding_trust_escape_scan`.

## Toolchain, build, acceptance
- Lean `leanprover/lean4:v4.29.1` (pinned in `lean-toolchain`), built via
  `nix-shell lean.nix --run "lake build"` (`defaultTargets = ["Grounding", "Audit"]`,
  `warningAsError = true`).
- Acceptance bar: `lake build` clean with zero warnings, zero `sorry`, zero
  custom axioms (only `propext`, `Classical.choice`, `Quot.sound`), and zero
  trust escapes (`axiom`, `opaque`, `partial`, `unsafe`, `@[extern]`,
  `@[implemented_by]`).
- Paper/PDF renders cleanly via `nix-shell shell.nix` (Quarto + TeXLive).

## Locked Terminology
- Formal engineering term: **learned transducer**.
- Operational analogy: **information refinery** (transforms feedstock already delivered to its intake; distinct from extraction/measurement).
