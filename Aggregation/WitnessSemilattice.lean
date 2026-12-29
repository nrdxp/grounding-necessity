import Grounding.Bridge
import Complementarity.RoutingCapacity
import Aggregation.VoucherImpossibility
import Mathlib.Topology.Instances.Real.Lemmas
import Mathlib.Analysis.SpecificLimits.Basic

/-!
# Aggregation.WitnessSemilattice — Two-Sided Sound Witnesses, Join-Semilattice Dominance,
  the `α = 0` Phase Transition, and Route-Then-Verify Flood Defense

Connects `Grounding.Bridge` (`DeterminedOnSupport`, `selectiveErr`, `abstainProb`) and
`Complementarity.RoutingCapacity` (`pGuess`) to multi-agent verification and aggregation:

* `IsSoundWitness` (`IsSoundCertifier := IsSoundWitness true`,
  `IsSoundRefuter := IsSoundWitness false`) & `soundWitness_implies_determined_on_fiber` (`C16`) —
  the two one-sided sound admission endpoints (Bounded/Mathematical `β = 0` vs.
  Defeasible/Scientific `α = 0`), each forcing fiber-wise `DeterminedOnSupport` when a
  witness fires, and together yielding `H(φ | R) = 0` via `Grounding.Bridge`.
* `ambiguous_fiber_blocks_both_closed_gates` & `twoSided_soundGate_abstention_bridge` (`C17`) —
  Paper 1 Grounding Honesty + direct `Grounding.Bridge` selective-abstention bridge:
  on any undetermined fiber `r`, *neither* closed sound gate can fire, and any two-sided
  sound witness gate on `R` has `selectiveErr = 0` and must abstain with probability `1`
  on every ambiguous record (`c ≤ abstainProb`).
* `soundWitness_monotone_under_extension` (`C18`) — Support-Shrinking Monotonicity under
  `AbsCont` (covering both joint record extensions `R ↦ (R, E)` and conditioned posteriors),
  contrasted with `provisional_unrefuted_nonmonotone_witness`.
* `joinWitnessOn` & `joinWitnessOn_image_invariance` / `joinWitness_clone_invariance` (`C19`) —
  algebraic Sybil/clone immunity (`v ∨ v = v`) for join-semilattice aggregation over any
  subset `S : Finset ι`.
* `joinWitnessOn_zero_false_alarm` (`C20`) — unified zero-false-alarm theorem parameterized
  by target truth value `b : Bool` and arbitrary noisy router `A : E → Finset ι`: covers
  sound refutation (`α = 0`), sound certification (`β = 0`), AND pre-verification routing
  in one universal law.
* `joinRefute_exponential_defect_suppression` (`C21`) — heterogeneous `indepBernoulli`
  challengers (`q_j ≥ q`) drive missed-defect probability to
  `p_mono · ∏ j, (1 - q_j) ≤ p_mono · (1 - q)^d`.
* `noisy_veto_risk_eq` (`C22`), `veto_zero_error_iff_sound` (`C23`),
  `unsound_veto_floor_and_paralysis` + `fixed_quorum_unsound_veto_paralysis` (`C24`), and
  `unsound_veto_threshold_and_turning_point` (`C25`) — exact `α = 0` vs. `α > 0` phase
  transition: `lim_{d→∞} R_veto(d) = 0 ↔ α = 0`, strictly positive uniform floor
  `0 < min((1 - p₀) p_mono, p₀ α)`, asymptotic vetocracy paralysis `→ p₀` (persisting even
  for any fixed `k`-of-`d` quorum `k ≥ 1`!), exact `d = 1` likelihood-ratio threshold,
  and least finite optimal challenger horizon `D`.
* `route_then_verify_asymmetry`, `route_then_verify_card_ceiling`,
  `verifier_budget_flooding_floor`, and `bucket_triage_dominance_witness` (`C26`) —
  Brandolini/Sybil flooding ceiling (`≤ r / K` unrouted, `≤ min 1 (r · P_guess(S | E)) ≤
  min 1 (r · |E| · M)` routed) and exact `m`-bucket dominance witness achieving
  `min 1 (r / b)` detection while preserving `α = 0` via `C20`.
-/

namespace Aggregation

open Grounding Complementarity Filter Topology

noncomputable section

variable {R X W E ι : Type*}
variable [Fintype R] [Fintype X] [Fintype W] [Fintype E] [Fintype ι] [DecidableEq ι]

/-- Unified one-sided sound witness predicate targeting truth value `b : Bool`:
    an accepted witness `V r π = true` guarantees `φ r x = b` everywhere on the
    positive-probability support of fiber `r`. -/
def IsSoundWitness (b : Bool) (P : FinDist (R × X)) (φ : R → X → Bool) (V : R → W → Bool) :
    Prop :=
  ∀ r π, V r π = true → ∀ x, 0 < P.prob (r, x) → φ r x = b

/-- One-sided sound certification gate (Bounded / Mathematical endpoint, `β = 0`). -/
abbrev IsSoundCertifier (P : FinDist (R × X)) (φ : R → X → Bool) (V : R → W → Bool) : Prop :=
  IsSoundWitness true P φ V

/-- One-sided sound refutation gate (Defeasible / Scientific endpoint, `α = 0`). -/
abbrev IsSoundRefuter (P : FinDist (R × X)) (φ : R → X → Bool) (V : R → W → Bool) : Prop :=
  IsSoundWitness false P φ V

/-- Exact Boolean duality between sound refuters and sound certifiers. -/
theorem isSoundRefuter_iff_certifier_not (P : FinDist (R × X)) (φ : R → X → Bool)
    (V : R → W → Bool) :
    IsSoundRefuter P φ V ↔ IsSoundCertifier P (fun r x => !(φ r x)) V := by
  sorry

/-- **C16 — Two-Sided Sound Witness Determination Bridge (`Grounding.Bridge`):**
    1. Whenever `IsSoundWitness b P φ V` accepts `(r, π)`, `φ r x = b` is constant on
       `supp(P_{X | R = r})`.
    2. If every positive-probability record `r` admits either a sound certifying witness
       or a sound refuting witness, then `DeterminedOnSupport P φ` and
       `H_cond (claimDist P φ) = 0`. -/
theorem soundWitness_implies_determined_on_fiber
    (P : FinDist (R × X)) (φ : R → X → Bool) (V_c V_r : R → W → Bool)
    (hc : IsSoundCertifier P φ V_c) (hr : IsSoundRefuter P φ V_r) :
    (∀ (b : Bool) (V : R → W → Bool), IsSoundWitness b P φ V →
      ∀ r π, V r π = true →
        ∀ x₁ x₂, 0 < P.prob (r, x₁) → 0 < P.prob (r, x₂) → φ r x₁ = b ∧ φ r x₁ = φ r x₂) ∧
    ((∀ r, 0 < P.fst.prob r → (∃ π, V_c r π = true) ∨ (∃ π, V_r r π = true)) →
      DeterminedOnSupport P φ ∧ H_cond (claimDist P φ) = 0) := by
  sorry

/-- **C17a — Grounding Honesty of Closed Sound Gates:** on any record fiber `r` where
    `φ(r, X)` is undetermined on support (positive probability for both `true` and `false`),
    *neither* a closed sound certifier *nor* a closed sound refuter can accept any witness.
    Sound empirical certification or refutation strictly requires extending `R` with an
    external grounding observation `E_ver`. -/
theorem ambiguous_fiber_blocks_both_closed_gates
    (P : FinDist (R × X)) (φ : R → X → Bool) (V_c V_r : R → W → Bool)
    (hc : IsSoundCertifier P φ V_c) (hr : IsSoundRefuter P φ V_r)
    (r : R) (x₁ x₂ : X)
    (h1 : 0 < P.prob (r, x₁)) (h2 : 0 < P.prob (r, x₂)) (hne : φ r x₁ ≠ φ r x₂) :
    (∀ π, V_c r π = false) ∧ (∀ π, V_r r π = false) := by
  sorry

/-- **C17b — Direct Selective-Abstention Bridge (`Grounding.Bridge`):**
    any selective gate `K : Kernel R (Option Bool)` that commits to `some true` only on
    records admitting a sound certifying witness `V_c` and commits to `some false` only
    on records admitting a sound refuting witness `V_r` achieves `selectiveErr P φ K = 0`;
    consequently, whenever `¬ DeterminedOnSupport P φ`, there is a strictly positive
    floor `c > 0` depending only on `(P, φ)` such that every such gate abstains with
    probability `1` on every ambiguous record and satisfies `c ≤ abstainProb P K`. -/
theorem twoSided_soundGate_abstention_bridge
    (P : FinDist (R × X)) (φ : R → X → Bool) (V_c V_r : R → W → Bool)
    (hc : IsSoundCertifier P φ V_c) (hr : IsSoundRefuter P φ V_r)
    (hnd : ¬ DeterminedOnSupport P φ) :
    ∃ c > 0, ∀ K : Kernel R (Option Bool),
      (∀ r, 0 < K.trans r (some true) → ∃ π, V_c r π = true) →
      (∀ r, 0 < K.trans r (some false) → ∃ π, V_r r π = true) →
      selectiveErr P φ K = 0 ∧
      (∀ r, 0 < (claimDist P φ).prob (true, r) → 0 < (claimDist P φ).prob (false, r) →
        K.trans r none = 1) ∧
      c ≤ abstainProb P K := by
  sorry

/-- **C18a — Support-Shrinking Monotonicity Under Record Extension & Conditioning (`M`):**
    whenever `P_ext : FinDist ((R × E) × X)` has `(R, X)` marginal absolutely continuous
    with respect to `P` (covering both marginal-preserving joint extensions `R ↦ (R, E)`
    and conditioned posteriors `P(· | E = e₀)`), any sound witness gate on `R` remains
    sound on `(R, E)`. -/
theorem soundWitness_monotone_under_extension
    (b : Bool) (P : FinDist (R × X)) (P_ext : FinDist ((R × E) × X))
    (hsupp : (P_ext.map (fun ((r, _), x) => (r, x))).AbsCont P)
    (φ : R → X → Bool) (V : R → W → Bool) :
    IsSoundWitness b P φ V →
      IsSoundWitness b P_ext (fun (r, _) x => φ r x) (fun (r, _) π => V r π) := by
  sorry

/-- **C18b — Non-Monotonicity Witness for Provisional "Unrefuted" Status:**
    an ambiguous record `r` blocks every closed sound refuter on `R`, yet an extension
    `(r, e)` shrinks support into a false fiber where a sound refuter fires. -/
theorem provisional_unrefuted_nonmonotone_witness :
    ∃ (P_ext : FinDist ((Unit × Bool) × Bool)) (φ : Unit → Bool → Bool)
      (V_ext : (Unit × Bool) → Unit → Bool),
      let P := P_ext.map (fun ((r, _), x) => (r, x))
      (∀ (V : Unit → Unit → Bool), IsSoundRefuter P φ V → ∀ π, V () π = false) ∧
      IsSoundRefuter P_ext (fun (r, _) x => φ r x) V_ext ∧
      ∃ e : Bool, 0 < P_ext.fst.prob ((), e) ∧ V_ext ((), e) () = true := by
  sorry

/-- Unified join-semilattice witness aggregation over an inspected subset `S : Finset ι`:
    `⋁_{j ∈ S} V(r, z_j)`. Specializes to full-pool `joinWitness` (`S = Finset.univ`)
    and routed `r`-budget verification (`S = A e`). -/
def joinWitnessOn {ι : Type*} (V : R → W → Bool) (S : Finset ι)
    (r : R) (z : ι → W) : Bool :=
  decide (∃ j ∈ S, V r (z j) = true)

/-- Full-pool join-semilattice aggregation across `n` candidate witnesses. -/
abbrev joinWitness {n : ℕ} (V : R → W → Bool) (r : R) (z : Fin n → W) : Bool :=
  joinWitnessOn V Finset.univ r z

/-- **C19a — Idempotent Join-Semilattice Image Invariance (`v ∨ v = v`):**
    any two inspected subsets and witness tuples with the same image of distinct witnesses
    produce the exact same join-semilattice output (giving clone invariance, deduplication,
    and permutation invariance in one law). -/
theorem joinWitnessOn_image_invariance {ι₁ ι₂ : Type*}
    (V : R → W → Bool) (r : R)
    (S₁ : Finset ι₁) (z₁ : ι₁ → W) (S₂ : Finset ι₂) (z₂ : ι₂ → W)
    (himg : ∀ π, (∃ j ∈ S₁, z₁ j = π) ↔ (∃ k ∈ S₂, z₂ k = π)) :
    joinWitnessOn V S₁ r z₁ = joinWitnessOn V S₂ r z₂ := by
  sorry

/-- **C19b — Concrete `m₀`-Clone Immunity Corollary:** duplicating a monoculture agent
    `m₀ ≥ 1` times alongside `d` challengers leaves the join-semilattice output identical
    to keeping `1` copy alongside those `d` challengers. -/
theorem joinWitness_clone_invariance {m₀ d : ℕ} (hm₀ : 1 ≤ m₀)
    (V : R → W → Bool) (r : R) (w₀ : W) (chal : Fin d → W) :
    joinWitness V r (fun k : Fin (m₀ + d) =>
        if h : k.1 < m₀ then w₀ else chal ⟨k.1 - m₀, by omega⟩) =
      joinWitness V r (fun k : Fin (1 + d) =>
        if h : k.1 < 1 then w₀ else chal ⟨k.1 - 1, by omega⟩) := by
  sorry

/-- **C20 — Unified Zero-False-Alarm Immunity (Refutation, Certification, & Routed Triage):**
    under `IsSoundWitness b P φ V`, for *any* index set `ι`, *any* arbitrary noisy router
    `A : E → Finset ι` (including full-pool `A _ = Finset.univ`), and *any* joint law `Q`
    whose `(R, X)` marginal equals `P`, the probability that `joinWitnessOn V (A e) r z`
    fires on a state where `φ r x = !b` is identically `0`.
    - `b = false` (`IsSoundRefuter`): zero false rejections (`α = 0`), preserved under
      arbitrary noisy pre-verification routing `A` and arbitrary ungrounded challengers.
    - `b = true` (`IsSoundCertifier`): zero false acceptances (`β = 0`), preserved under
      arbitrary clones and noisy routing. -/
theorem joinWitnessOn_zero_false_alarm
    (b : Bool) (P : FinDist (R × X)) (Q : FinDist ((R × X) × E × (ι → W)))
    (hmarg : Q.fst = P) (φ : R → X → Bool) (V : R → W → Bool)
    (hV : IsSoundWitness b P φ V) (A : E → Finset ι) :
    (∑ p : (R × X) × E × (ι → W),
      if φ p.1.1 p.1.2 = !b ∧ joinWitnessOn V (A p.2.1) p.1.1 p.2.2 = true
      then Q.prob p else 0) = 0 := by
  sorry

/-- Independent heterogeneous Bernoulli product over `Fin d → Bool` with per-coordinate
    success probabilities `q_chal : Fin d → ℝ`. -/
def indepBernoulli (d : ℕ) (q_chal : Fin d → ℝ)
    (hq0 : ∀ j, 0 ≤ q_chal j) (hq1 : ∀ j, q_chal j ≤ 1) : FinDist (Fin d → Bool) where
  prob v := ∏ j : Fin d, if v j then q_chal j else 1 - q_chal j
  nonneg := by sorry
  sum_eq_one := by sorry

/-- **C21 — Exponential Defect Suppression Under Heterogeneous Independent Challengers:**
    on a defective state where a monoculture substrate misses with probability `p_mono`
    and `d` conditionally independent challengers each discover a valid witness with
    probability `q_chal j ≥ q`, the exact missed-defect probability equals
    `p_mono · ∏ j, (1 - q_chal j)` and is bounded above by `p_mono · (1 - q)^d`. -/
theorem joinRefute_exponential_defect_suppression (d : ℕ)
    (p_mono : ℝ) (hm0 : 0 ≤ p_mono) (hm1 : p_mono ≤ 1)
    (q : ℝ) (q_chal : Fin d → ℝ)
    (hq_lo : ∀ j, q ≤ q_chal j) (hq0 : ∀ j, 0 ≤ q_chal j) (hq1 : ∀ j, q_chal j ≤ 1) :
    let P_mono : FinDist Bool :=
      { prob := fun m => if m then 1 - p_mono else p_mono
        nonneg := fun m => by cases m <;> dsimp <;> linarith
        sum_eq_one := by simp }
    let Q := P_mono.prod (indepBernoulli d q_chal hq0 hq1)
    let missProb := ∑ p : Bool × (Fin d → Bool),
      if p.1 = false ∧ decide (∃ j : Fin d, p.2 j = true) = false then Q.prob p else 0
    missProb = p_mono * (∏ j : Fin d, (1 - q_chal j)) ∧
      missProb ≤ p_mono * (1 - q) ^ d := by
  sorry

/-- Exact Bayes risk of unilateral veto across `d` independent challengers with
    valid prior `p₀`, monoculture defect-miss rate `p_mono`, per-challenger false
    refutation rate `α`, and per-challenger defect detection rate `q`. -/
def noisyVetoRisk (p₀ p_mono α q : ℝ) (d : ℕ) : ℝ :=
  p₀ * (1 - (1 - α) ^ d) + (1 - p₀) * p_mono * (1 - q) ^ d

/-- Finite joint model `(valid : Bool, mono_refutes : Bool, chal_refutes : Fin d → Bool)`
    for unilateral veto under false-refutation rate `α` and detection rate `q`. -/
def noisyVetoDist (d : ℕ) (p₀ p_mono α q : ℝ)
    (hp₀0 : 0 ≤ p₀) (hp₀1 : p₀ ≤ 1)
    (hm0 : 0 ≤ p_mono) (hm1 : p_mono ≤ 1)
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hq0 : 0 ≤ q) (hq1 : q ≤ 1) :
    FinDist (Bool × Bool × (Fin d → Bool)) where
  prob := fun (valid, mono, chal) =>
    if valid then
      p₀ * (if mono then 0 else 1) * (indepBernoulli d (fun _ => α) (fun _ => hα0) (fun _ => hα1)).prob chal
    else
      (1 - p₀) * (if mono then 1 - p_mono else p_mono) *
        (indepBernoulli d (fun _ => q) (fun _ => hq0) (fun _ => hq1)).prob chal
  nonneg := by sorry
  sum_eq_one := by sorry

/-- **C22 — Exact Noisy-Veto Risk Identity:** over `noisyVetoDist`, the exact error
    probability of unilateral veto (`mono ∨ ⋁ j chal_j`) equals `noisyVetoRisk p₀ p_mono α q d`. -/
theorem noisy_veto_risk_eq (d : ℕ) (p₀ p_mono α q : ℝ)
    (hp₀0 : 0 ≤ p₀) (hp₀1 : p₀ ≤ 1)
    (hm0 : 0 ≤ p_mono) (hm1 : p_mono ≤ 1)
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hq0 : 0 ≤ q) (hq1 : q ≤ 1) :
    let Q := noisyVetoDist d p₀ p_mono α q hp₀0 hp₀1 hm0 hm1 hα0 hα1 hq0 hq1
    (∑ p : Bool × Bool × (Fin d → Bool),
      let veto := p.2.1 || decide (∃ j : Fin d, p.2.2 j = true)
      if (p.1 = true ∧ veto = true) ∨ (p.1 = false ∧ veto = false) then Q.prob p else 0) =
      noisyVetoRisk p₀ p_mono α q d := by
  sorry

/-- **C23 — Sharp `α = 0` Bifurcation Theorem:** open unilateral refutation drives
    error to `0` as challengers `d → ∞` *if and only if* the gate is strictly sound
    (`α = 0`). -/
theorem veto_zero_error_iff_sound (p₀ p_mono α q : ℝ)
    (hp₀0 : 0 < p₀) (hα0 : 0 ≤ α) (hα1 : α ≤ 1) (hq0 : 0 < q) (hq1 : q ≤ 1) :
    Tendsto (noisyVetoRisk p₀ p_mono α q) atTop (𝓝 0) ↔ α = 0 := by
  sorry

/-- **C24a — Unsound Veto Strictly Positive Floor & Asymptotic Vetocracy Collapse:**
    for any unsound gate (`α > 0`):
    1. Error stays uniformly bounded above `0` for all `d`:
       `0 < min ((1 - p₀) * p_mono) (p₀ * α) ≤ noisyVetoRisk p₀ p_mono α q d`.
    2. As `d → ∞`, unilateral veto collapses to rejecting every valid claim (`→ p₀`). -/
theorem unsound_veto_floor_and_paralysis (p₀ p_mono α q : ℝ)
    (hp₀0 : 0 < p₀) (hp₀1 : p₀ < 1) (hm0 : 0 < p_mono)
    (hα0 : 0 < α) (hα1 : α ≤ 1) (hq0 : 0 < q) (hq1 : q ≤ 1) :
    0 < min ((1 - p₀) * p_mono) (p₀ * α) ∧
    (∀ d : ℕ, min ((1 - p₀) * p_mono) (p₀ * α) ≤ noisyVetoRisk p₀ p_mono α q d) ∧
    Tendsto (noisyVetoRisk p₀ p_mono α q) atTop (𝓝 p₀) := by
  sorry

/-- Exact probability that at least `k` of `d` i.i.d. `Bernoulli(p)` challengers fire. -/
def quorumFireProb (k : ℕ) (p : ℝ) (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (d : ℕ) : ℝ :=
  ∑ v : Fin d → Bool,
    if k ≤ (voteCount v).1 then (indepBernoulli d (fun _ => p) (fun _ => hp0) (fun _ => hp1)).prob v
    else 0

/-- **C24b — Fixed-Quorum `k`-of-`d` Unsound Veto Still Collapses (`→ p₀`):**
    raising the veto quorum from `1` to any fixed `k : ℕ` does *not* rescue an unsound
    gate (`α > 0`) as open challengers `d → ∞`: `P(Bin(d, α) ≥ k) → 1` and
    `P(Bin(d, q) < k) → 0`, so total Bayes risk still converges to `p₀` (avoiding
    paralysis when `α > 0` requires a fractional quorum `k / d ∈ (α, q)`, not fixed `k`). -/
theorem fixed_quorum_unsound_veto_paralysis (k : ℕ) (p₀ p_mono α q : ℝ)
    (hα0 : 0 < α) (hα1 : α ≤ 1) (hq0 : 0 < q) (hq1 : q ≤ 1) :
    Tendsto (fun d => p₀ * quorumFireProb k α hα0.le hα1 d +
        (1 - p₀) * p_mono * (1 - quorumFireProb k q hq0.le hq1 d)) atTop (𝓝 p₀) := by
  sorry

/-- **C25 — Exact Improvement Threshold & Least Finite Optimal Challenger Horizon:**
    1. Adding a first challenger reduces risk iff `p₀ · α < (1 - p₀) · p_mono · q`.
    2. Whenever `0 < α < q ≤ 1` and `p₀ · α < (1 - p₀) · p_mono · q`, there exists a
       finite optimal horizon `D ≥ 1` (the least global minimizer) such that risk
       strictly decreases up to `D`, attains its global minimum at `D`, and is
       non-decreasing for all `d ≥ D`. -/
theorem unsound_veto_threshold_and_turning_point (p₀ p_mono α q : ℝ)
    (hp₀0 : 0 < p₀) (hα0 : 0 < α) (hαq : α < q) (hq1 : q ≤ 1) :
    (noisyVetoRisk p₀ p_mono α q 1 < noisyVetoRisk p₀ p_mono α q 0 ↔
        p₀ * α < (1 - p₀) * p_mono * q) ∧
    (p₀ * α < (1 - p₀) * p_mono * q →
      ∃ D : ℕ, 1 ≤ D ∧
        (∀ d < D, noisyVetoRisk p₀ p_mono α q (d + 1) < noisyVetoRisk p₀ p_mono α q d) ∧
        (∀ d ≥ D, noisyVetoRisk p₀ p_mono α q d ≤ noisyVetoRisk p₀ p_mono α q (d + 1)) ∧
        (∀ d : ℕ, noisyVetoRisk p₀ p_mono α q D ≤ noisyVetoRisk p₀ p_mono α q d)) := by
  sorry

/-- **C26a — Route-Then-Verify Budget Ceiling (`pGuess` & `|E|` Triage Multiplier):**
    for any hidden witness index `S : ι`, triage clue `E`, and `r`-budget router
    `A : E → Finset ι` (`∀ e, (A e).card ≤ r`):
    1. Detection probability obeys `P(S ∈ A E) ≤ min 1 (r · P_guess(S | E))`.
    2. Whenever `∀ s, P_S(s) ≤ M`, `P(S ∈ A E) ≤ min 1 (r · |E| · M)`, exposing the exact
       `|E| = 2^{log₂ |E|}` multiplicative boost on sound-verifier budget.
    (By `C20`, pairing any such noisy router with an `α = 0` sound gate keeps false
    rejections identically `0`.) -/
theorem route_then_verify_asymmetry [Nonempty ι] (r : ℕ)
    (P_SE : FinDist (ι × E)) (A : E → Finset ι)
    (hA : ∀ e : E, (A e).card ≤ r) :
    (∑ p : ι × E, if p.1 ∈ A p.2 then P_SE.prob p else 0) ≤
      min 1 ((r : ℝ) * pGuess P_SE) ∧
    ∀ M : ℝ, (∀ s : ι, P_SE.fst.prob s ≤ M) →
      (∑ p : ι × E, if p.1 ∈ A p.2 then P_SE.prob p else 0) ≤
        min 1 ((r : ℝ) * ((Fintype.card E : ℝ) * M)) := by
  sorry

/-- **C26b — Unrouted Verifier-Budget Flooding Floor (Brandolini's Law / Sybil DoS):**
    `E = Unit` specialization of `C26a`: an unrouted `r`-slot verifier facing `1` valid
    witness among `K ≥ 1` uniform submissions detects it with probability at most `r / K`. -/
theorem verifier_budget_flooding_floor {K : ℕ} (hK : 0 < K) (r : ℕ)
    (A : Finset (Fin K)) (hA : A.card ≤ r) :
    letI : NeZero K := ⟨hK.ne'⟩
    let U : FinDist (Fin K) := FinDist.uniformOn Finset.univ Finset.univ_nonempty
    (∑ s : Fin K, if s ∈ A then U.prob s else 0) ≤ (r : ℝ) / (K : ℝ) := by
  sorry

/-- **C26c — Bucket-Triage Tightness & Dominance Witness:**
    over `K = m · b` (`m, b ≥ 1`) submissions with uniform hidden witness `S` and bucket
    triage signal `E : Fin m`, an `E`-routed `r`-budget router achieves exact detection
    probability `min 1 (r / b)` — saturating the `C26a` upper bound `min 1 (r · P_guess)`
    with an `m×` multiplicative gain over unrouted `r / (m · b)` flooding (while `C20`
    preserves `α = 0` false rejections). -/
theorem bucket_triage_dominance_witness (m b r : ℕ) (hm : 0 < m) (hb : 0 < b) :
    letI : NeZero m := ⟨hm.ne'⟩
    letI : NeZero b := ⟨hb.ne'⟩
    let P_SE : FinDist ((Fin m × Fin b) × Fin m) :=
      (FinDist.uniformOn (Finset.univ : Finset (Fin m × Fin b)) Finset.univ_nonempty).map
        (fun p => (p, p.1))
    ∃ A : Fin m → Finset (Fin m × Fin b),
      (∀ e : Fin m, (A e).card ≤ r) ∧
      (∑ p : (Fin m × Fin b) × Fin m, if p.1 ∈ A p.2 then P_SE.prob p else 0) =
        min 1 ((r : ℝ) / (b : ℝ)) := by
  sorry

end

end Aggregation
