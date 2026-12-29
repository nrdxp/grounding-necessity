import Grounding.TVDpi
import Grounding.Refinery
import Grounding.Fano
import Mathlib.Data.Fintype.Pi
import Mathlib.GroupTheory.Perm.Basic

/-!
# Aggregation.VoucherImpossibility — Anonymous Bare-Vote Impossibility & Epistemic Sybil Ceilings

Pure finite combinatorics and `Grounding.TVDpi`:

* `permInvariant_iff_factors_through_count` (`C11`) — exact characterization: an
  aggregator `A : Kernel (Fin n → Bool) Bool` is anonymous (permutation-invariant) iff
  it factors through the scalar vote count `voteCount v ∈ Fin (n + 1)`.
* `anonymous_bare_vote_impossibility` (`C12`) — Le Cam indistinguishability for anonymous
  bare-voucher rules: for any two vote-vector laws `P₁` ("`d` grounded dissenters vs. `m₀`
  blind-spot clones") and `P₂` ("`d` noisy cranks vs. `m₀` valid voters") whose vote-count
  marginals lie within `ε` TV, *every* anonymous stochastic aggregator `A` obeys
  `P₁(A = false) + P₂(A = true) ≥ 1 - ε` (and `= 1` when `ε = 0`, minimax error `≥ (1 - ε) / 2`).
* `epistemic_sybil_threshold_dilemma` (`C13`) — non-vacuous `(m₀, d)` dilemma for every
  deterministic permutation-invariant rule `f` (plus exact `thresholdRule τ` split):
  `(m₀ false, d true)` profiles exist, and every anonymous deterministic rule either
  lets `m₀` blind-spot clones outvote all `d` dissenters or lets `d` noisy cranks
  overturn `m₀` valid voters.
* `shared_blind_spot_consensus_floor` (`C14`) — exact overlap identity
  `tv P₁ P₂ = 1 - ∑ w, min (P₁ w) (P₂ w)` and `m`-agent blind-spot floor: for any
  substrate laws `Q₁, Q₂`, *any* `m`-agent channel `M : Kernel ω (ι → β)`, and *any*
  downstream aggregator `K : Kernel (ι → β) Bool`, combined error is bounded below by
  `∑ w ∈ B, Q₁.prob w` on any shared substrate blind-spot event `B` where `Q₁ = Q₂`,
  invariant to agent count `|ι|`.
* `unverified_mixing_degradation_witness` (`C15`) — explicit convex-mixture witness
  `K_mix = (1/2) K_strong + (1/2) K_bad` on the *same* prior `P_X`, proving unverified
  mixing degrades a `0`-error / `0`-log-loss predictor to Bayes error `≥ 1/2` and
  expected log-loss `≥ ln 2`.
-/

namespace Aggregation

open Grounding

noncomputable section

/-- Number of `true` votes in a binary verdict vector `v : Fin n → Bool`. -/
def voteCount {n : ℕ} (v : Fin n → Bool) : Fin (n + 1) :=
  ⟨(Finset.univ.filter fun j : Fin n => v j = true).card,
    Nat.lt_succ_of_le (by simpa using Finset.card_le_univ (Finset.univ.filter fun j : Fin n => v j = true))⟩

/-- An aggregator `A : Kernel (Fin n → Bool) Bool` is anonymous (permutation-invariant)
    when relabeling agent indices leaves its transition probabilities unchanged. -/
def IsPermInvariant {n : ℕ} (A : Kernel (Fin n → Bool) Bool) : Prop :=
  ∀ (σ : Equiv.Perm (Fin n)) (v : Fin n → Bool) (b : Bool),
    A.trans (v ∘ σ) b = A.trans v b

/-- **C11 — Exact Anonymous Factorization Through Vote Counts:** a stochastic aggregator
    `A : Kernel (Fin n → Bool) Bool` is permutation-invariant iff it factors through a
    reduced kernel `A_cnt : Kernel (Fin (n + 1)) Bool` depending only on `voteCount v`. -/
theorem permInvariant_iff_factors_through_count {n : ℕ}
    (A : Kernel (Fin n → Bool) Bool) :
    IsPermInvariant A ↔
      ∃ A_cnt : Kernel (Fin (n + 1)) Bool,
        (∀ v b, A.trans v b = A_cnt.trans (voteCount v) b) ∧
        (∀ P : FinDist (Fin n → Bool), A.push P = A_cnt.push (P.map voteCount)) := by
  sorry

/-- **C12 — Anonymous Bare-Vote Impossibility (Epistemic Sybil Ceiling):**
    if two vote-vector scenarios `P₁` and `P₂` induce vote-count distributions within
    total variation distance `ε = tv (P₁.map voteCount) (P₂.map voteCount)`, then
    *every* permutation-invariant stochastic aggregator `A` obeys:
    1. `1 - ε ≤ (A.push P₁).prob false + (A.push P₂).prob true`,
    2. minimax error `(1 - ε) / 2 ≤ max ((A.push P₁).prob false) ((A.push P₂).prob true)`,
    3. exact identity `(A.push P₁).prob false + (A.push P₂).prob true = 1` whenever
       `P₁.map voteCount = P₂.map voteCount`. -/
theorem anonymous_bare_vote_impossibility {n : ℕ}
    (P₁ P₂ : FinDist (Fin n → Bool))
    (A : Kernel (Fin n → Bool) Bool) (hA : IsPermInvariant A) :
    let ε := tv (P₁.map voteCount) (P₂.map voteCount)
    1 - ε ≤ (A.push P₁).prob false + (A.push P₂).prob true ∧
      (1 - ε) / 2 ≤ max ((A.push P₁).prob false) ((A.push P₂).prob true) ∧
      (P₁.map voteCount = P₂.map voteCount →
        (A.push P₁).prob false + (A.push P₂).prob true = 1) := by
  sorry

/-- Deterministic threshold vote rule firing `true` iff at least `τ` agents vote `true`. -/
def thresholdRule {n : ℕ} (τ : ℕ) (v : Fin n → Bool) : Bool :=
  decide (τ ≤ (voteCount v).1)

/-- **C13 — Epistemic Sybil Dichotomy for Deterministic Anonymous Rules:**
    for any `m₀` clones and `d` challengers (`n = m₀ + d`):
    1. Profiles with exactly `d` `true` votes and `m₀` `false` votes exist.
    2. Every deterministic permutation-invariant rule `f` is constant on all such profiles
       (either always `false` — clones overwhelm dissenters — or always `true` — cranks
       overturn valid consensus).
    3. Specifically, `thresholdRule τ` yields `false` iff `d < τ` and `true` iff `τ ≤ d`. -/
theorem epistemic_sybil_threshold_dilemma (m₀ d : ℕ) :
    (∃ v : Fin (m₀ + d) → Bool, (voteCount v).1 = d) ∧
    (∀ f : (Fin (m₀ + d) → Bool) → Bool,
      (∀ (σ : Equiv.Perm (Fin (m₀ + d))) v, f (v ∘ σ) = f v) →
      (∀ v, (voteCount v).1 = d → f v = false) ∨
      (∀ v, (voteCount v).1 = d → f v = true)) ∧
    (∀ τ : ℕ,
      (d < τ → ∀ v : Fin (m₀ + d) → Bool, (voteCount v).1 = d → thresholdRule τ v = false) ∧
      (τ ≤ d → ∀ v : Fin (m₀ + d) → Bool, (voteCount v).1 = d → thresholdRule τ v = true)) := by
  sorry

/-- Exact overlap identity: `tv P Q = 1 - ∑ w, min (P.prob w) (Q.prob w)`. -/
theorem tv_eq_one_sub_sum_min {ω : Type*} [Fintype ω] (P Q : FinDist ω) :
    tv P Q = 1 - ∑ w : ω, min (P.prob w) (Q.prob w) := by
  sorry

/-- **C14 — Shared Substrate Blind-Spot Overlap Floor (Invariant to Agent Count `|ι|`):**
    for any substrate distributions `Q₁, Q₂ : FinDist ω`, *any* `|ι|`-agent stochastic
    message channel `M : Kernel ω (ι → β)`, and *any* downstream decision kernel
    `K : Kernel (ι → β) Bool`, combined error is bounded below by the substrate overlap
    `∑ w, min (Q₁.prob w) (Q₂.prob w)` — hence on any shared blind-spot event `B` where
    `Q₁ = Q₂`, combined error is at least `∑ w ∈ B, Q₁.prob w`, regardless of `|ι|`. -/
theorem shared_blind_spot_consensus_floor {ι ω β : Type*}
    [Fintype ι] [DecidableEq ι] [Fintype ω] [Fintype β]
    (Q₁ Q₂ : FinDist ω) (M : Kernel ω (ι → β)) (K : Kernel (ι → β) Bool) :
    (∑ w : ω, min (Q₁.prob w) (Q₂.prob w)) ≤
      (K.push (M.push Q₁)).prob false + (K.push (M.push Q₂)).prob true ∧
    ∀ B : Finset ω, (∀ w ∈ B, Q₁.prob w = Q₂.prob w) →
      (∑ w ∈ B, Q₁.prob w) ≤
        (K.push (M.push Q₁)).prob false + (K.push (M.push Q₂)).prob true := by
  sorry

/-- Explicit convex combination `(1 - w) • K₁ + w • K₂` of two stochastic kernels. -/
def mixKernel {α β : Type*} [Fintype α] [Fintype β]
    (w : ℝ) (hw0 : 0 ≤ w) (hw1 : w ≤ 1) (K₁ K₂ : Kernel α β) : Kernel α β where
  trans a b := (1 - w) * K₁.trans a b + w * K₂.trans a b
  nonneg a b := add_nonneg (mul_nonneg (by linarith) (K₁.nonneg a b))
    (mul_nonneg hw0 (K₂.nonneg a b))
  sum_eq_one a := by
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, K₁.sum_eq_one, K₂.sum_eq_one]
    ring

/-- **C15 — Unverified Mixing Degradation Witness:** pushing the *same* uniform prior
    `P_X` through an explicit 50/50 unverified convex mixture `mixKernel (1/2) K_strong K_bad`
    degrades a `0`-error / `0`-log-loss predictor to Bayes error `≥ 1/2` and expected
    log-loss `≥ ln 2` for every downstream decoder and predictor. -/
theorem unverified_mixing_degradation_witness :
    ∃ (P_X : FinDist Bool) (K_strong K_bad : Kernel Bool Bool) (q_strong : Kernel Bool Bool),
      let P_diag := P_X.map (fun x => (x, x))
      let P_strong := (K_strong.extend P_diag).margXZ
      let K_mix := mixKernel (1 / 2) (by norm_num) (by norm_num) K_strong K_bad
      let P_mix := (K_mix.extend P_diag).margXZ
      Pe P_strong = 0 ∧
      CoversSupport P_strong q_strong ∧
      expectedLogLoss P_strong q_strong = 0 ∧
      (∀ D : Kernel Bool Bool, (1 / 2 : ℝ) ≤ Pe (D.extend P_mix).margXZ) ∧
      (∀ q : Kernel Bool Bool, CoversSupport P_mix q →
        Real.log 2 ≤ expectedLogLoss P_mix q) := by
  sorry

end

end Aggregation
