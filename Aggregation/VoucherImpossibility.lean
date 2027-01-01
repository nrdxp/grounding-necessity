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
  bare-voucher rules: for any two arbitrary vote-vector laws `P₁, P₂` (interpreted as
  grounded dissenters vs. noisy cranks whenever their vote-count marginals lie within
  `ε` TV), *every* anonymous stochastic aggregator `A` obeys
  `P₁(A = false) + P₂(A = true) ≥ 1 - ε` (and `= 1` when `ε = 0`, minimax error `≥ (1 - ε) / 2`).
* `epistemic_sybil_threshold_dilemma` (`C13`) — orbit-constancy illustration of `C11`/`C12`
  for deterministic permutation-invariant rules `f` (plus exact `thresholdRule τ` split):
  `(m₀ false, d true)` profiles exist, and every anonymous deterministic rule is constant
  on that count orbit—either always `false` or always `true`.
* `sybil_injection_trips_count_quorum` (`C13b`) — adversarial Sybil injection breaks every
  count quorum `thresholdRule τ`: appending `s ≥ τ` injected `true` flags forces
  `thresholdRule τ` to fire `true` regardless of all `n` honest votes.
* `shared_blind_spot_consensus_floor` (`C14`) — exact overlap identity
  `tv P₁ P₂ = 1 - ∑ w, min (P₁ w) (P₂ w)` and `m`-agent blind-spot floor: for any
  substrate laws `Q₁, Q₂`, *any* `m`-agent channel `M : Kernel ω (ι → β)` modeling agents
  observing reality *only through the shared substrate `ω`* (any agent with a private
  channel to reality escapes the floor), and *any* downstream aggregator
  `K : Kernel (ι → β) Bool`, combined error is bounded below by `∑ w ∈ B, Q₁.prob w` on
  any shared substrate blind-spot event `B` where `Q₁ = Q₂`, invariant to agent count `|ι|`.
* `Pe_mixKernel_linear` (`C15a`) — exact linearity of 0–1 error under unverified kernel
  mixing: `Pe(mixKernel w K₁ K₂) = (1 - w) · Pe(K₁) + w · Pe(K₂)` for any joint law `P`,
  mixture weight `w ∈ [0, 1]`, kernels `K₁, K₂`, and downstream decoder `D`.
* `unverified_mixing_degradation_witness` (`C15`) — extremal witness
  (`K_bad = Kernel.deterministic Bool.not`, complete inversion) illustrating
  `Pe_mixKernel_linear` (`C15a`): pushing the *same* prior `P_X` through
  `K_mix = (1/2) K_strong + (1/2) K_bad` degrades a `0`-error / `0`-log-loss predictor
  to Bayes error `≥ 1/2` and expected log-loss `≥ ln 2`.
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

private theorem voteCount_comp_perm {n : ℕ} (σ : Equiv.Perm (Fin n)) (v : Fin n → Bool) :
    voteCount (v ∘ σ) = voteCount v := by
  ext
  simp only [voteCount]
  refine Finset.card_bij (fun j _ => σ j) ?_ ?_ ?_
  · intro j hj
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Function.comp_apply] at hj ⊢
    exact hj
  · intro j₁ _ j₂ _ h
    exact σ.injective h
  · intro j hj
    refine ⟨σ.symm j, ?_, σ.apply_symm_apply j⟩
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Function.comp_apply] at hj ⊢
    simpa using hj

private theorem exists_perm_of_voteCount_eq {n : ℕ} {v₁ v₂ : Fin n → Bool}
    (h : voteCount v₁ = voteCount v₂) :
    ∃ σ : Equiv.Perm (Fin n), v₁ ∘ σ = v₂ := by
  have hval : (Finset.univ.filter fun j : Fin n => v₁ j = true).card =
      (Finset.univ.filter fun j : Fin n => v₂ j = true).card :=
    congrArg Fin.val h
  have hcard_t : Fintype.card {j : Fin n // v₂ j = true} =
      Fintype.card {j : Fin n // v₁ j = true} := by
    simp only [Fintype.card_subtype]
    exact hval.symm
  have hcard_f : Fintype.card {j : Fin n // ¬ v₂ j = true} =
      Fintype.card {j : Fin n // ¬ v₁ j = true} := by
    have h1 := Fintype.card_subtype_compl (fun j : Fin n => v₁ j = true)
    have h2 := Fintype.card_subtype_compl (fun j : Fin n => v₂ j = true)
    omega
  let e_t : {j : Fin n // v₂ j = true} ≃ {j : Fin n // v₁ j = true} :=
    Fintype.equivOfCardEq hcard_t
  let e_f : {j : Fin n // ¬ v₂ j = true} ≃ {j : Fin n // ¬ v₁ j = true} :=
    Fintype.equivOfCardEq hcard_f
  let σ : Equiv.Perm (Fin n) :=
    (Equiv.sumCompl (fun j : Fin n => v₂ j = true)).symm.trans
      ((Equiv.sumCongr e_t e_f).trans
        (Equiv.sumCompl (fun j : Fin n => v₁ j = true)))
  refine ⟨σ, ?_⟩
  funext j
  simp only [Function.comp_apply, σ, Equiv.trans_apply]
  by_cases hj : v₂ j = true
  · have hsymm : (Equiv.sumCompl (fun i : Fin n => v₂ i = true)).symm j = Sum.inl ⟨j, hj⟩ := by
      apply (Equiv.sumCompl (fun i : Fin n => v₂ i = true)).injective
      simp
    rw [hsymm, Equiv.sumCongr_apply, Sum.map_inl, Equiv.sumCompl_apply_inl, hj]
    exact (e_t ⟨j, hj⟩).2
  · have hsymm : (Equiv.sumCompl (fun i : Fin n => v₂ i = true)).symm j = Sum.inr ⟨j, hj⟩ := by
      apply (Equiv.sumCompl (fun i : Fin n => v₂ i = true)).injective
      simp
    rw [hsymm, Equiv.sumCongr_apply, Sum.map_inr, Equiv.sumCompl_apply_inr]
    have h1 : v₁ (e_f ⟨j, hj⟩).1 = false := Bool.eq_false_iff.mpr (e_f ⟨j, hj⟩).2
    have h2 : v₂ j = false := Bool.eq_false_iff.mpr hj
    rw [h1, h2]

private def canonVec {n : ℕ} (k : Fin (n + 1)) : Fin n → Bool :=
  fun j => decide (j.1 < k.1)

private theorem voteCount_canonVec {n : ℕ} (k : Fin (n + 1)) :
    voteCount (canonVec k) = k := by
  ext
  simp only [voteCount, canonVec, decide_eq_true_eq]
  have hcard : (Finset.univ.filter fun j : Fin n => j.1 < k.1).card =
      (Finset.univ : Finset (Fin k.1)).card := by
    refine Finset.card_bij (fun j hj => ⟨j.1, (Finset.mem_filter.mp hj).2⟩) ?_ ?_ ?_
    · intro j _; exact Finset.mem_univ _
    · intro j₁ _ j₂ _ h
      exact Fin.ext (by simpa using congrArg Fin.val h)
    · intro i _
      refine ⟨⟨i.1, lt_of_lt_of_le i.2 (Nat.lt_succ_iff.mp k.2)⟩, ?_, rfl⟩
      simp [i.2]
  simpa using hcard

private theorem one_sub_tv_le_bool_err (R₁ R₂ : FinDist Bool) :
    1 - tv R₁ R₂ ≤ R₁.prob false + R₂.prob true := by
  let t : Bool → ℝ := fun b => if b then 1 else 0
  have ht : ∀ b, 0 ≤ t b ∧ t b ≤ 1 := by
    intro b; cases b <;> norm_num [t]
  have h1 : expect R₁ t = R₁.prob true := by
    simp [expect, t]
  have h2 : expect R₂ t = R₂.prob true := by
    simp [expect, t]
  have htv := abs_expect_sub_le_tv R₁ R₂ t ht
  rw [h1, h2] at htv
  have hle : R₁.prob true - R₂.prob true ≤ tv R₁ R₂ :=
    le_trans (le_abs_self _) htv
  have hsum : R₁.prob true + R₁.prob false = 1 := by
    simpa [Fintype.sum_bool] using R₁.sum_eq_one
  linarith

/-- **C11 — Exact Anonymous Factorization Through Vote Counts:** a stochastic aggregator
    `A : Kernel (Fin n → Bool) Bool` is permutation-invariant iff it factors through a
    reduced kernel `A_cnt : Kernel (Fin (n + 1)) Bool` depending only on `voteCount v`. -/
theorem permInvariant_iff_factors_through_count {n : ℕ}
    (A : Kernel (Fin n → Bool) Bool) :
    IsPermInvariant A ↔
      ∃ A_cnt : Kernel (Fin (n + 1)) Bool,
        (∀ v b, A.trans v b = A_cnt.trans (voteCount v) b) ∧
        (∀ P : FinDist (Fin n → Bool), A.push P = A_cnt.push (P.map voteCount)) := by
  constructor
  · intro hA
    let A_cnt : Kernel (Fin (n + 1)) Bool :=
      { trans := fun k b => A.trans (canonVec k) b
        nonneg := fun k b => A.nonneg (canonVec k) b
        sum_eq_one := fun k => A.sum_eq_one (canonVec k) }
    have hfac : ∀ v b, A.trans v b = A_cnt.trans (voteCount v) b := by
      intro v b
      obtain ⟨σ, hσ⟩ := exists_perm_of_voteCount_eq (voteCount_canonVec (voteCount v))
      calc A.trans v b
          = A.trans (canonVec (voteCount v) ∘ σ) b := by rw [hσ]
        _ = A.trans (canonVec (voteCount v)) b := hA σ (canonVec (voteCount v)) b
        _ = A_cnt.trans (voteCount v) b := rfl
    refine ⟨A_cnt, hfac, fun P => ?_⟩
    classical
    ext b
    simp only [Kernel.push, FinDist.map, Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun v _ => ?_
    simp [hfac]
  · rintro ⟨A_cnt, hfac, _⟩ σ v b
    rw [hfac (v ∘ σ) b, voteCount_comp_perm σ v, ← hfac v b]

/-- **C12 — Anonymous Bare-Vote Impossibility (Epistemic Sybil Ceiling):**
    for any two arbitrary vote-vector laws `P₁, P₂ : FinDist (Fin n → Bool)`
    (interpreted as grounded dissenters vs. noisy cranks whenever their vote-count
    marginals lie within `ε = tv (P₁.map voteCount) (P₂.map voteCount)`),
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
  obtain ⟨A_cnt, _, hpush⟩ := (permInvariant_iff_factors_through_count A).mp hA
  have h1 : 1 - tv (P₁.map voteCount) (P₂.map voteCount) ≤
      (A.push P₁).prob false + (A.push P₂).prob true := by
    have hdpi : tv (A.push P₁) (A.push P₂) ≤ tv (P₁.map voteCount) (P₂.map voteCount) := by
      rw [hpush P₁, hpush P₂]
      exact tv_dpi A_cnt (P₁.map voteCount) (P₂.map voteCount)
    linarith [one_sub_tv_le_bool_err (A.push P₁) (A.push P₂)]
  refine ⟨h1, ?_, ?_⟩
  · have hm1 : (A.push P₁).prob false ≤ max ((A.push P₁).prob false) ((A.push P₂).prob true) :=
      le_max_left _ _
    have hm2 : (A.push P₂).prob true ≤ max ((A.push P₁).prob false) ((A.push P₂).prob true) :=
      le_max_right _ _
    linarith
  · intro hEq
    have hpushEq : A.push P₁ = A.push P₂ := by rw [hpush P₁, hpush P₂, hEq]
    rw [hpushEq]
    have hsum : (A.push P₂).prob true + (A.push P₂).prob false = 1 := by
      simpa [Fintype.sum_bool] using (A.push P₂).sum_eq_one
    linarith

/-- Deterministic threshold vote rule firing `true` iff at least `τ` agents vote `true`. -/
def thresholdRule {n : ℕ} (τ : ℕ) (v : Fin n → Bool) : Bool :=
  decide (τ ≤ (voteCount v).1)

/-- **C13 — Orbit-Constancy Illustration of `C11`/`C12` for Deterministic Anonymous Rules:**
    for any `m₀` `false` votes and `d` `true` votes (`n = m₀ + d`):
    1. Profiles with exactly `d` `true` votes and `m₀` `false` votes exist.
    2. Every deterministic permutation-invariant rule `f` is constant on the entire
       `voteCount = d` orbit (either always `false` — clones overwhelm dissenters — or
       always `true` — cranks overturn valid consensus).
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
  let k : Fin (m₀ + d + 1) := ⟨d, by omega⟩
  let v₀ : Fin (m₀ + d) → Bool := canonVec k
  have hv₀ : voteCount v₀ = k := voteCount_canonVec k
  refine ⟨⟨v₀, congrArg Fin.val hv₀⟩, ?_, ?_⟩
  · intro f hf
    have hconst : ∀ v, (voteCount v).1 = d → f v = f v₀ := by
      intro v hv
      have hvc : voteCount v₀ = voteCount v := Fin.ext (by rw [hv₀, hv])
      obtain ⟨σ, hσ⟩ := exists_perm_of_voteCount_eq hvc
      rw [← hσ, hf σ v₀]
    cases hf0 : f v₀
    · exact Or.inl fun v hv => (hconst v hv).trans hf0
    · exact Or.inr fun v hv => (hconst v hv).trans hf0
  · intro τ
    refine ⟨fun hlt v hv => ?_, fun hle v hv => ?_⟩
    · simp only [thresholdRule, hv, decide_eq_false_iff_not]
      omega
    · simp only [thresholdRule, hv, decide_eq_true_eq]
      exact hle

/-- **C13b — Adversarial Sybil Injection Trips Every Count Quorum:**
    appending `s ≥ τ` injected `true` flags forces `thresholdRule τ` to fire `true`
    regardless of all `n` honest votes `v` (whereas a sound witness join `C20`
    remains immune to arbitrary adversarial injections). -/
theorem sybil_injection_trips_count_quorum {n s : ℕ} (τ : ℕ) (hτ : τ ≤ s)
    (v : Fin n → Bool) :
    thresholdRule τ (Fin.append v (fun _ : Fin s => true)) = true := by
  simp only [thresholdRule, decide_eq_true_eq, voteCount]
  have hsub :
      (Finset.univ.image (Fin.natAdd n : Fin s → Fin (n + s))) ⊆
        Finset.univ.filter fun j : Fin (n + s) =>
          Fin.append v (fun _ : Fin s => true) j = true := by
    intro j hj
    rcases Finset.mem_image.mp hj with ⟨i, _, rfl⟩
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    exact Fin.append_right v (fun _ : Fin s => true) i
  have hinj : Function.Injective (Fin.natAdd n : Fin s → Fin (n + s)) := by
    intro a b h
    exact Fin.ext (by simpa [Fin.natAdd] using congrArg Fin.val h)
  have hcard : s = (Finset.univ.image (Fin.natAdd n : Fin s → Fin (n + s))).card := by
    rw [Finset.card_image_of_injective _ hinj, Finset.card_univ, Fintype.card_fin]
  exact hτ.trans (hcard.le.trans (Finset.card_le_card hsub))

/-- Exact overlap identity: `tv P Q = 1 - ∑ w, min (P.prob w) (Q.prob w)`. -/
theorem tv_eq_one_sub_sum_min {ω : Type*} [Fintype ω] (P Q : FinDist ω) :
    tv P Q = 1 - ∑ w : ω, min (P.prob w) (Q.prob w) := by
  have habs : ∀ a b : ℝ, |a - b| = a + b - 2 * min a b := by
    intro a b
    rcases le_total a b with h | h
    · rw [abs_of_nonpos (sub_nonpos.mpr h), min_eq_left h]; ring
    · rw [abs_of_nonneg (sub_nonneg.mpr h), min_eq_right h]; ring
  unfold tv
  simp_rw [habs, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
    P.sum_eq_one, Q.sum_eq_one]
  ring

/-- **C14 — Shared Substrate Blind-Spot Overlap Floor (Invariant to Agent Count `|ι|`):**
    for any substrate distributions `Q₁, Q₂ : FinDist ω`, *any* `|ι|`-agent stochastic
    message channel `M : Kernel ω (ι → β)` modeling agents that observe reality *only
    through the shared substrate `ω`* (any agent with a private channel to reality
    escapes this floor), and *any* downstream decision kernel `K : Kernel (ι → β) Bool`,
    combined error is bounded below by the substrate overlap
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
  have h1 : (∑ w : ω, min (Q₁.prob w) (Q₂.prob w)) ≤
      (K.push (M.push Q₁)).prob false + (K.push (M.push Q₂)).prob true := by
    have hdpi : tv (K.push (M.push Q₁)) (K.push (M.push Q₂)) ≤ tv Q₁ Q₂ :=
      (tv_dpi K (M.push Q₁) (M.push Q₂)).trans (tv_dpi M Q₁ Q₂)
    have htv := tv_eq_one_sub_sum_min Q₁ Q₂
    linarith [one_sub_tv_le_bool_err (K.push (M.push Q₁)) (K.push (M.push Q₂))]
  refine ⟨h1, fun B hB => ?_⟩
  have hsub : (∑ w ∈ B, Q₁.prob w) ≤ ∑ w : ω, min (Q₁.prob w) (Q₂.prob w) := by
    calc ∑ w ∈ B, Q₁.prob w
        = ∑ w ∈ B, min (Q₁.prob w) (Q₂.prob w) :=
          Finset.sum_congr rfl fun w hw => by rw [hB w hw, min_self]
      _ ≤ ∑ w : ω, min (Q₁.prob w) (Q₂.prob w) :=
          Finset.sum_le_univ_sum_of_nonneg fun w => le_min (Q₁.nonneg w) (Q₂.nonneg w)
  exact hsub.trans h1

/-- Explicit convex combination `(1 - w) • K₁ + w • K₂` of two stochastic kernels. -/
def mixKernel {α β : Type*} [Fintype α] [Fintype β]
    (w : ℝ) (hw0 : 0 ≤ w) (hw1 : w ≤ 1) (K₁ K₂ : Kernel α β) : Kernel α β where
  trans a b := (1 - w) * K₁.trans a b + w * K₂.trans a b
  nonneg a b := add_nonneg (mul_nonneg (by linarith) (K₁.nonneg a b))
    (mul_nonneg hw0 (K₂.nonneg a b))
  sum_eq_one a := by
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, K₁.sum_eq_one, K₂.sum_eq_one]
    ring

/-- **C15a — Exact Linearity of 0–1 Error Under Unverified Kernel Mixing:**
    for any joint law `P`, mixture weight `w ∈ [0, 1]`, kernels `K₁, K₂`, and
    downstream decoder `D`, 0–1 error of the unverified mixture `mixKernel w K₁ K₂`
    equals `(1 - w) · Pe(K₁) + w · Pe(K₂)`. -/
theorem Pe_mixKernel_linear {α β γ : Type*} [Fintype α] [Fintype β] [Fintype γ]
    (P : FinDist (α × β)) (w : ℝ) (hw0 : 0 ≤ w) (hw1 : w ≤ 1)
    (K₁ K₂ : Kernel β γ) (D : Kernel γ α) :
    Pe (D.extend ((mixKernel w hw0 hw1 K₁ K₂).extend P).margXZ).margXZ =
      (1 - w) * Pe (D.extend (K₁.extend P).margXZ).margXZ +
      w * Pe (D.extend (K₂.extend P).margXZ).margXZ := by
  have hprob : ∀ x x' : α,
      (D.extend ((mixKernel w hw0 hw1 K₁ K₂).extend P).margXZ).margXZ.prob (x, x') =
        (1 - w) * (D.extend (K₁.extend P).margXZ).margXZ.prob (x, x') +
        w * (D.extend (K₂.extend P).margXZ).margXZ.prob (x, x') := by
    intro x x'
    simp only [FinDist.margXZ, Kernel.extend, mixKernel]
    have hinner : ∀ z : γ,
        (∑ y : β, P.prob (x, y) * ((1 - w) * K₁.trans y z + w * K₂.trans y z)) * D.trans z x' =
          (1 - w) * ((∑ y : β, P.prob (x, y) * K₁.trans y z) * D.trans z x') +
          w * ((∑ y : β, P.prob (x, y) * K₂.trans y z) * D.trans z x') := by
      intro z
      have hsum :
          (∑ y : β, P.prob (x, y) * ((1 - w) * K₁.trans y z + w * K₂.trans y z)) =
            (1 - w) * (∑ y : β, P.prob (x, y) * K₁.trans y z) +
            w * (∑ y : β, P.prob (x, y) * K₂.trans y z) := by
        have hterm : ∀ y : β,
            P.prob (x, y) * ((1 - w) * K₁.trans y z + w * K₂.trans y z) =
              (1 - w) * (P.prob (x, y) * K₁.trans y z) +
              w * (P.prob (x, y) * K₂.trans y z) := fun y => by ring
        simp_rw [hterm, Finset.sum_add_distrib, ← Finset.mul_sum]
      rw [hsum]
      ring
    simp_rw [hinner, Finset.sum_add_distrib, ← Finset.mul_sum]
  classical
  unfold Pe
  have hterm : ∀ p : α × α,
      (if p.1 ≠ p.2 then
        (D.extend ((mixKernel w hw0 hw1 K₁ K₂).extend P).margXZ).margXZ.prob p else 0) =
      (1 - w) * (if p.1 ≠ p.2 then (D.extend (K₁.extend P).margXZ).margXZ.prob p else 0) +
      w * (if p.1 ≠ p.2 then (D.extend (K₂.extend P).margXZ).margXZ.prob p else 0) := by
    rintro ⟨x, x'⟩
    simp only [hprob x x']
    split_ifs <;> ring
  simp_rw [hterm, Finset.sum_add_distrib, ← Finset.mul_sum]

/-- **C15 — Unverified Mixing Degradation Witness:** extremal witness
    (`K_bad = Kernel.deterministic Bool.not`, complete inversion) illustrating
    `Pe_mixKernel_linear` (`C15a`): pushing the *same* uniform prior `P_X` through
    an explicit 50/50 unverified convex mixture `mixKernel (1/2) K_strong K_bad`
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
  let P_X : FinDist Bool :=
    { prob := fun _ => 1 / 2
      nonneg := fun _ => by norm_num
      sum_eq_one := by simp }
  let K_strong : Kernel Bool Bool := Kernel.deterministic id
  let K_bad : Kernel Bool Bool := Kernel.deterministic Bool.not
  let q_strong : Kernel Bool Bool := Kernel.deterministic id
  refine ⟨P_X, K_strong, K_bad, q_strong, ?_⟩
  dsimp only
  set P_diag := P_X.map (fun x => (x, x))
  set P_strong := (K_strong.extend P_diag).margXZ
  set K_mix := mixKernel (1 / 2) (by norm_num) (by norm_num) K_strong K_bad
  set P_mix := (K_mix.extend P_diag).margXZ
  have hP_diag : ∀ x y : Bool, P_diag.prob (x, y) = if x = y then (1 / 2 : ℝ) else 0 := by
    intro x y
    cases x <;> cases y <;> simp [P_diag, FinDist.map, P_X]
  have hP_strong : ∀ x z : Bool, P_strong.prob (x, z) = if x = z then (1 / 2 : ℝ) else 0 := by
    intro x z
    cases x <;> cases z <;>
      simp [P_strong, FinDist.margXZ, Kernel.extend, K_strong, Kernel.deterministic, hP_diag]
  have hK_mix : ∀ a b : Bool, K_mix.trans a b = (1 / 2 : ℝ) := by
    intro a b
    cases a <;> cases b <;>
      simp [K_mix, mixKernel, K_strong, K_bad, Kernel.deterministic] <;> norm_num
  have hP_mix : ∀ x z : Bool, P_mix.prob (x, z) = (1 / 4 : ℝ) := by
    intro x z
    cases x <;> cases z <;>
      simp [P_mix, FinDist.margXZ, Kernel.extend, hP_diag, hK_mix] <;> norm_num
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp [Pe, Fintype.sum_prod_type, hP_strong]
  · intro x z hz
    cases x <;> cases z <;> simp [q_strong, Kernel.deterministic, hP_strong] at hz ⊢
  · simp [expectedLogLoss, hP_strong, q_strong, Kernel.deterministic]
  · intro D
    have hDt : D.trans true true + D.trans true false = 1 := by
      simpa [Fintype.sum_bool] using D.sum_eq_one true
    have hDf : D.trans false true + D.trans false false = 1 := by
      simpa [Fintype.sum_bool] using D.sum_eq_one false
    have hPe : Pe (D.extend P_mix).margXZ = 1 / 2 := by
      simp only [Pe, FinDist.margXZ, Kernel.extend, hP_mix,
        Fintype.sum_prod_type, Fintype.sum_bool, ne_eq, not_true_eq_false, ↓reduceIte,
        Bool.true_eq_false, not_false_eq_true, Bool.false_eq_true]
      linarith
    linarith
  · intro q hcov
    have hlog2 : Real.log (1 / 2 : ℝ) = -Real.log 2 := by rw [one_div, Real.log_inv]
    have hlog4 : Real.log (1 / 4 : ℝ) = -2 * Real.log 2 := by
      rw [show (1 / 4 : ℝ) = ((2 : ℝ) ^ 2)⁻¹ by norm_num, Real.log_inv, Real.log_pow]; ring
    have hHcond : H_cond P_mix = Real.log 2 := by
      simp only [H_cond, H, FinDist.snd, hP_mix, Fintype.sum_prod_type, Fintype.sum_bool]
      norm_num [hlog2, hlog4]
      ring
    calc Real.log 2 = H_cond P_mix := hHcond.symm
      _ ≤ expectedLogLoss P_mix q := expectedLogLoss_ge_H_cond P_mix q hcov

end

end Aggregation
