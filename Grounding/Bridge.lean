import Grounding.Fano

/-!
# Grounding.Bridge — Zero-Error Bridge to `factoring-trust` (Determination `D`)

Connects the probabilistic bounds in this repository to the deterministic
verification framework of `factoring-trust`:

* `Determined φ` is the finite, `Bool`-valued counterpart of
  `Factoring.Determined` (which quantifies over `R → X → Prop` on arbitrary
  types): a claim `φ(r, x)` over a record `r` and unseen context `x` does not
  depend on `x`.
* `H_cond_claim_eq_I_cond` proves `H(φ(R, X) | R) = I(φ(R, X); X | R)`.
* `H_cond_claim_eq_zero_iff_determinedOnSupport` proves that conditional
  entropy (and conditional mutual information) vanishes iff `φ` is determined
  on the support of `P`.
* `H_cond_claim_eq_zero_iff_determined_of_fullSupport` mechanizes the finite,
  `Bool`-valued three-way equivalence `H(φ | R) = 0 ↔ I(φ; X | R) = 0 ↔ Determined φ`
  under full support (finite case of `factoring-trust`, Paper 1, Prop. 4.6(1)).
* `undetermined_forces_error_floor` establishes an explicit, kernel-independent
  Bayes error floor `c > 0` depending only on `(P, φ)` such that every
  ungrounded predictor `K : Kernel R Bool` suffers error at least `c`.
* `selective_error_abstain_tradeoff` and `undetermined_zero_error_forces_abstain`
  extend the floor to selective predictors `K : Kernel R (Option Bool)` with an
  explicit abstention outcome (`none`): no ungrounded selective predictor can
  simultaneously eliminate committed error and abstention on an undetermined
  claim, and zero committed error forces abstention with probability `1` on
  every ambiguous record.
-/

namespace Grounding

noncomputable section

variable {R X : Type*} [Fintype R] [Fintype X]

/-- Determination (finite `Bool`-valued counterpart of `Factoring.Determined`):
    the claim's truth value at every record is independent of the unseen context. -/
def Determined (φ : R → X → Bool) : Prop :=
  ∀ r x₁ x₂, φ r x₁ = φ r x₂

/-- Determination on the support of `P`: whenever `(r, x₁)` and `(r, x₂)` both
    occur with positive probability, `φ` agrees on them. -/
def DeterminedOnSupport (P : FinDist (R × X)) (φ : R → X → Bool) : Prop :=
  ∀ r x₁ x₂, 0 < P.prob (r, x₁) → 0 < P.prob (r, x₂) → φ r x₁ = φ r x₂

/-- Joint distribution of `(φ(R, X), R)` induced by `P : FinDist (R × X)`. -/
def claimDist (P : FinDist (R × X)) (φ : R → X → Bool) : FinDist (Bool × R) :=
  P.map (fun (r, x) => (φ r x, r))

/-- Joint triple distribution of `(φ(R, X), R, X)` induced by `P : FinDist (R × X)`. -/
def claimTripleDist (P : FinDist (R × X)) (φ : R → X → Bool) : FinDist (Bool × R × X) :=
  P.map (fun (r, x) => (φ r x, r, x))

private theorem claimTripleDist_prob (P : FinDist (R × X)) (φ : R → X → Bool)
    (b : Bool) (r : R) (x : X) :
    (claimTripleDist P φ).prob (b, r, x) = if φ r x = b then P.prob (r, x) else 0 := by
  classical
  simp only [claimTripleDist, FinDist.map]
  rw [Fintype.sum_prod_type]
  trans ∑ r' : R, ∑ x' : X, if r' = r then (if x' = x then (if φ r' x' = b then P.prob (r', x') else 0) else 0) else 0
  · apply Finset.sum_congr rfl; intro r' _
    apply Finset.sum_congr rfl; intro x' _
    by_cases hr : r' = r <;> by_cases hx : x' = x <;> simp [hr, hx]
  · simp

/-- **Entropy–CMI identity for deterministic claims:** because `φ(R, X)` is a
    function of `(R, X)`, `H(φ(R, X) | R) = I(φ(R, X); X | R)`. -/
theorem H_cond_claim_eq_I_cond (P : FinDist (R × X)) (φ : R → X → Bool) :
    H_cond (claimDist P φ) = I_cond (claimTripleDist P φ) := by
  classical
  have hXY : (claimTripleDist P φ).margXY = claimDist P φ := by
    ext ⟨b, r⟩
    simp only [FinDist.margXY, claimTripleDist_prob, claimDist, FinDist.map, Fintype.sum_prod_type]
    symm
    trans ∑ r' : R, ∑ x' : X, if r' = r then (if φ r' x' = b then P.prob (r', x') else 0) else 0
    · apply Finset.sum_congr rfl; intro r' _
      apply Finset.sum_congr rfl; intro x' _
      by_cases hr : r' = r <;> simp [hr]
    · simp
  have hYZ : (claimTripleDist P φ).margYZ = P := by
    ext ⟨r, x⟩
    simp only [FinDist.margYZ, FinDist.snd, claimTripleDist_prob]
    simp
  have hY : (claimTripleDist P φ).margY = (claimDist P φ).snd := by
    rw [← FinDist.margXY_snd, hXY]
  have hH : H (claimTripleDist P φ) = H P := by
    unfold H
    congr 1
    rw [Fintype.sum_prod_type]
    simp_rw [Fintype.sum_prod_type, claimTripleDist_prob]
    rw [Finset.sum_comm]
    trans ∑ r : R, ∑ x : X, ∑ b : Bool,
        (if φ r x = b then P.prob (r, x) else 0) * Real.log (if φ r x = b then P.prob (r, x) else 0)
    · apply Finset.sum_congr rfl; intro r _
      exact Finset.sum_comm
    · apply Finset.sum_congr rfl; intro r _
      apply Finset.sum_congr rfl; intro x _
      cases φ r x <;> simp
  unfold I_cond H_cond
  rw [hXY, hYZ, hY, hH]
  ring

private theorem claimDist_prob_pos_iff (P : FinDist (R × X)) (φ : R → X → Bool)
    (b : Bool) (r : R) :
    0 < (claimDist P φ).prob (b, r) ↔ ∃ x, 0 < P.prob (r, x) ∧ φ r x = b := by
  simp only [claimDist, FinDist.map]
  rw [Finset.sum_pos_iff_of_nonneg (fun p _ => by split_ifs; exact P.nonneg p; exact le_rfl)]
  constructor
  · rintro ⟨⟨r', x⟩, _, hpos⟩
    split_ifs at hpos with heq
    · rcases Prod.mk.inj heq with ⟨hφ, hr⟩
      subst hr
      exact ⟨x, hpos, hφ⟩
    · exact absurd hpos (lt_irrefl 0)
  · rintro ⟨x, hpos, hφ⟩
    exact ⟨(r, x), Finset.mem_univ _, by simp [hφ, hpos]⟩

private theorem claimDist_snd_prob_pos_iff (P : FinDist (R × X)) (φ : R → X → Bool) (r : R) :
    0 < (claimDist P φ).snd.prob r ↔ ∃ x, 0 < P.prob (r, x) := by
  change 0 < ∑ b : Bool, (claimDist P φ).prob (b, r) ↔ _
  rw [Finset.sum_pos_iff_of_nonneg (fun b _ => (claimDist P φ).nonneg (b, r))]
  constructor
  · rintro ⟨b, _, hb⟩
    rcases (claimDist_prob_pos_iff P φ b r).mp hb with ⟨x, hpos, _⟩
    exact ⟨x, hpos⟩
  · rintro ⟨x, hpos⟩
    exact ⟨φ r x, Finset.mem_univ _, (claimDist_prob_pos_iff P φ (φ r x) r).mpr ⟨x, hpos, rfl⟩⟩

/-- **Zero-error bridge (support form):** a Boolean claim over record `R` and
    unseen context `X` has zero conditional entropy given `R` if and only if
    it is determined on the support of `P` (and by `H_cond_claim_eq_I_cond`,
    equivalently `I(φ(R, X); X | R) = 0`). -/
theorem H_cond_claim_eq_zero_iff_determinedOnSupport
    (P : FinDist (R × X)) (φ : R → X → Bool) :
    H_cond (claimDist P φ) = 0 ↔ DeterminedOnSupport P φ := by
  rw [H_cond_eq_zero_iff]
  constructor
  · intro h r x₁ x₂ hx₁ hx₂
    have hr : 0 < (claimDist P φ).snd.prob r :=
      (claimDist_snd_prob_pos_iff P φ r).mpr ⟨x₁, hx₁⟩
    rcases h r hr with ⟨b₀, hb₀⟩
    have h₁ := hb₀ (φ r x₁) ((claimDist_prob_pos_iff P φ (φ r x₁) r).mpr ⟨x₁, hx₁, rfl⟩)
    have h₂ := hb₀ (φ r x₂) ((claimDist_prob_pos_iff P φ (φ r x₂) r).mpr ⟨x₂, hx₂, rfl⟩)
    exact h₁.trans h₂.symm
  · intro h r hr
    rcases (claimDist_snd_prob_pos_iff P φ r).mp hr with ⟨x₀, hx₀⟩
    refine ⟨φ r x₀, fun b hb => ?_⟩
    rcases (claimDist_prob_pos_iff P φ b r).mp hb with ⟨x, hx, hφ⟩
    exact hφ.symm.trans (h r x x₀ hx hx₀)

/-- **Zero-error bridge (full-support form):** under full support, vanishing
    conditional entropy `H(φ(R, X) | R) = 0` (equivalently `I(φ(R, X); X | R) = 0`
    by `H_cond_claim_eq_I_cond`) is equivalent to `Determined φ` (finite
    `Bool`-valued case of `factoring-trust`, Paper 1, Prop. 4.6(1)). -/
theorem H_cond_claim_eq_zero_iff_determined_of_fullSupport
    (P : FinDist (R × X)) (hfull : ∀ p, 0 < P.prob p) (φ : R → X → Bool) :
    H_cond (claimDist P φ) = 0 ↔ Determined φ := by
  rw [H_cond_claim_eq_zero_iff_determinedOnSupport]
  exact ⟨fun h r x₁ x₂ => h r x₁ x₂ (hfull (r, x₁)) (hfull (r, x₂)),
    fun h r x₁ x₂ _ _ => h r x₁ x₂⟩

/-- **Undetermined claims force a uniform positive error floor:** if `φ` is not
    determined on the support of `P`, there exists a strictly positive constant
    `c > 0` depending only on `(P, φ)` (namely the Bayes error
    `∑ r, min (Q(true, r)) (Q(false, r))`) such that *every* ungrounded
    predictor `K : Kernel R Bool` suffers error probability at least `c`. -/
theorem undetermined_forces_error_floor
    (P : FinDist (R × X)) (φ : R → X → Bool) (hnd : ¬ DeterminedOnSupport P φ) :
    ∃ c > 0, ∀ K : Kernel R Bool, c ≤ Pe (K.extend (claimDist P φ)).margXZ := by
  classical
  let Q := claimDist P φ
  refine ⟨∑ r : R, min (Q.prob (true, r)) (Q.prob (false, r)), ?_, ?_⟩
  · simp only [DeterminedOnSupport, not_forall] at hnd
    rcases hnd with ⟨r₀, x₁, x₂, hx₁, hx₂, hne⟩
    have hboth : 0 < Q.prob (true, r₀) ∧ 0 < Q.prob (false, r₀) := by
      cases h₁ : φ r₀ x₁ <;> cases h₂ : φ r₀ x₂
      · exact absurd (h₁.trans h₂.symm) hne
      · exact ⟨(claimDist_prob_pos_iff P φ true r₀).mpr ⟨x₂, hx₂, h₂⟩,
          (claimDist_prob_pos_iff P φ false r₀).mpr ⟨x₁, hx₁, h₁⟩⟩
      · exact ⟨(claimDist_prob_pos_iff P φ true r₀).mpr ⟨x₁, hx₁, h₁⟩,
          (claimDist_prob_pos_iff P φ false r₀).mpr ⟨x₂, hx₂, h₂⟩⟩
      · exact absurd (h₁.trans h₂.symm) hne
    exact lt_of_lt_of_le (lt_min hboth.1 hboth.2)
      (Finset.single_le_sum (fun r _ => le_min (Q.nonneg (true, r)) (Q.nonneg (false, r)))
        (Finset.mem_univ r₀))
  · intro K
    have hPe : Pe (K.extend Q).margXZ =
        ∑ r : R, (Q.prob (true, r) * K.trans r false + Q.prob (false, r) * K.trans r true) := by
      unfold Pe FinDist.margXZ Kernel.extend
      simp [Fintype.sum_prod_type, Finset.sum_add_distrib, add_comm]
    rw [hPe]
    refine Finset.sum_le_sum fun r _ => ?_
    have hKsum : K.trans r false + K.trans r true = 1 := by
      simpa [Fintype.sum_bool, add_comm] using K.sum_eq_one r
    have h1 := mul_le_mul_of_nonneg_right (min_le_left (Q.prob (true, r)) (Q.prob (false, r)))
      (K.nonneg r false)
    have h2 := mul_le_mul_of_nonneg_right (min_le_right (Q.prob (true, r)) (Q.prob (false, r)))
      (K.nonneg r true)
    have h3 : min (Q.prob (true, r)) (Q.prob (false, r)) =
        min (Q.prob (true, r)) (Q.prob (false, r)) * (K.trans r false + K.trans r true) := by
      rw [hKsum, mul_one]
    linarith

/-- Committed error probability of a selective predictor `K : Kernel R (Option Bool)`
    (where `none` denotes abstention and `some b` denotes committing to `b`). -/
def selectiveErr (P : FinDist (R × X)) (φ : R → X → Bool)
    (K : Kernel R (Option Bool)) : ℝ :=
  let Q := claimDist P φ
  ∑ r : R, (Q.prob (true, r) * K.trans r (some false) +
    Q.prob (false, r) * K.trans r (some true))

/-- Abstention probability `P(Z = none)` of a selective predictor
    `K : Kernel R (Option Bool)`. -/
def abstainProb (P : FinDist (R × X)) (K : Kernel R (Option Bool)) : ℝ :=
  ∑ r : R, P.fst.prob r * K.trans r none

private theorem claimDist_true_add_false (P : FinDist (R × X)) (φ : R → X → Bool) (r : R) :
    (claimDist P φ).prob (true, r) + (claimDist P φ).prob (false, r) = P.fst.prob r := by
  classical
  have hsnd : (claimDist P φ).snd.prob r =
      (claimDist P φ).prob (true, r) + (claimDist P φ).prob (false, r) := by
    change ∑ b : Bool, (claimDist P φ).prob (b, r) = _
    rw [Fintype.sum_bool, add_comm]
  rw [← hsnd]
  simp only [claimDist, FinDist.snd, FinDist.fst, FinDist.map, Fintype.sum_prod_type,
    Prod.mk.injEq]
  rw [Finset.sum_comm]
  trans ∑ r' : R, if r' = r then ∑ x : X, P.prob (r', x) else 0
  · apply Finset.sum_congr rfl; intro r' _
    rw [Finset.sum_comm]
    by_cases hr : r' = r
    · simp only [hr, and_true, ↓reduceIte]
      apply Finset.sum_congr rfl; intro x _
      simp
    · simp [hr]
  · simp

private theorem kernel_option_bool_sum (K : Kernel R (Option Bool)) (r : R) :
    K.trans r none + K.trans r (some false) + K.trans r (some true) = 1 := by
  have h := K.sum_eq_one r
  rw [Fintype.sum_option, Fintype.sum_bool] at h
  linarith

/-- **Error–abstention tradeoff for selective predictors:** if `φ` is not
    determined on the support of `P`, there exists a strictly positive constant
    `c > 0` depending only on `(P, φ)` (the Bayes error floor) such that every
    ungrounded selective predictor `K : Kernel R (Option Bool)` obeys
    `c ≤ selectiveErr P φ K + (1 / 2) * abstainProb P K`. Adding an abstain
    option lets a predictor trade error for abstention, never eliminate both. -/
theorem selective_error_abstain_tradeoff
    (P : FinDist (R × X)) (φ : R → X → Bool) (hnd : ¬ DeterminedOnSupport P φ) :
    ∃ c > 0, ∀ K : Kernel R (Option Bool),
      c ≤ selectiveErr P φ K + (1 / 2 : ℝ) * abstainProb P K := by
  classical
  let Q := claimDist P φ
  refine ⟨∑ r : R, min (Q.prob (true, r)) (Q.prob (false, r)), ?_, ?_⟩
  · simp only [DeterminedOnSupport, not_forall] at hnd
    rcases hnd with ⟨r₀, x₁, x₂, hx₁, hx₂, hne⟩
    have hboth : 0 < Q.prob (true, r₀) ∧ 0 < Q.prob (false, r₀) := by
      cases h₁ : φ r₀ x₁ <;> cases h₂ : φ r₀ x₂
      · exact absurd (h₁.trans h₂.symm) hne
      · exact ⟨(claimDist_prob_pos_iff P φ true r₀).mpr ⟨x₂, hx₂, h₂⟩,
          (claimDist_prob_pos_iff P φ false r₀).mpr ⟨x₁, hx₁, h₁⟩⟩
      · exact ⟨(claimDist_prob_pos_iff P φ true r₀).mpr ⟨x₁, hx₁, h₁⟩,
          (claimDist_prob_pos_iff P φ false r₀).mpr ⟨x₂, hx₂, h₂⟩⟩
      · exact absurd (h₁.trans h₂.symm) hne
    exact lt_of_lt_of_le (lt_min hboth.1 hboth.2)
      (Finset.single_le_sum (fun r _ => le_min (Q.nonneg (true, r)) (Q.nonneg (false, r)))
        (Finset.mem_univ r₀))
  · intro K
    unfold selectiveErr abstainProb
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun r _ => ?_
    have hsumQ : Q.prob (true, r) + Q.prob (false, r) = P.fst.prob r :=
      claimDist_true_add_false P φ r
    have hKsum := kernel_option_bool_sum K r
    have hmin_half : min (Q.prob (true, r)) (Q.prob (false, r)) ≤ (1 / 2 : ℝ) * P.fst.prob r := by
      have h1 := min_le_left (Q.prob (true, r)) (Q.prob (false, r))
      have h2 := min_le_right (Q.prob (true, r)) (Q.prob (false, r))
      linarith
    have h1 := mul_le_mul_of_nonneg_right (min_le_left (Q.prob (true, r)) (Q.prob (false, r)))
      (K.nonneg r (some false))
    have h2 := mul_le_mul_of_nonneg_right (min_le_right (Q.prob (true, r)) (Q.prob (false, r)))
      (K.nonneg r (some true))
    have h3 := mul_le_mul_of_nonneg_right hmin_half (K.nonneg r none)
    have h4 : min (Q.prob (true, r)) (Q.prob (false, r)) =
        min (Q.prob (true, r)) (Q.prob (false, r)) *
          (K.trans r none + K.trans r (some false) + K.trans r (some true)) := by
      rw [hKsum, mul_one]
    linarith

/-- **Zero committed error forces abstention on every ambiguous record:** if `φ`
    is not determined on the support of `P`, there exists a strictly positive
    floor `c > 0` depending only on `(P, φ)` (the total probability mass of
    ambiguous records) such that every selective predictor
    `K : Kernel R (Option Bool)` with zero committed error
    (`selectiveErr P φ K = 0`) abstains with probability `1` on every ambiguous
    record and satisfies `c ≤ abstainProb P K`. -/
theorem undetermined_zero_error_forces_abstain
    (P : FinDist (R × X)) (φ : R → X → Bool) (hnd : ¬ DeterminedOnSupport P φ) :
    ∃ c > 0, ∀ K : Kernel R (Option Bool), selectiveErr P φ K = 0 →
      (∀ r, 0 < (claimDist P φ).prob (true, r) → 0 < (claimDist P φ).prob (false, r) →
        K.trans r none = 1) ∧ c ≤ abstainProb P K := by
  classical
  let Q := claimDist P φ
  let ambig (r : R) : Prop := 0 < Q.prob (true, r) ∧ 0 < Q.prob (false, r)
  refine ⟨∑ r : R, if ambig r then P.fst.prob r else 0, ?_, ?_⟩
  · simp only [DeterminedOnSupport, not_forall] at hnd
    rcases hnd with ⟨r₀, x₁, x₂, hx₁, hx₂, hne⟩
    have hboth : ambig r₀ := by
      cases h₁ : φ r₀ x₁ <;> cases h₂ : φ r₀ x₂
      · exact absurd (h₁.trans h₂.symm) hne
      · exact ⟨(claimDist_prob_pos_iff P φ true r₀).mpr ⟨x₂, hx₂, h₂⟩,
          (claimDist_prob_pos_iff P φ false r₀).mpr ⟨x₁, hx₁, h₁⟩⟩
      · exact ⟨(claimDist_prob_pos_iff P φ true r₀).mpr ⟨x₁, hx₁, h₁⟩,
          (claimDist_prob_pos_iff P φ false r₀).mpr ⟨x₂, hx₂, h₂⟩⟩
      · exact absurd (h₁.trans h₂.symm) hne
    have hr₀ : 0 < P.fst.prob r₀ := by
      rw [← claimDist_true_add_false P φ r₀]
      linarith [hboth.1, hboth.2]
    have hle : (if ambig r₀ then P.fst.prob r₀ else 0) ≤
        ∑ r : R, if ambig r then P.fst.prob r else 0 :=
      Finset.single_le_sum (f := fun r => if ambig r then P.fst.prob r else 0)
        (fun r _ => by dsimp only; split_ifs; exact P.fst.nonneg r; exact le_rfl)
        (Finset.mem_univ r₀)
    rw [if_pos hboth] at hle
    exact lt_of_lt_of_le hr₀ hle
  · intro K hzero
    have hall : ∀ r ∈ Finset.univ,
        Q.prob (true, r) * K.trans r (some false) +
          Q.prob (false, r) * K.trans r (some true) = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun r _ =>
        add_nonneg (mul_nonneg (Q.nonneg (true, r)) (K.nonneg r (some false)))
          (mul_nonneg (Q.nonneg (false, r)) (K.nonneg r (some true)))).mp hzero
    have habst : ∀ r, ambig r → K.trans r none = 1 := by
      intro r ⟨ht, hf⟩
      have hsum0 := hall r (Finset.mem_univ r)
      have h1nn := mul_nonneg (Q.nonneg (true, r)) (K.nonneg r (some false))
      have h2nn := mul_nonneg (Q.nonneg (false, r)) (K.nonneg r (some true))
      have h1 : Q.prob (true, r) * K.trans r (some false) = 0 := by linarith
      have h2 : Q.prob (false, r) * K.trans r (some true) = 0 := by linarith
      have hkF : K.trans r (some false) = 0 := (mul_eq_zero.mp h1).resolve_left ht.ne'
      have hkT : K.trans r (some true) = 0 := (mul_eq_zero.mp h2).resolve_left hf.ne'
      have hKsum := kernel_option_bool_sum K r
      linarith
    refine ⟨fun r ht hf => habst r ⟨ht, hf⟩, ?_⟩
    unfold abstainProb
    refine Finset.sum_le_sum fun r _ => ?_
    split_ifs with ha
    · rw [habst r ha, mul_one]
    · exact mul_nonneg (P.fst.nonneg r) (K.nonneg r none)

end

end Grounding
