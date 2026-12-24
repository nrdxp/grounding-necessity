import Grounding.Defs

/-!
# Grounding.TVDpi — Total Variation Contraction and Le Cam's Coin-Flip Ceiling

Pure finite-sum algebra with zero logarithms:

* `tv_dpi` — stochastic post-processing never increases total variation distance.
* `le_cam_coin_flip_ceiling` — two rival world-states projecting within `ε` TV
  on the corpus cannot be distinguished by any ungrounded kernel and classifier
  with balanced discrimination accuracy above `(1 + ε) / 2`.
* `indistinguishable_ceiling` — when `tv P₁ P₂ = 0` (`P₁ = P₂`), no ungrounded
  stochastic kernel `K : Kernel α β` (regardless of internal compute steps or
  independent randomness, via `of_kernel_with_noise`) beats `1 / 2` in balanced
  discrimination accuracy (uniform 50/50 prior).
* `le_cam_minimax_error` — frequentist/minimax form requiring no prior on
  reality: worst-case error over `{P₁, P₂}` is at least `(1 - ε) / 2`.
* `synthetic_chain_tv_mono` — iterating a memoryless replacement chain of
  ungrounded synthetic kernels never increases total variation distance at any
  subsequent generation.
-/

namespace Grounding

noncomputable section

variable {α β : Type*} [Fintype α] [Fintype β]

/-- Total variation distance between two finite distributions. -/
def tv (P Q : FinDist α) : ℝ :=
  (1 / 2) * ∑ a, |P.prob a - Q.prob a|

/-- Expectation of a real-valued function under a finite distribution. -/
def expect (P : FinDist α) (f : α → ℝ) : ℝ :=
  ∑ a, P.prob a * f a

/-- Iterate a list of ungrounded stochastic kernels on a distribution. -/
def chainPush (P : FinDist α) : List (Kernel α α) → FinDist α
  | [] => P
  | K :: Ks => chainPush (K.push P) Ks

theorem tv_nonneg (P Q : FinDist α) : 0 ≤ tv P Q := by
  exact mul_nonneg (by norm_num) (Finset.sum_nonneg fun _ _ => abs_nonneg _)

theorem tv_self (P : FinDist α) : tv P P = 0 := by
  simp [tv]

theorem tv_eq_zero_iff (P Q : FinDist α) : tv P Q = 0 ↔ P = Q := by
  constructor
  · intro h
    have hsum : ∑ a, |P.prob a - Q.prob a| = 0 := by unfold tv at h; linarith
    have hall := (Finset.sum_eq_zero_iff_of_nonneg fun _ _ => abs_nonneg _).mp hsum
    ext a
    exact sub_eq_zero.mp (abs_eq_zero.mp (hall a (Finset.mem_univ a)))
  · rintro rfl
    exact tv_self P

theorem tv_symm (P Q : FinDist α) : tv P Q = tv Q P := by
  simp only [tv, abs_sub_comm]

theorem tv_le_one (P Q : FinDist α) : tv P Q ≤ 1 := by
  have hsum : ∑ a, |P.prob a - Q.prob a| ≤ ∑ a, (P.prob a + Q.prob a) :=
    Finset.sum_le_sum fun a _ =>
      abs_le.mpr ⟨by linarith [P.nonneg a], by linarith [Q.nonneg a]⟩
  rw [Finset.sum_add_distrib, P.sum_eq_one, Q.sum_eq_one] at hsum
  unfold tv
  linarith

/-- **Total Variation Data Processing Inequality:** no ungrounded stochastic
    kernel can increase the total variation distance between two distributions. -/
theorem tv_dpi (K : Kernel α β) (P Q : FinDist α) :
    tv (K.push P) (K.push Q) ≤ tv P Q := by
  have hb : ∀ b, |(K.push P).prob b - (K.push Q).prob b| ≤
      ∑ a, |P.prob a - Q.prob a| * K.trans a b := by
    intro b
    calc |(K.push P).prob b - (K.push Q).prob b|
        = |∑ a, (P.prob a - Q.prob a) * K.trans a b| := by
          simp only [Kernel.push, ← Finset.sum_sub_distrib, sub_mul]
      _ ≤ ∑ a, |(P.prob a - Q.prob a) * K.trans a b| :=
          Finset.abs_sum_le_sum_abs _ _
      _ = ∑ a, |P.prob a - Q.prob a| * K.trans a b := by
          refine Finset.sum_congr rfl fun a _ => ?_
          rw [abs_mul, abs_of_nonneg (K.nonneg a b)]
  have hsum : ∑ b, |(K.push P).prob b - (K.push Q).prob b| ≤
      ∑ a, |P.prob a - Q.prob a| := by
    calc ∑ b, |(K.push P).prob b - (K.push Q).prob b|
        ≤ ∑ b, ∑ a, |P.prob a - Q.prob a| * K.trans a b :=
          Finset.sum_le_sum fun b _ => hb b
      _ = ∑ a, ∑ b, |P.prob a - Q.prob a| * K.trans a b := Finset.sum_comm
      _ = ∑ a, |P.prob a - Q.prob a| := by
          simp_rw [← Finset.mul_sum, K.sum_eq_one, mul_one]
  unfold tv
  linarith

/-- **Variational bound:** any randomized test `t : α → [0, 1]` separates `P`
    and `Q` by at most `tv P Q`. -/
theorem abs_expect_sub_le_tv (P Q : FinDist α) (t : α → ℝ)
    (ht : ∀ a, 0 ≤ t a ∧ t a ≤ 1) :
    |expect P t - expect Q t| ≤ tv P Q := by
  have hzero : ∑ a, (1 / 2 : ℝ) * (P.prob a - Q.prob a) = 0 := by
    rw [← Finset.mul_sum, Finset.sum_sub_distrib, P.sum_eq_one, Q.sum_eq_one, sub_self, mul_zero]
  have hdiff : expect P t - expect Q t = ∑ a, (t a - 1 / 2) * (P.prob a - Q.prob a) := by
    calc expect P t - expect Q t
        = (∑ a, P.prob a * t a - ∑ a, Q.prob a * t a) -
            ∑ a, (1 / 2 : ℝ) * (P.prob a - Q.prob a) := by
          rw [hzero, sub_zero]; rfl
      _ = ∑ a, ((P.prob a * t a - Q.prob a * t a) - (1 / 2 : ℝ) * (P.prob a - Q.prob a)) := by
          simp only [← Finset.sum_sub_distrib]
      _ = ∑ a, (t a - 1 / 2) * (P.prob a - Q.prob a) :=
          Finset.sum_congr rfl fun a _ => by ring
  rw [hdiff]
  calc |∑ a, (t a - 1 / 2) * (P.prob a - Q.prob a)|
      ≤ ∑ a, |(t a - 1 / 2) * (P.prob a - Q.prob a)| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ a, (1 / 2 : ℝ) * |P.prob a - Q.prob a| := by
        refine Finset.sum_le_sum fun a _ => ?_
        rw [abs_mul]
        have hta : |t a - 1 / 2| ≤ 1 / 2 :=
          abs_le.mpr ⟨by linarith [(ht a).1], by linarith [(ht a).2]⟩
        exact mul_le_mul_of_nonneg_right hta (abs_nonneg _)
    _ = tv P Q := by
        rw [← Finset.mul_sum]; rfl

/-- **Le Cam's coin-flip ceiling:** if two rival world-states project to
    corpus distributions `P₁, P₂` with `tv P₁ P₂ ≤ ε`, then for every
    ungrounded model `K : Kernel α β` and every randomized classifier
    `t : β → [0, 1]`, balanced discrimination accuracy is at most `(1 + ε) / 2`. -/
theorem le_cam_coin_flip_ceiling {ε : ℝ} (P₁ P₂ : FinDist α) (hε : tv P₁ P₂ ≤ ε)
    (K : Kernel α β) (t : β → ℝ) (ht : ∀ b, 0 ≤ t b ∧ t b ≤ 1) :
    (1 / 2) * expect (K.push P₁) t + (1 / 2) * (1 - expect (K.push P₂) t) ≤
      (1 + ε) / 2 := by
  have h1 := le_abs_self (expect (K.push P₁) t - expect (K.push P₂) t)
  have h2 := abs_expect_sub_le_tv (K.push P₁) (K.push P₂) t ht
  have h3 := tv_dpi K P₁ P₂
  linarith

/-- **Indistinguishability ceiling:** when two rival hypotheses induce identical
    corpus distributions (`tv P₁ P₂ = 0`, equivalently `P₁ = P₂`), no ungrounded
    stochastic kernel beats a fair coin flip (`1 / 2`) in balanced discrimination
    accuracy (uniform 50/50 prior). -/
theorem indistinguishable_ceiling (P₁ P₂ : FinDist α) (h0 : tv P₁ P₂ = 0)
    (K : Kernel α β) (t : β → ℝ) (ht : ∀ b, 0 ≤ t b ∧ t b ≤ 1) :
    (1 / 2) * expect (K.push P₁) t + (1 / 2) * (1 - expect (K.push P₂) t) ≤
      1 / 2 := by
  linarith [le_cam_coin_flip_ceiling P₁ P₂ h0.le K t ht]

/-- **Minimax (frequentist) Le Cam error floor:** requiring no prior over the
    two rival world-states, every ungrounded kernel `K` and randomized test
    `t : β → [0, 1]` suffers worst-case error at least `(1 - ε) / 2`. -/
theorem le_cam_minimax_error {ε : ℝ} (P₁ P₂ : FinDist α) (hε : tv P₁ P₂ ≤ ε)
    (K : Kernel α β) (t : β → ℝ) (ht : ∀ b, 0 ≤ t b ∧ t b ≤ 1) :
    (1 - ε) / 2 ≤ max (1 - expect (K.push P₁) t) (expect (K.push P₂) t) := by
  have hacc := le_cam_coin_flip_ceiling P₁ P₂ hε K t ht
  have h1 : 1 - expect (K.push P₁) t ≤
      max (1 - expect (K.push P₁) t) (expect (K.push P₂) t) := le_max_left _ _
  have h2 : expect (K.push P₂) t ≤
      max (1 - expect (K.push P₁) t) (expect (K.push P₂) t) := le_max_right _ _
  linarith

private theorem chainPush_append (P : FinDist α) (Ks₁ Ks₂ : List (Kernel α α)) :
    chainPush P (Ks₁ ++ Ks₂) = chainPush (chainPush P Ks₁) Ks₂ := by
  induction Ks₁ generalizing P with
  | nil => rfl
  | cons K Ks ih => exact ih (K.push P)

private theorem chainPush_tv_le (P Q : FinDist α) (Ks : List (Kernel α α)) :
    tv (chainPush P Ks) (chainPush Q Ks) ≤ tv P Q := by
  induction Ks generalizing P Q with
  | nil => exact le_rfl
  | cons K Ks ih => exact (ih (K.push P) (K.push Q)).trans (tv_dpi K P Q)

/-- **Recursive synthetic TV non-expansion:** extending any memoryless
    replacement chain `Ks₁` by further ungrounded generations `Ks₂` (without
    re-injecting `P` or external verifiers) never increases total variation
    distance (`Ks₁ = []` yields `tv (chainPush P Ks₂) (chainPush Q Ks₂) ≤ tv P Q`). -/
theorem synthetic_chain_tv_mono (P Q : FinDist α) (Ks₁ Ks₂ : List (Kernel α α)) :
    tv (chainPush P (Ks₁ ++ Ks₂)) (chainPush Q (Ks₁ ++ Ks₂)) ≤
      tv (chainPush P Ks₁) (chainPush Q Ks₁) := by
  rw [chainPush_append, chainPush_append]
  exact chainPush_tv_le (chainPush P Ks₁) (chainPush Q Ks₁) Ks₂

end

end Grounding
