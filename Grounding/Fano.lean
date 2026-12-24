import Grounding.GroundingBounds

/-!
# Grounding.Fano — Fano's Inequality and the Ungrounded Error Bound

Whenever the corpus `Y` is a lossy shadow of reality `X` (`H(X | Y) > 0`),
any ungrounded estimator `X̂` satisfying the Markov closure `X → Y → X̂`
(which absorbs arbitrary compute and independent randomness via
`of_kernel_with_noise`) obeys Fano's inequality:

* `fano_base`: `H(X | X̂) ≤ h₂(Pe) + Pe * ln(|α| - 1)`
* `fano_ungrounded` (tight, non-vacuous at `|α| = 2`):
  `H(X | Y) ≤ h₂(Pe) + Pe * ln(|α| - 1)`
* `fano_ungrounded_floor` (relaxed `h₂ ≤ ln 2` form):
  `H(X | Y) ≤ ln 2 + Pe * ln(|α| - 1)`
* `fano_ungrounded_error_lb` (for `|α| ≥ 3`): `(H(X | Y) - ln 2) / ln(|α| - 1) ≤ Pe`
* `fano_ungrounded_error_pos`: `0 < H(X | Y) → 0 < Pe` (no zero-error estimator).

Here `Pe` is the exact 0–1 equality error probability `P(X ≠ X̂)`, and
`fano_ungrounded_error_lb` is non-positive (hence vacuous) whenever
`H(X | Y) ≤ ln 2`.
-/

namespace Grounding

noncomputable section

variable {α β : Type*} [Fintype α] [Fintype β]

/-- Binary Shannon entropy `h₂(p)` in nats. Meaningful on `[0, 1]` (outside
    `[0, 1]`, Mathlib defines `Real.log (-x) = Real.log x`). -/
def h₂ (p : ℝ) : ℝ :=
  -(p * Real.log p + (1 - p) * Real.log (1 - p))

open scoped Classical in
/-- Error probability `P(X ≠ X̂)` for a joint distribution on `α × α`. -/
def Pe (P : FinDist (α × α)) : ℝ :=
  ∑ p, if p.1 ≠ p.2 then P.prob p else 0

theorem Pe_nonneg (P : FinDist (α × α)) : 0 ≤ Pe P := by
  classical
  unfold Pe
  refine Finset.sum_nonneg fun p _ => ?_
  split_ifs
  · exact P.nonneg p
  · exact le_rfl

theorem Pe_le_one (P : FinDist (α × α)) : Pe P ≤ 1 := by
  classical
  unfold Pe
  calc
    ∑ p, (if p.1 ≠ p.2 then P.prob p else 0)
      ≤ ∑ p, P.prob p := Finset.sum_le_sum fun p _ => by
        split_ifs
        · exact le_rfl
        · exact P.nonneg p
    _ = 1 := P.sum_eq_one

private def boolDist (p : ℝ) (hp0 : 0 ≤ p) (hp1 : p ≤ 1) : FinDist Bool where
  prob b := if b then p else 1 - p
  nonneg b := by cases b <;> dsimp <;> linarith
  sum_eq_one := by simp

private theorem H_boolDist (p : ℝ) (hp0 : 0 ≤ p) (hp1 : p ≤ 1) :
    H (boolDist p hp0 hp1) = h₂ p := by
  simp [H, boolDist, h₂]

theorem h₂_le_log_two {p : ℝ} (hp0 : 0 ≤ p) (hp1 : p ≤ 1) :
    h₂ p ≤ Real.log 2 := by
  rw [← H_boolDist p hp0 hp1]
  simpa using H_le_log_card (boolDist p hp0 hp1)

open scoped Classical in
/-- **Fano's inequality:** for any joint distribution on `(X, X̂)` over a finite
    alphabet with `|α| ≥ 2`, `H(X | X̂) ≤ h₂(Pe) + Pe * ln(|α| - 1)`. -/
theorem fano_base (P : FinDist (α × α)) (hcard : 2 ≤ Fintype.card α) :
    H_cond P ≤ h₂ (Pe P) + Pe P * Real.log ((Fintype.card α : ℝ) - 1) := by
  let Q : FinDist (α × (Bool × α)) := P.map (fun (x, y) => (x, (decide (x ≠ y), y)))
  have hQprob : ∀ x b y, Q.prob (x, (b, y)) = if decide (x ≠ y) = b then P.prob (x, y) else 0 := by
    intro x b y
    simp only [Q, FinDist.map, Fintype.sum_prod_type, Prod.mk.injEq]
    trans ∑ x' : α, ∑ y' : α, if x' = x then (if y' = y then (if decide (x' ≠ y') = b then P.prob (x', y') else 0) else 0) else 0
    · apply Finset.sum_congr rfl; intro x' _
      apply Finset.sum_congr rfl; intro y' _
      by_cases hx : x' = x <;> by_cases hy : y' = y <;> simp [hx, hy]
    · simp
  have hHQ : H Q = H P := by
    unfold H
    congr 1
    simp_rw [Fintype.sum_prod_type, hQprob]
    refine Finset.sum_congr rfl fun x _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun y _ => ?_
    have hterm : ∀ b : Bool,
        (if decide (x ≠ y) = b then P.prob (x, y) else 0) *
          Real.log (if decide (x ≠ y) = b then P.prob (x, y) else 0) =
        if decide (x ≠ y) = b then P.prob (x, y) * Real.log (P.prob (x, y)) else 0 := by
      intro b; split_ifs <;> simp
    simp_rw [hterm]
    by_cases hxy : x = y <;> simp [hxy]
  have hQss : Q.snd.snd = P.snd := by
    ext y
    simp only [FinDist.snd, hQprob]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun x _ => by by_cases hxy : x = y <;> simp [hxy]
  have hQsf_true : Q.snd.fst.prob true = Pe P := by
    simp only [FinDist.fst, FinDist.snd, hQprob, Pe, Fintype.sum_prod_type]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => by simp
  have hQsf : Q.snd.fst = boolDist (Pe P) (Pe_nonneg P) (Pe_le_one P) := by
    ext b
    cases b
    · have hsum := Q.snd.fst.sum_eq_one
      rw [Fintype.sum_bool, hQsf_true] at hsum
      simp [boolDist]; linarith
    · simp [boolDist, hQsf_true]
  have hchain : H_cond P = H_cond Q + H_cond Q.snd := by
    unfold H_cond
    rw [hHQ, hQss]
    ring
  have hE_le : H_cond Q.snd ≤ h₂ (Pe P) := by
    rw [← H_boolDist (Pe P) (Pe_nonneg P) (Pe_le_one P), ← hQsf]
    exact H_cond_le_H Q.snd
  have hcard1 : 1 ≤ Fintype.card α := by omega
  have hQ_le : H_cond Q ≤ Pe P * Real.log ((Fintype.card α : ℝ) - 1) := by
    rw [H_cond_eq_sum Q]
    calc
      ∑ p : Bool × α, (if hp : 0 < Q.snd.prob p then Q.snd.prob p * H (Q.condFst p hp) else 0)
        ≤ ∑ p : Bool × α, if p.1 then Q.snd.prob p * Real.log ((Fintype.card α : ℝ) - 1) else 0 := by
          refine Finset.sum_le_sum fun ⟨b, y⟩ _ => ?_
          by_cases hb : 0 < Q.snd.prob (b, y)
          · rw [dif_pos hb]
            cases b
            · simp only [Bool.false_eq_true, ↓reduceIte]
              have hle : H (Q.condFst (false, y) hb) ≤ Real.log (({y} : Finset α).card : ℝ) := by
                refine H_le_log_card_of_support _ {y} fun x hx => ?_
                have hpos : 0 < Q.prob (x, (false, y)) := by
                  by_contra hle
                  simp [FinDist.condFst, le_antisymm (not_lt.mp hle) (Q.nonneg _)] at hx
                rw [hQprob] at hpos
                by_cases hxy : x = y
                · simp [hxy]
                · simp [hxy] at hpos
              simp only [Finset.card_singleton, Nat.cast_one, Real.log_one] at hle
              exact mul_nonpos_of_nonneg_of_nonpos hb.le hle
            · simp only [↓reduceIte]
              refine mul_le_mul_of_nonneg_left ?_ hb.le
              have hscard : ((Finset.univ.erase y).card : ℝ) = (Fintype.card α : ℝ) - 1 := by
                simp [Finset.card_erase_of_mem, Nat.cast_sub hcard1]
              rw [← hscard]
              refine H_le_log_card_of_support _ (Finset.univ.erase y) fun x hx => ?_
              have hpos : 0 < Q.prob (x, (true, y)) := by
                by_contra hle
                simp [FinDist.condFst, le_antisymm (not_lt.mp hle) (Q.nonneg _)] at hx
              rw [hQprob] at hpos
              refine Finset.mem_erase.mpr ⟨?_, Finset.mem_univ x⟩
              intro hEq; subst hEq; simp at hpos
          · rw [dif_neg hb]
            have hb0 : Q.snd.prob (b, y) = 0 := le_antisymm (not_lt.mp hb) (Q.snd.nonneg _)
            simp [hb0]
      _ = Q.snd.fst.prob true * Real.log ((Fintype.card α : ℝ) - 1) := by
          rw [Fintype.sum_prod_type, Fintype.sum_bool]
          simp [FinDist.fst, Finset.sum_mul]
      _ = Pe P * Real.log ((Fintype.card α : ℝ) - 1) := by rw [hQsf_true]
  linarith

/-- **Tight ungrounded Fano bound:** for any ungrounded estimator `X → Y → X̂`
    with `|α| ≥ 2`, `H(X | Y) ≤ h₂(Pe(X, X̂)) + Pe(X, X̂) * ln(|α| - 1)`.
    Non-vacuous even at `|α| = 2`, where it reduces to `H(X | Y) ≤ h₂(Pe)`. -/
theorem fano_ungrounded (P : FinDist (α × β × α))
    (hmarkov : P.IsMarkov) (hcard : 2 ≤ Fintype.card α) :
    H_cond P.margXY ≤ h₂ (Pe P.margXZ) + Pe P.margXZ * Real.log ((Fintype.card α : ℝ) - 1) :=
  le_trans (cond_entropy_dpi P hmarkov) (fano_base P.margXZ hcard)

/-- **Relaxed ungrounded Fano bound:** replacing `h₂(Pe)` with its upper bound
    `ln 2` gives `H(X | Y) ≤ ln 2 + Pe(X, X̂) * ln(|α| - 1)`. -/
theorem fano_ungrounded_floor (P : FinDist (α × β × α))
    (hmarkov : P.IsMarkov) (hcard : 2 ≤ Fintype.card α) :
    H_cond P.margXY ≤ Real.log 2 + Pe P.margXZ * Real.log ((Fintype.card α : ℝ) - 1) := by
  have h1 := fano_ungrounded P hmarkov hcard
  have h2 := h₂_le_log_two (Pe_nonneg P.margXZ) (Pe_le_one P.margXZ)
  linarith

/-- **Explicit error lower bound (`|α| ≥ 3`):**
    `Pe(X, X̂) ≥ (H(X | Y) - ln 2) / ln(|α| - 1)` (strictly positive whenever
    `H(X | Y) > ln 2`). -/
theorem fano_ungrounded_error_lb (P : FinDist (α × β × α))
    (hmarkov : P.IsMarkov) (hcard : 3 ≤ Fintype.card α) :
    (H_cond P.margXY - Real.log 2) / Real.log ((Fintype.card α : ℝ) - 1) ≤ Pe P.margXZ := by
  have hcard2 : 2 ≤ Fintype.card α := by omega
  have hfloor := fano_ungrounded_floor P hmarkov hcard2
  have hlog_pos : 0 < Real.log ((Fintype.card α : ℝ) - 1) := by
    apply Real.log_pos
    have h3 : (3 : ℝ) ≤ (Fintype.card α : ℝ) := by exact_mod_cast hcard
    linarith
  rw [div_le_iff₀ hlog_pos]
  linarith

/-- **No zero-error ungrounded estimator:** whenever the corpus leaves positive
    residual uncertainty (`H(X | Y) > 0`), every ungrounded estimator suffers
    strictly positive error probability (`Pe > 0`). -/
theorem fano_ungrounded_error_pos (P : FinDist (α × β × α))
    (hmarkov : P.IsMarkov) (hpos : 0 < H_cond P.margXY) :
    0 < Pe P.margXZ := by
  haveI : Nonempty α := P.margX.nonempty
  have hcard1 : 1 ≤ Fintype.card α := Fintype.card_pos
  have hcard2 : 2 ≤ Fintype.card α := by
    by_contra hlt
    have h1 : Fintype.card α = 1 := by omega
    have hle : H_cond P.margXY ≤ 0 := calc
      H_cond P.margXY ≤ H P.margXY.fst := H_cond_le_H P.margXY
      _ ≤ Real.log (Fintype.card α : ℝ) := H_le_log_card P.margXY.fst
      _ = 0 := by simp [h1]
    linarith
  refine lt_of_le_of_ne (Pe_nonneg P.margXZ) (Ne.symm fun h0 => ?_)
  have hf := fano_ungrounded P hmarkov hcard2
  rw [h0] at hf
  have hh0 : h₂ 0 = 0 := by simp [h₂]
  rw [hh0, zero_mul, add_zero] at hf
  linarith

end

end Grounding
