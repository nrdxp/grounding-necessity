import Grounding.Defs
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# Grounding.InfoTheory — Elementary Finite Information Theory (in Nats)

Self-contained finite Shannon primitives over `ℝ` and natural logarithms
(`Real.log`), derived directly from `Real.log_le_sub_one_of_pos` and
`Real.log_lt_sub_one_of_pos`:

* `kl_nonneg` (Gibbs' inequality) and `kl_eq_zero_iff` (equality iff `P = Q`)
* `log_sum_ineq` (Log-Sum inequality)
* `kl_dpi` (Kullback–Leibler Data Processing Inequality)
* `H`, `H_cond`, `I`, `I_cond` and their non-negativity, chain rules, support
  bounds, conditional-entropy upper bound (`I_cond_le_H_margZ`), and exact
  Markov characterization (`I_cond_eq_zero_iff_isMarkov`).

Note: in Mathlib `Real.log 0 = 0` and `x / 0 = 0`, so `0 * Real.log 0 = 0` holds
without branch boilerplate, but `kl P Q` does **not** evaluate to `+∞` outside
`P.AbsCont Q`. All theorems requiring `P ≪ Q` carry `FinDist.AbsCont P Q`
explicitly.
-/

namespace Grounding

noncomputable section

variable {α β γ : Type*} [Fintype α] [Fintype β] [Fintype γ]

/-- Kullback–Leibler divergence `D_KL(P ‖ Q)` in nats. Meaningful only under
    `P.AbsCont Q`: outside that hypothesis, `ℝ` division/log totalization
    (`x / 0 = 0`, `Real.log 0 = 0`) evaluates missing-support terms to `0`
    rather than `+∞`. -/
def kl (P Q : FinDist α) : ℝ :=
  ∑ a, P.prob a * Real.log (P.prob a / Q.prob a)

/-- Shannon entropy `H(P)` in nats. -/
def H (P : FinDist α) : ℝ :=
  - ∑ a, P.prob a * Real.log (P.prob a)

/-- Conditional entropy `H(X | Y) = H(X, Y) - H(Y)` in nats. -/
def H_cond (P : FinDist (α × β)) : ℝ :=
  H P - H P.snd

/-- Mutual information `I(X; Y) = H(X) + H(Y) - H(X, Y)` in nats. -/
def I (P : FinDist (α × β)) : ℝ :=
  H P.fst + H P.snd - H P

/-- Conditional mutual information `I(α; γ | β) = H(X, Y) + H(Y, Z) - H(Y) - H(X, Y, Z)`
    in nats, conditioning on the **middle** coordinate `β` (matching Markov order `α → β → γ`). -/
def I_cond (P : FinDist (α × β × γ)) : ℝ :=
  H P.margXY + H P.margYZ - H P.margY - H P

private theorem sub_le_mul_log_div {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) (h : q = 0 → p = 0) :
    p - q ≤ p * Real.log (p / q) := by
  by_cases hp0 : p = 0
  · simp [hp0, hq]
  · have hp_pos : 0 < p := lt_of_le_of_ne hp (Ne.symm hp0)
    have hq_pos : 0 < q := lt_of_le_of_ne hq (Ne.symm fun hq0 => hp0 (h hq0))
    have hlog := Real.log_le_sub_one_of_pos (div_pos hq_pos hp_pos)
    have hinv : Real.log (q / p) = -Real.log (p / q) := by
      rw [← inv_div, Real.log_inv]
    rw [hinv] at hlog
    have hmul := mul_le_mul_of_nonneg_left hlog hp
    have hcancel : p * (q / p - 1) = q - p := by
      rw [mul_sub, mul_one, mul_div_cancel₀ q hp0]
    linarith

private theorem sub_lt_mul_log_div {p q : ℝ} (hp : 0 < p) (hq : 0 ≤ q)
    (h : q = 0 → p = 0) (hne : p ≠ q) :
    p - q < p * Real.log (p / q) := by
  have hq_pos : 0 < q := lt_of_le_of_ne hq (Ne.symm fun hq0 => hp.ne' (h hq0))
  have hne1 : q / p ≠ 1 := fun h1 => hne ((div_eq_one_iff_eq hp.ne').mp h1).symm
  have hlog := Real.log_lt_sub_one_of_pos (div_pos hq_pos hp) hne1
  have hinv : Real.log (q / p) = -Real.log (p / q) := by
    rw [← inv_div, Real.log_inv]
  rw [hinv] at hlog
  have hmul := mul_lt_mul_of_pos_left hlog hp
  have hcancel : p * (q / p - 1) = q - p := by
    rw [mul_sub, mul_one, mul_div_cancel₀ q hp.ne']
  linarith

private theorem mul_log_div (x y : ℝ) (hy : y ≠ 0) :
    x * Real.log (x / y) = x * Real.log x - x * Real.log y := by
  by_cases hx : x = 0
  · simp [hx]
  · rw [Real.log_div hx hy, mul_sub]

/-- **Gibbs' inequality:** `D_KL(P ‖ Q) ≥ 0` whenever `P ≪ Q`. -/
theorem kl_nonneg {P Q : FinDist α} (h : P.AbsCont Q) : 0 ≤ kl P Q := by
  have hsum : ∑ a, (P.prob a - Q.prob a) ≤ ∑ a, P.prob a * Real.log (P.prob a / Q.prob a) :=
    Finset.sum_le_sum fun a _ => sub_le_mul_log_div (P.nonneg a) (Q.nonneg a) (h a)
  rw [Finset.sum_sub_distrib, P.sum_eq_one, Q.sum_eq_one, sub_self] at hsum
  exact hsum

private theorem kl_self (P : FinDist α) : kl P P = 0 := by
  unfold kl
  refine Finset.sum_eq_zero fun a _ => ?_
  by_cases ha : P.prob a = 0
  · simp [ha]
  · rw [div_self ha, Real.log_one, mul_zero]

/-- **Equality case of Gibbs' inequality:** under `P ≪ Q`, `D_KL(P ‖ Q) = 0 ↔ P = Q`. -/
theorem kl_eq_zero_iff {P Q : FinDist α} (h : P.AbsCont Q) : kl P Q = 0 ↔ P = Q := by
  constructor
  · intro hkl
    have hsum :
        ∑ a, (P.prob a * Real.log (P.prob a / Q.prob a) - (P.prob a - Q.prob a)) = 0 := by
      rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, P.sum_eq_one, Q.sum_eq_one, sub_self,
        sub_zero]
      exact hkl
    have hall := (Finset.sum_eq_zero_iff_of_nonneg fun a _ =>
      sub_nonneg.mpr (sub_le_mul_log_div (P.nonneg a) (Q.nonneg a) (h a))).mp hsum
    ext a
    have ha := sub_eq_zero.mp (hall a (Finset.mem_univ a))
    by_cases hp0 : P.prob a = 0
    · simp only [hp0, zero_mul, zero_sub] at ha
      linarith
    · by_contra hne
      have hp_pos : 0 < P.prob a := lt_of_le_of_ne (P.nonneg a) (Ne.symm hp0)
      linarith [sub_lt_mul_log_div hp_pos (Q.nonneg a) (h a) hne]
  · rintro rfl
    exact kl_self P

/-- **Log-Sum inequality:** finite elementary form derived from `sub_le_mul_log_div`. -/
theorem log_sum_ineq {ι : Type*} (s : Finset ι) (a b : ι → ℝ)
    (ha : ∀ i ∈ s, 0 ≤ a i) (hb : ∀ i ∈ s, 0 ≤ b i)
    (hac : ∀ i ∈ s, b i = 0 → a i = 0) :
    (∑ i ∈ s, a i) * Real.log ((∑ i ∈ s, a i) / (∑ i ∈ s, b i)) ≤
      ∑ i ∈ s, a i * Real.log (a i / b i) := by
  set A := ∑ i ∈ s, a i
  set B := ∑ i ∈ s, b i
  have hA0 : 0 ≤ A := Finset.sum_nonneg ha
  have hB0 : 0 ≤ B := Finset.sum_nonneg hb
  by_cases hAz : A = 0
  · have hai : ∀ i ∈ s, a i = 0 := (Finset.sum_eq_zero_iff_of_nonneg ha).mp hAz
    rw [hAz, zero_mul, Finset.sum_eq_zero fun i hi => by simp [hai i hi]]
  · have hBz : B ≠ 0 := fun hBz =>
      hAz (Finset.sum_eq_zero fun i hi =>
        hac i hi ((Finset.sum_eq_zero_iff_of_nonneg hb).mp hBz i hi))
    have hAB_pos : 0 < A / B :=
      div_pos (lt_of_le_of_ne hA0 (Ne.symm hAz)) (lt_of_le_of_ne hB0 (Ne.symm hBz))
    have hpt : ∀ i ∈ s,
        a i - (A / B) * b i ≤ a i * Real.log (a i / b i) - a i * Real.log (A / B) := by
      intro i hi
      have hstep := sub_le_mul_log_div (ha i hi) (mul_nonneg hAB_pos.le (hb i hi))
        (fun hq => hac i hi ((mul_eq_zero.mp hq).resolve_left hAB_pos.ne'))
      by_cases hai : a i = 0
      · simpa [hai] using hstep
      · have hbi : b i ≠ 0 := fun hbi => hai (hac i hi hbi)
        have hdiv : a i / ((A / B) * b i) = (a i / b i) / (A / B) := by
          rw [mul_comm, ← div_div]
        rwa [hdiv, Real.log_div (div_ne_zero hai hbi) hAB_pos.ne', mul_sub] at hstep
    have hsum := Finset.sum_le_sum hpt
    rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_mul,
      div_mul_cancel₀ A hBz, sub_self] at hsum
    linarith

/-- **KL Data Processing Inequality:** stochastic kernels preserve absolute
    continuity and never increase KL divergence. -/
theorem kl_dpi (K : Kernel α β) {P Q : FinDist α} (h : P.AbsCont Q) :
    (K.push P).AbsCont (K.push Q) ∧ kl (K.push P) (K.push Q) ≤ kl P Q := by
  have hAC : (K.push P).AbsCont (K.push Q) := by
    intro b hb
    have hall : ∀ a ∈ Finset.univ, Q.prob a * K.trans a b = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun a _ =>
        mul_nonneg (Q.nonneg a) (K.nonneg a b)).mp hb
    exact Finset.sum_eq_zero fun a ha => by
      rcases mul_eq_zero.mp (hall a ha) with hqa | hkab
      · simp [h a hqa]
      · simp [hkab]
  refine ⟨hAC, ?_⟩
  unfold kl Kernel.push
  dsimp only
  calc
    ∑ b, (∑ a, P.prob a * K.trans a b) *
        Real.log ((∑ a, P.prob a * K.trans a b) / (∑ a, Q.prob a * K.trans a b))
      ≤ ∑ b, ∑ a, (P.prob a * K.trans a b) *
          Real.log ((P.prob a * K.trans a b) / (Q.prob a * K.trans a b)) := by
        refine Finset.sum_le_sum fun b _ => log_sum_ineq Finset.univ
          (fun a => P.prob a * K.trans a b) (fun a => Q.prob a * K.trans a b)
          (fun a _ => mul_nonneg (P.nonneg a) (K.nonneg a b))
          (fun a _ => mul_nonneg (Q.nonneg a) (K.nonneg a b))
          (fun a _ hq => ?_)
        rcases mul_eq_zero.mp hq with hqa | hkab
        · simp [h a hqa]
        · simp [hkab]
    _ = ∑ b, ∑ a, (P.prob a * Real.log (P.prob a / Q.prob a)) * K.trans a b := by
        refine Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun a _ => ?_
        by_cases hk : K.trans a b = 0
        · simp [hk]
        · rw [mul_div_mul_right _ _ hk]
          ring
    _ = ∑ a, P.prob a * Real.log (P.prob a / Q.prob a) := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [← Finset.mul_sum, K.sum_eq_one a, mul_one]

private theorem mul_log_nonpos {p : ℝ} (hp0 : 0 ≤ p) (hp1 : p ≤ 1) :
    p * Real.log p ≤ 0 := by
  by_cases hpz : p = 0
  · simp [hpz]
  · have hp_pos : 0 < p := lt_of_le_of_ne hp0 (Ne.symm hpz)
    have hlog : Real.log p ≤ 0 := by linarith [Real.log_le_sub_one_of_pos hp_pos]
    exact mul_nonpos_of_nonneg_of_nonpos hp0 hlog

theorem H_nonneg (P : FinDist α) : 0 ≤ H P := by
  unfold H
  exact neg_nonneg.mpr (Finset.sum_nonpos fun a _ =>
    mul_log_nonpos (P.nonneg a) (P.prob_le_one a))

/-- Support upper bound: if `P` is supported on `s`, then `H(P) ≤ ln |s|`. -/
theorem H_le_log_card_of_support (P : FinDist α) (s : Finset α)
    (hs : ∀ a, 0 < P.prob a → a ∈ s) :
    H P ≤ Real.log (s.card : ℝ) := by
  have hne : s.Nonempty := let ⟨a, ha⟩ := P.exists_prob_pos; ⟨a, hs a ha⟩
  let U := FinDist.uniformOn s hne
  have hcard_pos : (0 : ℝ) < s.card := Nat.cast_pos.mpr hne.card_pos
  have hPU : P.AbsCont U := by
    intro a hu
    by_contra hpa
    have hpos : 0 < P.prob a := lt_of_le_of_ne (P.nonneg a) (Ne.symm hpa)
    have hu_eq : U.prob a = (s.card : ℝ)⁻¹ := if_pos (hs a hpos)
    rw [hu_eq] at hu
    exact inv_ne_zero hcard_pos.ne' hu
  have hkl := kl_nonneg hPU
  have hkl_eq : kl P U = Real.log (s.card : ℝ) - H P := by
    unfold kl H
    have hterm : ∀ a ∈ Finset.univ,
        P.prob a * Real.log (P.prob a / U.prob a) =
          P.prob a * Real.log (s.card : ℝ) + P.prob a * Real.log (P.prob a) := by
      intro a _
      by_cases hpa : P.prob a = 0
      · simp [hpa]
      · have hpos : 0 < P.prob a := lt_of_le_of_ne (P.nonneg a) (Ne.symm hpa)
        have hu_eq : U.prob a = (s.card : ℝ)⁻¹ := if_pos (hs a hpos)
        rw [hu_eq, div_inv_eq_mul, Real.log_mul hpa hcard_pos.ne']
        ring
    rw [Finset.sum_congr rfl hterm, Finset.sum_add_distrib, ← Finset.sum_mul,
      P.sum_eq_one, one_mul]
    ring
  linarith

theorem H_le_log_card (P : FinDist α) : H P ≤ Real.log (Fintype.card α : ℝ) := by
  simpa only [Finset.card_univ] using
    H_le_log_card_of_support P Finset.univ (fun a _ => Finset.mem_univ a)

private theorem prob_eq_zero_of_prob_eq_one {P : FinDist α} {a₀ a : α}
    (ha₀ : P.prob a₀ = 1) (hne : a ≠ a₀) : P.prob a = 0 := by
  classical
  have hsub : ∑ x ∈ ({a, a₀} : Finset α), P.prob x ≤ ∑ x, P.prob x :=
    Finset.sum_le_univ_sum_of_nonneg P.nonneg
  rw [Finset.sum_pair hne, ha₀, P.sum_eq_one] at hsub
  linarith [P.nonneg a]

/-- Zero entropy characterizes point masses. -/
theorem H_eq_zero_iff (P : FinDist α) : H P = 0 ↔ ∃ a₀, P.prob a₀ = 1 := by
  constructor
  · intro hH
    have hsum : ∑ a, -(P.prob a * Real.log (P.prob a)) = 0 := by
      rw [Finset.sum_neg_distrib]
      exact hH
    have hall : ∀ a ∈ Finset.univ, -(P.prob a * Real.log (P.prob a)) = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun a _ =>
        neg_nonneg.mpr (mul_log_nonpos (P.nonneg a) (P.prob_le_one a))).mp hsum
    rcases P.exists_prob_pos with ⟨a₀, hpos⟩
    refine ⟨a₀, ?_⟩
    have hmul : P.prob a₀ * Real.log (P.prob a₀) = 0 :=
      neg_eq_zero.mp (hall a₀ (Finset.mem_univ a₀))
    have hlog : Real.log (P.prob a₀) = 0 := (mul_eq_zero.mp hmul).resolve_left hpos.ne'
    linarith [Real.log_le_sub_one_of_pos hpos, P.prob_le_one a₀]
  · rintro ⟨a₀, ha₀⟩
    unfold H
    rw [Finset.sum_eq_zero, neg_zero]
    intro a _
    by_cases h : a = a₀
    · simp [h, ha₀]
    · simp [prob_eq_zero_of_prob_eq_one ha₀ h]

theorem H_equivMap (e : α ≃ β) (P : FinDist α) : H (P.equivMap e) = H P := by
  unfold H FinDist.equivMap
  congr 1
  exact Fintype.sum_equiv e.symm
    (fun b => P.prob (e.symm b) * Real.log (P.prob (e.symm b)))
    (fun a => P.prob a * Real.log (P.prob a))
    (fun _ => rfl)

open scoped Classical in
/-- Conditional entropy as the `Y`-weighted average of conditional entropies `H(X | Y = y)`. -/
theorem H_cond_eq_sum (P : FinDist (α × β)) :
    H_cond P = ∑ b, if hb : 0 < P.snd.prob b then P.snd.prob b * H (P.condFst b hb) else 0 := by
  unfold H_cond H
  have hprod : (∑ p : α × β, P.prob p * Real.log (P.prob p)) =
      ∑ b : β, ∑ a : α, P.prob (a, b) * Real.log (P.prob (a, b)) := by
    rw [Fintype.sum_prod_type, Finset.sum_comm]
  rw [hprod]
  have hlhs : -(∑ b, ∑ a, P.prob (a, b) * Real.log (P.prob (a, b))) -
      -(∑ b, P.snd.prob b * Real.log (P.snd.prob b)) =
      ∑ b, (P.snd.prob b * Real.log (P.snd.prob b) -
        ∑ a, P.prob (a, b) * Real.log (P.prob (a, b))) := by
    rw [Finset.sum_sub_distrib]
    ring
  rw [hlhs]
  refine Finset.sum_congr rfl fun b _ => ?_
  by_cases hb : 0 < P.snd.prob b
  · rw [dif_pos hb]
    simp only [FinDist.condFst]
    rw [mul_neg, Finset.mul_sum]
    have hterm : ∀ a ∈ Finset.univ,
        P.snd.prob b * (P.prob (a, b) / P.snd.prob b *
          Real.log (P.prob (a, b) / P.snd.prob b)) =
        P.prob (a, b) * Real.log (P.prob (a, b)) -
          P.prob (a, b) * Real.log (P.snd.prob b) := by
      intro a _
      rw [← mul_assoc, mul_div_cancel₀ _ hb.ne']
      exact mul_log_div (P.prob (a, b)) (P.snd.prob b) hb.ne'
    rw [Finset.sum_congr rfl hterm, Finset.sum_sub_distrib, ← Finset.sum_mul]
    have hsnd : ∑ a, P.prob (a, b) = P.snd.prob b := rfl
    rw [hsnd]
    ring
  · rw [dif_neg hb]
    have hb0 : P.snd.prob b = 0 := le_antisymm (not_lt.mp hb) (P.snd.nonneg b)
    have hall : ∀ a ∈ Finset.univ, P.prob (a, b) = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun a _ => P.nonneg (a, b)).mp hb0
    rw [hb0, zero_mul, zero_sub, neg_eq_zero]
    exact Finset.sum_eq_zero fun a ha => by simp [hall a ha]

theorem H_cond_nonneg (P : FinDist (α × β)) : 0 ≤ H_cond P := by
  classical
  rw [H_cond_eq_sum]
  refine Finset.sum_nonneg fun b _ => ?_
  split_ifs with hb
  · exact mul_nonneg hb.le (H_nonneg (P.condFst b hb))
  · exact le_rfl

/-- Zero conditional entropy characterizes determinism on the support of `P`. -/
theorem H_cond_eq_zero_iff (P : FinDist (α × β)) :
    H_cond P = 0 ↔
      ∀ b, 0 < P.snd.prob b → ∃ a₀, ∀ a, 0 < P.prob (a, b) → a = a₀ := by
  classical
  rw [H_cond_eq_sum]
  have hnonneg : ∀ b ∈ Finset.univ,
      0 ≤ (if hb : 0 < P.snd.prob b then P.snd.prob b * H (P.condFst b hb) else 0) := by
    intro b _
    split_ifs with hb
    · exact mul_nonneg hb.le (H_nonneg (P.condFst b hb))
    · exact le_rfl
  rw [Finset.sum_eq_zero_iff_of_nonneg hnonneg]
  constructor
  · intro hall b hb
    have hterm := hall b (Finset.mem_univ b)
    rw [dif_pos hb] at hterm
    have hHz : H (P.condFst b hb) = 0 := (mul_eq_zero.mp hterm).resolve_left hb.ne'
    rcases (H_eq_zero_iff (P.condFst b hb)).mp hHz with ⟨a₀, ha₀⟩
    refine ⟨a₀, fun a hpa => ?_⟩
    by_contra hne
    have h0 := prob_eq_zero_of_prob_eq_one ha₀ hne
    exact (div_pos hpa hb).ne' h0
  · intro hall b _
    by_cases hb : 0 < P.snd.prob b
    · rw [dif_pos hb]
      rcases hall b hb with ⟨a₀, ha₀⟩
      have hcond1 : (P.condFst b hb).prob a₀ = 1 := by
        show P.prob (a₀, b) / P.snd.prob b = 1
        rw [div_eq_one_iff_eq hb.ne']
        symm
        exact Finset.sum_eq_single a₀
          (fun a _ hne => by
            by_contra hpa
            exact hne (ha₀ a (lt_of_le_of_ne (P.nonneg (a, b)) (Ne.symm hpa))))
          (fun hmem => absurd (Finset.mem_univ a₀) hmem)
      rw [(H_eq_zero_iff (P.condFst b hb)).mpr ⟨a₀, hcond1⟩, mul_zero]
    · exact dif_neg hb

private theorem prob_eq_zero_of_fst_eq_zero {P : FinDist (α × β)} {a : α} {b : β}
    (ha : P.fst.prob a = 0) : P.prob (a, b) = 0 := by
  have hle : P.prob (a, b) ≤ P.fst.prob a :=
    Finset.single_le_sum (fun b' _ => P.nonneg (a, b')) (Finset.mem_univ b)
  linarith [P.nonneg (a, b)]

private theorem prob_eq_zero_of_snd_eq_zero {P : FinDist (α × β)} {a : α} {b : β}
    (hb : P.snd.prob b = 0) : P.prob (a, b) = 0 := by
  have hle : P.prob (a, b) ≤ P.snd.prob b :=
    Finset.single_le_sum (fun a' _ => P.nonneg (a', b)) (Finset.mem_univ a)
  linarith [P.nonneg (a, b)]

private theorem mul_log_div_mul (x y z : ℝ) (hxy : y = 0 → x = 0) (hxz : z = 0 → x = 0) :
    x * Real.log (x / (y * z)) = x * Real.log x - x * Real.log y - x * Real.log z := by
  by_cases hx : x = 0
  · simp [hx]
  · have hy : y ≠ 0 := fun h => hx (hxy h)
    have hz : z ≠ 0 := fun h => hx (hxz h)
    rw [Real.log_div hx (mul_ne_zero hy hz), Real.log_mul hy hz]
    ring

private theorem prod_absCont (P : FinDist (α × β)) : P.AbsCont (P.fst.prod P.snd) := by
  rintro ⟨a, b⟩ hprod
  rcases mul_eq_zero.mp hprod with ha | hb
  · exact prob_eq_zero_of_fst_eq_zero ha
  · exact prob_eq_zero_of_snd_eq_zero hb

theorem I_eq_kl_prod (P : FinDist (α × β)) : I P = kl P (P.fst.prod P.snd) := by
  unfold I kl H
  simp_rw [Fintype.sum_prod_type]
  have hterm : ∀ a ∈ Finset.univ, ∀ b ∈ Finset.univ,
      P.prob (a, b) * Real.log (P.prob (a, b) / (P.fst.prod P.snd).prob (a, b)) =
        P.prob (a, b) * Real.log (P.prob (a, b)) -
          P.prob (a, b) * Real.log (P.fst.prob a) -
          P.prob (a, b) * Real.log (P.snd.prob b) :=
    fun a _ b _ => mul_log_div_mul (P.prob (a, b)) (P.fst.prob a) (P.snd.prob b)
      prob_eq_zero_of_fst_eq_zero prob_eq_zero_of_snd_eq_zero
  have hsum : (∑ a : α, ∑ b : β,
      P.prob (a, b) * Real.log (P.prob (a, b) / (P.fst.prod P.snd).prob (a, b))) =
      (∑ a : α, ∑ b : β, P.prob (a, b) * Real.log (P.prob (a, b))) -
        (∑ a : α, P.fst.prob a * Real.log (P.fst.prob a)) -
        (∑ b : β, P.snd.prob b * Real.log (P.snd.prob b)) := by
    rw [Finset.sum_congr rfl fun a ha => Finset.sum_congr rfl fun b hb => hterm a ha b hb]
    simp_rw [Finset.sum_sub_distrib, ← Finset.sum_mul]
    have hfst : ∀ a : α, ∑ b : β, P.prob (a, b) = P.fst.prob a := fun _ => rfl
    have hsnd : (∑ a : α, ∑ b : β, P.prob (a, b) * Real.log (P.snd.prob b)) =
        ∑ b : β, P.snd.prob b * Real.log (P.snd.prob b) := by
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun b _ => by rw [← Finset.sum_mul]; rfl
    simp_rw [hfst]
    rw [hsnd]
  rw [hsum]
  ring

theorem I_eq_H_sub_H_cond (P : FinDist (α × β)) : I P = H P.fst - H_cond P := by
  unfold I H_cond
  ring

theorem I_nonneg (P : FinDist (α × β)) : 0 ≤ I P := by
  rw [I_eq_kl_prod]
  exact kl_nonneg (prod_absCont P)

/-- Conditioning reduces entropy: `H(X | Y) ≤ H(X)`. -/
theorem H_cond_le_H (P : FinDist (α × β)) : H_cond P ≤ H P.fst := by
  linarith [I_nonneg P, I_eq_H_sub_H_cond P]

/-- Chain rule for mutual information: `I(X; Y, Z) = I(X; Y) + I(X; Z | Y)`. -/
theorem I_chain_rule (P : FinDist (α × β × γ)) :
    I P = I P.margXY + I_cond P := by
  unfold I I_cond
  rw [P.margXY_fst, P.margXY_snd]
  dsimp only [FinDist.margX, FinDist.margYZ]
  ring

/-- Swapped chain rule: `I(X; Y, Z) = I(X; Z) + I(X; Y | Z)`. -/
theorem I_chain_rule_swap (P : FinDist (α × β × γ)) :
    I P = I P.margXZ + I_cond P.swapLast := by
  rw [← P.swapLast_margXY, ← I_chain_rule P.swapLast]
  unfold I
  have hfst : P.swapLast.fst = P.fst := by
    change P.swapLast.margX = P.margX
    rw [← P.swapLast.margXY_fst, P.swapLast_margXY, P.margXZ_fst]
  have hsnd : P.swapLast.snd = P.snd.equivMap (Equiv.prodComm β γ) := by
    ext ⟨z, y⟩; rfl
  have htot : H P.swapLast = H P :=
    H_equivMap (Equiv.prodCongr (Equiv.refl α) (Equiv.prodComm β γ)) P
  rw [hfst, hsnd, H_equivMap, htot]

private theorem margXY_eq_zero_of_margY_eq_zero {P : FinDist (α × β × γ)} {x : α} {y : β}
    (hy : P.margY.prob y = 0) : P.margXY.prob (x, y) = 0 :=
  prob_eq_zero_of_snd_eq_zero (P := P.margXY) (P.margXY_snd ▸ hy)

private theorem prob_eq_zero_of_margXY_eq_zero {P : FinDist (α × β × γ)} {x : α} {y : β} {z : γ}
    (hxy : P.margXY.prob (x, y) = 0) : P.prob (x, y, z) = 0 := by
  have hle : P.prob (x, y, z) ≤ P.margXY.prob (x, y) :=
    Finset.single_le_sum (fun z' _ => P.nonneg (x, y, z')) (Finset.mem_univ z)
  linarith [P.nonneg (x, y, z)]

private theorem prob_eq_zero_of_margYZ_eq_zero {P : FinDist (α × β × γ)} {x : α} {y : β} {z : γ}
    (hyz : P.margYZ.prob (y, z) = 0) : P.prob (x, y, z) = 0 :=
  prob_eq_zero_of_snd_eq_zero (P := P) hyz

/-- Conditional product distribution `P_{X,Y}(x, y) * P_{Y,Z}(y, z) / P_Y(y)`
    (and `0` when `P_Y(y) = 0`). -/
private def condProd (P : FinDist (α × β × γ)) : FinDist (α × β × γ) where
  prob
    | (x, y, z) =>
      if P.margY.prob y = 0 then 0
      else P.margXY.prob (x, y) * P.margYZ.prob (y, z) / P.margY.prob y
  nonneg
    | (x, y, z) => by
      dsimp only
      split_ifs
      · exact le_rfl
      · exact div_nonneg (mul_nonneg (P.margXY.nonneg (x, y)) (P.margYZ.nonneg (y, z)))
          (P.margY.nonneg y)
  sum_eq_one := by
    rw [Fintype.sum_prod_type]
    simp_rw [Fintype.sum_prod_type]
    rw [Finset.sum_comm]
    have hinner : ∀ y : β,
        (∑ x : α, ∑ z : γ,
          if P.margY.prob y = 0 then 0
          else P.margXY.prob (x, y) * P.margYZ.prob (y, z) / P.margY.prob y) =
        P.margY.prob y := by
      intro y
      by_cases hy : P.margY.prob y = 0
      · simp [hy]
      · simp only [hy, ↓reduceIte, ← Finset.sum_div, ← Finset.mul_sum]
        have hYZ : ∑ z : γ, P.margYZ.prob (y, z) = P.margY.prob y := rfl
        have hXY : ∑ x : α, P.margXY.prob (x, y) = P.margY.prob y := by
          rw [← P.margXY_snd]; rfl
        rw [hYZ, ← Finset.sum_mul, hXY, mul_div_cancel_right₀ _ hy]
    simp_rw [hinner]
    exact P.margY.sum_eq_one

private theorem condProd_absCont (P : FinDist (α × β × γ)) : P.AbsCont (condProd P) := by
  rintro ⟨x, y, z⟩ h0
  dsimp only [condProd] at h0
  by_cases hy : P.margY.prob y = 0
  · exact prob_eq_zero_of_margXY_eq_zero (margXY_eq_zero_of_margY_eq_zero hy)
  · simp only [hy, ↓reduceIte, div_eq_zero_iff, or_false, mul_eq_zero] at h0
    rcases h0 with hxy | hyz
    · exact prob_eq_zero_of_margXY_eq_zero hxy
    · exact prob_eq_zero_of_margYZ_eq_zero hyz

private theorem I_cond_eq_kl_condProd (P : FinDist (α × β × γ)) :
    I_cond P = kl P (condProd P) := by
  unfold I_cond kl H
  have hterm : ∀ p : α × β × γ,
      P.prob p * Real.log (P.prob p / (condProd P).prob p) =
        P.prob p * Real.log (P.prob p) -
          P.prob p * Real.log (P.margXY.prob (p.1, p.2.1)) -
          P.prob p * Real.log (P.margYZ.prob (p.2.1, p.2.2)) +
          P.prob p * Real.log (P.margY.prob p.2.1) := by
    rintro ⟨x, y, z⟩
    by_cases hp : P.prob (x, y, z) = 0
    · simp [hp]
    · have hxy : P.margXY.prob (x, y) ≠ 0 :=
        fun h => hp (prob_eq_zero_of_margXY_eq_zero h)
      have hyz : P.margYZ.prob (y, z) ≠ 0 :=
        fun h => hp (prob_eq_zero_of_margYZ_eq_zero h)
      have hy : P.margY.prob y ≠ 0 :=
        fun h => hxy (margXY_eq_zero_of_margY_eq_zero h)
      dsimp only [condProd]
      rw [if_neg hy, Real.log_div hp (div_ne_zero (mul_ne_zero hxy hyz) hy),
        Real.log_div (mul_ne_zero hxy hyz) hy, Real.log_mul hxy hyz]
      ring
  have hsum_xy :
      (∑ p : α × β × γ, P.prob p * Real.log (P.margXY.prob (p.1, p.2.1))) =
        ∑ q : α × β, P.margXY.prob q * Real.log (P.margXY.prob q) := by
    simp_rw [Fintype.sum_prod_type, ← Finset.sum_mul]
    rfl
  have hsum_yz :
      (∑ p : α × β × γ, P.prob p * Real.log (P.margYZ.prob (p.2.1, p.2.2))) =
        ∑ q : β × γ, P.margYZ.prob q * Real.log (P.margYZ.prob q) := by
    simp_rw [Fintype.sum_prod_type]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun y _ => ?_
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun z _ => by rw [← Finset.sum_mul]; rfl
  have hsum_y :
      (∑ p : α × β × γ, P.prob p * Real.log (P.margY.prob p.2.1)) =
        ∑ y : β, P.margY.prob y * Real.log (P.margY.prob y) := by
    simp_rw [Fintype.sum_prod_type]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun y _ => ?_
    simp_rw [← Finset.sum_mul]
    have hsum : ∑ x : α, ∑ z : γ, P.prob (x, y, z) = P.margY.prob y := by
      rw [← P.margXY_snd]; rfl
    rw [hsum]
  simp_rw [hterm]
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_sub_distrib,
    hsum_xy, hsum_yz, hsum_y]
  ring

private theorem eq_condProd_iff_isMarkov (P : FinDist (α × β × γ)) :
    P = condProd P ↔ P.IsMarkov := by
  constructor
  · intro hEq x y z
    have hpt : P.prob (x, y, z) = (condProd P).prob (x, y, z) :=
      congrArg (fun D => D.prob (x, y, z)) hEq
    rw [hpt]
    dsimp only [condProd]
    by_cases hy : P.margY.prob y = 0
    · simp [hy, margXY_eq_zero_of_margY_eq_zero hy]
    · simp only [hy, ↓reduceIte]
      exact div_mul_cancel₀ _ hy
  · intro hM
    ext ⟨x, y, z⟩
    dsimp only [condProd]
    by_cases hy : P.margY.prob y = 0
    · simp [hy, prob_eq_zero_of_margXY_eq_zero (margXY_eq_zero_of_margY_eq_zero hy)]
    · simp only [hy, ↓reduceIte]
      rw [eq_div_iff hy]
      exact hM x y z

theorem I_cond_nonneg (P : FinDist (α × β × γ)) : 0 ≤ I_cond P := by
  rw [I_cond_eq_kl_condProd]
  exact kl_nonneg (condProd_absCont P)

/-- Conditional mutual information vanishes exactly under the Markov chain `X → Y → Z`. -/
theorem I_cond_eq_zero_iff_isMarkov (P : FinDist (α × β × γ)) :
    I_cond P = 0 ↔ P.IsMarkov := by
  rw [I_cond_eq_kl_condProd, kl_eq_zero_iff (condProd_absCont P), eq_condProd_iff_isMarkov]

/-- Under the Markov chain `X → Y → Z`, conditional mutual information vanishes:
    `I(X; Z | Y) = 0`. -/
theorem I_cond_eq_zero_of_isMarkov {P : FinDist (α × β × γ)} (h : P.IsMarkov) :
    I_cond P = 0 :=
  (I_cond_eq_zero_iff_isMarkov P).mpr h

/-- Conditional mutual information is bounded above by the entropy of the third
    coordinate: `I(X; Z | Y) ≤ H(Z)`. -/
theorem I_cond_le_H_margZ (P : FinDist (α × β × γ)) : I_cond P ≤ H P.margZ := by
  let Pzy := P.margYZ.equivMap (Equiv.prodComm β γ)
  let e : α × β × γ ≃ γ × (α × β) :=
    { toFun := fun (x, y, z) => (z, (x, y))
      invFun := fun (z, (x, y)) => (x, y, z)
      left_inv := fun (_, _, _) => rfl
      right_inv := fun (_, (_, _)) => rfl }
  let Pzxy := P.equivMap e
  have h1 : H_cond Pzy = H P.margYZ - H P.margY := by
    unfold H_cond
    have hsnd : Pzy.snd = P.margY := by ext y; rfl
    rw [hsnd, H_equivMap]
  have h1_le : H_cond Pzy ≤ H P.margZ := by
    have hfst : Pzy.fst = P.margZ := by ext z; rfl
    simpa only [hfst] using H_cond_le_H Pzy
  have h2 : H_cond Pzxy = H P - H P.margXY := by
    unfold H_cond
    have hsnd : Pzxy.snd = P.margXY := by ext ⟨x, y⟩; rfl
    rw [hsnd, H_equivMap]
  have h2_ge : 0 ≤ H_cond Pzxy := H_cond_nonneg Pzxy
  unfold I_cond
  linarith

end

end Grounding
