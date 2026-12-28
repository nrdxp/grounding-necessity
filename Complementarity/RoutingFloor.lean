import Grounding.Fano
import Grounding.Refinery
import Mathlib.Data.Fintype.Pi

/-!
# Complementarity.RoutingFloor — Blind-Selector Bandwidth Floor for the Active Target Alone

Formalizes why even **infinite / lossless bulk storage** (`Y = X`, zero
uncertainty about every individual task answer) still requires situated
selection across an external channel `E`—strictly for recovering the active
target `X_S` alone (never stuffing `S` into the target):

* `CoordDistinguishable P_X P_S` — distinct supported tasks `i ≠ j` are
  separated by at least one supported state `x` (`x i ≠ x j`).
* `blind_selector_zero_error_forces_H_S` — **One-shot Orlitsky–Roche converse
  for `f(X, S) = X_S`:** under `(X, Y) ⊥ (S, E)` and coordinate distinguishability,
  zero residual uncertainty `H(X_S | Y, E) = 0` forces `H(S | E) = 0` and hence
  `H(S) ≤ H(E) ≤ ln |ε|`. Even when Paper 1's empirical information gain
  `I(X_S; E | Y) ≤ ln |α|` is just `1` bit, a blind situated selector must still
  carry at least `H(S) = ln k` nats.
* `blind_selector_insufficient_forces_error` — whenever `H(E) < H(S)` (in
  particular `ln |ε| < H(S)`), `0 < H(X_S | Y, E)`, forcing positive expected
  log-loss and strictly positive Fano error `0 < Pe` for every closed decoder.
* `ungrounded_active_target_collision_floor` — quantitative lower bound on
  `H(X_S | Y)` alone when `S ⊥ (X, Y)` and `X` is uniform on `ι → α`:
  `-ln((∑ p_i²) + (1 - ∑ p_i²) / |α|) ≤ H(X_S | Y)`, derived directly from
  `Grounding.log_sum_ineq`.
-/

namespace Complementarity

open Grounding

noncomputable section

variable {ι α β ε : Type*}
variable [Fintype ι] [DecidableEq ι] [Fintype α] [Fintype β] [Fintype ε]

/-- Coordinate distinguishability: every pair of distinct tasks in the support
    of `P_S` differs on at least one state in the support of `P_X`. Automatic
    whenever `P_X` has full support and `|α| ≥ 2`, and necessary since identical
    coordinates need not be disambiguated. -/
def CoordDistinguishable (P_X : FinDist (ι → α)) (P_S : FinDist ι) : Prop :=
  ∀ i j : ι, 0 < P_S.prob i → 0 < P_S.prob j → i ≠ j →
    ∃ x : ι → α, 0 < P_X.prob x ∧ x i ≠ x j

/-- Joint distribution of `(X_S, (Y, E))` under independent bulk `(X, Y)` and
    situated task-and-selector `(S, E)` (`(X, Y) ⊥ (S, E)`). -/
def blindSelectorDist (P_XY : FinDist ((ι → α) × β)) (P_SE : FinDist (ι × ε)) :
    FinDist (α × (β × ε)) :=
  (P_XY.prod P_SE).map (fun ((x, y), (s, e)) => (x s, (y, e)))

private theorem map_prob_ge {γ δ : Type*} [Fintype γ] [Fintype δ]
    (P : FinDist γ) (f : γ → δ) (c : γ) :
    P.prob c ≤ (P.map f).prob (f c) := by
  classical
  unfold FinDist.map
  simpa using
    Finset.single_le_sum (f := fun x : γ => if f x = f c then P.prob x else 0)
      (fun x _ => by dsimp only; split_ifs; exact P.nonneg x; exact le_rfl)
      (Finset.mem_univ c)

private theorem exists_fst_pos_of_snd_pos {γ δ : Type*} [Fintype γ] [Fintype δ]
    (P : FinDist (γ × δ)) {b : δ} (hb : 0 < P.snd.prob b) :
    ∃ a : γ, 0 < P.prob (a, b) := by
  by_contra h
  have h0 : P.snd.prob b = 0 := Finset.sum_eq_zero fun a _ =>
    le_antisymm (not_lt.mp fun ha => h ⟨a, ha⟩) (P.nonneg (a, b))
  linarith

private theorem exists_snd_pos_of_fst_pos {γ δ : Type*} [Fintype γ] [Fintype δ]
    (P : FinDist (γ × δ)) {a : γ} (ha : 0 < P.fst.prob a) :
    ∃ b : δ, 0 < P.prob (a, b) := by
  by_contra h
  have h0 : P.fst.prob a = 0 := Finset.sum_eq_zero fun b _ =>
    le_antisymm (not_lt.mp fun hb => h ⟨b, hb⟩) (P.nonneg (a, b))
  linarith

private theorem fst_prob_ge {γ δ : Type*} [Fintype γ] [Fintype δ]
    (P : FinDist (γ × δ)) (a : γ) (b : δ) :
    P.prob (a, b) ≤ P.fst.prob a :=
  Finset.single_le_sum (fun b' _ => P.nonneg (a, b')) (Finset.mem_univ b)

private theorem snd_prob_ge {γ δ : Type*} [Fintype γ] [Fintype δ]
    (P : FinDist (γ × δ)) (a : γ) (b : δ) :
    P.prob (a, b) ≤ P.snd.prob b :=
  Finset.single_le_sum (fun a' _ => P.nonneg (a', b)) (Finset.mem_univ a)

/-- **One-shot Orlitsky–Roche blind-selector floor (for `X_S` alone):** under
    `(X, Y) ⊥ (S, E)` and coordinate distinguishability, vanishing residual
    uncertainty `H(X_S | Y, E) = 0` forces `E` to determine `S` on support
    (`H(S | E) = 0`), hence `H(S) ≤ H(E) ≤ ln |ε|`. Note that `Y` may be
    completely lossless (`Y = X`) and `I(X_S; E | Y) ≤ ln |α|` can remain 1 bit
    while `H(S)` is arbitrarily large. -/
theorem blind_selector_zero_error_forces_H_S
    (P_XY : FinDist ((ι → α) × β)) (P_SE : FinDist (ι × ε))
    (hdist : CoordDistinguishable P_XY.fst P_SE.fst)
    (hzero : H_cond (blindSelectorDist P_XY P_SE) = 0) :
    H_cond P_SE = 0 ∧
      H P_SE.fst ≤ H P_SE.snd ∧
      H P_SE.fst ≤ Real.log (Fintype.card ε : ℝ) := by
  have hdet := (H_cond_eq_zero_iff (blindSelectorDist P_XY P_SE)).mp hzero
  have hSE : H_cond P_SE = 0 := by
    refine (H_cond_eq_zero_iff P_SE).mpr fun e he => ?_
    obtain ⟨i₀, hi₀⟩ := exists_fst_pos_of_snd_pos P_SE he
    refine ⟨i₀, fun j hj => ?_⟩
    by_contra hne
    have hj_fst : 0 < P_SE.fst.prob j := lt_of_lt_of_le hj (fst_prob_ge P_SE j e)
    have hi₀_fst : 0 < P_SE.fst.prob i₀ := lt_of_lt_of_le hi₀ (fst_prob_ge P_SE i₀ e)
    obtain ⟨x, hx_pos, hx_ne⟩ := hdist j i₀ hj_fst hi₀_fst hne
    obtain ⟨y, hy_pos⟩ := exists_snd_pos_of_fst_pos P_XY hx_pos
    let f : ((ι → α) × β) × (ι × ε) → α × (β × ε) := fun ((x', y'), (s', e')) => (x' s', (y', e'))
    have hqj : 0 < (blindSelectorDist P_XY P_SE).prob (x j, (y, e)) := by
      have hle : (P_XY.prod P_SE).prob ((x, y), (j, e)) ≤
          (blindSelectorDist P_XY P_SE).prob (x j, (y, e)) :=
        map_prob_ge (P_XY.prod P_SE) f ((x, y), (j, e))
      exact lt_of_lt_of_le (mul_pos hy_pos hj) hle
    have hqi₀ : 0 < (blindSelectorDist P_XY P_SE).prob (x i₀, (y, e)) := by
      have hle : (P_XY.prod P_SE).prob ((x, y), (i₀, e)) ≤
          (blindSelectorDist P_XY P_SE).prob (x i₀, (y, e)) :=
        map_prob_ge (P_XY.prod P_SE) f ((x, y), (i₀, e))
      exact lt_of_lt_of_le (mul_pos hy_pos hi₀) hle
    have hye : 0 < (blindSelectorDist P_XY P_SE).snd.prob (y, e) :=
      lt_of_lt_of_le hqj (snd_prob_ge (blindSelectorDist P_XY P_SE) (x j) (y, e))
    obtain ⟨a₀, ha₀⟩ := hdet (y, e) hye
    exact hx_ne ((ha₀ (x j) hqj).trans (ha₀ (x i₀) hqi₀).symm)
  have hH_eq : H P_SE = H P_SE.snd := by
    unfold H_cond at hSE
    linarith
  have hH_le : H P_SE.fst ≤ H P_SE.snd := by
    let P_ES : FinDist (ε × ι) := P_SE.equivMap (Equiv.prodComm ι ε)
    have hnn : 0 ≤ H_cond P_ES := H_cond_nonneg P_ES
    have hsnd : P_ES.snd = P_SE.fst := by ext i; rfl
    have htot : H P_ES = H P_SE := H_equivMap (Equiv.prodComm ι ε) P_SE
    unfold H_cond at hnn
    rw [hsnd, htot, hH_eq] at hnn
    linarith
  exact ⟨hSE, hH_le, hH_le.trans (H_le_log_card P_SE.snd)⟩

/-- **Insufficient blind-selector bandwidth forces positive uncertainty,
    log-loss, and Fano error:** under `(X, Y) ⊥ (S, E)` and coordinate
    distinguishability, `H(E) < H(S)` forces `0 < H(X_S | Y, E)` and hence
    strictly positive log-loss and `0 < Pe` for every decoder on `(Y, E)`. -/
theorem blind_selector_insufficient_forces_error
    (P_XY : FinDist ((ι → α) × β)) (P_SE : FinDist (ι × ε))
    (hdist : CoordDistinguishable P_XY.fst P_SE.fst)
    (hsmall : H P_SE.snd < H P_SE.fst) :
    0 < H_cond (blindSelectorDist P_XY P_SE) ∧
      (∀ q : Kernel (β × ε) α, CoversSupport (blindSelectorDist P_XY P_SE) q →
        0 < expectedLogLoss (blindSelectorDist P_XY P_SE) q) ∧
      (∀ D : Kernel (β × ε) α,
        0 < Pe (D.extend (blindSelectorDist P_XY P_SE)).margXZ) := by
  have hpos : 0 < H_cond (blindSelectorDist P_XY P_SE) := by
    refine lt_of_le_of_ne (H_cond_nonneg _) (Ne.symm fun h0 => ?_)
    have hle := (blind_selector_zero_error_forces_H_S P_XY P_SE hdist h0).2.1
    linarith
  refine ⟨hpos, fun q hcov => ?_, fun D => ?_⟩
  · exact lt_of_lt_of_le hpos (expectedLogLoss_ge_H_cond (blindSelectorDist P_XY P_SE) q hcov)
  · refine fano_ungrounded_error_pos (D.extend (blindSelectorDist P_XY P_SE))
      (D.extend_isMarkov _) ?_
    rw [D.extend_margXY]
    exact hpos

private def eqCoordEquiv {ι α : Type*} [DecidableEq ι] {i j : ι} (hij : i ≠ j) :
    { x : ι → α // x i = x j } × α ≃ (ι → α) where
  toFun p := Function.update p.1.1 j p.2
  invFun y := (⟨Function.update y j (y i), by simp [hij]⟩, y j)
  left_inv := by
    rintro ⟨⟨x, hx⟩, b⟩
    refine Prod.ext (Subtype.ext ?_) (by simp)
    funext k
    by_cases hk : k = j
    · subst hk; simp [hij, hx]
    · simp [hk]
  right_inv y := by
    funext k
    by_cases hk : k = j
    · subst hk; simp
    · simp [hk]

/-- **Quantitative ungrounded floor for `X_S` alone (collision-entropy bound):**
    when bulk `(X, Y)` has uniform marginal `X` on `ι → α` and `S ⊥ (X, Y)`,
    residual uncertainty about the active target `X_S` given `Y` satisfies
    `-ln((∑ p_i²) + (1 - ∑ p_i²) / |α|) ≤ H(X_S | Y)` — strictly positive
    whenever `|α| ≥ 2` and `S` is non-degenerate (`∑ p_i² < 1`), and approaching
    `ln |α|` as `∑ p_i² → 0`. -/
theorem ungrounded_active_target_collision_floor
    [Nonempty α]
    (P_XY : FinDist ((ι → α) × β)) (P_S : FinDist ι)
    (hunif : P_XY.fst = FinDist.uniformOn Finset.univ Finset.univ_nonempty) :
    let P_act : FinDist (α × β) := (P_XY.prod P_S).map (fun ((x, y), s) => (x s, y))
    let c₂ : ℝ := ∑ i : ι, (P_S.prob i) ^ 2;
    -Real.log (c₂ + (1 - c₂) / (Fintype.card α : ℝ)) ≤ H_cond P_act := by
  classical
  dsimp only
  let P_act : FinDist (α × β) := (P_XY.prod P_S).map (fun ((x, y), s) => (x s, y))
  let P_triple : FinDist (α × (ι → α) × β) :=
    (P_XY.prod P_S).map (fun ((x, y), s) => (x s, x, y))
  let w : (ι → α) → α → ℝ := fun x a => ∑ s : ι, if x s = a then P_S.prob s else 0
  have hw_nonneg : ∀ x a, 0 ≤ w x a := fun x a =>
    Finset.sum_nonneg fun s _ => by split_ifs; exact P_S.nonneg s; exact le_rfl
  have hw_sum : ∀ x, ∑ a : α, w x a = 1 := by
    intro x
    simp only [w]
    rw [Finset.sum_comm]
    simp [P_S.sum_eq_one]
  have htriple_prob : ∀ a x y, P_triple.prob (a, x, y) = P_XY.prob (x, y) * w x a := by
    intro a x y
    simp only [P_triple, FinDist.map, FinDist.prod, w, Fintype.sum_prod_type, Prod.mk.injEq,
      Finset.mul_sum]
    trans ∑ x' : ι → α, if x' = x then
        (∑ y' : β, if y' = y then
          ∑ s : ι, if x' s = a then P_XY.prob (x', y') * P_S.prob s else 0
        else 0)
      else 0
    · refine Finset.sum_congr rfl fun x' _ => ?_
      by_cases hx : x' = x
      · simp only [hx, true_and, ↓reduceIte]
        refine Finset.sum_congr rfl fun y' _ => ?_
        by_cases hy : y' = y
        · simp only [hy, and_true, ↓reduceIte]
        · simp [hy]
      · simp only [hx, ↓reduceIte]
        refine Finset.sum_eq_zero fun y' _ => Finset.sum_eq_zero fun s _ => ?_
        simp
    · simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
      refine Finset.sum_congr rfl fun s _ => ?_
      split_ifs <;> simp
  have hmargXY : ∀ a x, P_triple.margXY.prob (a, x) = P_XY.fst.prob x * w x a := by
    intro a x
    simp only [FinDist.margXY, htriple_prob, ← Finset.sum_mul]
    rfl
  have hmargYZ : P_triple.margYZ = P_XY := by
    ext ⟨x, y⟩
    simp only [FinDist.margYZ, FinDist.snd, htriple_prob, ← Finset.mul_sum, hw_sum, mul_one]
  have hmargY : P_triple.margY = P_XY.fst := by
    change P_triple.margYZ.fst = P_XY.fst
    rw [hmargYZ]
  have hMarkov : P_triple.IsMarkov := by
    intro a x y
    rw [htriple_prob, hmargXY, hmargYZ, hmargY]
    ring
  have hmargXZ : P_triple.margXZ = P_act := by
    ext ⟨a, y⟩
    simp only [FinDist.margXZ, htriple_prob, P_act, FinDist.map, FinDist.prod, w,
      Fintype.sum_prod_type, Prod.mk.injEq, Finset.mul_sum]
    refine Finset.sum_congr rfl fun x _ => ?_
    trans ∑ y' : β, if y' = y then
        (∑ s : ι, if x s = a then P_XY.prob (x, y') * P_S.prob s else 0)
      else 0
    · simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
      refine Finset.sum_congr rfl fun s _ => ?_
      split_ifs <;> simp
    · refine Finset.sum_congr rfl fun y' _ => ?_
      by_cases hy : y' = y
      · simp only [hy, and_true, ↓reduceIte]
      · simp only [hy, and_false, ↓reduceIte]
        exact (Finset.sum_const_zero).symm
  have hdpi : H_cond P_triple.margXY ≤ H_cond P_act := by
    rw [← hmargXZ]
    exact cond_entropy_dpi P_triple hMarkov
  let Q : FinDist (α × (ι → α)) := P_triple.margXY
  let N : ℝ := (Fintype.card (ι → α) : ℝ)
  let M : ℝ := (Fintype.card α : ℝ)
  have hN_pos : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
  have hM_pos : 0 < M := Nat.cast_pos.mpr Fintype.card_pos
  have hNinv_pos : 0 < N⁻¹ := inv_pos.mpr hN_pos
  have hPX : ∀ x : ι → α, P_XY.fst.prob x = N⁻¹ := by
    intro x
    rw [hunif]
    simp [FinDist.uniformOn, N]
  have hQ_prob : ∀ a x, Q.prob (a, x) = N⁻¹ * w x a := by
    intro a x
    change P_triple.margXY.prob (a, x) = N⁻¹ * w x a
    rw [hmargXY, hPX]
  have hQ_snd : ∀ x, Q.snd.prob x = N⁻¹ := by
    intro x
    change P_triple.margXY.snd.prob x = N⁻¹
    rw [P_triple.margXY_snd, hmargY, hPX]
  let A : α × (ι → α) → ℝ := fun (a, x) => N⁻¹ * w x a
  let B : α × (ι → α) → ℝ := fun (a, x) => N⁻¹ * (w x a) ^ 2
  have hA_nonneg : ∀ p ∈ Finset.univ, 0 ≤ A p := fun ⟨a, x⟩ _ =>
    mul_nonneg hNinv_pos.le (hw_nonneg x a)
  have hB_nonneg : ∀ p ∈ Finset.univ, 0 ≤ B p := fun ⟨a, x⟩ _ =>
    mul_nonneg hNinv_pos.le (sq_nonneg (w x a))
  have hAB_ac : ∀ p ∈ Finset.univ, B p = 0 → A p = 0 := by
    rintro ⟨a, x⟩ _ hB0
    have hw0 : w x a = 0 := by
      have hsq : (w x a) ^ 2 = 0 := (mul_eq_zero.mp hB0).resolve_left hNinv_pos.ne'
      exact sq_eq_zero_iff.mp hsq
    simp [A, hw0]
  have hsumA : ∑ p : α × (ι → α), A p = 1 := by
    have hEq : (fun p : α × (ι → α) => A p) = Q.prob := by
      funext ⟨a, x⟩
      exact (hQ_prob a x).symm
    rw [hEq]
    exact Q.sum_eq_one
  have hH_eq : ∑ p : α × (ι → α), A p * Real.log (A p / B p) = H_cond Q := by
    rw [H_cond_eq_sum Q, Fintype.sum_prod_type, Finset.sum_comm]
    refine Finset.sum_congr rfl fun x _ => ?_
    have hx : 0 < Q.snd.prob x := by rw [hQ_snd]; exact hNinv_pos
    rw [dif_pos hx, hQ_snd x]
    unfold H
    rw [mul_neg, Finset.mul_sum, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun a _ => ?_
    have hcond : (Q.condFst x hx).prob a = w x a := by
      change Q.prob (a, x) / Q.snd.prob x = w x a
      rw [hQ_prob, hQ_snd, mul_div_cancel_left₀ _ hNinv_pos.ne']
    rw [hcond]
    by_cases hw : w x a = 0
    · simp [A, hw]
    · have hdiv : A (a, x) / B (a, x) = (w x a)⁻¹ := by
        dsimp only [A, B]
        rw [sq, mul_div_mul_left _ _ hNinv_pos.ne',
          div_mul_eq_div_div, div_self hw, one_div]
      rw [hdiv, Real.log_inv]
      dsimp only [A]
      ring
  have hcoord : ∀ i j : ι,
      N⁻¹ * (∑ x : ι → α, if x i = x j then (1 : ℝ) else 0) =
        if i = j then 1 else 1 / M := by
    intro i j
    by_cases hij : i = j
    · subst hij
      simp only [↓reduceIte, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one]
      exact inv_mul_cancel₀ hN_pos.ne'
    · rw [if_neg hij]
      have hcard_eq : Fintype.card { x : ι → α // x i = x j } * Fintype.card α =
          Fintype.card (ι → α) := by
        rw [← Fintype.card_prod]
        exact Fintype.card_congr (eqCoordEquiv hij)
      have hsum_eq : (∑ x : ι → α, if x i = x j then (1 : ℝ) else 0) =
          (Fintype.card { x : ι → α // x i = x j } : ℝ) := by
        rw [Finset.sum_boole, Fintype.card_subtype]
      have hcard_cast : (Fintype.card { x : ι → α // x i = x j } : ℝ) * M = N := by
        dsimp only [M, N]
        exact_mod_cast hcard_eq
      rw [hsum_eq]
      have hsub : (Fintype.card { x : ι → α // x i = x j } : ℝ) = N / M := by
        rw [eq_div_iff hM_pos.ne']
        exact hcard_cast
      rw [hsub, inv_mul_eq_div, div_div, mul_comm, ← div_div, div_self hN_pos.ne']
  have hsumB : ∑ p : α × (ι → α), B p =
      (∑ i : ι, (P_S.prob i) ^ 2) + (1 - ∑ i : ι, (P_S.prob i) ^ 2) / M := by
    have hstep1 : ∑ p : α × (ι → α), B p =
        ∑ x : ι → α, N⁻¹ * ∑ a : α, (w x a) ^ 2 := by
      rw [Fintype.sum_prod_type, Finset.sum_comm]
      refine Finset.sum_congr rfl fun x _ => ?_
      rw [Finset.mul_sum]
    have hstep2 : ∀ x : ι → α,
        ∑ a : α, (w x a) ^ 2 =
          ∑ i : ι, ∑ j : ι, if x i = x j then P_S.prob i * P_S.prob j else 0 := by
      intro x
      simp only [w, sq, Finset.sum_mul, Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun j _ => ?_
      trans ∑ a : α, if a = x i then (if x i = x j then P_S.prob i * P_S.prob j else 0) else 0
      · refine Finset.sum_congr rfl fun a _ => ?_
        by_cases hia : x i = a <;> by_cases hja : x j = a
        · simp [hia, hja, mul_comm]
        · simp [hia, hja, Ne.symm hja]
        · have hai : a ≠ x i := Ne.symm hia
          simp [hia, hja, hai]
        · have hai : a ≠ x i := Ne.symm hia
          simp [hia, hja, hai]
      · simp
    have hstep3 : ∑ p : α × (ι → α), B p =
        ∑ i : ι, ∑ j : ι, P_S.prob i * P_S.prob j * (if i = j then 1 else 1 / M) := by
      rw [hstep1]
      simp_rw [hstep2, Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [← hcoord i j, Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun x _ => ?_
      split_ifs <;> ring
    rw [hstep3]
    have hsplit : ∀ i j : ι,
        P_S.prob i * P_S.prob j * (if i = j then (1 : ℝ) else 1 / M) =
          (if i = j then (P_S.prob i) ^ 2 * (1 - 1 / M) else 0) +
            P_S.prob i * P_S.prob j * (1 / M) := by
      intro i j
      by_cases hij : i = j
      · subst hij; simp only [↓reduceIte]; ring
      · simp only [hij, ↓reduceIte]; ring
    simp_rw [hsplit, Finset.sum_add_distrib]
    have hdiag : (∑ i : ι, ∑ j : ι, if i = j then (P_S.prob i) ^ 2 * (1 - 1 / M) else 0) =
        (∑ i : ι, (P_S.prob i) ^ 2) * (1 - 1 / M) := by
      simp_rw [Finset.sum_ite_eq, Finset.mem_univ, if_true]
      rw [← Finset.sum_mul]
    have hfull : (∑ i : ι, ∑ j : ι, P_S.prob i * P_S.prob j * (1 / M)) = 1 / M := by
      simp_rw [← Finset.sum_mul, ← Finset.mul_sum, P_S.sum_eq_one, mul_one]
      rw [P_S.sum_eq_one, one_mul]
    rw [hdiag, hfull]
    ring
  have hlogsum := log_sum_ineq Finset.univ A B hA_nonneg hB_nonneg hAB_ac
  rw [hsumA, hsumB, hH_eq, one_mul, one_div, Real.log_inv] at hlogsum
  exact hlogsum.trans hdpi

end

end Complementarity
