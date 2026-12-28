import Grounding.Fano
import Mathlib.Data.Fintype.Pi

/-!
# Complementarity.TotalCorrelation — Multi-Target Capacity Conservation

Elementary finite total correlation (Watanabe, 1960) and multi-target capacity
conservation over `[Fintype ι]`, `[Fintype α]`, and `ℝ`, built directly on top
of `Grounding`:

* `prodMarginals P` — product of coordinate marginals `∏ i, P_{X_i}(x_i)`.
* `TC P` — total correlation `∑ i, H(X_i) - H(X)`, equal to `D_KL(P ‖ ∏ P_i)`.
* `TC_cond P` — conditional total correlation `∑ i, H(X_i | Z) - H(X | Z)`.
* `sum_I_eq` — exact Watanabe identity:
  `∑ i, I(X_i; Z) = I(X; Z) + TC(X) - TC(X | Z)`.
* `capacity_conservation` — `∑ i, I(X_i; Z) ≤ I(X; Z) + TC(X) ≤ H(Z) + TC(X) ≤ ln |γ| + TC(X)`.
* `sum_H_cond_ge` — `∑ i, H(X_i | Z) ≥ H(X) - I(X; Z) ≥ H(X) - ln |γ|`
  (requires no independence hypothesis).
* `exists_I_le_avg` and `exists_H_cond_pos_and_fano` — separated pigeonhole
  consequences: under `TC(X) = 0`, some coordinate has `I(X_i; Z) ≤ ln |γ| / |ι|`;
  under `H(X) > ln |γ|` (with no `TC = 0` requirement), some coordinate has
  strictly positive residual uncertainty and positive Fano error for every
  closed decoder.
-/

namespace Complementarity

open Grounding

noncomputable section

variable {ι α β γ : Type*}
variable [Fintype ι] [DecidableEq ι] [Fintype α] [Fintype β] [Fintype γ]

/-- Mutual information is bounded above by the entropy of the second coordinate:
    `I(X; Z) ≤ H(Z)`. -/
theorem I_le_H_snd (P : FinDist (α × γ)) : I P ≤ H P.snd := by
  let Q := P.equivMap (Equiv.prodComm α γ)
  have hQ_snd : Q.snd = P.fst := by ext a; rfl
  have hQ_H : H Q = H P := H_equivMap (Equiv.prodComm α γ) P
  have hcond : 0 ≤ H_cond Q := H_cond_nonneg Q
  unfold H_cond at hcond
  rw [hQ_H, hQ_snd] at hcond
  unfold I
  linarith

/-- Vanishing mutual information characterizes product distributions:
    `I(X; Y) = 0 ↔ P = P_X ⊗ P_Y`. -/
theorem I_eq_zero_iff_eq_prod (P : FinDist (α × β)) :
    I P = 0 ↔ P = P.fst.prod P.snd := by
  have hac : P.AbsCont (P.fst.prod P.snd) := by
    rintro ⟨a, b⟩ hprod
    rcases mul_eq_zero.mp hprod with ha | hb
    · have hle : P.prob (a, b) ≤ P.fst.prob a :=
        Finset.single_le_sum (fun b' _ => P.nonneg (a, b')) (Finset.mem_univ b)
      linarith [P.nonneg (a, b)]
    · have hle : P.prob (a, b) ≤ P.snd.prob b :=
        Finset.single_le_sum (fun a' _ => P.nonneg (a', b)) (Finset.mem_univ a)
      linarith [P.nonneg (a, b)]
  rw [I_eq_kl_prod, kl_eq_zero_iff hac]

/-- Product of the coordinate marginal distributions of `P : FinDist (ι → α)`. -/
def prodMarginals (P : FinDist (ι → α)) : FinDist (ι → α) where
  prob x := ∏ i : ι, (P.map (fun f => f i)).prob (x i)
  nonneg x := Finset.prod_nonneg fun i _ => (P.map (fun f => f i)).nonneg (x i)
  sum_eq_one := by
    rw [← Fintype.prod_sum]
    exact Finset.prod_eq_one fun i _ => (P.map (fun f => f i)).sum_eq_one

/-- Total correlation (multi-information, Watanabe 1960) of `X : ι → α` in nats:
    `TC(X) = (∑ i, H(X_i)) - H(X)`. Measures shared statistical redundancy across
    coordinates; vanishes iff the coordinates are mutually independent. -/
def TC (P : FinDist (ι → α)) : ℝ :=
  (∑ i : ι, H (P.map (fun f => f i))) - H P

/-- Conditional total correlation of `X : ι → α` given `Z : γ` in nats:
    `TC(X | Z) = (∑ i, H(X_i | Z)) - H(X | Z)`. Measures residual coordinate
    coupling induced or left behind after conditioning on `Z`. -/
def TC_cond (P : FinDist ((ι → α) × γ)) : ℝ :=
  (∑ i : ι, H_cond (P.map (fun (x, z) => (x i, z)))) - H_cond P

private theorem sum_map_mul (P : FinDist α) (f : α → β) (g : β → ℝ) :
    ∑ b : β, (P.map f).prob b * g b = ∑ a : α, P.prob a * g (f a) := by
  classical
  simp only [FinDist.map, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun a _ => ?_
  have h : ∀ b : β, (if f a = b then P.prob a else 0) * g b =
      if f a = b then P.prob a * g b else 0 := fun b => by split_ifs <;> simp
  simp_rw [h]
  simp

private theorem prob_le_coordMarginal (P : FinDist (ι → α)) (x : ι → α) (i : ι) :
    P.prob x ≤ (P.map (fun f => f i)).prob (x i) := by
  classical
  have hle := Finset.single_le_sum
    (f := fun f : ι → α => if f i = x i then P.prob f else 0)
    (fun f _ => by dsimp only; split_ifs; exact P.nonneg f; exact le_rfl)
    (Finset.mem_univ x)
  simpa [FinDist.map] using hle

private theorem prob_eq_zero_of_coordMarginal_eq_zero (P : FinDist (ι → α)) {x : ι → α} {i : ι}
    (hi : (P.map (fun f => f i)).prob (x i) = 0) : P.prob x = 0 :=
  le_antisymm (hi ▸ prob_le_coordMarginal P x i) (P.nonneg x)

private theorem prodMarginals_absCont (P : FinDist (ι → α)) :
    P.AbsCont (prodMarginals P) := by
  intro x hx
  rcases Finset.prod_eq_zero_iff.mp hx with ⟨i, _, hi⟩
  exact prob_eq_zero_of_coordMarginal_eq_zero P hi

private theorem map_fst_prob (P : FinDist (α × γ)) (f : α → β) (b : β) (z : γ) :
    (P.map (fun (x, z) => (f x, z))).prob (b, z) =
      open scoped Classical in ∑ x : α, if f x = b then P.prob (x, z) else 0 := by
  classical
  simp only [FinDist.map, Fintype.sum_prod_type, Prod.mk.injEq]
  refine Finset.sum_congr rfl fun x _ => ?_
  by_cases hfx : f x = b <;> simp [hfx]

private theorem map_fst_snd (P : FinDist (α × γ)) (f : α → β) :
    (P.map (fun (x, z) => (f x, z))).snd = P.snd := by
  classical
  ext z
  simp only [FinDist.snd, map_fst_prob]
  rw [Finset.sum_comm]
  simp

private theorem map_fst_fst (P : FinDist (α × γ)) (f : α → β) :
    (P.map (fun (x, z) => (f x, z))).fst = P.fst.map f := by
  classical
  ext b
  change ∑ z : γ, (P.map (fun (x, z) => (f x, z))).prob (b, z) =
      ∑ x : α, if f x = b then P.fst.prob x else 0
  simp_rw [map_fst_prob]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun x _ => ?_
  by_cases hfx : f x = b <;> simp [hfx, FinDist.fst]

private theorem map_fst_condFst (P : FinDist (α × γ)) (f : α → β) (z : γ)
    (hz : 0 < P.snd.prob z) (hz' : 0 < (P.map (fun (x, z) => (f x, z))).snd.prob z) :
    (P.map (fun (x, z) => (f x, z))).condFst z hz' = (P.condFst z hz).map f := by
  classical
  ext b
  have hsnd : (P.map (fun (x, z) => (f x, z))).snd.prob z = P.snd.prob z :=
    congrArg (fun D => D.prob z) (map_fst_snd P f)
  change (P.map (fun (x, z) => (f x, z))).prob (b, z) /
      (P.map (fun (x, z) => (f x, z))).snd.prob z =
      ∑ x : α, if f x = b then P.prob (x, z) / P.snd.prob z else 0
  rw [map_fst_prob, hsnd, Finset.sum_div]
  refine Finset.sum_congr rfl fun x _ => ?_
  split_ifs <;> simp

/-- `TC(X) = D_KL(P_X ‖ ∏_i P_{X_i})`, with absolute continuity `P ≪ ∏ P_i`. -/
theorem TC_eq_kl_prodMarginals (P : FinDist (ι → α)) :
    P.AbsCont (prodMarginals P) ∧ TC P = kl P (prodMarginals P) := by
  refine ⟨prodMarginals_absCont P, ?_⟩
  unfold TC kl H
  have hterm : ∀ x : ι → α,
      P.prob x * Real.log (P.prob x / (prodMarginals P).prob x) =
        P.prob x * Real.log (P.prob x) -
          ∑ i : ι, P.prob x * Real.log ((P.map (fun f => f i)).prob (x i)) := by
    intro x
    by_cases hx : P.prob x = 0
    · simp [hx]
    · have hcoord : ∀ i ∈ Finset.univ, (P.map (fun f => f i)).prob (x i) ≠ 0 :=
        fun i _ hi => hx (prob_eq_zero_of_coordMarginal_eq_zero P hi)
      have hprod_ne : (prodMarginals P).prob x ≠ 0 :=
        fun h0 => hx (prodMarginals_absCont P x h0)
      rw [Real.log_div hx hprod_ne]
      dsimp only [prodMarginals]
      rw [Real.log_prod hcoord, mul_sub, Finset.mul_sum]
  have hdouble :
      (∑ x : ι → α, ∑ i : ι, P.prob x * Real.log ((P.map (fun f => f i)).prob (x i))) =
        ∑ i : ι, ∑ a : α, (P.map (fun f => f i)).prob a * Real.log ((P.map (fun f => f i)).prob a) := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    exact (sum_map_mul P (fun f => f i)
      (fun a => Real.log ((P.map (fun f => f i)).prob a))).symm
  simp_rw [hterm]
  rw [Finset.sum_sub_distrib, hdouble, Finset.sum_neg_distrib]
  ring

/-- Total correlation is non-negative: `TC(X) ≥ 0`. -/
theorem TC_nonneg (P : FinDist (ι → α)) : 0 ≤ TC P := by
  obtain ⟨hac, hkl⟩ := TC_eq_kl_prodMarginals P
  rw [hkl]
  exact kl_nonneg hac

/-- Total correlation vanishes iff `X` has mutually independent coordinates:
    `TC(X) = 0 ↔ P = ∏_i P_{X_i}`. -/
theorem TC_eq_zero_iff (P : FinDist (ι → α)) :
    TC P = 0 ↔ P = prodMarginals P := by
  obtain ⟨hac, hkl⟩ := TC_eq_kl_prodMarginals P
  rw [hkl]
  exact kl_eq_zero_iff hac

open scoped Classical in
/-- Conditional total correlation is the `Z`-weighted average of fiber total
    correlations `TC(X | Z = z)`. -/
theorem TC_cond_eq_sum (P : FinDist ((ι → α) × γ)) :
    TC_cond P =
      ∑ z : γ, if hz : 0 < P.snd.prob z then P.snd.prob z * TC (P.condFst z hz) else 0 := by
  unfold TC_cond
  have hcoord : ∀ i : ι, H_cond (P.map (fun (x, z) => (x i, z))) =
      ∑ z : γ, if hz : 0 < P.snd.prob z then
        P.snd.prob z * H ((P.condFst z hz).map (fun f => f i)) else 0 := by
    intro i
    rw [H_cond_eq_sum]
    refine Finset.sum_congr rfl fun z _ => ?_
    have hsnd : (P.map (fun (x, z) => (x i, z))).snd.prob z = P.snd.prob z :=
      congrArg (fun D => D.prob z) (map_fst_snd P (fun f => f i))
    by_cases hz : 0 < P.snd.prob z
    · have hz' : 0 < (P.map (fun (x, z) => (x i, z))).snd.prob z := hsnd.symm ▸ hz
      rw [dif_pos hz', dif_pos hz, hsnd, map_fst_condFst P (fun f => f i) z hz hz']
    · have hz' : ¬ 0 < (P.map (fun (x, z) => (x i, z))).snd.prob z := hsnd.symm ▸ hz
      rw [dif_neg hz', dif_neg hz]
  simp_rw [hcoord]
  rw [Finset.sum_comm, H_cond_eq_sum P, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun z _ => ?_
  by_cases hz : 0 < P.snd.prob z
  · simp only [dif_pos hz, TC, mul_sub, Finset.mul_sum]
  · simp [hz]

/-- Conditional total correlation is non-negative: `TC(X | Z) ≥ 0`. -/
theorem TC_cond_nonneg (P : FinDist ((ι → α) × γ)) : 0 ≤ TC_cond P := by
  classical
  rw [TC_cond_eq_sum]
  refine Finset.sum_nonneg fun z _ => ?_
  split_ifs with hz
  · exact mul_nonneg hz.le (TC_nonneg (P.condFst z hz))
  · exact le_rfl

/-- Conditional total correlation vanishes iff coordinates are conditionally
    independent given every support value `z` of `Z`. -/
theorem TC_cond_eq_zero_iff (P : FinDist ((ι → α) × γ)) :
    TC_cond P = 0 ↔
      ∀ z (hz : 0 < P.snd.prob z), P.condFst z hz = prodMarginals (P.condFst z hz) := by
  classical
  rw [TC_cond_eq_sum]
  have hnonneg : ∀ z ∈ Finset.univ,
      0 ≤ (if hz : 0 < P.snd.prob z then P.snd.prob z * TC (P.condFst z hz) else 0) := by
    intro z _
    split_ifs with hz
    · exact mul_nonneg hz.le (TC_nonneg (P.condFst z hz))
    · exact le_rfl
  rw [Finset.sum_eq_zero_iff_of_nonneg hnonneg]
  constructor
  · intro hall z hz
    have hterm := hall z (Finset.mem_univ z)
    rw [dif_pos hz] at hterm
    exact (TC_eq_zero_iff (P.condFst z hz)).mp ((mul_eq_zero.mp hterm).resolve_left hz.ne')
  · intro hall z _
    by_cases hz : 0 < P.snd.prob z
    · rw [dif_pos hz, (TC_eq_zero_iff (P.condFst z hz)).mpr (hall z hz), mul_zero]
    · exact dif_neg hz

/-- **Exact Watanabe decomposition identity:** for every joint law on `(X, Z)`
    (independent or correlated),
    `∑ i, I(X_i; Z) = I(X; Z) + TC(X) - TC(X | Z)`.
    Input redundancy `TC(X)` lets one bottleneck serve correlated targets;
    conditional coupling `TC(X | Z) ≥ 0` represents collider/synergy waste. -/
theorem sum_I_eq (P : FinDist ((ι → α) × γ)) :
    (∑ i : ι, I (P.map (fun (x, z) => (x i, z)))) =
      I P + TC P.fst - TC_cond P := by
  have hterm : ∀ i : ι,
      I (P.map (fun (x, z) => (x i, z))) =
        H (P.fst.map (fun f => f i)) - H_cond (P.map (fun (x, z) => (x i, z))) := by
    intro i
    rw [I_eq_H_sub_H_cond, map_fst_fst P (fun f => f i)]
  simp_rw [hterm]
  rw [Finset.sum_sub_distrib, I_eq_H_sub_H_cond]
  unfold TC TC_cond
  ring

/-- **Multi-target capacity conservation:** shared input structure `TC(X)` is
    the sole term allowing summed per-target mutual information to exceed the
    bottleneck capacity `ln |γ|`:
    `∑ i, I(X_i; Z) ≤ I(X; Z) + TC(X) ≤ H(Z) + TC(X) ≤ ln |γ| + TC(X)`. -/
theorem capacity_conservation (P : FinDist ((ι → α) × γ)) :
    (∑ i : ι, I (P.map (fun (x, z) => (x i, z)))) ≤ I P + TC P.fst ∧
      I P + TC P.fst ≤ H P.snd + TC P.fst ∧
      H P.snd + TC P.fst ≤ Real.log (Fintype.card γ : ℝ) + TC P.fst := by
  refine ⟨?_, ?_, ?_⟩
  · linarith [sum_I_eq P, TC_cond_nonneg P]
  · linarith [I_le_H_snd P]
  · linarith [H_le_log_card P.snd]

/-- **Total residual uncertainty lower bound (no independence required):**
    `∑ i, H(X_i | Z) ≥ H(X) - I(X; Z) ≥ H(X) - ln |γ|`. -/
theorem sum_H_cond_ge (P : FinDist ((ι → α) × γ)) :
    H P.fst - Real.log (Fintype.card γ : ℝ) ≤ H P.fst - I P ∧
      H P.fst - I P ≤ ∑ i : ι, H_cond (P.map (fun (x, z) => (x i, z))) := by
  refine ⟨?_, ?_⟩
  · linarith [I_le_H_snd P, H_le_log_card P.snd]
  · have h1 := I_eq_H_sub_H_cond P
    have h2 := TC_cond_nonneg P
    unfold TC_cond at h2
    linarith

/-- **Independent-target breadth–fidelity tradeoff (min-MI witness):** when
    `[Nonempty ι]` and coordinates are mutually independent (`TC(X) = 0`), some
    target `i` has mutual information at most `H(Z) / |ι| ≤ ln |γ| / |ι|`. -/
theorem exists_I_le_avg [Nonempty ι] (P : FinDist ((ι → α) × γ))
    (hind : TC P.fst = 0) :
    ∃ i : ι,
      I (P.map (fun (x, z) => (x i, z))) ≤ H P.snd / (Fintype.card ι : ℝ) ∧
        H P.snd / (Fintype.card ι : ℝ) ≤ Real.log (Fintype.card γ : ℝ) / (Fintype.card ι : ℝ) := by
  have hcard_pos : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.mpr Fintype.card_pos
  have hcap := capacity_conservation P
  have hsum : ∑ i : ι, I (P.map (fun (x, z) => (x i, z))) ≤ H P.snd := by
    linarith [hcap.1, hcap.2.1, hind]
  have hex : ∃ i : ι, I (P.map (fun (x, z) => (x i, z))) ≤ H P.snd / (Fintype.card ι : ℝ) := by
    by_contra hall
    have hgt : ∀ i : ι, H P.snd / (Fintype.card ι : ℝ) < I (P.map (fun (x, z) => (x i, z))) :=
      fun i => lt_of_not_ge fun hi => hall ⟨i, hi⟩
    have hlt : ∑ _i : ι, (H P.snd / (Fintype.card ι : ℝ)) <
        ∑ i : ι, I (P.map (fun (x, z) => (x i, z))) :=
      Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun i _ => hgt i
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
      mul_div_cancel₀ _ hcard_pos.ne'] at hlt
    linarith
  rcases hex with ⟨i, hi⟩
  exact ⟨i, hi, div_le_div_of_nonneg_right (H_le_log_card P.snd) hcard_pos.le⟩

/-- **Capacity overflow forces residual uncertainty and positive Fano error
    (no independence required):** whenever `H(X) > ln |γ|`, automatically
    `0 < |ι|` and some target `i` suffers residual uncertainty at least
    `(H(X) - ln |γ|) / |ι| > 0`, forcing `0 < Pe` for every closed decoder
    `K : Kernel γ α` on `Z`. -/
theorem exists_H_cond_pos_and_fano (P : FinDist ((ι → α) × γ))
    (hover : Real.log (Fintype.card γ : ℝ) < H P.fst) :
    ∃ i : ι,
      0 < (H P.fst - Real.log (Fintype.card γ : ℝ)) / (Fintype.card ι : ℝ) ∧
        (H P.fst - Real.log (Fintype.card γ : ℝ)) / (Fintype.card ι : ℝ) ≤
          H_cond (P.map (fun (x, z) => (x i, z))) ∧
        ∀ K : Kernel γ α,
          0 < Pe (K.extend (P.map (fun (x, z) => (x i, z)))).margXZ := by
  have hcard_pos_nat : 0 < Fintype.card ι := by
    by_contra h0
    have hzero : Fintype.card ι = 0 := Nat.eq_zero_of_not_pos h0
    have hHle : H P.fst ≤ 0 := by
      have h1 := H_le_log_card P.fst
      simp [hzero] at h1
      exact h1
    haveI : Nonempty γ := P.snd.nonempty
    have hγ1 : (1 : ℝ) ≤ (Fintype.card γ : ℝ) := by exact_mod_cast Fintype.card_pos (α := γ)
    have hlog0 : 0 ≤ Real.log (Fintype.card γ : ℝ) := Real.log_nonneg hγ1
    linarith
  haveI : Nonempty ι := Fintype.card_pos_iff.mp hcard_pos_nat
  have hcard_pos : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.mpr hcard_pos_nat
  set δ := (H P.fst - Real.log (Fintype.card γ : ℝ)) / (Fintype.card ι : ℝ)
  have hδ_pos : 0 < δ := div_pos (sub_pos.mpr hover) hcard_pos
  have hsum : H P.fst - Real.log (Fintype.card γ : ℝ) ≤
      ∑ i : ι, H_cond (P.map (fun (x, z) => (x i, z))) :=
    le_trans (sum_H_cond_ge P).1 (sum_H_cond_ge P).2
  have hex : ∃ i : ι, δ ≤ H_cond (P.map (fun (x, z) => (x i, z))) := by
    by_contra hall
    have hlt_pt : ∀ i : ι, H_cond (P.map (fun (x, z) => (x i, z))) < δ :=
      fun i => lt_of_not_ge fun hi => hall ⟨i, hi⟩
    have hlt : ∑ i : ι, H_cond (P.map (fun (x, z) => (x i, z))) < ∑ _i : ι, δ :=
      Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun i _ => hlt_pt i
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
      mul_div_cancel₀ _ hcard_pos.ne'] at hlt
    linarith
  rcases hex with ⟨i, hi⟩
  refine ⟨i, hδ_pos, hi, fun K => ?_⟩
  refine fano_ungrounded_error_pos (K.extend _) (K.extend_isMarkov _) ?_
  rw [K.extend_margXY]
  exact lt_of_lt_of_le hδ_pos hi

end

end Complementarity
