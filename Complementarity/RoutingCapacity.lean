import Complementarity.TotalCorrelation
import Grounding.Refinery

/-!
# Complementarity.RoutingCapacity — Routing–Capacity Non-Commutation and the Multiplicative Routing Lever

Mechanizes the finite one-shot separation between **Compress-Then-Route**
(compressing bulk `Y` into a capacity-`ln |γ|` bottleneck `Z` before knowing
active task `S`) and **Route-Then-Compress** (supplying a narrow pre-bottleneck
routing clue `E` before `Z`):

* `indep_pair_iff_indep_and_markov` — exact characterization of Compress-Then-Route
  independence: `S ⊥ (X, Z) ↔ S ⊥ X ∧ S → X → Z` (encoder blindness alone is
  insufficient if `X` itself leaks `S`).
* `pGuess` — Bayes-optimal task-guessing probability `P_guess(S | E) = ∑ e, max_i P(S = i, E = e)`.
* `routing_capacity_conservation` — **Master Multiplicative Routing Lever:**
  for `(X, Y) ⊥ (S, E)` (so `E` carries zero empirical bits about the answers
  themselves: `I(X_S; E | Y, S) = 0`) and bottleneck kernel `K : Kernel (β × ε) γ`,
  `I(X_S; Z | S) ≤ min(ln |γ|, P_guess(S | E) * (ln |γ| + TC(X)))`,
  with `P_guess(S | E) ≤ |ε| * max_i P_S(i)`. On uniform `S` and `TC(X) = 0`,
  `b = log₂ |ε|` pre-bottleneck routing bits multiply usable capacity by up to `2^b`.
* `ctr_capacity_ceiling`, `ctr_log_loss_floor`, `ctr_fano_floor` — non-uniform
  Compress-Then-Route ceilings governed by `max_i P_S(i) = e^{-H_∞(S)}`.
* `rtc_achievability` — given `emb : α ↪ γ`, Route-Then-Compress achieves zero
  `Z`-only residual entropy `H(X_S | Z) = 0`, zero expected log-loss, and zero
  Fano error with a `Z`-only decoder `D : Kernel γ α`, for arbitrary breadth `|ι|`.
* `bucket_routing_tightness` — exact equality
  `I(X_S; Z | S) = min (ln |α|, (|ε| / |ι|) * ln |γ|)` for `m`-bucket routing
  over `m * r` independent uniform targets through a `c`-slot bottleneck
  `γ = Fin c → α` (`C = c * ln |α|`), achieving both the `2^b` ramp (`c ≤ r`)
  and the exact saturation knee (`c ≥ r`).
* `non_commutation_gap` — parametric uniform-independent witness proving strict
  separation `≥ (1 - 1 / |ι|) * ln |α| > 0` between Route-Then-Compress and
  every Compress-Then-Route encoder of matched bottleneck size `γ = α`.
* `shared_latent_zero_breadth_penalty` — scope-honesty witness showing shared
  cross-task structure (`X_i = U` for all `i`, saturating `TC(X)`) suffers zero
  breadth dilution through a bottleneck of size `|α|`.
-/

namespace Complementarity

open Grounding

noncomputable section

variable {ι α β ε γ : Type*}
variable [Fintype ι] [DecidableEq ι] [Fintype α] [Fintype β] [Fintype ε] [Fintype γ]

/-- **Exact Compress-Then-Route hypothesis characterization:** `X` is jointly
    independent of `(Y, Z)` if and only if `X` is independent of `Y` and
    `X → Y → Z` is Markov. Applied to `(S, X, Z)`, encoder blindness (`S → X → Z`)
    alone is insufficient when `X` itself leaks `S`. -/
theorem indep_pair_iff_indep_and_markov
    (P : FinDist (α × β × γ)) :
    P = P.margX.prod P.margYZ ↔
      (P.margXY = P.margX.prod P.margY ∧ P.IsMarkov) := by
  constructor
  · intro h
    have hpt : ∀ x y z, P.prob (x, y, z) = P.margX.prob x * P.margYZ.prob (y, z) :=
      fun x y z => congrArg (fun D => D.prob (x, y, z)) h
    have hXY : P.margXY = P.margX.prod P.margY := by
      ext ⟨x, y⟩
      change ∑ z : γ, P.prob (x, y, z) = P.margX.prob x * P.margY.prob y
      simp_rw [hpt, ← Finset.mul_sum]
      rfl
    refine ⟨hXY, fun x y z => ?_⟩
    have hxy : P.margXY.prob (x, y) = P.margX.prob x * P.margY.prob y :=
      congrArg (fun D => D.prob (x, y)) hXY
    rw [hpt x y z, hxy]
    ring
  · rintro ⟨hXY, hM⟩
    ext ⟨x, y, z⟩
    change P.prob (x, y, z) = P.margX.prob x * P.margYZ.prob (y, z)
    by_cases hy : P.margY.prob y = 0
    · have hyz0 : P.margYZ.prob (y, z) = 0 := by
        have hle : P.margYZ.prob (y, z) ≤ P.margY.prob y :=
          Finset.single_le_sum (fun z' _ => P.margYZ.nonneg (y, z')) (Finset.mem_univ z)
        linarith [P.margYZ.nonneg (y, z)]
      have hp0 : P.prob (x, y, z) = 0 := by
        have hle : P.prob (x, y, z) ≤ P.margYZ.prob (y, z) :=
          Finset.single_le_sum (fun x' _ => P.nonneg (x', y, z)) (Finset.mem_univ x)
        linarith [P.nonneg (x, y, z)]
      rw [hp0, hyz0, mul_zero]
    · have hxy : P.margXY.prob (x, y) = P.margX.prob x * P.margY.prob y :=
        congrArg (fun D => D.prob (x, y)) hXY
      have hmul := hM x y z
      rw [hxy] at hmul
      exact mul_right_cancel₀ hy (by linarith)

/-- Bayes-optimal task-guessing probability from routing clue `E`:
    `P_guess(S | E) = ∑ e, max_i P(S = i, E = e)`. -/
def pGuess [Nonempty ι] (P : FinDist (ι × ε)) : ℝ :=
  ∑ e : ε, Finset.univ.sup' Finset.univ_nonempty (fun i : ι => P.prob (i, e))

omit [DecidableEq ι] in
theorem pGuess_nonneg [Nonempty ι] (P : FinDist (ι × ε)) : 0 ≤ pGuess P := by
  obtain ⟨i₀⟩ := ‹Nonempty ι›
  exact Finset.sum_nonneg fun e _ =>
    le_trans (P.nonneg (i₀, e))
      (Finset.le_sup' (fun i : ι => P.prob (i, e)) (Finset.mem_univ i₀))

omit [DecidableEq ι] in
theorem pGuess_le_one [Nonempty ι] (P : FinDist (ι × ε)) : pGuess P ≤ 1 := by
  rw [← P.snd.sum_eq_one]
  refine Finset.sum_le_sum fun e _ => ?_
  exact Finset.sup'_le _ _ fun i _ =>
    Finset.single_le_sum (fun i' _ => P.nonneg (i', e)) (Finset.mem_univ i)

omit [DecidableEq ι] in
theorem pGuess_le_card_mul_bound [Nonempty ι] (P : FinDist (ι × ε))
    (M : ℝ) (hM : ∀ i : ι, P.fst.prob i ≤ M) :
    pGuess P ≤ (Fintype.card ε : ℝ) * M := by
  calc
    pGuess P ≤ ∑ _e : ε, M := by
      refine Finset.sum_le_sum fun e _ => ?_
      refine Finset.sup'_le _ _ fun i _ => ?_
      exact le_trans
        (Finset.single_le_sum (fun e' _ => P.nonneg (i, e')) (Finset.mem_univ e))
        (hM i)
    _ = (Fintype.card ε : ℝ) * M := by
      rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]

/-- Compress-Then-Route triple `(X_S, S, Z)` induced by joint `(X, Z)` and
    independent active-task selector `S ⊥ (X, Z)`. -/
def ctrTriple (P_XZ : FinDist ((ι → α) × γ)) (P_S : FinDist ι) :
    FinDist (α × ι × γ) :=
  (P_XZ.prod P_S).map (fun ((x, z), s) => (x s, s, z))

/-- Pre-bottleneck routed triple `(X_S, S, Z)` induced by bulk `(X, Y)`,
    independent task-and-router `(S, E)` (`(X, Y) ⊥ (S, E)`), and bottleneck
    kernel `K : Kernel (β × ε) γ` observing `(Y, E)` but not `S`. -/
def routedTriple (P_XY : FinDist ((ι → α) × β)) (P_SE : FinDist (ι × ε))
    (K : Kernel (β × ε) γ) : FinDist (α × ι × γ) :=
  let Pjoint : FinDist (((ι → α) × ι) × (β × ε)) :=
    (P_XY.prod P_SE).equivMap
      { toFun := fun ((x, y), (s, e)) => ((x, s), (y, e))
        invFun := fun ((x, s), (y, e)) => ((x, y), (s, e))
        left_inv := fun ((_, _), (_, _)) => rfl
        right_inv := fun ((_, _), (_, _)) => rfl }
  (K.extend Pjoint).map (fun ((x, s), _, z) => (x s, s, z))

/-! ### Private helper lemmas -/

private theorem map_id (P : FinDist α) : P.map (fun a => a) = P := by
  classical
  ext a
  simp only [FinDist.map]
  rw [Finset.sum_eq_single a (fun x _ hx => if_neg hx) (fun h => absurd (Finset.mem_univ a) h),
    if_pos rfl]

private theorem map_comp {δ : Type*} [Fintype δ] (P : FinDist α) (f : α → β) (g : β → δ) :
    (P.map f).map g = P.map (g ∘ f) := by
  classical
  ext d
  simp only [FinDist.map, Function.comp_apply]
  trans ∑ b : β, ∑ a : α, if g b = d then (if f a = b then P.prob a else 0) else 0
  · refine Finset.sum_congr rfl fun b _ => ?_
    split_ifs <;> simp
  · rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun a _ => ?_
    trans ∑ b : β, if f a = b then (if g b = d then P.prob a else 0) else 0
    · refine Finset.sum_congr rfl fun b _ => ?_
      by_cases h1 : g b = d <;> by_cases h2 : f a = b <;> simp [h1, h2]
    · simp

private theorem map_pair_fst {δ : Type*} [Fintype δ] (P : FinDist α) (f : α → β) (g : α → δ) :
    (P.map (fun a => (f a, g a))).fst = P.map f := by
  classical
  ext b
  simp only [FinDist.fst, FinDist.map, Prod.mk.injEq]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun a _ => ?_
  by_cases h : f a = b <;> simp [h]

private theorem H_map_injective (P : FinDist α) {f : α → β} (hf : Function.Injective f) :
    H (P.map f) = H P := by
  classical
  have hprob_img : ∀ a : α, (P.map f).prob (f a) = P.prob a := by
    intro a
    simp only [FinDist.map]
    rw [Finset.sum_eq_single a
      (fun a' _ hne => if_neg fun hEq => hne (hf hEq))
      (fun hmem => absurd (Finset.mem_univ a) hmem), if_pos rfl]
  have hprob_out : ∀ b : β, b ∉ Finset.univ.image f → (P.map f).prob b = 0 := by
    intro b hb
    simp only [FinDist.map]
    exact Finset.sum_eq_zero fun a _ =>
      if_neg fun hEq => hb (Finset.mem_image.mpr ⟨a, Finset.mem_univ a, hEq⟩)
  unfold H
  congr 1
  rw [← Finset.sum_subset (Finset.subset_univ (Finset.univ.image f)) (fun b _ hb => by
    simp [hprob_out b hb])]
  rw [Finset.sum_image (fun a₁ _ a₂ _ h => hf h)]
  exact Finset.sum_congr rfl fun a _ => by rw [hprob_img a]

private theorem I_cond_eq_H_cond_sub_H_cond (P : FinDist (α × β × γ)) :
    I_cond P = H_cond P.margXY - H_cond P := by
  unfold I_cond H_cond
  rw [P.margXY_snd]
  dsimp only [FinDist.margYZ]
  ring

private theorem H_cond_equivMap_snd {β₁ β₂ : Type*} [Fintype β₁] [Fintype β₂]
    (e : β₁ ≃ β₂) (P : FinDist (α × β₁)) :
    H_cond (P.equivMap (Equiv.prodCongr (Equiv.refl α) e)) = H_cond P := by
  unfold H_cond
  have hsnd : (P.equivMap (Equiv.prodCongr (Equiv.refl α) e)).snd = P.snd.equivMap e := by
    ext b₂; rfl
  rw [hsnd, H_equivMap, H_equivMap]

private theorem H_cond_fiber_sum {σ τ : Type*} [Fintype σ] [Fintype τ]
    (P : FinDist (α × (σ × τ))) (w : FinDist σ)
    (F : ∀ s : σ, 0 < w.prob s → FinDist (α × τ))
    (hpos : ∀ a s t (hs : 0 < w.prob s), P.prob (a, (s, t)) = w.prob s * (F s hs).prob (a, t))
    (hzero : ∀ a s t, w.prob s = 0 → P.prob (a, (s, t)) = 0) :
    H_cond P =
      open scoped Classical in
      ∑ s : σ, if hs : 0 < w.prob s then w.prob s * H_cond (F s hs) else 0 := by
  classical
  rw [H_cond_eq_sum P, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun s _ => ?_
  by_cases hs : 0 < w.prob s
  · rw [dif_pos hs, H_cond_eq_sum (F s hs), Finset.mul_sum]
    refine Finset.sum_congr rfl fun t _ => ?_
    have hsnd : P.snd.prob (s, t) = w.prob s * (F s hs).snd.prob t := by
      change ∑ a : α, P.prob (a, (s, t)) = w.prob s * ∑ a : α, (F s hs).prob (a, t)
      simp_rw [hpos _ s t hs, ← Finset.mul_sum]
    by_cases ht : 0 < (F s hs).snd.prob t
    · have hp : 0 < P.snd.prob (s, t) := hsnd ▸ mul_pos hs ht
      have hcond : P.condFst (s, t) hp = (F s hs).condFst t ht := by
        ext a
        change P.prob (a, (s, t)) / P.snd.prob (s, t) = (F s hs).prob (a, t) / (F s hs).snd.prob t
        rw [hpos a s t hs, hsnd, mul_div_mul_left _ _ hs.ne']
      rw [dif_pos hp, dif_pos ht, hsnd, hcond, mul_assoc]
    · have ht0 : (F s hs).snd.prob t = 0 := le_antisymm (not_lt.mp ht) ((F s hs).snd.nonneg t)
      have hp : ¬ 0 < P.snd.prob (s, t) := by rw [hsnd, ht0, mul_zero]; exact lt_irrefl 0
      rw [dif_neg hp, dif_neg ht, mul_zero]
  · rw [dif_neg hs]
    have hs0 : w.prob s = 0 := le_antisymm (not_lt.mp hs) (w.nonneg s)
    refine Finset.sum_eq_zero fun t _ => ?_
    have hsnd0 : P.snd.prob (s, t) = 0 :=
      Finset.sum_eq_zero fun a _ => hzero a s t hs0
    rw [dif_neg (by rw [hsnd0]; exact lt_irrefl 0)]

private theorem H_cond_weighted_marg {σ : Type*} [Fintype σ]
    (P : FinDist (α × σ)) (w : FinDist σ) (F : σ → FinDist α)
    (hprob : ∀ a s, P.prob (a, s) = w.prob s * (F s).prob a) :
    H_cond P = ∑ s : σ, w.prob s * H (F s) := by
  classical
  rw [H_cond_eq_sum P]
  refine Finset.sum_congr rfl fun s _ => ?_
  have hsnd : P.snd.prob s = w.prob s := by
    change ∑ a : α, P.prob (a, s) = w.prob s
    simp_rw [hprob, ← Finset.mul_sum, (F s).sum_eq_one, mul_one]
  by_cases hs : 0 < P.snd.prob s
  · rw [dif_pos hs]
    have hw : 0 < w.prob s := hsnd ▸ hs
    have hcond : P.condFst s hs = F s := by
      ext a
      change P.prob (a, s) / P.snd.prob s = (F s).prob a
      rw [hprob, hsnd, mul_div_cancel_left₀ _ hw.ne']
    rw [hsnd, hcond]
  · rw [dif_neg hs]
    have hs0 : w.prob s = 0 := by
      rw [← hsnd]
      exact le_antisymm (not_lt.mp hs) (P.snd.nonneg s)
    rw [hs0, zero_mul]

private theorem I_cond_mixture {σ : Type*} [Fintype σ]
    (Q : FinDist (α × σ × γ)) (w : FinDist σ) (F : σ → FinDist (α × γ))
    (hprob : ∀ a s z, Q.prob (a, s, z) = w.prob s * (F s).prob (a, z)) :
    I_cond Q = ∑ s : σ, w.prob s * I (F s) := by
  classical
  have hmarg : H_cond Q.margXY = ∑ s : σ, w.prob s * H (F s).fst := by
    refine H_cond_weighted_marg Q.margXY w (fun s => (F s).fst) fun a s => ?_
    change ∑ z : γ, Q.prob (a, s, z) = w.prob s * ∑ z : γ, (F s).prob (a, z)
    simp_rw [hprob, ← Finset.mul_sum]
  have hjoint : H_cond Q = ∑ s : σ, w.prob s * H_cond (F s) := by
    rw [H_cond_fiber_sum Q w (fun s _ => F s) (fun a s z _ => hprob a s z)
      (fun a s z hs0 => by rw [hprob, hs0, zero_mul])]
    refine Finset.sum_congr rfl fun s _ => ?_
    by_cases hs : 0 < w.prob s
    · rw [dif_pos hs]
    · have hs0 : w.prob s = 0 := le_antisymm (not_lt.mp hs) (w.nonneg s)
      rw [dif_neg hs, hs0, zero_mul]
  rw [I_cond_eq_H_cond_sub_H_cond, hmarg, hjoint, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [I_eq_H_sub_H_cond, mul_sub]

private theorem ctrTriple_prob (P_XZ : FinDist ((ι → α) × γ)) (P_S : FinDist ι)
    (a : α) (i : ι) (z : γ) :
    (ctrTriple P_XZ P_S).prob (a, i, z) =
      P_S.prob i * (P_XZ.map (fun p => (p.1 i, p.2))).prob (a, z) := by
  classical
  simp only [ctrTriple, FinDist.map, FinDist.prod, Fintype.sum_prod_type, Prod.mk.injEq]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun z' _ => ?_
  trans ∑ s : ι, if s = i then (if x s = a ∧ z' = z then P_XZ.prob (x, z') * P_S.prob s else 0) else 0
  · refine Finset.sum_congr rfl fun s _ => ?_
    by_cases hs : s = i <;> by_cases hx : x s = a <;> by_cases hz : z' = z <;> simp [hs, hx, hz]
  · simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    by_cases hx : x i = a <;> by_cases hz : z' = z <;> simp [hx, hz, mul_comm]

/-- Exact weighted-sum formula for Compress-Then-Route conditional mutual
    information: `I(X_S; Z | S) = ∑ i, P_S(i) * I(X_i; Z)`. -/
theorem ctr_I_cond_eq_weighted_sum (P_XZ : FinDist ((ι → α) × γ)) (P_S : FinDist ι) :
    I_cond (ctrTriple P_XZ P_S) =
      ∑ i : ι, P_S.prob i * I (P_XZ.map (fun (x, z) => (x i, z))) := by
  rw [I_cond_mixture (ctrTriple P_XZ P_S) P_S
    (fun i => P_XZ.map (fun p => (p.1 i, p.2)))
    (ctrTriple_prob P_XZ P_S)]

/-- **Non-uniform Compress-Then-Route capacity ceiling:** for any upper bound
    `M` on `max_i P_S(i)` (equivalently `e^{-H_∞(S)}`),
    `I(X_S; Z | S) ≤ M * (I(X; Z) + TC(X)) ≤ M * (ln |γ| + TC(X))`. -/
theorem ctr_capacity_ceiling (P_XZ : FinDist ((ι → α) × γ)) (P_S : FinDist ι)
    (M : ℝ) (hM : ∀ i : ι, P_S.prob i ≤ M) :
    I_cond (ctrTriple P_XZ P_S) ≤ M * (I P_XZ + TC P_XZ.fst) ∧
      M * (I P_XZ + TC P_XZ.fst) ≤ M * (Real.log (Fintype.card γ : ℝ) + TC P_XZ.fst) := by
  obtain ⟨i₀, hi₀⟩ := P_S.exists_prob_pos
  have hM0 : 0 ≤ M := le_trans hi₀.le (hM i₀)
  have hcap := capacity_conservation P_XZ
  refine ⟨?_, ?_⟩
  · rw [ctr_I_cond_eq_weighted_sum]
    calc
      ∑ i : ι, P_S.prob i * I (P_XZ.map (fun (x, z) => (x i, z)))
        ≤ ∑ i : ι, M * I (P_XZ.map (fun (x, z) => (x i, z))) :=
          Finset.sum_le_sum fun i _ =>
            mul_le_mul_of_nonneg_right (hM i) (I_nonneg _)
      _ = M * ∑ i : ι, I (P_XZ.map (fun (x, z) => (x i, z))) := by
          rw [← Finset.mul_sum]
      _ ≤ M * (I P_XZ + TC P_XZ.fst) :=
          mul_le_mul_of_nonneg_left hcap.1 hM0
  · exact mul_le_mul_of_nonneg_left (hcap.2.1.trans hcap.2.2) hM0

private def routedAug (P_XY : FinDist ((ι → α) × β)) (P_SE : FinDist (ι × ε))
    (K : Kernel (β × ε) γ) : FinDist (α × (ε × ι) × γ) :=
  let Pjoint : FinDist (((ι → α) × ι) × (β × ε)) :=
    (P_XY.prod P_SE).equivMap
      { toFun := fun ((x, y), (s, e)) => ((x, s), (y, e))
        invFun := fun ((x, s), (y, e)) => ((x, y), (s, e))
        left_inv := fun ((_, _), (_, _)) => rfl
        right_inv := fun ((_, _), (_, _)) => rfl }
  (K.extend Pjoint).map (fun ((x, s), (_, e), z) => (x s, (e, s), z))

private theorem routedAug_prob (P_XY : FinDist ((ι → α) × β)) (P_SE : FinDist (ι × ε))
    (K : Kernel (β × ε) γ) (a : α) (e : ε) (s : ι) (z : γ) :
    (routedAug P_XY P_SE K).prob (a, (e, s), z) =
      P_SE.prob (s, e) *
        open scoped Classical in
        ∑ x : ι → α, ∑ y : β, if x s = a then P_XY.prob (x, y) * K.trans (y, e) z else 0 := by
  classical
  simp only [routedAug, FinDist.map, Kernel.extend, FinDist.equivMap, FinDist.prod,
    Fintype.sum_prod_type, Prod.mk.injEq]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun x _ => ?_
  trans ∑ s' : ι, if s' = s then
      (∑ y : β, ∑ e' : ε, if e' = e then
        (∑ z' : γ, if z' = z then
          (if x s' = a then P_XY.prob (x, y) * P_SE.prob (s', e') * K.trans (y, e') z' else 0)
        else 0)
      else 0)
    else 0
  · refine Finset.sum_congr rfl fun s' _ => ?_
    by_cases hs : s' = s
    · subst hs
      simp only [↓reduceIte]
      refine Finset.sum_congr rfl fun y _ => ?_
      refine Finset.sum_congr rfl fun e' _ => ?_
      by_cases he : e' = e
      · subst he
        simp only [↓reduceIte]
        refine Finset.sum_congr rfl fun z' _ => ?_
        by_cases hz : z' = z <;> by_cases hx : x s' = a <;> simp [hz, hx]
      · simp only [he, ↓reduceIte]
        simp
    · simp only [hs, ↓reduceIte]
      simp
  · simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte, Finset.mul_sum]
    refine Finset.sum_congr rfl fun y _ => ?_
    by_cases hx : x s = a
    · simp [hx]; ring
    · simp [hx]

private theorem routedTriple_prob_eq_sum_routedAug
    (P_XY : FinDist ((ι → α) × β)) (P_SE : FinDist (ι × ε))
    (K : Kernel (β × ε) γ) (a : α) (s : ι) (z : γ) :
    (routedTriple P_XY P_SE K).prob (a, s, z) =
      ∑ e : ε, (routedAug P_XY P_SE K).prob (a, (e, s), z) := by
  classical
  have hmap : routedTriple P_XY P_SE K =
      (routedAug P_XY P_SE K).map (fun (a, (_, s), z) => (a, s, z)) := by
    unfold routedTriple routedAug
    rw [map_comp]
    rfl
  rw [hmap]
  simp only [FinDist.map, Fintype.sum_prod_type, Prod.mk.injEq]
  trans ∑ a' : α, if a' = a then
      (∑ e : ε, ∑ s' : ι, if s' = s then
        (∑ z' : γ, if z' = z then (routedAug P_XY P_SE K).prob (a', (e, s'), z') else 0)
      else 0)
    else 0
  · refine Finset.sum_congr rfl fun a' _ => ?_
    by_cases ha : a' = a
    · subst ha
      simp only [↓reduceIte]
      refine Finset.sum_congr rfl fun e _ => ?_
      refine Finset.sum_congr rfl fun s' _ => ?_
      by_cases hs : s' = s
      · subst hs
        simp only [↓reduceIte]
        refine Finset.sum_congr rfl fun z' _ => ?_
        by_cases hz : z' = z <;> simp [hz]
      · simp only [hs, ↓reduceIte]
        simp
    · simp only [ha, ↓reduceIte]
      simp
  · simp

private theorem routedAug_margXY_prob (P_XY : FinDist ((ι → α) × β)) (P_SE : FinDist (ι × ε))
    (K : Kernel (β × ε) γ) (a : α) (e : ε) (s : ι) :
    (routedAug P_XY P_SE K).margXY.prob (a, (e, s)) =
      P_SE.prob (s, e) * (P_XY.fst.map (fun f => f s)).prob a := by
  classical
  change ∑ z : γ, (routedAug P_XY P_SE K).prob (a, (e, s), z) = _
  simp_rw [routedAug_prob, ← Finset.mul_sum]
  congr 1
  rw [Finset.sum_comm]
  simp only [FinDist.map, FinDist.fst]
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [Finset.sum_comm]
  by_cases hx : x s = a
  · simp only [hx, ↓reduceIte]
    refine Finset.sum_congr rfl fun y _ => ?_
    rw [← Finset.mul_sum, K.sum_eq_one (y, e), mul_one]
  · simp [hx]

private theorem routedTriple_margXY_prob (P_XY : FinDist ((ι → α) × β)) (P_SE : FinDist (ι × ε))
    (K : Kernel (β × ε) γ) (a : α) (s : ι) :
    (routedTriple P_XY P_SE K).margXY.prob (a, s) =
      P_SE.fst.prob s * (P_XY.fst.map (fun f => f s)).prob a := by
  change ∑ z : γ, (routedTriple P_XY P_SE K).prob (a, s, z) = _
  simp_rw [routedTriple_prob_eq_sum_routedAug]
  rw [Finset.sum_comm]
  have hinner : ∀ e : ε, ∑ z : γ, (routedAug P_XY P_SE K).prob (a, (e, s), z) =
      P_SE.prob (s, e) * (P_XY.fst.map (fun f => f s)).prob a :=
    fun e => routedAug_margXY_prob P_XY P_SE K a e s
  simp_rw [hinner, ← Finset.sum_mul]
  rfl

/-- **Master Theorem — Multiplicative Routing Lever (`routing_capacity_conservation`):**
    Under `(X, Y) ⊥ (S, E)` (so `E` carries zero empirical bits about the answers
    `X` themselves) and pre-bottleneck kernel `K : Kernel (β × ε) γ`,
    `I(X_S; Z | S) ≤ ln |γ|` and
    `I(X_S; Z | S) ≤ P_guess(S | E) * (ln |γ| + TC(X))`.
    Combined with `pGuess_le_card_mul_bound`, `b = log₂ |ε|` pre-bottleneck
    routing bits multiply effective bottleneck capacity by up to `2^b`. -/
theorem routing_capacity_conservation [Nonempty ι]
    (P_XY : FinDist ((ι → α) × β)) (P_SE : FinDist (ι × ε))
    (K : Kernel (β × ε) γ) :
    I_cond (routedTriple P_XY P_SE K) ≤ Real.log (Fintype.card γ : ℝ) ∧
      I_cond (routedTriple P_XY P_SE K) ≤
        pGuess P_SE * (Real.log (Fintype.card γ : ℝ) + TC P_XY.fst) := by
  refine ⟨(I_cond_le_H_margZ _).trans (H_le_log_card _), ?_⟩
  let Q := routedTriple P_XY P_SE K
  let R := routedAug P_XY P_SE K
  -- Step 1: Show I_cond Q ≤ I_cond R via chain rule and (X_S, S, E) Markov.
  let eRT : α × (ε × ι) × γ ≃ α × ι × (ε × γ) :=
    { toFun := fun (a, (e, s), z) => (a, s, (e, z))
      invFun := fun (a, s, (e, z)) => (a, (e, s), z)
      left_inv := fun (_, (_, _), _) => rfl
      right_inv := fun (_, _, (_, _)) => rfl }
  let eRU : α × (ε × ι) × γ ≃ α × (ι × γ) × ε :=
    { toFun := fun (a, (e, s), z) => (a, (s, z), e)
      invFun := fun (a, (s, z), e) => (a, (e, s), z)
      left_inv := fun (_, (_, _), _) => rfl
      right_inv := fun (_, (_, _), _) => rfl }
  let T : FinDist (α × ι × (ε × γ)) := R.equivMap eRT
  let U : FinDist (α × (ι × γ) × ε) := R.equivMap eRU
  let T_E : FinDist (α × ι × ε) :=
    R.margXY.equivMap (Equiv.prodCongr (Equiv.refl α) (Equiv.prodComm ε ι))
  have hU_margXY : U.margXY = Q := by
    ext ⟨a, s, z⟩
    exact (routedTriple_prob_eq_sum_routedAug P_XY P_SE K a s z).symm
  have hT_margXY : T.margXY = Q.margXY := by
    ext ⟨a, s⟩
    change ∑ p : ε × γ, R.prob (a, (p.1, s), p.2) = ∑ z : γ, Q.prob (a, s, z)
    rw [Fintype.sum_prod_type, Finset.sum_comm]
    refine Finset.sum_congr rfl fun z _ => ?_
    exact (routedTriple_prob_eq_sum_routedAug P_XY P_SE K a s z).symm
  have hT_margY : T.margY = Q.margY := by
    rw [← T.margXY_snd, ← Q.margXY_snd, hT_margXY]
  have hTE_margXY : T_E.margXY = Q.margXY := by
    ext ⟨a, s⟩
    change ∑ e : ε, (routedAug P_XY P_SE K).margXY.prob (a, (e, s)) = Q.margXY.prob (a, s)
    simp_rw [routedAug_margXY_prob, ← Finset.sum_mul]
    exact (routedTriple_margXY_prob P_XY P_SE K a s).symm
  have hTE_margY : T_E.margY = Q.margY := by
    rw [← T_E.margXY_snd, ← Q.margXY_snd, hTE_margXY]
  have hTE_margYZ : H T_E.margYZ = H R.margY := by
    have hEq : T_E.margYZ = R.margY.equivMap (Equiv.prodComm ε ι) := by
      ext ⟨s, e⟩
      change ∑ a : α, R.margXY.prob (a, (e, s)) = R.margY.prob (e, s)
      rw [← R.margXY_snd]
      rfl
    rw [hEq, H_equivMap]
  have hTE_H : H T_E = H R.margXY := H_equivMap _ R.margXY
  have hR_margYZ : H R.margYZ = H T.margYZ := by
    let eYZ : (ε × ι) × γ ≃ ι × (ε × γ) :=
      { toFun := fun ((e, s), z) => (s, (e, z))
        invFun := fun (s, (e, z)) => ((e, s), z)
        left_inv := fun ((_, _), _) => rfl
        right_inv := fun (_, (_, _)) => rfl }
    have hEq : T.margYZ = R.margYZ.equivMap eYZ := by
      ext ⟨s, e, z⟩; rfl
    rw [hEq, H_equivMap]
  have hU_margYZ : H U.margYZ = H T.margYZ := by
    let eYZ : (ι × γ) × ε ≃ ι × (ε × γ) :=
      { toFun := fun ((s, z), e) => (s, (e, z))
        invFun := fun (s, (e, z)) => ((s, z), e)
        left_inv := fun ((_, _), _) => rfl
        right_inv := fun (_, (_, _)) => rfl }
    have hEq : T.margYZ = U.margYZ.equivMap eYZ := by
      ext ⟨s, e, z⟩; rfl
    rw [hEq, H_equivMap]
  have hU_margY : U.margY = Q.margYZ := by
    rw [← U.margXY_snd, hU_margXY]
  have hT_H : H T = H R := H_equivMap eRT R
  have hU_H : H U = H R := H_equivMap eRU R
  have hTE_markov : T_E.IsMarkov := by
    intro a s e
    have hprob : T_E.prob (a, s, e) = P_SE.prob (s, e) * (P_XY.fst.map (fun f => f s)).prob a :=
      routedAug_margXY_prob P_XY P_SE K a e s
    have hXY : T_E.margXY.prob (a, s) = P_SE.fst.prob s * (P_XY.fst.map (fun f => f s)).prob a := by
      rw [hTE_margXY]
      exact routedTriple_margXY_prob P_XY P_SE K a s
    have hYZ : T_E.margYZ.prob (s, e) = P_SE.prob (s, e) := by
      change ∑ a' : α, T_E.prob (a', s, e) = P_SE.prob (s, e)
      have hterm : ∀ a' : α, T_E.prob (a', s, e) =
          P_SE.prob (s, e) * (P_XY.fst.map (fun f => f s)).prob a' :=
        fun a' => routedAug_margXY_prob P_XY P_SE K a' e s
      simp_rw [hterm, ← Finset.mul_sum, (P_XY.fst.map (fun f => f s)).sum_eq_one, mul_one]
    have hY : T_E.margY.prob s = P_SE.fst.prob s := by
      change ∑ e' : ε, T_E.margYZ.prob (s, e') = ∑ e' : ε, P_SE.prob (s, e')
      refine Finset.sum_congr rfl fun e' _ => ?_
      change ∑ a' : α, T_E.prob (a', s, e') = P_SE.prob (s, e')
      have hterm : ∀ a' : α, T_E.prob (a', s, e') =
          P_SE.prob (s, e') * (P_XY.fst.map (fun f => f s)).prob a' :=
        fun a' => routedAug_margXY_prob P_XY P_SE K a' e' s
      simp_rw [hterm, ← Finset.mul_sum, (P_XY.fst.map (fun f => f s)).sum_eq_one, mul_one]
    rw [hprob, hXY, hYZ, hY]
    ring
  have hTE_zero : I_cond T_E = 0 := I_cond_eq_zero_of_isMarkov hTE_markov
  have hQ_le_R : I_cond Q ≤ I_cond R := by
    have h1 : I_cond Q + I_cond U = I_cond T := by
      unfold I_cond
      rw [hT_margXY, hT_margY, hU_margXY, hU_margY, hU_margYZ, hT_H, hU_H]
      ring
    have h2 : I_cond T_E + I_cond R = I_cond T := by
      unfold I_cond
      rw [hT_margXY, hT_margY, hTE_margXY, hTE_margY, hTE_margYZ, hTE_H, hR_margYZ, hT_H]
      ring
    linarith [I_cond_nonneg U]
  -- Step 2: Fiber-by-fiber decomposition of I_cond R over e : ε.
  let K_e : ε → Kernel β γ := fun e =>
    { trans := fun y z => K.trans (y, e) z
      nonneg := fun y z => K.nonneg (y, e) z
      sum_eq_one := fun y => K.sum_eq_one (y, e) }
  let P_XZ_e : ε → FinDist ((ι → α) × γ) := fun e => ((K_e e).extend P_XY).margXZ
  have hPXZ_fst : ∀ e : ε, (P_XZ_e e).fst = P_XY.fst := by
    intro e
    change ((K_e e).extend P_XY).margXZ.fst = P_XY.fst
    rw [FinDist.margXZ_fst, ← FinDist.margXY_fst, Kernel.extend_margXY]
  have hR_fiber : ∀ (a : α) (e : ε) (s : ι) (z : γ) (he : 0 < P_SE.snd.prob e),
      R.prob (a, (e, s), z) =
        P_SE.snd.prob e * (ctrTriple (P_XZ_e e) (P_SE.condFst e he)).prob (a, s, z) := by
    intro a e s z he
    classical
    rw [ctrTriple_prob, ← mul_assoc]
    have hps : P_SE.snd.prob e * (P_SE.condFst e he).prob s = P_SE.prob (s, e) :=
      mul_div_cancel₀ _ he.ne'
    rw [hps, routedAug_prob]
    congr 1
    simp only [FinDist.map, P_XZ_e, FinDist.margXZ, Kernel.extend, K_e,
      Fintype.sum_prod_type, Prod.mk.injEq]
    refine Finset.sum_congr rfl fun x _ => ?_
    trans ∑ z' : γ, if z' = z then (if x s = a then ∑ y : β, P_XY.prob (x, y) * K.trans (y, e) z' else 0) else 0
    · by_cases hx : x s = a
      · simp [hx]
      · simp [hx]
    · refine Finset.sum_congr rfl fun z' _ => ?_
      by_cases hx : x s = a <;> by_cases hz : z' = z <;> simp [hx, hz]
  have hR_zero : ∀ (a : α) (e : ε) (s : ι) (z : γ), P_SE.snd.prob e = 0 →
      R.prob (a, (e, s), z) = 0 := by
    intro a e s z he0
    have hse0 : P_SE.prob (s, e) = 0 := by
      have hle : P_SE.prob (s, e) ≤ P_SE.snd.prob e :=
        Finset.single_le_sum (fun s' _ => P_SE.nonneg (s', e)) (Finset.mem_univ s)
      linarith [P_SE.nonneg (s, e)]
    rw [routedAug_prob, hse0, zero_mul]
  classical
  have hIR_decomp : I_cond R =
      ∑ e : ε, if he : 0 < P_SE.snd.prob e then
        P_SE.snd.prob e * I_cond (ctrTriple (P_XZ_e e) (P_SE.condFst e he))
      else 0 := by
    have hmarg : H_cond R.margXY =
        ∑ e : ε, if he : 0 < P_SE.snd.prob e then
          P_SE.snd.prob e * H_cond (ctrTriple (P_XZ_e e) (P_SE.condFst e he)).margXY
        else 0 := by
      refine H_cond_fiber_sum R.margXY P_SE.snd
        (fun e he => (ctrTriple (P_XZ_e e) (P_SE.condFst e he)).margXY)
        (fun a e s he => ?_) (fun a e s he0 => ?_)
      · change ∑ z : γ, R.prob (a, (e, s), z) =
          P_SE.snd.prob e * ∑ z : γ, (ctrTriple (P_XZ_e e) (P_SE.condFst e he)).prob (a, s, z)
        simp_rw [hR_fiber a e s _ he, ← Finset.mul_sum]
      · exact Finset.sum_eq_zero fun z _ => hR_zero a e s z he0
    have hjoint : H_cond R =
        ∑ e : ε, if he : 0 < P_SE.snd.prob e then
          P_SE.snd.prob e * H_cond (ctrTriple (P_XZ_e e) (P_SE.condFst e he))
        else 0 := by
      let R' : FinDist (α × (ε × (ι × γ))) :=
        R.equivMap (Equiv.prodCongr (Equiv.refl α) (Equiv.prodAssoc ε ι γ))
      rw [← H_cond_equivMap_snd (Equiv.prodAssoc ε ι γ) R]
      refine H_cond_fiber_sum R' P_SE.snd
        (fun e he => ctrTriple (P_XZ_e e) (P_SE.condFst e he))
        (fun a e p he => hR_fiber a e p.1 p.2 he)
        (fun a e p he0 => hR_zero a e p.1 p.2 he0)
    rw [I_cond_eq_H_cond_sub_H_cond, hmarg, hjoint, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun e _ => ?_
    by_cases he : 0 < P_SE.snd.prob e
    · simp only [dif_pos he, I_cond_eq_H_cond_sub_H_cond, mul_sub]
    · simp [he]
  -- Step 3: Apply ctr_capacity_ceiling fiber-by-fiber and sum over e : ε.
  have hC_nonneg : 0 ≤ Real.log (Fintype.card γ : ℝ) + TC P_XY.fst := by
    haveI : Nonempty γ := Q.margZ.nonempty
    have h1 : (1 : ℝ) ≤ (Fintype.card γ : ℝ) := by exact_mod_cast Fintype.card_pos (α := γ)
    exact add_nonneg (Real.log_nonneg h1) (TC_nonneg P_XY.fst)
  have hR_le : I_cond R ≤ pGuess P_SE * (Real.log (Fintype.card γ : ℝ) + TC P_XY.fst) := by
    rw [hIR_decomp, pGuess, Finset.sum_mul]
    refine Finset.sum_le_sum fun e _ => ?_
    by_cases he : 0 < P_SE.snd.prob e
    · rw [dif_pos he]
      set M_e : ℝ := Finset.univ.sup' Finset.univ_nonempty (fun i : ι => (P_SE.condFst e he).prob i)
      have hceil := ctr_capacity_ceiling (P_XZ_e e) (P_SE.condFst e he) M_e
        (fun i => Finset.le_sup' (fun j : ι => (P_SE.condFst e he).prob j) (Finset.mem_univ i))
      have hMe_mul : P_SE.snd.prob e * M_e ≤
          Finset.univ.sup' Finset.univ_nonempty (fun i : ι => P_SE.prob (i, e)) := by
        rw [mul_comm, ← le_div_iff₀ he]
        refine Finset.sup'_le _ _ fun i _ => ?_
        exact div_le_div_of_nonneg_right
          (Finset.le_sup' (fun j : ι => P_SE.prob (j, e)) (Finset.mem_univ i)) he.le
      calc
        P_SE.snd.prob e * I_cond (ctrTriple (P_XZ_e e) (P_SE.condFst e he))
          ≤ P_SE.snd.prob e * (M_e * (Real.log (Fintype.card γ : ℝ) + TC (P_XZ_e e).fst)) :=
            mul_le_mul_of_nonneg_left (hceil.1.trans hceil.2) he.le
        _ = (P_SE.snd.prob e * M_e) * (Real.log (Fintype.card γ : ℝ) + TC P_XY.fst) := by
            rw [hPXZ_fst e, mul_assoc]
        _ ≤ Finset.univ.sup' Finset.univ_nonempty (fun i : ι => P_SE.prob (i, e)) *
              (Real.log (Fintype.card γ : ℝ) + TC P_XY.fst) :=
            mul_le_mul_of_nonneg_right hMe_mul hC_nonneg
    · rw [dif_neg he]
      obtain ⟨i₀⟩ := ‹Nonempty ι›
      exact mul_nonneg
        (le_trans (P_SE.nonneg (i₀, e))
          (Finset.le_sup' (fun i : ι => P_SE.prob (i, e)) (Finset.mem_univ i₀)))
        hC_nonneg
  exact le_trans hQ_le_R hR_le

/-- **Compress-Then-Route expected log-loss floor:** any downstream predictor
    `q(x_s | s, z)` covering support of `(X_S, (S, Z))` suffers expected log-loss
    at least `H(X_S | S) - M * (ln |γ| + TC(X))`. -/
theorem ctr_log_loss_floor (P_XZ : FinDist ((ι → α) × γ)) (P_S : FinDist ι)
    (M : ℝ) (hM : ∀ i : ι, P_S.prob i ≤ M)
    (q : Kernel (ι × γ) α) (hcov : CoversSupport (ctrTriple P_XZ P_S) q) :
    H_cond (ctrTriple P_XZ P_S).margXY -
        M * (Real.log (Fintype.card γ : ℝ) + TC P_XZ.fst) ≤
      expectedLogLoss (ctrTriple P_XZ P_S) q := by
  have h1 := expectedLogLoss_ge_H_cond (ctrTriple P_XZ P_S) q hcov
  have h2 := I_cond_eq_H_cond_sub_H_cond (ctrTriple P_XZ P_S)
  have h3 := ctr_capacity_ceiling P_XZ P_S M hM
  linarith [h1, h2, h3.1, h3.2]

/-- **Compress-Then-Route Fano error floor:** whenever
    `M * (ln |γ| + TC(X)) < H(X_S | S)`, every downstream closed decoder
    `D : Kernel (ι × γ) α` suffers strictly positive error probability `0 < Pe`. -/
theorem ctr_fano_floor (P_XZ : FinDist ((ι → α) × γ)) (P_S : FinDist ι)
    (M : ℝ) (hM : ∀ i : ι, P_S.prob i ≤ M)
    (hover : M * (Real.log (Fintype.card γ : ℝ) + TC P_XZ.fst) <
      H_cond (ctrTriple P_XZ P_S).margXY)
    (D : Kernel (ι × γ) α) :
    0 < Pe (D.extend (ctrTriple P_XZ P_S)).margXZ := by
  have hceil := ctr_capacity_ceiling P_XZ P_S M hM
  have hI := I_cond_eq_H_cond_sub_H_cond (ctrTriple P_XZ P_S)
  have hpos : 0 < H_cond (ctrTriple P_XZ P_S) := by linarith [hceil.1, hceil.2]
  refine fano_ungrounded_error_pos (D.extend (ctrTriple P_XZ P_S)) (D.extend_isMarkov _) ?_
  rw [D.extend_margXY]
  exact hpos

private theorem routedTriple_det_prob
    (P_X : FinDist (ι → α)) (P_S : FinDist ι) (r : ι → ε) (f : (ι → α) × ε → γ)
    (a : α) (s : ι) (z : γ) :
    (routedTriple (P_X.map (fun x => (x, x))) (P_S.map (fun s => (s, r s)))
      (Kernel.deterministic f)).prob (a, s, z) =
      P_S.prob s * (P_X.map (fun x => (x s, f (x, r s)))).prob (a, z) := by
  classical
  have hXY : ∀ x y : ι → α,
      (P_X.map (fun x => (x, x))).prob (x, y) = if x = y then P_X.prob x else 0 := by
    intro x y
    simp only [FinDist.map, Prod.mk.injEq]
    trans ∑ x' : ι → α, if x' = x then (if x' = y then P_X.prob x' else 0) else 0
    · refine Finset.sum_congr rfl fun x' _ => ?_
      by_cases h1 : x' = x <;> by_cases h2 : x' = y <;> simp [h1, h2]
    · simp
  have hSE : ∀ (s' : ι) (e : ε),
      (P_S.map (fun s => (s, r s))).prob (s', e) = if r s' = e then P_S.prob s' else 0 := by
    intro s' e
    simp only [FinDist.map, Prod.mk.injEq]
    trans ∑ s'' : ι, if s'' = s' then (if r s'' = e then P_S.prob s'' else 0) else 0
    · refine Finset.sum_congr rfl fun s'' _ => ?_
      by_cases h1 : s'' = s' <;> by_cases h2 : r s'' = e <;> simp [h1, h2]
    · simp
  rw [routedTriple_prob_eq_sum_routedAug]
  simp_rw [routedAug_prob, hSE, hXY, Kernel.deterministic]
  trans ∑ e : ε, if e = r s then
      (P_S.prob s * ∑ x : ι → α, ∑ y : ι → α,
        if x s = a then (if x = y then P_X.prob x else 0) * (if f (y, e) = z then 1 else 0) else 0)
    else 0
  · refine Finset.sum_congr rfl fun e _ => ?_
    by_cases he : e = r s
    · subst he; simp
    · simp [he, Ne.symm he]
  · simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    congr 1
    simp only [FinDist.map, Prod.mk.injEq]
    refine Finset.sum_congr rfl fun x _ => ?_
    by_cases hx : x s = a
    · simp only [hx, ↓reduceIte, true_and]
      trans ∑ y : ι → α, if y = x then (if f (y, r s) = z then P_X.prob x else 0) else 0
      · refine Finset.sum_congr rfl fun y _ => ?_
        by_cases hy : y = x
        · subst hy; by_cases hf : f (y, r s) = z <;> simp [hf]
        · simp [hy, Ne.symm hy]
      · simp
    · simp [hx]

/-- **Route-Then-Compress achievability:** when the active selector `S` is
    provided upstream of the bottleneck (`E = S`, lossless bulk `Y = X`) and
    `emb : α ↪ γ` (i.e. `|γ| ≥ |α|`, independent of breadth `|ι|`), there exist
    an encoder `K : Kernel ((ι → α) × ι) γ` and a purely `Z`-only decoder
    `D : Kernel γ α` achieving zero conditional entropy `H(X_S | Z) = 0` (and
    hence `H(X_S | S, Z) = 0`), full mutual information `I(X_S; Z | S) = H(X_S | S)`,
    zero expected log-loss, and zero Fano error. -/
theorem rtc_achievability
    (P_X : FinDist (ι → α)) (P_S : FinDist ι) (emb : α ↪ γ) :
    let P_XY : FinDist ((ι → α) × (ι → α)) := P_X.map (fun x => (x, x))
    let P_SE : FinDist (ι × ι) := P_S.map (fun s => (s, s))
    ∃ (K : Kernel ((ι → α) × ι) γ) (D : Kernel γ α),
      H_cond (routedTriple P_XY P_SE K).margXZ = 0 ∧
        H_cond (routedTriple P_XY P_SE K) = 0 ∧
        I_cond (routedTriple P_XY P_SE K) = H_cond (routedTriple P_XY P_SE K).margXY ∧
        CoversSupport (routedTriple P_XY P_SE K).margXZ D ∧
        expectedLogLoss (routedTriple P_XY P_SE K).margXZ D = 0 ∧
        Pe (D.extend (routedTriple P_XY P_SE K).margXZ).margXZ = 0 := by
  classical
  dsimp only
  obtain ⟨x₀⟩ := P_X.nonempty
  obtain ⟨s₀⟩ := P_S.nonempty
  let a₀ : α := x₀ s₀
  let K : Kernel ((ι → α) × ι) γ := Kernel.deterministic (fun (x, s) => emb (x s))
  let dec : γ → α := fun z => if h : ∃ a : α, emb a = z then h.choose else a₀
  let D : Kernel γ α := Kernel.deterministic dec
  have hdec : ∀ a : α, dec (emb a) = a := fun a => by
    have h : ∃ a' : α, emb a' = emb a := ⟨a, rfl⟩
    simp only [dec, dif_pos h]
    exact emb.injective h.choose_spec
  let Q := routedTriple (P_X.map (fun x => (x, x))) (P_S.map (fun s => (s, s))) K
  have hsupp : ∀ a s z, z ≠ emb a → Q.prob (a, s, z) = 0 := by
    intro a s z hne
    have hprob := routedTriple_det_prob P_X P_S (fun s => s) (fun p => emb (p.1 p.2)) a s z
    change Q.prob (a, s, z) = P_S.prob s * (P_X.map (fun x => (x s, emb (x s)))).prob (a, z) at hprob
    rw [hprob]
    suffices h0 : (P_X.map (fun x => (x s, emb (x s)))).prob (a, z) = 0 by rw [h0, mul_zero]
    simp only [FinDist.map, Prod.mk.injEq]
    refine Finset.sum_eq_zero fun x _ => ?_
    refine if_neg fun ⟨h1, h2⟩ => hne ?_
    rw [← h1, ← h2]
  have hsuppXZ : ∀ a z, z ≠ emb a → Q.margXZ.prob (a, z) = 0 := fun a z hne =>
    Finset.sum_eq_zero fun s _ => hsupp a s z hne
  have hHXZ : H_cond Q.margXZ = 0 := by
    rw [H_cond_eq_zero_iff]
    intro z _
    refine ⟨dec z, fun a hpa => ?_⟩
    have hz : z = emb a := by
      by_contra hne
      exact hpa.ne' (hsuppXZ a z hne)
    rw [hz, hdec a]
  have hH : H_cond Q = 0 := by
    rw [H_cond_eq_zero_iff]
    intro ⟨s, z⟩ _
    refine ⟨dec z, fun a hpa => ?_⟩
    have hz : z = emb a := by
      by_contra hne
      exact hpa.ne' (hsupp a s z hne)
    rw [hz, hdec a]
  have hI : I_cond Q = H_cond Q.margXY := by
    rw [I_cond_eq_H_cond_sub_H_cond, hH, sub_zero]
  have hcov : CoversSupport Q.margXZ D := by
    intro a z hD
    refine hsuppXZ a z fun hz => ?_
    simp only [D, Kernel.deterministic, hz, hdec a, ↓reduceIte] at hD
    norm_num at hD
  have hloss : expectedLogLoss Q.margXZ D = 0 := by
    unfold expectedLogLoss
    rw [neg_eq_zero]
    refine Finset.sum_eq_zero fun a _ => Finset.sum_eq_zero fun z _ => ?_
    by_cases hz : z = emb a
    · simp [D, Kernel.deterministic, hz, hdec a]
    · simp [hsuppXZ a z hz]
  have hPe : Pe (D.extend Q.margXZ).margXZ = 0 := by
    unfold Pe
    refine Finset.sum_eq_zero fun ⟨a, a'⟩ _ => ?_
    by_cases haa' : a ≠ a'
    · rw [if_pos haa']
      change ∑ z : γ, Q.margXZ.prob (a, z) * D.trans z a' = 0
      refine Finset.sum_eq_zero fun z _ => ?_
      by_cases hz : z = emb a
      · simp [D, Kernel.deterministic, hz, hdec a, haa']
      · simp [hsuppXZ a z hz]
    · exact if_neg haa'
  exact ⟨K, D, hHXZ, hH, hI, hcov, hloss, hPe⟩

private theorem H_uniformOn_univ [Nonempty α] :
    H (FinDist.uniformOn (Finset.univ : Finset α) Finset.univ_nonempty) =
      Real.log (Fintype.card α : ℝ) := by
  unfold H FinDist.uniformOn
  simp only [Finset.mem_univ, ↓reduceIte, Finset.card_univ, Real.log_inv, mul_neg,
    Finset.sum_neg_distrib, neg_neg, Finset.sum_const, nsmul_eq_mul]
  rw [← mul_assoc, mul_inv_cancel₀ (Nat.cast_ne_zero.mpr Fintype.card_pos.ne'), one_mul]

private theorem uniform_pi_coord [Nonempty α] (i : ι) :
    (FinDist.uniformOn (Finset.univ : Finset (ι → α)) Finset.univ_nonempty).map (fun f => f i) =
      FinDist.uniformOn (Finset.univ : Finset α) Finset.univ_nonempty := by
  classical
  let Q := (FinDist.uniformOn (Finset.univ : Finset (ι → α)) Finset.univ_nonempty).map (fun f => f i)
  have hconst : ∀ a b : α, Q.prob a = Q.prob b := by
    intro a b
    let e : (ι → α) ≃ (ι → α) := Equiv.piCongrRight (fun _ => Equiv.swap a b)
    simp only [Q, FinDist.map, FinDist.uniformOn, Finset.mem_univ, ↓reduceIte]
    refine Fintype.sum_equiv e _ _ fun f => ?_
    have hiff : f i = a ↔ e f i = b := by
      simp only [e, Equiv.piCongrRight_apply, Pi.map_apply]
      constructor
      · intro h; rw [h, Equiv.swap_apply_left]
      · intro h
        have := congrArg (Equiv.swap a b) h
        simpa using this
    by_cases h : f i = a
    · rw [if_pos h, if_pos (hiff.mp h)]
    · rw [if_neg h, if_neg (fun hb => h (hiff.mpr hb))]
  ext a
  have hsum : (Fintype.card α : ℝ) * Q.prob a = 1 := by
    calc
      (Fintype.card α : ℝ) * Q.prob a = ∑ _b : α, Q.prob a := by
        rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      _ = ∑ b : α, Q.prob b := Finset.sum_congr rfl fun b _ => hconst a b
      _ = 1 := Q.sum_eq_one
  have hQa : Q.prob a = (Fintype.card α : ℝ)⁻¹ := eq_inv_of_mul_eq_one_right hsum
  change Q.prob a = (FinDist.uniformOn (Finset.univ : Finset α) Finset.univ_nonempty).prob a
  rw [hQa]
  simp [FinDist.uniformOn]

private theorem uniform_pi_coord_indep_vec {σ : Type*} [Fintype σ] [DecidableEq σ] [Nonempty α]
    (i₀ : ι) (idx : σ → ι) (hdisj : ∀ t : σ, idx t ≠ i₀) :
    (FinDist.uniformOn (Finset.univ : Finset (ι → α)) Finset.univ_nonempty).map
        (fun f => (f i₀, fun t : σ => f (idx t))) =
      ((FinDist.uniformOn (Finset.univ : Finset (ι → α)) Finset.univ_nonempty).map
        (fun f => (f i₀, fun t : σ => f (idx t)))).fst.prod
      ((FinDist.uniformOn (Finset.univ : Finset (ι → α)) Finset.univ_nonempty).map
        (fun f => (f i₀, fun t : σ => f (idx t)))).snd := by
  classical
  set Q := (FinDist.uniformOn (Finset.univ : Finset (ι → α)) Finset.univ_nonempty).map
    (fun f => (f i₀, fun t : σ => f (idx t)))
  have hswap : ∀ (a₁ a₂ : α) (v : σ → α), Q.prob (a₁, v) = Q.prob (a₂, v) := by
    intro a₁ a₂ v
    let e : (ι → α) ≃ (ι → α) :=
      Equiv.piCongrRight (fun k => if k = i₀ then Equiv.swap a₁ a₂ else Equiv.refl α)
    simp only [Q, FinDist.map, FinDist.uniformOn, Finset.mem_univ, ↓reduceIte, Prod.mk.injEq]
    refine Fintype.sum_equiv e _ _ fun f => ?_
    have h1 : f i₀ = a₁ ↔ e f i₀ = a₂ := by
      simp only [e, Equiv.piCongrRight_apply, Pi.map_apply, ↓reduceIte]
      constructor
      · intro h; rw [h, Equiv.swap_apply_left]
      · intro h
        have := congrArg (Equiv.swap a₁ a₂) h
        simpa using this
    have h2 : (fun t : σ => e f (idx t)) = (fun t : σ => f (idx t)) := by
      funext t
      simp only [e, Equiv.piCongrRight_apply, Pi.map_apply, if_neg (hdisj t), Equiv.refl_apply]
    rw [h2]
    by_cases hc : f i₀ = a₁ ∧ (fun t : σ => f (idx t)) = v
    · rw [if_pos hc, if_pos ⟨h1.mp hc.1, hc.2⟩]
    · rw [if_neg hc, if_neg (fun h' => hc ⟨h1.mpr h'.1, h'.2⟩)]
  have hcard_ne : (Fintype.card α : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_pos.ne'
  have hrow : ∀ (a : α) (v : σ → α), Q.prob (a, v) = (Fintype.card α : ℝ)⁻¹ * Q.snd.prob v := by
    intro a v
    have hsum : (Fintype.card α : ℝ) * Q.prob (a, v) = Q.snd.prob v := by
      calc
        (Fintype.card α : ℝ) * Q.prob (a, v) = ∑ _a' : α, Q.prob (a, v) := by
          rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
        _ = ∑ a' : α, Q.prob (a', v) := Finset.sum_congr rfl fun a' _ => hswap a a' v
        _ = Q.snd.prob v := rfl
    rw [← hsum, inv_mul_cancel_left₀ hcard_ne]
  ext ⟨a, v⟩
  change Q.prob (a, v) = Q.fst.prob a * Q.snd.prob v
  have hfst : Q.fst.prob a = (Fintype.card α : ℝ)⁻¹ := by
    change ∑ v' : σ → α, Q.prob (a, v') = (Fintype.card α : ℝ)⁻¹
    simp_rw [hrow a, ← Finset.mul_sum, Q.snd.sum_eq_one, mul_one]
  rw [hrow a v, hfst]

private theorem TC_uniform_pi [Nonempty α] :
    TC (FinDist.uniformOn (Finset.univ : Finset (ι → α)) Finset.univ_nonempty) = 0 := by
  rw [TC_eq_zero_iff]
  ext x
  dsimp only [prodMarginals]
  simp_rw [uniform_pi_coord]
  simp only [FinDist.uniformOn, Finset.mem_univ, ↓reduceIte,
    Finset.card_univ, Finset.prod_const, Fintype.card_fun, Nat.cast_pow, inv_pow]

private theorem H_cond_factor_eq_zero {τ : Type*} [Fintype τ]
    (P : FinDist τ) (f : τ → α) (g : τ → γ) (h : γ → α) (hfg : ∀ t, h (g t) = f t) :
    H_cond (P.map (fun t => (f t, g t))) = 0 := by
  classical
  rw [H_cond_eq_zero_iff]
  intro z _
  refine ⟨h z, fun a hpa => ?_⟩
  by_contra hne
  have h0 : (P.map (fun t => (f t, g t))).prob (a, z) = 0 := by
    simp only [FinDist.map, Prod.mk.injEq]
    exact Finset.sum_eq_zero fun t _ => if_neg fun ⟨h1, h2⟩ => hne (by rw [← h2, hfg, h1])
  exact hpa.ne' h0

private theorem I_diag (P : FinDist α) :
    I (P.map (fun a => (a, a))) = H P := by
  rw [I_eq_H_sub_H_cond, map_pair_fst, map_id,
    H_cond_factor_eq_zero P (fun a => a) (fun a => a) (fun a => a) (fun _ => rfl), sub_zero]

/-- **Multi-slot bucket-routing tightness (exact sharpness of the `2^b` ramp and
    saturation knee):** for `m * r` uniform independent `α`-valued targets
    (`ι = Fin m × Fin r`, target entropy `h = ln |α|`), a router `E : Fin m`
    revealing only the bucket of `S`, and a `c`-slot bottleneck `γ = Fin c → α`
    (`C = ln |γ| = c * h`), there exists an encoder achieving exact equality
    `I(X_S; Z | S) = min (ln |α|, (|ε| / |ι|) * ln |γ|)`—matching both the
    multiplicative lever `(|ε| / |ι|) * C` for `c ≤ r` (`h ≤ C`, including
    `c ≥ 4`) and exact lossless saturation `ln |α|` for `c ≥ r`. -/
theorem bucket_routing_tightness {m r c : ℕ} (hm : 0 < m) (hr : 0 < r) (hc : 0 < c)
    [Nonempty α] :
    letI : NeZero m := ⟨hm.ne'⟩
    letI : NeZero r := ⟨hr.ne'⟩
    letI : NeZero c := ⟨hc.ne'⟩
    let P_X : FinDist ((Fin m × Fin r) → α) :=
      FinDist.uniformOn Finset.univ Finset.univ_nonempty
    let P_XY : FinDist (((Fin m × Fin r) → α) × ((Fin m × Fin r) → α)) :=
      P_X.map (fun x => (x, x))
    let P_S : FinDist (Fin m × Fin r) :=
      FinDist.uniformOn Finset.univ Finset.univ_nonempty
    let P_SE : FinDist ((Fin m × Fin r) × Fin m) :=
      P_S.map (fun s => (s, s.1))
    ∃ K : Kernel (((Fin m × Fin r) → α) × Fin m) (Fin c → α),
      TC P_X = 0 ∧
        pGuess P_SE =
          (Fintype.card (Fin m) : ℝ) / (Fintype.card (Fin m × Fin r) : ℝ) ∧
        Real.log (Fintype.card (Fin c → α) : ℝ) =
          (c : ℝ) * Real.log (Fintype.card α : ℝ) ∧
        I_cond (routedTriple P_XY P_SE K) =
          min (Real.log (Fintype.card α : ℝ))
            (((Fintype.card (Fin m) : ℝ) / (Fintype.card (Fin m × Fin r) : ℝ)) *
              Real.log (Fintype.card (Fin c → α) : ℝ)) := by
  classical
  letI : NeZero m := ⟨hm.ne'⟩
  letI : NeZero r := ⟨hr.ne'⟩
  letI : NeZero c := ⟨hc.ne'⟩
  dsimp only
  set P_X : FinDist ((Fin m × Fin r) → α) :=
    FinDist.uniformOn Finset.univ Finset.univ_nonempty
  set P_XY : FinDist (((Fin m × Fin r) → α) × ((Fin m × Fin r) → α)) :=
    P_X.map (fun x => (x, x))
  set P_S : FinDist (Fin m × Fin r) :=
    FinDist.uniformOn Finset.univ Finset.univ_nonempty
  set P_SE : FinDist ((Fin m × Fin r) × Fin m) :=
    P_S.map (fun s => (s, s.1))
  let j₀ : Fin r := ⟨0, hr⟩
  let enc : (((Fin m × Fin r) → α) × Fin m) → (Fin c → α) :=
    fun (x, b) t => if h : t.1 < r then x (b, ⟨t.1, h⟩) else x (b, j₀)
  let K : Kernel (((Fin m × Fin r) → α) × Fin m) (Fin c → α) :=
    Kernel.deterministic enc
  have hlog_card : Real.log (Fintype.card (Fin c → α) : ℝ) =
      (c : ℝ) * Real.log (Fintype.card α : ℝ) := by
    rw [Fintype.card_fun, Fintype.card_fin, Nat.cast_pow, Real.log_pow]
  refine ⟨K, TC_uniform_pi, ?_, hlog_card, ?_⟩
  · have hSE : ∀ (s : Fin m × Fin r) (e : Fin m),
        P_SE.prob (s, e) = if s.1 = e then (Fintype.card (Fin m × Fin r) : ℝ)⁻¹ else 0 := by
      intro s e
      simp only [P_SE, P_S, FinDist.map, FinDist.uniformOn, Finset.mem_univ, ↓reduceIte,
        Finset.card_univ, Prod.mk.injEq]
      trans ∑ s' : Fin m × Fin r,
          if s' = s then (if s'.1 = e then (Fintype.card (Fin m × Fin r) : ℝ)⁻¹ else 0) else 0
      · refine Finset.sum_congr rfl fun s' _ => ?_
        by_cases h1 : s' = s <;> by_cases h2 : s'.1 = e <;> simp [h1, h2]
      · simp
    have hsup : ∀ e : Fin m,
        Finset.univ.sup' Finset.univ_nonempty (fun s : Fin m × Fin r => P_SE.prob (s, e)) =
          (Fintype.card (Fin m × Fin r) : ℝ)⁻¹ := by
      intro e
      refine le_antisymm ?_ ?_
      · refine Finset.sup'_le _ _ fun s _ => ?_
        rw [hSE]
        split_ifs
        · exact le_rfl
        · exact inv_nonneg.mpr (Nat.cast_nonneg _)
      · have hle := Finset.le_sup' (fun s : Fin m × Fin r => P_SE.prob (s, e))
          (Finset.mem_univ (e, j₀))
        simpa [hSE] using hle
    unfold pGuess
    trans ∑ _e : Fin m, (Fintype.card (Fin m × Fin r) : ℝ)⁻¹
    · exact Finset.sum_congr rfl fun e _ => hsup e
    · rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, div_eq_mul_inv]
  · have hmix := I_cond_mixture (routedTriple P_XY P_SE K) P_S
      (fun s => P_X.map (fun x => (x s, enc (x, s.1))))
      (routedTriple_det_prob P_X P_S Prod.fst enc)
    rw [hmix, Fintype.sum_prod_type]
    have hterm : ∀ (b : Fin m) (j : Fin r),
        I (P_X.map (fun x => (x (b, j), enc (x, b)))) =
          if j.1 < c then Real.log (Fintype.card α : ℝ) else 0 := by
      intro b j
      by_cases hj : j.1 < c
      · rw [if_pos hj]
        have hproj : ∀ x : (Fin m × Fin r) → α,
            (enc (x, b)) ⟨j.1, hj⟩ = x (b, j) := fun x => by
          simp only [enc, j.isLt, ↓reduceDIte]
        rw [I_eq_H_sub_H_cond, map_pair_fst,
          H_cond_factor_eq_zero P_X (fun x => x (b, j)) (fun x => enc (x, b))
            (fun v => v ⟨j.1, hj⟩) hproj, sub_zero, uniform_pi_coord, H_uniformOn_univ]
      · rw [if_neg hj]
        have hcr : c < r := lt_of_le_of_lt (not_lt.mp hj) j.isLt
        let idx : Fin c → Fin m × Fin r := fun t => (b, ⟨t.1, lt_trans t.isLt hcr⟩)
        have henc : ∀ x : (Fin m × Fin r) → α,
            enc (x, b) = (fun t : Fin c => x (idx t)) := fun x => by
          funext t
          simp only [enc, idx, lt_trans t.isLt hcr, ↓reduceDIte]
        have hdisj : ∀ t : Fin c, idx t ≠ (b, j) := by
          intro t h
          have hval : t.1 = j.1 := congrArg Fin.val (Prod.mk.inj h).2
          exact hj (hval ▸ t.isLt)
        simp_rw [henc]
        rw [I_eq_zero_iff_eq_prod]
        exact uniform_pi_coord_indep_vec (b, j) idx hdisj
    simp_rw [hterm]
    have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
    have hr_ne : (r : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hr.ne'
    have hlog_nn : 0 ≤ Real.log (Fintype.card α : ℝ) :=
      Real.log_nonneg (by exact_mod_cast Fintype.card_pos (α := α))
    have hcard_filter :
        ((Finset.univ : Finset (Fin r)).filter (fun j : Fin r => j.1 < c)).card = min c r := by
      rw [← Fintype.card_fin (min c r), ← Finset.card_univ]
      symm
      refine Finset.card_bij (fun (t : Fin (min c r)) _ =>
          (⟨t.1, lt_of_lt_of_le t.isLt (Nat.min_le_right c r)⟩ : Fin r)) ?_ ?_ ?_
      · intro t _
        simp [lt_of_lt_of_le t.isLt (Nat.min_le_left c r)]
      · intro t₁ _ t₂ _ h
        exact Fin.ext (congrArg (Fin.val : Fin r → ℕ) h)
      · intro j hj
        simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hj
        exact ⟨⟨j.1, lt_min hj j.isLt⟩, Finset.mem_univ _, Fin.ext rfl⟩
    have hinner : ∀ b : Fin m,
        (∑ j : Fin r, P_S.prob (b, j) *
            (if j.1 < c then Real.log (Fintype.card α : ℝ) else 0)) =
          ((min c r : ℕ) : ℝ) *
            (((m : ℝ) * (r : ℝ))⁻¹ * Real.log (Fintype.card α : ℝ)) := by
      intro b
      simp only [P_S, FinDist.uniformOn, Finset.mem_univ, ↓reduceIte, Finset.card_univ,
        Fintype.card_prod, Fintype.card_fin, Nat.cast_mul]
      trans ∑ j : Fin r, if j.1 < c then
          (((m : ℝ) * (r : ℝ))⁻¹ * Real.log (Fintype.card α : ℝ)) else 0
      · refine Finset.sum_congr rfl fun j _ => ?_
        split_ifs <;> simp
      · rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const,
          hcard_filter, nsmul_eq_mul]
    simp_rw [hinner, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [hlog_card, Fintype.card_prod, Fintype.card_fin, Fintype.card_fin, Nat.cast_mul]
    have hrhs_eq :
        ((m : ℝ) / ((m : ℝ) * (r : ℝ))) * ((c : ℝ) * Real.log (Fintype.card α : ℝ)) =
          ((c : ℝ) / (r : ℝ)) * Real.log (Fintype.card α : ℝ) := by
      field_simp [hm_ne, hr_ne]
    have hlhs_eq :
        (m : ℝ) * (((min c r : ℕ) : ℝ) * (((m : ℝ) * (r : ℝ))⁻¹ *
            Real.log (Fintype.card α : ℝ))) =
          (((min c r : ℕ) : ℝ) / (r : ℝ)) * Real.log (Fintype.card α : ℝ) := by
      field_simp [hm_ne, hr_ne]
    rw [hlhs_eq, hrhs_eq]
    by_cases hcr : c ≤ r
    · rw [Nat.min_eq_left hcr, eq_comm, min_eq_right]
      have hle : (c : ℝ) / (r : ℝ) ≤ 1 := (div_le_one (by positivity)).mpr (by exact_mod_cast hcr)
      nlinarith
    · have hrc : r ≤ c := le_of_not_ge hcr
      rw [Nat.min_eq_right hrc, div_self hr_ne, one_mul, eq_comm, min_eq_left]
      have hge : 1 ≤ (c : ℝ) / (r : ℝ) := (one_le_div (by positivity)).mpr (by exact_mod_cast hrc)
      nlinarith

/-- **Exact non-commutation gap (parametric uniform witness):** for `k = |ι| ≥ 2`
    independent uniform targets over `α` (`|α| ≥ 2`), uniform `S`, and matched
    bottleneck `γ = α`, Route-Then-Compress exceeds EVERY Compress-Then-Route
    encoder `P_XZ` (with uniform `X` marginal) by at least
    `(1 - 1 / |ι|) * ln |α| > 0`, while total two-way communication is
    `ln |ι| + ln |α|` versus `|ι| * ln |α|` for lossless one-way CTR. -/
theorem non_commutation_gap [Nonempty ι] [Nonempty α]
    (hk : 2 ≤ Fintype.card ι) (hα : 2 ≤ Fintype.card α) :
    let P_X : FinDist (ι → α) := FinDist.uniformOn Finset.univ Finset.univ_nonempty
    let P_S : FinDist ι := FinDist.uniformOn Finset.univ Finset.univ_nonempty
    let P_XY : FinDist ((ι → α) × (ι → α)) := P_X.map (fun x => (x, x))
    let P_SE : FinDist (ι × ι) := P_S.map (fun s => (s, s))
    ∃ K_rtc : Kernel ((ι → α) × ι) α,
      0 < (1 - 1 / (Fintype.card ι : ℝ)) * Real.log (Fintype.card α : ℝ) ∧
        ∀ (P_XZ : FinDist ((ι → α) × α)), P_XZ.fst = P_X →
          (1 - 1 / (Fintype.card ι : ℝ)) * Real.log (Fintype.card α : ℝ) ≤
            I_cond (routedTriple P_XY P_SE K_rtc) - I_cond (ctrTriple P_XZ P_S) := by
  dsimp only
  set P_X : FinDist (ι → α) := FinDist.uniformOn Finset.univ Finset.univ_nonempty
  set P_S : FinDist ι := FinDist.uniformOn Finset.univ Finset.univ_nonempty
  set P_XY : FinDist ((ι → α) × (ι → α)) := P_X.map (fun x => (x, x))
  set P_SE : FinDist (ι × ι) := P_S.map (fun s => (s, s))
  obtain ⟨K_rtc, _, _, _, hI_rtc, _, _, _⟩ :=
    rtc_achievability P_X P_S (Function.Embedding.refl α)
  have hpos : 0 < (1 - 1 / (Fintype.card ι : ℝ)) * Real.log (Fintype.card α : ℝ) := by
    have hk' : (2 : ℝ) ≤ (Fintype.card ι : ℝ) := by exact_mod_cast hk
    have hα' : (2 : ℝ) ≤ (Fintype.card α : ℝ) := by exact_mod_cast hα
    have h1 : 0 < 1 - 1 / (Fintype.card ι : ℝ) := by
      have hdiv : 1 / (Fintype.card ι : ℝ) ≤ 1 / 2 :=
        one_div_le_one_div_of_le (by norm_num) hk'
      linarith
    have h2 : 0 < Real.log (Fintype.card α : ℝ) := Real.log_pos (by linarith)
    exact mul_pos h1 h2
  have hrtc_eq : I_cond (routedTriple P_XY P_SE K_rtc) = Real.log (Fintype.card α : ℝ) := by
    rw [hI_rtc]
    have hSE_fst : P_SE.fst = P_S := by rw [map_pair_fst, map_id]
    have hXY_fst : P_XY.fst = P_X := by rw [map_pair_fst, map_id]
    have hH := H_cond_weighted_marg (routedTriple P_XY P_SE K_rtc).margXY P_S
      (fun s => P_X.map (fun f => f s)) (fun a s => by
        rw [routedTriple_margXY_prob, hSE_fst, hXY_fst])
    rw [hH]
    have hcoord : ∀ s : ι, H (P_X.map (fun f => f s)) = Real.log (Fintype.card α : ℝ) := fun s => by
      dsimp only [P_X]
      rw [uniform_pi_coord, H_uniformOn_univ]
    simp_rw [hcoord, ← Finset.sum_mul, P_S.sum_eq_one, one_mul]
  refine ⟨K_rtc, hpos, fun P_XZ hfst => ?_⟩
  have hceil := ctr_capacity_ceiling P_XZ P_S (1 / (Fintype.card ι : ℝ)) fun i => by
    simp [P_S, FinDist.uniformOn, one_div]
  have hctr : I_cond (ctrTriple P_XZ P_S) ≤
      (1 / (Fintype.card ι : ℝ)) * Real.log (Fintype.card α : ℝ) := by
    have h := hceil.1.trans hceil.2
    rw [hfst, TC_uniform_pi, add_zero] at h
    exact h
  rw [hrtc_eq]
  linarith

/-- **Scope-honesty witness — shared cross-task structure escapes breadth
    dilution (`TC(X)` saturation):** when all `|ι|` targets share a single
    underlying random variable `U` (`X_i = U` for every `i`), a Compress-Then-Route
    bottleneck of size `|γ| = |α|` (independent of `|ι|`) achieves zero residual
    uncertainty and zero error on every task, with `TC(X) = (|ι| - 1) * H(U)`. -/
theorem shared_latent_zero_breadth_penalty
    (P_U : FinDist α) (P_S : FinDist ι) :
    let P_XZ : FinDist ((ι → α) × α) := P_U.map (fun u => (fun _ => u, u))
    TC P_XZ.fst = ((Fintype.card ι : ℝ) - 1) * H P_U ∧
      H_cond (ctrTriple P_XZ P_S) = 0 ∧
      I_cond (ctrTriple P_XZ P_S) = H P_U := by
  dsimp only
  set P_XZ : FinDist ((ι → α) × α) := P_U.map (fun u => (fun _ => u, u))
  obtain ⟨i₀⟩ := P_S.nonempty
  have hfst : P_XZ.fst = P_U.map (fun u (_ : ι) => u) := map_pair_fst P_U _ _
  have hinj : Function.Injective (fun (u : α) (_ : ι) => u) := fun u v h => congrFun h i₀
  have hcoord : ∀ i : ι, P_XZ.fst.map (fun f => f i) = P_U := by
    intro i
    rw [hfst, map_comp]
    exact map_id P_U
  have hpair : ∀ i : ι, P_XZ.map (fun p => (p.1 i, p.2)) = P_U.map (fun u => (u, u)) := by
    intro i
    simp only [P_XZ, map_comp]
    rfl
  refine ⟨?_, ?_, ?_⟩
  · unfold TC
    simp_rw [hcoord, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    rw [hfst, H_map_injective P_U hinj]
    ring
  · classical
    rw [H_cond_eq_zero_iff]
    intro ⟨s, z⟩ _
    refine ⟨z, fun a hpa => ?_⟩
    rw [ctrTriple_prob, hpair s] at hpa
    by_contra hne
    have h0 : (P_U.map (fun u => (u, u))).prob (a, z) = 0 := by
      simp only [FinDist.map, Prod.mk.injEq]
      exact Finset.sum_eq_zero fun u _ => if_neg fun ⟨h1, h2⟩ => hne (h1.symm.trans h2)
    rw [h0, mul_zero] at hpa
    exact lt_irrefl 0 hpa
  · rw [ctr_I_cond_eq_weighted_sum]
    have hpair' : ∀ i : ι, P_XZ.map (fun (x, z) => (x i, z)) = P_U.map (fun u => (u, u)) := fun i => by
      have hfn : (fun (x, z) => (x i, z)) = (fun p : (ι → α) × α => (p.1 i, p.2)) :=
        funext fun ⟨_, _⟩ => rfl
      rw [hfn]
      exact hpair i
    simp_rw [hpair', I_diag, ← Finset.sum_mul, P_S.sum_eq_one, one_mul]

end

end Complementarity
