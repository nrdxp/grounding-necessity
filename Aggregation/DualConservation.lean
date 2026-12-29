import Complementarity.TotalCorrelation
import Grounding.Refinery
import Grounding.Fano

/-!
# Aggregation.DualConservation — Fan-Out Conservation, Substrate Coupling, and Proxy Saturation

The arrow-dual of `Complementarity.TotalCorrelation` over `[Fintype]` and `ℝ`:

* `conditional_watanabe_eq` (`C1`) — unified symmetric conditional Watanabe identity
  `∑ i, I(A_i; B | C) - I(A; B | C) = TC(A | C) - TC(A | C, B)`, specializing at
  `C = Unit` to Paper 2's `Complementarity.sum_I_eq` and at `(A, B, C) = (Z^m, X, R)`
  to Paper 3's fan-out identity `dual_watanabe_eq` (`C2`).
* `fanin_fanout_conservation` (`C3`) — simultaneous `k × m` bilinear conservation law
  eliminating `I(X^k; Z^m | R)` to unify Paper 2 (fan-in) and Paper 3 (fan-out).
* `substrate_signal_ceiling` (`C4`) — conditional cloning ceiling: under
  `X → (R, W) → Z`, `I(X; Z | R) ≤ I(X; W | R)` (unconditional `I(X; Z) ≤ I(X; W)`
  is directly `Grounding.mi_dpi`).
* `upstream_pipeline_monoculture` (`C5`) — any ensemble `W` trained/distilled from
  one shared upstream source `U` (either one closed lab's data lake or one closed
  teacher distilling open-weight models, `X → U → W`, `X → (U, W) → Z`) obeys
  `I(X; Z) ≤ I(X; U)` and `H(X | U) ≤ H(X | Z)`.
* `substrate_error_coupling_eq` & `substrate_coupling_linear_growth` (`C6`) — exact
  conditional error-coupling decomposition and unconditional `Θ(m)` linear growth
  `TC(Z | R, X) ≥ |ι| · β₀ - H(W | R, X)` (requiring no conditional independence among draws).
* `naive_pooling_excess_log_loss_eq` (`C7`) — exact excess log-loss identity for naive
  conditional-independence pooling (`Supports`, `AbsCont`, `excess ≤ TC(Z | R, X)`,
  and exact zero-excess characterization).
* `convergence_trap_noisy_draws` & `convergence_trap_log_loss_divergence` (`C8`) —
  linear `Ω(m)` cross-entropy blowup under a shared error-rate `η ∈ (0, 1/2)` substrate,
  both for arbitrary noisy correlated draws (`Z_j` disagreeing with `W` at rate `≤ ε < 1/2`
  on the substrate error fiber, with zero independence assumption) and for `m ≥ 1` identical
  clones (where true Bayes error remains pinned at `η` and Bayes log-loss at `h₂(η)`).
* `proxy_simulator_saturation` (`C9`) — Information-Theoretic Goodhart Law over an
  explicit `n`-round adaptive `IsProxyRLVRLoop` (`Grounding.Transcript δ ω n`): uniform
  in `n`, `I(X_real; Z) - I(X_real; Y) ≤ I(X_real; X_sim | Y)` and
  `H(X_real | Y, X_sim) ≤ H(X_real | Z)`.
* `refinery_vs_substrate_separation_witness` (`C10`) — finite witness with two
  conditionally i.i.d. draws `(Z₁, Z₂)` from a single stochastic kernel on `W₁`,
  separating intra-substrate multi-sample recovery (`I(X; Z₁) < I(X; Z₁, Z₂) ≤ I(X; W₁)`)
  from complementary multi-substrate gain (`I(X; W₁) < I(X; W₁, W₂)`).
-/

namespace Aggregation

open Grounding Complementarity

noncomputable section

variable {ι ι₁ ι₂ α β ρ ω υ σ δ γ : Type*}
variable [Fintype ι] [DecidableEq ι]
variable [Fintype ι₁] [DecidableEq ι₁] [Fintype ι₂] [DecidableEq ι₂]
variable [Fintype α] [Fintype β] [Fintype ρ] [Fintype ω] [Fintype υ] [Fintype σ]
variable [Fintype δ] [Fintype γ]

/-! ### Private `FinDist.map` and entropy invariance helpers -/

private theorem map_comp {α₁ β₁ γ₁ : Type*} [Fintype α₁] [Fintype β₁] [Fintype γ₁]
    (P : FinDist α₁) (f : α₁ → β₁) (g : β₁ → γ₁) :
    (P.map f).map g = P.map (g ∘ f) := by
  classical
  ext c
  simp only [FinDist.map, Function.comp]
  trans ∑ b : β₁, ∑ a : α₁, if g b = c ∧ f a = b then P.prob a else 0
  · refine Finset.sum_congr rfl fun b _ => ?_
    by_cases hg : g b = c <;> simp [hg]
  · rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun a _ => ?_
    trans ∑ b : β₁, if f a = b then (if g b = c then P.prob a else 0) else 0
    · refine Finset.sum_congr rfl fun b _ => ?_
      by_cases hf : f a = b <;> by_cases hg : g b = c <;> simp [hf, hg]
    · simp

private theorem map_equiv {α₁ β₁ : Type*} [Fintype α₁] [Fintype β₁]
    (e : α₁ ≃ β₁) (P : FinDist α₁) :
    P.map e = P.equivMap e := by
  classical
  ext b
  simp only [FinDist.map, FinDist.equivMap]
  rw [Finset.sum_eq_single (e.symm b)]
  · simp
  · intro a _ hne
    have hne' : e a ≠ b := fun h => hne (e.symm_apply_eq.mpr h.symm).symm
    simp [hne']
  · intro h; exact absurd (Finset.mem_univ _) h

private theorem H_map_of_equiv {α₁ β₁ : Type*} [Fintype α₁] [Fintype β₁]
    (P : FinDist α₁) {f : α₁ → β₁} (e : α₁ ≃ β₁) (h : ∀ x, f x = e x) :
    H (P.map f) = H P := by
  have hf : f = e := funext h
  rw [hf, map_equiv, H_equivMap]

private theorem H_map_equiv {α₁ β₁ γ₁ : Type*} [Fintype α₁] [Fintype β₁] [Fintype γ₁]
    (P : FinDist α₁) {f : α₁ → γ₁} {g : α₁ → β₁} (e : β₁ ≃ γ₁)
    (h : ∀ x, f x = e (g x)) :
    H (P.map f) = H (P.map g) := by
  have hf : f = e ∘ g := funext h
  rw [hf, ← map_comp, map_equiv, H_equivMap]

private theorem sum_map_mul {α₁ β₁ : Type*} [Fintype α₁] [Fintype β₁]
    (P : FinDist α₁) (f : α₁ → β₁) (g : β₁ → ℝ) :
    ∑ b : β₁, (P.map f).prob b * g b = ∑ a : α₁, P.prob a * g (f a) := by
  classical
  simp only [FinDist.map, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun a _ => ?_
  have h : ∀ b : β₁, (if f a = b then P.prob a else 0) * g b =
      if f a = b then P.prob a * g b else 0 := fun b => by split_ifs <;> simp
  simp_rw [h]
  simp

private theorem fst_eq_map {α₁ β₁ : Type*} [Fintype α₁] [Fintype β₁]
    (P : FinDist (α₁ × β₁)) : P.fst = P.map Prod.fst := by
  classical
  ext a
  simp only [FinDist.fst, FinDist.map, Fintype.sum_prod_type]
  rw [Finset.sum_eq_single a]
  · simp
  · intro a' _ hne; simp [hne]
  · intro h; exact absurd (Finset.mem_univ _) h

private theorem snd_eq_map {α₁ β₁ : Type*} [Fintype α₁] [Fintype β₁]
    (P : FinDist (α₁ × β₁)) : P.snd = P.map Prod.snd := by
  classical
  ext b
  simp only [FinDist.snd, FinDist.map, Fintype.sum_prod_type]
  rw [Finset.sum_comm, Finset.sum_eq_single b]
  · simp
  · intro b' _ hne; simp [hne]
  · intro h; exact absurd (Finset.mem_univ _) h

private theorem margXY_eq_map {α₁ β₁ γ₁ : Type*} [Fintype α₁] [Fintype β₁] [Fintype γ₁]
    (P : FinDist (α₁ × β₁ × γ₁)) : P.margXY = P.map (fun (x, y, _) => (x, y)) := by
  classical
  ext ⟨x, y⟩
  simp only [FinDist.margXY, FinDist.map, Fintype.sum_prod_type, Prod.mk.injEq]
  rw [Finset.sum_eq_single x]
  · rw [Finset.sum_eq_single y]
    · simp
    · intro y' _ hne; simp [hne]
    · intro h; exact absurd (Finset.mem_univ _) h
  · intro x' _ hne; simp [hne]
  · intro h; exact absurd (Finset.mem_univ _) h

private theorem margYZ_eq_map {α₁ β₁ γ₁ : Type*} [Fintype α₁] [Fintype β₁] [Fintype γ₁]
    (P : FinDist (α₁ × β₁ × γ₁)) : P.margYZ = P.map (fun (_, y, z) => (y, z)) :=
  snd_eq_map P

private theorem margXZ_eq_map {α₁ β₁ γ₁ : Type*} [Fintype α₁] [Fintype β₁] [Fintype γ₁]
    (P : FinDist (α₁ × β₁ × γ₁)) : P.margXZ = P.map (fun (x, _, z) => (x, z)) := by
  classical
  ext ⟨x, z⟩
  simp only [FinDist.margXZ, FinDist.map, Fintype.sum_prod_type, Prod.mk.injEq]
  rw [Finset.sum_eq_single x]
  · refine Finset.sum_congr rfl fun y _ => ?_
    rw [Finset.sum_eq_single z]
    · simp
    · intro z' _ hne; simp [hne]
    · intro h; exact absurd (Finset.mem_univ _) h
  · intro x' _ hne; simp [hne]
  · intro h; exact absurd (Finset.mem_univ _) h

private theorem margY_eq_map {α₁ β₁ γ₁ : Type*} [Fintype α₁] [Fintype β₁] [Fintype γ₁]
    (P : FinDist (α₁ × β₁ × γ₁)) : P.margY = P.map (fun (_, y, _) => y) := by
  change P.snd.fst = _
  rw [fst_eq_map, snd_eq_map, map_comp]
  rfl

private theorem I_cond_swap_outer {α₁ ρ₁ β₁ : Type*} [Fintype α₁] [Fintype ρ₁] [Fintype β₁]
    (P : FinDist (α₁ × ρ₁ × β₁)) :
    I_cond (P.map (fun (a, c, b) => (b, c, a))) = I_cond P := by
  let e : α₁ × ρ₁ × β₁ ≃ β₁ × ρ₁ × α₁ :=
    { toFun := fun (a, c, b) => (b, c, a)
      invFun := fun (b, c, a) => (a, c, b)
      left_inv := fun (_, _, _) => rfl
      right_inv := fun (_, _, _) => rfl }
  let Q := P.map (fun (a, c, b) => (b, c, a))
  have hQ : H Q = H P := H_map_of_equiv P e (fun ⟨_, _, _⟩ => rfl)
  have hXY : H Q.margXY = H P.margYZ := by
    rw [margXY_eq_map, map_comp, margYZ_eq_map]
    exact H_map_equiv P (Equiv.prodComm ρ₁ β₁) (fun ⟨_, _, _⟩ => rfl)
  have hYZ : H Q.margYZ = H P.margXY := by
    rw [margYZ_eq_map, map_comp, margXY_eq_map]
    exact H_map_equiv P (Equiv.prodComm α₁ ρ₁) (fun ⟨_, _, _⟩ => rfl)
  have hY : Q.margY = P.margY := by
    rw [margY_eq_map, map_comp, margY_eq_map]
    rfl
  unfold I_cond
  rw [hQ, hXY, hYZ, hY]
  ring

private theorem H_unit (P : FinDist Unit) : H P = 0 := by
  have h1 : P.prob () = 1 := by simpa using P.sum_eq_one
  exact (H_eq_zero_iff P).mpr ⟨(), h1⟩

private theorem I_equivMap_snd {α₁ β₁ β₂ : Type*} [Fintype α₁] [Fintype β₁] [Fintype β₂]
    (e : β₁ ≃ β₂) (P : FinDist (α₁ × β₁)) :
    I (P.equivMap (Equiv.prodCongr (Equiv.refl α₁) e)) = I P := by
  unfold I
  have hfst : (P.equivMap (Equiv.prodCongr (Equiv.refl α₁) e)).fst = P.fst := by
    ext x
    exact Fintype.sum_equiv e.symm (fun b₂ => P.prob (x, e.symm b₂))
      (fun b₁ => P.prob (x, b₁)) (fun _ => rfl)
  have hsnd : (P.equivMap (Equiv.prodCongr (Equiv.refl α₁) e)).snd = P.snd.equivMap e := by
    ext b₂; rfl
  rw [hfst, hsnd, H_equivMap, H_equivMap]

/-- **C1 — Unified Conditional Watanabe Identity:** for any joint law over
    `(A, C, B)` with `A : ι → α`, the discrepancy between the sum of marginal
    conditional mutual informations and the joint conditional mutual information
    equals the drop in conditional total correlation:
    `∑ i, I(A_i; B | C) - I(A; B | C) = TC(A | C) - TC(A | C, B)`. -/
theorem conditional_watanabe_eq (P : FinDist ((ι → α) × ρ × β)) :
    (∑ i : ι, I_cond (P.map (fun (a, c, b) => (a i, c, b)))) - I_cond P =
      TC_cond P.margXY - TC_cond P := by
  have hterm : ∀ i : ι,
      I_cond (P.map (fun (a, c, b) => (a i, c, b))) =
        H_cond (P.margXY.map (fun (a, c) => (a i, c))) -
          H_cond (P.map (fun (a, z) => (a i, z))) := by
    intro i
    let Pi := P.map (fun (a, c, b) => (a i, c, b))
    have hPi : Pi = P.map (fun (a, z) => (a i, z)) := rfl
    have hXY : Pi.margXY = P.margXY.map (fun (a, c) => (a i, c)) := by
      rw [margXY_eq_map, margXY_eq_map, map_comp, map_comp]
      rfl
    have hYZ : Pi.margYZ = P.margYZ := by
      rw [margYZ_eq_map, map_comp, margYZ_eq_map]
      rfl
    have hY : Pi.margY = P.margY := by
      rw [margY_eq_map, map_comp, margY_eq_map]
      rfl
    have hXYsnd : (P.margXY.map (fun (a, c) => (a i, c))).snd = P.margY := by
      rw [snd_eq_map, margXY_eq_map, map_comp, map_comp, margY_eq_map]
      rfl
    have hPisnd : (P.map (fun (a, z) => (a i, z))).snd = P.margYZ := by
      rw [← hPi]
      exact hYZ
    unfold I_cond H_cond
    rw [hXY, hYZ, hY, hXYsnd, hPisnd, ← hPi]
    ring
  have hP : I_cond P = H_cond P.margXY - H_cond P := by
    unfold I_cond H_cond
    rw [P.margXY_snd]
    dsimp only [FinDist.margYZ]
    ring
  simp_rw [hterm]
  rw [Finset.sum_sub_distrib, hP]
  unfold TC_cond
  ring

/-- Paper 2's fan-in identity `Complementarity.sum_I_eq` recovered directly as the
    `C = Unit` specialization of `conditional_watanabe_eq`. -/
theorem sum_I_eq_of_conditional_watanabe (P : FinDist ((ι → α) × β)) :
    ∑ i : ι, I (P.map (fun (x, z) => (x i, z))) = I P + TC P.fst - TC_cond P := by
  let Q : FinDist ((ι → α) × Unit × β) := P.map (fun (x, z) => (x, (), z))
  let eAll : ((ι → α) × β) ≃ ((ι → α) × Unit × β) :=
    { toFun := fun (x, z) => (x, (), z)
      invFun := fun (x, _, z) => (x, z)
      left_inv := fun (_, _) => rfl
      right_inv := fun (_, (), _) => rfl }
  let eYZ : β ≃ Unit × β := (Equiv.punitProd β).symm
  let eXY : (ι → α) ≃ (ι → α) × Unit := (Equiv.prodPUnit (ι → α)).symm
  have hHQ : H Q = H P := H_map_of_equiv P eAll (fun ⟨_, _⟩ => rfl)
  have hHQsnd : H Q.snd = H P.snd := by
    rw [snd_eq_map, map_comp, snd_eq_map]
    exact H_map_equiv P eYZ (fun ⟨_, _⟩ => rfl)
  have hHQXY : H Q.margXY = H P.fst := by
    rw [margXY_eq_map, map_comp, fst_eq_map]
    exact H_map_equiv P eXY (fun ⟨_, _⟩ => rfl)
  have hHQY : H Q.margY = 0 := H_unit Q.margY
  have hIQ : I_cond Q = I P := by
    unfold I_cond I
    dsimp only [FinDist.margYZ]
    rw [hHQXY, hHQsnd, hHQY, hHQ]
    ring
  have hQi_cond : ∀ i : ι,
      H_cond (Q.map (fun (x, z) => (x i, z))) = H_cond (P.map (fun (x, z) => (x i, z))) := by
    intro i
    let eI : (α × β) ≃ (α × Unit × β) :=
      { toFun := fun (a, z) => (a, (), z)
        invFun := fun (a, _, z) => (a, z)
        left_inv := fun (_, _) => rfl
        right_inv := fun (_, (), _) => rfl }
    have hH : H (Q.map (fun (x, z) => (x i, z))) = H (P.map (fun (x, z) => (x i, z))) := by
      rw [map_comp]
      exact H_map_equiv P eI (fun ⟨_, _⟩ => rfl)
    have hHsnd : H (Q.map (fun (x, z) => (x i, z))).snd =
        H (P.map (fun (x, z) => (x i, z))).snd := by
      rw [snd_eq_map, snd_eq_map, map_comp, map_comp, map_comp]
      exact H_map_equiv P eYZ (fun ⟨_, _⟩ => rfl)
    unfold H_cond
    rw [hH, hHsnd]
  have hQi_XY : ∀ i : ι,
      H_cond (Q.margXY.map (fun (x, u) => (x i, u))) = H (P.fst.map (fun x => x i)) := by
    intro i
    let eX : α ≃ α × Unit := (Equiv.prodPUnit α).symm
    have hH : H (Q.margXY.map (fun (x, u) => (x i, u))) = H (P.fst.map (fun x => x i)) := by
      rw [margXY_eq_map, map_comp, map_comp, fst_eq_map, map_comp]
      exact H_map_equiv P eX (fun ⟨_, _⟩ => rfl)
    have hHsnd : H (Q.margXY.map (fun (x, u) => (x i, u))).snd = 0 := H_unit _
    unfold H_cond
    rw [hH, hHsnd, sub_zero]
  have hTC_Q : TC_cond Q = TC_cond P := by
    unfold TC_cond
    have hHQcond : H_cond Q = H_cond P := by unfold H_cond; rw [hHQ, hHQsnd]
    simp_rw [hQi_cond]
    rw [hHQcond]
  have hTC_QXY : TC_cond Q.margXY = TC P.fst := by
    unfold TC_cond TC
    have hHQXYcond : H_cond Q.margXY = H P.fst := by
      unfold H_cond
      rw [hHQXY, Q.margXY_snd, hHQY, sub_zero]
    simp_rw [hQi_XY]
    rw [hHQXYcond]
  have hI_i : ∀ i : ι,
      I_cond (Q.map (fun (a, c, b) => (a i, c, b))) = I (P.map (fun (x, z) => (x i, z))) := by
    intro i
    let Qi := Q.map (fun (a, c, b) => (a i, c, b))
    have hQi_eq : Qi = Q.map (fun (x, z) => (x i, z)) := rfl
    have hQiXY : Qi.margXY = Q.margXY.map (fun (x, u) => (x i, u)) := by
      simp only [Qi, margXY_eq_map, map_comp]
      rfl
    have hQiYZ : Qi.margYZ = Q.snd := by
      rw [margYZ_eq_map, map_comp, snd_eq_map]
      rfl
    have hQiY : H Qi.margY = 0 := H_unit Qi.margY
    have h1 : I_cond Qi = H_cond (Q.margXY.map (fun (x, u) => (x i, u))) -
        H_cond (Q.map (fun (x, z) => (x i, z))) := by
      unfold I_cond H_cond
      have hUsnd : H (Q.margXY.map (fun (x, u) => (x i, u))).snd = 0 := H_unit _
      have hQs : (Q.map (fun (x, z) => (x i, z))).snd = Q.snd := by
        rw [← hQi_eq]; exact hQiYZ
      rw [hQiXY, hQiYZ, hQiY, hUsnd, hQs, ← hQi_eq]
      ring
    rw [h1, hQi_XY i, hQi_cond i, I_eq_H_sub_H_cond]
    have hfst : (P.map (fun (x, z) => (x i, z))).fst = P.fst.map (fun x => x i) := by
      rw [fst_eq_map, fst_eq_map, map_comp, map_comp]
      rfl
    rw [hfst]
  have hw := conditional_watanabe_eq Q
  simp_rw [hI_i] at hw
  rw [hIQ, hTC_QXY, hTC_Q] at hw
  linarith

/-- **C2 — Fan-Out Dual Watanabe Identity:** reversing target and observers in
    `conditional_watanabe_eq` (`A = Z^m`, `B = X`, `C = R`):
    `I(X; Z | R) = ∑ j, I(X; Z_j | R) - TC(Z | R) + TC(Z | R, X)`. -/
theorem dual_watanabe_eq (P : FinDist (α × ρ × (ι → β))) :
    I_cond P =
      (∑ j : ι, I_cond (P.map (fun (x, r, z) => (x, r, z j)))) -
        TC_cond (P.map (fun (_, r, z) => (z, r))) +
        TC_cond (P.map (fun (x, r, z) => (z, (r, x)))) := by
  let Q : FinDist ((ι → β) × ρ × α) := P.map (fun (x, r, z) => (z, r, x))
  have hw := conditional_watanabe_eq Q
  have hIQ : I_cond Q = I_cond P := I_cond_swap_outer P
  have hterm : ∀ j : ι,
      I_cond (Q.map (fun (z, r, x) => (z j, r, x))) =
        I_cond (P.map (fun (x, r, z) => (x, r, z j))) := by
    intro j
    have hEq : Q.map (fun (z, r, x) => (z j, r, x)) =
        (P.map (fun (x, r, z) => (x, r, z j))).map (fun (x, r, b) => (b, r, x)) := by
      rw [map_comp, map_comp]
      rfl
    rw [hEq]
    exact I_cond_swap_outer _
  have hQXY : Q.margXY = P.map (fun (_, r, z) => (z, r)) := by
    rw [margXY_eq_map, map_comp]
    rfl
  simp_rw [hterm] at hw
  rw [hIQ, hQXY] at hw
  change _ - _ = _ - TC_cond (P.map (fun (x, r, z) => (z, (r, x)))) at hw
  linarith

/-- **C3 — Simultaneous `k × m` Fan-In / Fan-Out Conservation Law:**
    eliminating `I(X^k; Z^m | R)` via `conditional_watanabe_eq` on both sides yields
    a single bilinear identity unifying Paper 2 (`ι₂ = Unit, ρ = Unit`) and
    Paper 3 (`ι₁ = Unit`). -/
theorem fanin_fanout_conservation (P : FinDist ((ι₁ → α) × ρ × (ι₂ → β))) :
    (∑ i : ι₁, I_cond (P.map (fun (x, r, z) => (x i, r, z)))) -
        TC_cond P.margXY +
        TC_cond P =
      (∑ j : ι₂, I_cond (P.map (fun (x, r, z) => (x, r, z j)))) -
        TC_cond (P.map (fun (_, r, z) => (z, r))) +
        TC_cond (P.map (fun (x, r, z) => (z, (r, x)))) := by
  have h1 := conditional_watanabe_eq P
  have h2 := dual_watanabe_eq P
  linarith

/-- **C4 — Conditional Substrate Signal Ceiling:** under `X → (R, W) → Z`,
    arbitrary post-processing (prompts, personas, or closed multi-agent debate)
    cannot exceed `I(X; W | R)`. (Unconditional `I(X; Z) ≤ I(X; W)` is `Grounding.mi_dpi`.) -/
theorem substrate_signal_ceiling (P : FinDist (α × (ρ × ω) × γ)) (hM : P.IsMarkov) :
    I_cond (P.map (fun (x, (r, _), z) => (x, r, z))) ≤ I_cond P.margXY := by
  let Q1 : FinDist (α × ρ × γ) := P.map (fun (x, (r, _), z) => (x, r, z))
  let Q2 : FinDist (α × (ρ × γ) × ω) := P.map (fun (x, (r, w), z) => (x, (r, z), w))
  let eAll : α × (ρ × ω) × γ ≃ α × (ρ × γ) × ω :=
    { toFun := fun (x, (r, w), z) => (x, (r, z), w)
      invFun := fun (x, (r, z), w) => (x, (r, w), z)
      left_inv := fun (_, (_, _), _) => rfl
      right_inv := fun (_, (_, _), _) => rfl }
  let eYZ : (ρ × ω) × γ ≃ (ρ × γ) × ω :=
    { toFun := fun ((r, w), z) => ((r, z), w)
      invFun := fun ((r, z), w) => ((r, w), z)
      left_inv := fun ((_, _), _) => rfl
      right_inv := fun ((_, _), _) => rfl }
  have hQ1XY : Q1.margXY = P.margXY.margXY := by
    rw [margXY_eq_map, margXY_eq_map, margXY_eq_map, map_comp, map_comp]
    rfl
  have hQ1Y : Q1.margY = P.margXY.margY := by
    rw [margY_eq_map, margY_eq_map, margXY_eq_map, map_comp, map_comp]
    rfl
  have hQ2XY : Q2.margXY = Q1 := by
    rw [margXY_eq_map, map_comp]
    rfl
  have hQ2Y : Q2.margY = Q1.margYZ := by
    rw [margY_eq_map, margYZ_eq_map, map_comp, map_comp]
    rfl
  have hQ2YZ : H Q2.margYZ = H P.margYZ := by
    rw [margYZ_eq_map, map_comp, margYZ_eq_map]
    exact H_map_equiv P eYZ (fun ⟨_, ⟨_, _⟩, _⟩ => rfl)
  have hQ2 : H Q2 = H P := H_map_of_equiv P eAll (fun ⟨_, ⟨_, _⟩, _⟩ => rfl)
  have hPXY_YZ : P.margXY.margYZ = P.margY := by
    rw [margYZ_eq_map, margXY_eq_map, map_comp, margY_eq_map]
    rfl
  have hsum : I_cond Q1 + I_cond Q2 = I_cond P.margXY + I_cond P := by
    unfold I_cond
    rw [hQ1XY, hQ1Y, hQ2XY, hQ2Y, hQ2YZ, hQ2, hPXY_YZ]
    ring
  have hP0 : I_cond P = 0 := I_cond_eq_zero_of_isMarkov hM
  have hQ2nn : 0 ≤ I_cond Q2 := I_cond_nonneg Q2
  linarith

/-- **C5 — Upstream-Pipeline / Distillation Monoculture:** if downstream models `W`
    (instantiable at `W : ι → ω₀`, whether multiple architectures trained on one closed
    lab data lake or open-weight models distilled from one teacher `U`) satisfy
    `X → U → W` and outputs satisfy `X → (U, W) → Z`, then empirical signal stays
    capped at `I(X; U)` and residual uncertainty stays floored at `H(X | U)`. -/
theorem upstream_pipeline_monoculture
    (P : FinDist (α × (υ × ω) × γ))
    (hUW : P.margXY.IsMarkov) (hWZ : P.IsMarkov) :
    I P.margXZ ≤ I P.margX_Y ∧ H_cond P.margX_Y ≤ H_cond P.margXZ := by
  have haug := synthetic_augmentation_zero_gain P.margXY hUW
  have hmi := mi_dpi P hWZ
  have hcond := cond_entropy_dpi P hWZ
  exact ⟨by linarith [haug.1], by linarith [haug.2]⟩

private theorem H_cond_drop_markov {α₁ ρ₁ ω₁ γ₁ : Type*}
    [Fintype α₁] [Fintype ρ₁] [Fintype ω₁] [Fintype γ₁]
    (R : FinDist (α₁ × (ρ₁ × ω₁) × γ₁)) (hM : R.IsMarkov) :
    H_cond (R.map (fun (x, (r, w), z) => (z, ((r, x), w)))) =
      H_cond (R.map (fun (_, (r, w), z) => (z, (r, w)))) := by
  let e1 : α₁ × (ρ₁ × ω₁) × γ₁ ≃ γ₁ × ((ρ₁ × α₁) × ω₁) :=
    { toFun := fun (x, (r, w), z) => (z, ((r, x), w))
      invFun := fun (z, ((r, x), w)) => (x, (r, w), z)
      left_inv := fun (_, (_, _), _) => rfl
      right_inv := fun (_, ((_, _), _)) => rfl }
  let e2 : α₁ × (ρ₁ × ω₁) ≃ (ρ₁ × α₁) × ω₁ :=
    { toFun := fun (x, (r, w)) => ((r, x), w)
      invFun := fun ((r, x), w) => (x, (r, w))
      left_inv := fun (_, (_, _)) => rfl
      right_inv := fun ((_, _), _) => rfl }
  have h1 : H (R.map (fun (x, (r, w), z) => (z, ((r, x), w)))) = H R :=
    H_map_of_equiv R e1 (fun ⟨_, ⟨_, _⟩, _⟩ => rfl)
  have h2 : H (R.map (fun (x, (r, w), z) => (z, ((r, x), w)))).snd = H R.margXY := by
    rw [snd_eq_map, map_comp, margXY_eq_map]
    exact H_map_equiv R e2 (fun ⟨_, ⟨_, _⟩, _⟩ => rfl)
  have h3 : H (R.map (fun (_, (r, w), z) => (z, (r, w)))) = H R.margYZ := by
    rw [margYZ_eq_map]
    exact H_map_equiv R (Equiv.prodComm (ρ₁ × ω₁) γ₁) (fun ⟨_, ⟨_, _⟩, _⟩ => rfl)
  have h4 : (R.map (fun (_, (r, w), z) => (z, (r, w)))).snd = R.margY := by
    rw [snd_eq_map, map_comp, margY_eq_map]
    rfl
  have hI0 : I_cond R = 0 := I_cond_eq_zero_of_isMarkov hM
  unfold H_cond I_cond at *
  rw [h1, h2, h3, h4]
  linarith

/-- **C6a — Exact Substrate-Induced Error Coupling Identity:** under `X → (R, W) → Z`,
    conditional error coupling decomposes identically as
    `TC(Z | R, X) = TC(Z | R, W) + ∑ j, I(W; Z_j | R, X) - I(W; Z | R, X)`. -/
theorem substrate_error_coupling_eq
    (P : FinDist (α × (ρ × ω) × (ι → β))) (hM : P.IsMarkov) :
    TC_cond (P.map (fun (x, (r, _), z) => (z, (r, x)))) =
      TC_cond (P.map (fun (_, (r, w), z) => (z, (r, w)))) +
        (∑ j : ι, I_cond (P.map (fun (x, (r, w), z) => (w, (r, x), z j)))) -
        I_cond (P.map (fun (x, (r, w), z) => (w, (r, x), z))) := by
  let Q : FinDist ((ι → β) × (ρ × α) × ω) := P.map (fun (x, (r, w), z) => (z, (r, x), w))
  have hw := conditional_watanabe_eq Q
  have hQXY : Q.margXY = P.map (fun (x, (r, _), z) => (z, (r, x))) := by
    rw [margXY_eq_map, map_comp]
    rfl
  have hIQ : I_cond Q = I_cond (P.map (fun (x, (r, w), z) => (w, (r, x), z))) := by
    have hEq : Q = (P.map (fun (x, (r, w), z) => (w, (r, x), z))).map
        (fun (w, rx, z) => (z, rx, w)) := by
      rw [map_comp]
      rfl
    rw [hEq]
    exact I_cond_swap_outer _
  have hterm : ∀ j : ι,
      I_cond (Q.map (fun (z, rx, w) => (z j, rx, w))) =
        I_cond (P.map (fun (x, (r, w), z) => (w, (r, x), z j))) := by
    intro j
    have hEq : Q.map (fun (z, rx, w) => (z j, rx, w)) =
        (P.map (fun (x, (r, w), z) => (w, (r, x), z j))).map
          (fun (w, rx, b) => (b, rx, w)) := by
      rw [map_comp, map_comp]
      rfl
    rw [hEq]
    exact I_cond_swap_outer _
  have hTC_Q : TC_cond Q = TC_cond (P.map (fun (_, (r, w), z) => (z, (r, w)))) := by
    unfold TC_cond
    have hjoint : H_cond Q = H_cond (P.map (fun (_, (r, w), z) => (z, (r, w)))) :=
      H_cond_drop_markov P hM
    have hcoord : ∀ j : ι,
        H_cond (Q.map (fun (z, p) => (z j, p))) =
          H_cond ((P.map (fun (_, (r, w), z) => (z, (r, w)))).map (fun (z, rw) => (z j, rw))) := by
      intro j
      let Pj : FinDist (α × (ρ × ω) × β) := P.map (fun (x, rw, z) => (x, rw, z j))
      have hMj : Pj.IsMarkov := P.isMarkov_map hM (fun x _ => x) (fun _ z => z j)
      have h1 : Q.map (fun (z, p) => (z j, p)) =
          Pj.map (fun (x, (r, w), b) => (b, ((r, x), w))) := by
        rw [map_comp, map_comp]
        rfl
      have h2 : (P.map (fun (_, (r, w), z) => (z, (r, w)))).map (fun (z, rw) => (z j, rw)) =
          Pj.map (fun (_, (r, w), b) => (b, (r, w))) := by
        rw [map_comp, map_comp]
        rfl
      rw [h1, h2]
      exact H_cond_drop_markov Pj hMj
    simp_rw [hcoord]
    rw [hjoint]
  simp_rw [hterm] at hw
  rw [hQXY, hIQ, hTC_Q] at hw
  linarith

/-- **C6b — Unconditional Linear Error-Coupling Growth (`Θ(m)`):** under `X → (R, W) → Z`
    (with *no* conditional-independence assumption among draws), if each agent carries
    per-agent substrate artifact `I(W; Z_j | R, X) ≥ β₀`, then conditional error coupling
    grows linearly in agent count: `TC(Z | R, X) ≥ |ι| · β₀ - H(W | R, X)`. -/
theorem substrate_coupling_linear_growth
    (P : FinDist (α × (ρ × ω) × (ι → β))) (hM : P.IsMarkov) (β₀ : ℝ)
    (hβ : ∀ j : ι, β₀ ≤ I_cond (P.map (fun (x, (r, w), z) => (w, (r, x), z j)))) :
    (Fintype.card ι : ℝ) * β₀ - H_cond (P.map (fun (x, (r, w), _) => (w, (r, x)))) ≤
      TC_cond (P.map (fun (x, (r, _), z) => (z, (r, x)))) := by
  have heq := substrate_error_coupling_eq P hM
  have hTCnn : 0 ≤ TC_cond (P.map (fun (_, (r, w), z) => (z, (r, w)))) := TC_cond_nonneg _
  have hsum : (Fintype.card ι : ℝ) * β₀ ≤
      ∑ j : ι, I_cond (P.map (fun (x, (r, w), z) => (w, (r, x), z j))) := by
    calc
      (Fintype.card ι : ℝ) * β₀ = ∑ _j : ι, β₀ := by
        rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      _ ≤ ∑ j : ι, I_cond (P.map (fun (x, (r, w), z) => (w, (r, x), z j))) :=
        Finset.sum_le_sum fun j _ => hβ j
  let Q : FinDist (ω × (ρ × α) × (ι → β)) := P.map (fun (x, (r, w), z) => (w, (r, x), z))
  have hQXY : Q.margXY = P.map (fun (x, (r, w), _) => (w, (r, x))) := by
    rw [margXY_eq_map, map_comp]
    rfl
  have hIle : I_cond Q ≤ H_cond Q.margXY := by
    have hnn : 0 ≤ H_cond Q := H_cond_nonneg Q
    unfold I_cond H_cond at *
    rw [Q.margXY_snd]
    dsimp only [FinDist.margYZ]
    linarith
  rw [hQXY] at hIle
  linarith

/-- Naive conditionally-independent joint model `Q_naive(x, r, z) = P(x, r) · ∏ j P(z_j | r, x)`
    constructed from the true marginals of `P : FinDist (α × ρ × (ι → β))`. -/
def naiveIndepJoint (P : FinDist (α × ρ × (ι → β))) : FinDist (α × ρ × (ι → β)) where
  prob := fun (x, r, z) =>
    if P.margXY.prob (x, r) = 0 then 0
    else P.margXY.prob (x, r) *
      ∏ j : ι, ((P.map (fun (x', r', z') => (x', r', z' j))).prob (x, r, z j) /
        P.margXY.prob (x, r))
  nonneg := fun (x, r, z) => by
    dsimp only
    split_ifs
    · exact le_rfl
    · refine mul_nonneg (P.margXY.nonneg (x, r)) (Finset.prod_nonneg fun j _ => ?_)
      exact div_nonneg (FinDist.nonneg _ _) (P.margXY.nonneg (x, r))
  sum_eq_one := by
    rw [Fintype.sum_prod_type]
    simp_rw [Fintype.sum_prod_type]
    have hinner : ∀ x : α, ∀ r : ρ,
        (∑ z : ι → β,
          if P.margXY.prob (x, r) = 0 then 0
          else P.margXY.prob (x, r) *
            ∏ j : ι, ((P.map (fun (x', r', z') => (x', r', z' j))).prob (x, r, z j) /
              P.margXY.prob (x, r))) =
          P.margXY.prob (x, r) := by
      intro x r
      by_cases hxr : P.margXY.prob (x, r) = 0
      · simp [hxr]
      · simp only [hxr, ↓reduceIte, ← Finset.mul_sum]
        rw [← Fintype.prod_sum
          (fun j b => (P.map (fun (x', r', z') => (x', r', z' j))).prob (x, r, b) /
            P.margXY.prob (x, r))]
        have hprod : ∏ j : ι, ∑ b : β,
            ((P.map (fun (x', r', z') => (x', r', z' j))).prob (x, r, b) /
              P.margXY.prob (x, r)) = 1 := by
          refine Finset.prod_eq_one fun j _ => ?_
          rw [← Finset.sum_div]
          have hmarg : (∑ b : β, (P.map (fun (x', r', z') => (x', r', z' j))).prob (x, r, b)) =
              P.margXY.prob (x, r) := by
            change (P.map (fun (x', r', z') => (x', r', z' j))).margXY.prob (x, r) =
              P.margXY.prob (x, r)
            have hEq : (P.map (fun (x', r', z') => (x', r', z' j))).margXY = P.margXY := by
              rw [margXY_eq_map, map_comp, margXY_eq_map]
              rfl
            rw [hEq]
          rw [hmarg, div_self hxr]
        rw [hprod, mul_one]
    simp_rw [hinner]
    rw [← Fintype.sum_prod_type]
    exact P.margXY.sum_eq_one

/-- Naive conditional-independence Bayesian posterior kernel `q_naive(x | r, z)`
    derived from `naiveIndepJoint P` (falling back to `P.margX` on zero-probability fibers,
    which automatically covers the support of `P`). -/
def naivePoolKernel (P : FinDist (α × ρ × (ι → β))) : Kernel (ρ × (ι → β)) α where
  trans := fun (r, z) x =>
    if (naiveIndepJoint P).margYZ.prob (r, z) = 0 then P.margX.prob x
    else (naiveIndepJoint P).prob (x, r, z) / (naiveIndepJoint P).margYZ.prob (r, z)
  nonneg := fun (r, z) x => by
    dsimp only
    split_ifs
    · exact P.margX.nonneg x
    · exact div_nonneg ((naiveIndepJoint P).nonneg (x, r, z))
        ((naiveIndepJoint P).margYZ.nonneg (r, z))
  sum_eq_one := fun (r, z) => by
    dsimp only
    by_cases hrz : (naiveIndepJoint P).margYZ.prob (r, z) = 0
    · simp [hrz, P.margX.sum_eq_one]
    · simp only [hrz, ↓reduceIte, ← Finset.sum_div]
      exact div_self hrz

private theorem naiveIndepJoint_absCont (P : FinDist (α × ρ × (ι → β))) :
    P.AbsCont (naiveIndepJoint P) := by
  rintro ⟨x, r, z⟩ h0
  dsimp only [naiveIndepJoint] at h0
  by_cases hxr : P.margXY.prob (x, r) = 0
  · have hle : P.prob (x, r, z) ≤ P.margXY.prob (x, r) :=
      Finset.single_le_sum (fun z' _ => P.nonneg (x, r, z')) (Finset.mem_univ z)
    linarith [P.nonneg (x, r, z)]
  · simp only [hxr, ↓reduceIte, mul_eq_zero, false_or] at h0
    rcases Finset.prod_eq_zero_iff.mp h0 with ⟨j, _, hj⟩
    have hproj0 : (P.map (fun (x', r', z') => (x', r', z' j))).prob (x, r, z j) = 0 :=
      (div_eq_zero_iff.mp hj).resolve_right hxr
    have hle : P.prob (x, r, z) ≤
        (P.map (fun (x', r', z') => (x', r', z' j))).prob (x, r, z j) := by
      classical
      have hs := Finset.single_le_sum
        (f := fun p : α × ρ × (ι → β) =>
          if (p.1, p.2.1, p.2.2 j) = (x, r, z j) then P.prob p else 0)
        (fun p _ => by dsimp only; split_ifs; exact P.nonneg p; exact le_rfl)
        (Finset.mem_univ (x, r, z))
      simpa [FinDist.map] using hs
    linarith [P.nonneg (x, r, z)]

/-- **C7 — Exact Excess Log-Loss Identity for Naive Conditional-Independence Pooling:**
    for every finite joint distribution `P` over `(X, R, Z)`:
    1. `naivePoolKernel P` covers the support of `P`, and `P.margYZ ≪ (naiveIndepJoint P).margYZ`.
    2. `expectedLogLoss P (naivePoolKernel P) - H_cond P = TC(Z | R, X) - D_KL(P_{R,Z} ‖ Q_naive_{R,Z})`.
    3. Consequently `expectedLogLoss P (naivePoolKernel P) - H_cond P ≤ TC(Z | R, X)`,
       and excess log-loss vanishes iff `TC(Z | R, X) = D_KL(P_{R,Z} ‖ Q_naive_{R,Z})`. -/
theorem naive_pooling_excess_log_loss_eq (P : FinDist (α × ρ × (ι → β))) :
    CoversSupport P (naivePoolKernel P) ∧
    P.margYZ.AbsCont (naiveIndepJoint P).margYZ ∧
    expectedLogLoss P (naivePoolKernel P) - H_cond P =
      TC_cond (P.map (fun (x, r, z) => (z, (r, x)))) -
        kl P.margYZ (naiveIndepJoint P).margYZ ∧
    expectedLogLoss P (naivePoolKernel P) - H_cond P ≤
      TC_cond (P.map (fun (x, r, z) => (z, (r, x)))) ∧
    (expectedLogLoss P (naivePoolKernel P) = H_cond P ↔
      TC_cond (P.map (fun (x, r, z) => (z, (r, x)))) =
        kl P.margYZ (naiveIndepJoint P).margYZ) := by
  let Q := naiveIndepJoint P
  have hAC : P.AbsCont Q := naiveIndepJoint_absCont P
  have hAC_YZ : P.margYZ.AbsCont Q.margYZ := by
    rintro ⟨r, z⟩ h0
    have hall : ∀ x ∈ Finset.univ, Q.prob (x, r, z) = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun x _ => Q.nonneg (x, r, z)).mp h0
    exact Finset.sum_eq_zero fun x hx => hAC (x, r, z) (hall x hx)
  have hCov : CoversSupport P (naivePoolKernel P) := by
    intro x ⟨r, z⟩ h0
    dsimp only [naivePoolKernel] at h0
    by_cases hrz : Q.margYZ.prob (r, z) = 0
    · have hPyz0 : P.margYZ.prob (r, z) = 0 := hAC_YZ (r, z) hrz
      have hle : P.prob (x, r, z) ≤ P.margYZ.prob (r, z) :=
        Finset.single_le_sum (fun x' _ => P.nonneg (x', r, z)) (Finset.mem_univ x)
      linarith [P.nonneg (x, r, z)]
    · change (if Q.margYZ.prob (r, z) = 0 then P.margX.prob x
          else Q.prob (x, r, z) / Q.margYZ.prob (r, z)) = 0 at h0
      rw [if_neg hrz, div_eq_zero_iff] at h0
      exact hAC (x, r, z) (h0.resolve_right hrz)
  have hkl_TC : kl P Q = TC_cond (P.map (fun (x, r, z) => (z, (r, x)))) := by
    let R : FinDist ((ι → β) × (ρ × α)) := P.map (fun (x, r, z) => (z, (r, x)))
    let Pj : ι → FinDist (α × ρ × β) := fun j => P.map (fun (x, r, z) => (x, r, z j))
    let eR : α × ρ × (ι → β) ≃ (ι → β) × (ρ × α) :=
      { toFun := fun (x, r, z) => (z, (r, x))
        invFun := fun (z, (r, x)) => (x, r, z)
        left_inv := fun (_, _, _) => rfl
        right_inv := fun (_, (_, _)) => rfl }
    let ePj : α × ρ × β ≃ β × (ρ × α) :=
      { toFun := fun (x, r, b) => (b, (r, x))
        invFun := fun (b, (r, x)) => (x, r, b)
        left_inv := fun (_, _, _) => rfl
        right_inv := fun (_, (_, _)) => rfl }
    have hHR : H R = H P := H_map_of_equiv P eR (fun ⟨_, _, _⟩ => rfl)
    have hHRsnd : H R.snd = H P.margXY := by
      rw [snd_eq_map, map_comp, margXY_eq_map]
      exact H_map_equiv P (Equiv.prodComm α ρ) (fun ⟨_, _, _⟩ => rfl)
    have hHj : ∀ j : ι,
        H_cond (R.map (fun (z, rx) => (z j, rx))) = H (Pj j) - H P.margXY := by
      intro j
      have h1 : H (R.map (fun (z, rx) => (z j, rx))) = H (Pj j) := by
        rw [map_comp]
        exact H_map_equiv P ePj (fun ⟨_, _, _⟩ => rfl)
      have h2 : (R.map (fun (z, rx) => (z j, rx))).snd = R.snd := by
        rw [snd_eq_map, map_comp, snd_eq_map]
        rfl
      unfold H_cond
      rw [h1, h2, hHRsnd]
    have hTC_expand : TC_cond R =
        (∑ j : ι, (H (Pj j) - H P.margXY)) - (H P - H P.margXY) := by
      unfold TC_cond
      simp_rw [hHj]
      unfold H_cond
      rw [hHR, hHRsnd]
    have hterm : ∀ p : α × ρ × (ι → β),
        P.prob p * Real.log (P.prob p / Q.prob p) =
          P.prob p * Real.log (P.prob p) -
            P.prob p * Real.log (P.margXY.prob (p.1, p.2.1)) -
            ∑ j : ι, (P.prob p * Real.log ((Pj j).prob (p.1, p.2.1, p.2.2 j)) -
              P.prob p * Real.log (P.margXY.prob (p.1, p.2.1))) := by
      rintro ⟨x, r, z⟩
      by_cases hp : P.prob (x, r, z) = 0
      · simp [hp]
      · have hQne : Q.prob (x, r, z) ≠ 0 := fun h => hp (hAC (x, r, z) h)
        have hxr : P.margXY.prob (x, r) ≠ 0 := by
          intro h0
          have hle : P.prob (x, r, z) ≤ P.margXY.prob (x, r) :=
            Finset.single_le_sum (fun z' _ => P.nonneg (x, r, z')) (Finset.mem_univ z)
          exact hp (le_antisymm (h0 ▸ hle) (P.nonneg (x, r, z)))
        have hPj_ne : ∀ j ∈ Finset.univ, (Pj j).prob (x, r, z j) ≠ 0 := by
          intro j _ h0
          have hle : P.prob (x, r, z) ≤ (Pj j).prob (x, r, z j) := by
            classical
            have hs := Finset.single_le_sum
              (f := fun p : α × ρ × (ι → β) =>
                if (p.1, p.2.1, p.2.2 j) = (x, r, z j) then P.prob p else 0)
              (fun p _ => by dsimp only; split_ifs; exact P.nonneg p; exact le_rfl)
              (Finset.mem_univ (x, r, z))
            simpa [Pj, FinDist.map] using hs
          exact hp (le_antisymm (h0 ▸ hle) (P.nonneg (x, r, z)))
        have hdiv_ne : ∀ j ∈ Finset.univ, (Pj j).prob (x, r, z j) / P.margXY.prob (x, r) ≠ 0 :=
          fun j hj => div_ne_zero (hPj_ne j hj) hxr
        have hprod_ne : (∏ j : ι, (Pj j).prob (x, r, z j) / P.margXY.prob (x, r)) ≠ 0 :=
          Finset.prod_ne_zero_iff.mpr hdiv_ne
        have hQval : Q.prob (x, r, z) =
            P.margXY.prob (x, r) * ∏ j : ι, ((Pj j).prob (x, r, z j) / P.margXY.prob (x, r)) := by
          dsimp only [Q, naiveIndepJoint, Pj]
          rw [if_neg hxr]
        rw [Real.log_div hp hQne, hQval, Real.log_mul hxr hprod_ne, Real.log_prod hdiv_ne]
        have hlog_div : ∀ j : ι,
            Real.log ((Pj j).prob (x, r, z j) / P.margXY.prob (x, r)) =
              Real.log ((Pj j).prob (x, r, z j)) - Real.log (P.margXY.prob (x, r)) :=
          fun j => Real.log_div (hPj_ne j (Finset.mem_univ j)) hxr
        simp_rw [hlog_div, mul_sub, mul_add, Finset.mul_sum, mul_sub]
        ring
    have hsum_xy :
        (∑ p : α × ρ × (ι → β), P.prob p * Real.log (P.margXY.prob (p.1, p.2.1))) =
          -H P.margXY := by
      unfold H
      simp_rw [Fintype.sum_prod_type, ← Finset.sum_mul]
      simp [FinDist.margXY]
    have hsum_j : ∀ j : ι,
        (∑ p : α × ρ × (ι → β), P.prob p * Real.log ((Pj j).prob (p.1, p.2.1, p.2.2 j))) =
          -H (Pj j) := by
      intro j
      unfold H
      rw [← sum_map_mul P (fun (x, r, z) => (x, r, z j)) (fun q => Real.log ((Pj j).prob q))]
      simp [Pj]
    unfold kl
    simp_rw [hterm]
    rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, Finset.sum_comm]
    have hsum_inner :
        (∑ j : ι, ∑ p : α × ρ × (ι → β),
          (P.prob p * Real.log ((Pj j).prob (p.1, p.2.1, p.2.2 j)) -
            P.prob p * Real.log (P.margXY.prob (p.1, p.2.1)))) =
        ∑ j : ι, (-H (Pj j) - -H P.margXY) := by
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Finset.sum_sub_distrib, hsum_j j, hsum_xy]
    rw [hsum_inner, hsum_xy, hTC_expand]
    have hHP : (∑ p : α × ρ × (ι → β), P.prob p * Real.log (P.prob p)) = -H P := by
      unfold H; ring
    rw [hHP]
    have hneg : (∑ j : ι, (-H (Pj j) - -H P.margXY)) =
        -(∑ j : ι, (H (Pj j) - H P.margXY)) := by
      rw [← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [hneg]
    ring
  have hchain : expectedLogLoss P (naivePoolKernel P) - H_cond P =
      kl P Q - kl P.margYZ Q.margYZ := by
    have hpt : ∀ x : α, ∀ yz : ρ × (ι → β),
        P.prob (x, yz) * Real.log (P.prob (x, yz) / Q.prob (x, yz)) -
          P.prob (x, yz) * Real.log (P.margYZ.prob yz / Q.margYZ.prob yz) =
        -(P.prob (x, yz) * Real.log ((naivePoolKernel P).trans yz x)) +
          P.prob (x, yz) * Real.log (P.prob (x, yz)) -
          P.prob (x, yz) * Real.log (P.margYZ.prob yz) := by
      intro x ⟨r, z⟩
      by_cases hp : P.prob (x, r, z) = 0
      · simp [hp]
      · have hQne : Q.prob (x, r, z) ≠ 0 := fun h => hp (hAC (x, r, z) h)
        have hPyz : P.margYZ.prob (r, z) ≠ 0 := by
          intro h0
          have hle : P.prob (x, r, z) ≤ P.margYZ.prob (r, z) :=
            Finset.single_le_sum (fun x' _ => P.nonneg (x', r, z)) (Finset.mem_univ x)
          exact hp (le_antisymm (h0 ▸ hle) (P.nonneg (x, r, z)))
        have hQyz : Q.margYZ.prob (r, z) ≠ 0 := fun h => hPyz (hAC_YZ (r, z) h)
        have hker : (naivePoolKernel P).trans (r, z) x =
            Q.prob (x, r, z) / Q.margYZ.prob (r, z) := by
          dsimp only [naivePoolKernel, Q]
          rw [if_neg hQyz]
        rw [hker, Real.log_div hp hQne, Real.log_div hPyz hQyz, Real.log_div hQne hQyz]
        ring
    have hkl_diff : kl P Q - kl P.margYZ Q.margYZ =
        ∑ x : α, ∑ yz : ρ × (ι → β),
          (P.prob (x, yz) * Real.log (P.prob (x, yz) / Q.prob (x, yz)) -
            P.prob (x, yz) * Real.log (P.margYZ.prob yz / Q.margYZ.prob yz)) := by
      unfold kl
      rw [Fintype.sum_prod_type]
      simp_rw [Finset.sum_sub_distrib]
      congr 1
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun yz _ => ?_
      rw [← Finset.sum_mul]
      rfl
    rw [hkl_diff]
    simp_rw [hpt, Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.sum_neg_distrib]
    have hsum_yz :
        (∑ x : α, ∑ yz : ρ × (ι → β), P.prob (x, yz) * Real.log (P.margYZ.prob yz)) =
          ∑ yz : ρ × (ι → β), P.margYZ.prob yz * Real.log (P.margYZ.prob yz) := by
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun yz _ => by rw [← Finset.sum_mul]; rfl
    rw [hsum_yz]
    unfold expectedLogLoss H_cond H
    simp_rw [Fintype.sum_prod_type]
    dsimp only [FinDist.margYZ]
    ring
  have hId : expectedLogLoss P (naivePoolKernel P) - H_cond P =
      TC_cond (P.map (fun (x, r, z) => (z, (r, x)))) - kl P.margYZ Q.margYZ := by
    rw [hchain, hkl_TC]
  have hkl_nn : 0 ≤ kl P.margYZ Q.margYZ := kl_nonneg hAC_YZ
  exact ⟨hCov, hAC_YZ, hId, by linarith, by constructor <;> intro h <;> linarith⟩

/-- **C8a — General Convergence-Trap Divergence for Noisy Correlated Draws:**
    for uniform `X : Bool`, shared binary substrate `W : Bool` with error probability
    `η = P(W ≠ X) ∈ (0, 1/2)`, and arbitrary `m` binary judges `Z : ι → Bool`
    (with *no* conditional-independence assumption among `Z_j`!) whose marginals have
    symmetric error rates `P(Z_j = !b | X = b) = η_j ∈ (0, 1/2)` and conditional
    substrate disagreement `P(Z_j ≠ W, W ≠ X) ≤ ε · η` (`ε < 1/2`):
    naive conditional-independence pooling suffers expected log-loss at least
    `η · (1 - 2 ε) · ∑ j, ln((1 - η_j) / η_j)` (diverging linearly as `Ω(m)`). -/
theorem convergence_trap_noisy_draws
    (P : FinDist (Bool × Bool × (ι → Bool)))
    (η ε : ℝ) (η_j : ι → ℝ)
    (hX : ∀ b : Bool, P.margX.prob b = 1 / 2)
    (hη_eq : (∑ p : Bool × Bool × (ι → Bool), if p.1 ≠ p.2.1 then P.prob p else 0) = η)
    (hη_j_bounds : ∀ j : ι, 0 < η_j j ∧ η_j j < 1 / 2)
    (hη_j_sym : ∀ (j : ι) (b : Bool),
      (P.map (fun (x, _, z) => (x, z j))).prob (b, !b) = η_j j / 2)
    (hε : ∀ j : ι,
      (∑ p : Bool × Bool × (ι → Bool),
        if p.1 ≠ p.2.1 ∧ p.2.2 j ≠ p.2.1 then P.prob p else 0) ≤ ε * η) :
    let P_XZ : FinDist (Bool × Unit × (ι → Bool)) := P.map (fun (x, _, z) => (x, (), z))
    η * (1 - 2 * ε) * (∑ j : ι, Real.log ((1 - η_j j) / η_j j)) ≤
      expectedLogLoss P_XZ (naivePoolKernel P_XZ) := by
  intro P_XZ
  have hPXZ_XY : ∀ b : Bool, P_XZ.margXY.prob (b, ()) = 1 / 2 := by
    intro b
    have h1 : P_XZ.margXY.prob (b, ()) = P_XZ.margX.prob b := by
      rw [← P_XZ.margXY_fst]
      change P_XZ.margXY.prob (b, ()) = ∑ u : Unit, P_XZ.margXY.prob (b, u)
      simp
    have h2 : P_XZ.margX = P.margX := by
      change P_XZ.fst = P.fst
      rw [fst_eq_map, fst_eq_map, map_comp]
      rfl
    rw [h1, h2, hX b]
  have hPXZ_j : ∀ (j : ι) (b c : Bool),
      (P_XZ.map (fun (x', r', z') => (x', r', z' j))).prob (b, (), c) =
        if c = b then (1 - η_j j) / 2 else η_j j / 2 := by
    intro j b c
    let P2j := P.map (fun (x, _, z) => (x, z j))
    have hEq_prob : (P_XZ.map (fun (x', r', z') => (x', r', z' j))).prob (b, (), c) =
        P2j.prob (b, c) := by
      let e : Bool × Bool ≃ Bool × Unit × Bool :=
        { toFun := fun (x, y) => (x, (), y)
          invFun := fun (x, _, y) => (x, y)
          left_inv := fun (_, _) => rfl
          right_inv := fun (_, (), _) => rfl }
      have hmap : P_XZ.map (fun (x', r', z') => (x', r', z' j)) = P2j.equivMap e := by
        rw [← map_equiv, map_comp, map_comp]
        rfl
      rw [hmap]
      rfl
    rw [hEq_prob]
    have hsum_b : P2j.prob (b, b) + P2j.prob (b, !b) = 1 / 2 := by
      have hfst : P2j.fst = P.margX := by
        change P2j.fst = P.fst
        rw [fst_eq_map, fst_eq_map, map_comp]
        rfl
      have h1 : P2j.fst.prob b = 1 / 2 := by rw [hfst, hX b]
      change (∑ c' : Bool, P2j.prob (b, c')) = 1 / 2 at h1
      rw [Fintype.sum_bool] at h1
      cases b <;> simp only [Bool.not_true, Bool.not_false] <;> linarith
    have hnot : P2j.prob (b, !b) = η_j j / 2 := hη_j_sym j b
    by_cases hcb : c = b
    · subst hcb
      simp only [↓reduceIte]
      linarith
    · have hc_eq : c = !b := by cases b <;> cases c <;> simp at hcb ⊢
      subst hc_eq
      simp only [hcb, ↓reduceIte]
      exact hnot
  let Q := naiveIndepJoint P_XZ
  have hQ_prob : ∀ (x : Bool) (z : ι → Bool),
      Q.prob (x, (), z) = (1 / 2) * ∏ j : ι, (if z j = x then 1 - η_j j else η_j j) := by
    intro x z
    dsimp only [Q, naiveIndepJoint]
    rw [hPXZ_XY x]
    have hne : (1 / 2 : ℝ) ≠ 0 := by norm_num
    rw [if_neg hne]
    congr 1
    refine Finset.prod_congr rfl fun j _ => ?_
    rw [hPXZ_j j x (z j)]
    split_ifs <;> ring
  have hQ_pos : ∀ (x : Bool) (z : ι → Bool), 0 < Q.prob (x, (), z) := by
    intro x z
    rw [hQ_prob]
    refine mul_pos (by norm_num) (Finset.prod_pos fun j _ => ?_)
    have ⟨h0, h1⟩ := hη_j_bounds j
    split_ifs <;> linarith
  have hQ_YZ : ∀ (x : Bool) (z : ι → Bool),
      Q.margYZ.prob ((), z) = Q.prob (x, (), z) + Q.prob (!x, (), z) := by
    intro x z
    change (∑ x' : Bool, Q.prob (x', (), z)) = _
    rw [Fintype.sum_bool]
    cases x
    · simp only [Bool.not_false]; ring
    · simp only [Bool.not_true]
  let L : Bool → (ι → Bool) → ℝ :=
    fun x z => -Real.log ((naivePoolKernel P_XZ).trans ((), z) x)
  have hL_eq : ∀ (x : Bool) (z : ι → Bool),
      L x z = Real.log ((Q.prob (x, (), z) + Q.prob (!x, (), z)) / Q.prob (x, (), z)) := by
    intro x z
    have hq1 := hQ_pos x z
    have hq2 := hQ_pos (!x) z
    have hyz_pos : 0 < Q.margYZ.prob ((), z) := by rw [hQ_YZ x z]; linarith
    have hker : (naivePoolKernel P_XZ).trans ((), z) x =
        Q.prob (x, (), z) / (Q.prob (x, (), z) + Q.prob (!x, (), z)) := by
      dsimp only [naivePoolKernel, Q]
      rw [if_neg hyz_pos.ne', hQ_YZ x z]
    dsimp only [L]
    rw [hker, Real.log_div hq1.ne' (by linarith), Real.log_div (by linarith) hq1.ne']
    ring
  have hL_nonneg : ∀ (x : Bool) (z : ι → Bool), 0 ≤ L x z := by
    intro x z
    rw [hL_eq]
    refine Real.log_nonneg ?_
    rw [one_le_div (hQ_pos x z)]
    linarith [hQ_pos (!x) z]
  let ℓ : ι → ℝ := fun j => Real.log ((1 - η_j j) / η_j j)
  have hℓ_pos : ∀ j : ι, 0 < ℓ j := by
    intro j
    have ⟨h0, h1⟩ := hη_j_bounds j
    refine Real.log_pos ?_
    rw [one_lt_div h0]
    linarith
  have hL_ge : ∀ (x : Bool) (z : ι → Bool),
      (∑ j : ι, if z j ≠ x then ℓ j else -ℓ j) ≤ L x z := by
    intro x z
    have hq1 := hQ_pos x z
    have hq2 := hQ_pos (!x) z
    have hratio : Q.prob (!x, (), z) / Q.prob (x, (), z) =
        ∏ j : ι, ((if z j = !x then 1 - η_j j else η_j j) /
          (if z j = x then 1 - η_j j else η_j j)) := by
      rw [hQ_prob (!x) z, hQ_prob x z, mul_div_mul_left _ _ (by norm_num), Finset.prod_div_distrib]
    have hfac_ne : ∀ j ∈ Finset.univ,
        (if z j = !x then 1 - η_j j else η_j j) / (if z j = x then 1 - η_j j else η_j j) ≠ 0 := by
      intro j _
      have ⟨h0, h1⟩ := hη_j_bounds j
      refine div_ne_zero ?_ ?_ <;> (split_ifs <;> linarith)
    have hlog_ratio : Real.log (Q.prob (!x, (), z) / Q.prob (x, (), z)) =
        ∑ j : ι, if z j ≠ x then ℓ j else -ℓ j := by
      rw [hratio, Real.log_prod hfac_ne]
      refine Finset.sum_congr rfl fun j _ => ?_
      cases x <;> cases z j
      · simp only [Bool.not_false, Bool.false_eq_true, ↓reduceIte, ne_eq, not_true_eq_false]
        rw [← inv_div, Real.log_inv]
      · simp only [Bool.not_false, Bool.true_eq_false, ↓reduceIte, ne_eq, not_false_eq_true, ℓ]
      · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, ne_eq, not_false_eq_true, ℓ]
      · simp only [Bool.not_true, Bool.true_eq_false, ↓reduceIte, ne_eq, not_true_eq_false]
        rw [← inv_div, Real.log_inv]
    rw [← hlog_ratio, hL_eq]
    refine Real.log_le_log (div_pos hq2 hq1) ?_
    exact div_le_div_of_nonneg_right (by linarith) hq1.le
  have hloss_eq : expectedLogLoss P_XZ (naivePoolKernel P_XZ) =
      ∑ p : Bool × Bool × (ι → Bool), P.prob p * L p.1 p.2.2 := by
    unfold expectedLogLoss
    rw [← Finset.sum_neg_distrib]
    have h1 : (∑ x : Bool, -(∑ yz : Unit × (ι → Bool),
        P_XZ.prob (x, yz) * Real.log ((naivePoolKernel P_XZ).trans yz x))) =
        ∑ q : Bool × Unit × (ι → Bool), P_XZ.prob q * L q.1 q.2.2 := by
      rw [Fintype.sum_prod_type]
      refine Finset.sum_congr rfl fun x _ => ?_
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun ⟨u, z⟩ _ => ?_
      cases u
      dsimp only [L]
      ring
    rw [h1]
    dsimp only [P_XZ]
    exact sum_map_mul P (fun p => (p.1, (), p.2.2)) (fun q => L q.1 q.2.2)
  have hstep1 :
      (∑ p : Bool × Bool × (ι → Bool),
        if p.1 ≠ p.2.1 then P.prob p * (∑ j : ι, if p.2.2 j ≠ p.1 then ℓ j else -ℓ j) else 0) ≤
      expectedLogLoss P_XZ (naivePoolKernel P_XZ) := by
    rw [hloss_eq]
    refine Finset.sum_le_sum fun p _ => ?_
    split_ifs
    · exact mul_le_mul_of_nonneg_left (hL_ge p.1 p.2.2) (P.nonneg p)
    · exact mul_nonneg (P.nonneg p) (hL_nonneg p.1 p.2.2)
  have hrewrite :
      (∑ p : Bool × Bool × (ι → Bool),
        if p.1 ≠ p.2.1 then P.prob p * (∑ j : ι, if p.2.2 j ≠ p.1 then ℓ j else -ℓ j) else 0) =
      ∑ j : ι, ℓ j * ((∑ p : Bool × Bool × (ι → Bool), if p.1 ≠ p.2.1 then P.prob p else 0) -
        2 * (∑ p : Bool × Bool × (ι → Bool),
          if p.1 ≠ p.2.1 ∧ p.2.2 j ≠ p.2.1 then P.prob p else 0)) := by
    have hpt : ∀ p : Bool × Bool × (ι → Bool),
        (if p.1 ≠ p.2.1 then P.prob p * (∑ j : ι, if p.2.2 j ≠ p.1 then ℓ j else -ℓ j) else 0) =
        ∑ j : ι, (ℓ j * (if p.1 ≠ p.2.1 then P.prob p else 0) -
          ℓ j * (2 * (if p.1 ≠ p.2.1 ∧ p.2.2 j ≠ p.2.1 then P.prob p else 0))) := by
      rintro ⟨x, w, z⟩
      cases x <;> cases w
      · simp
      · simp only [ne_eq, Bool.false_eq_true, not_false_eq_true, ↓reduceIte, true_and,
          Finset.mul_sum]
        refine Finset.sum_congr rfl fun j _ => ?_
        rcases Bool.eq_false_or_eq_true (z j) with hzj | hzj <;>
          simp only [hzj, Bool.false_eq_true, Bool.true_eq_false, not_true_eq_false,
            not_false_eq_true, ↓reduceIte] <;>
          ring
      · simp only [ne_eq, Bool.true_eq_false, not_false_eq_true, ↓reduceIte, true_and,
          Finset.mul_sum]
        refine Finset.sum_congr rfl fun j _ => ?_
        rcases Bool.eq_false_or_eq_true (z j) with hzj | hzj <;>
          simp only [hzj, Bool.false_eq_true, Bool.true_eq_false, not_true_eq_false,
            not_false_eq_true, ↓reduceIte] <;>
          ring
      · simp
    simp_rw [hpt]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum]
    ring
  calc
    η * (1 - 2 * ε) * (∑ j : ι, ℓ j)
      = ∑ j : ι, ℓ j * (η - 2 * (ε * η)) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun j _ => ?_
        ring
    _ ≤ ∑ j : ι, ℓ j * ((∑ p : Bool × Bool × (ι → Bool), if p.1 ≠ p.2.1 then P.prob p else 0) -
          2 * (∑ p : Bool × Bool × (ι → Bool),
            if p.1 ≠ p.2.1 ∧ p.2.2 j ≠ p.2.1 then P.prob p else 0)) := by
        refine Finset.sum_le_sum fun j _ => ?_
        rw [hη_eq]
        exact mul_le_mul_of_nonneg_left (by linarith [hε j]) (hℓ_pos j).le
    _ ≤ expectedLogLoss P_XZ (naivePoolKernel P_XZ) := by rw [← hrewrite]; exact hstep1

private theorem const_ne_const_not {m : ℕ} (hm : 1 ≤ m) (x : Bool) :
    (fun _ : Fin m => x) ≠ (fun _ : Fin m => !x) := by
  intro h
  have h0 := congrFun h ⟨0, hm⟩
  cases x <;> simp at h0

/-- Parametric `m`-clone binary judge family (`1 ≤ m`): uniform `X : Bool`, shared
    binary substrate `W` disagreeing with `X` with probability `η ∈ (0, 1/2)`, and
    `m` identical judges `Z_j = W`. -/
def clonedBinaryJudges (m : ℕ) (hm : 1 ≤ m) (η : ℝ) (hη0 : 0 < η) (hη1 : η < 1 / 2) :
    FinDist (Bool × Unit × (Fin m → Bool)) where
  prob := fun (x, _, z) =>
    if z = (fun _ => x) then (1 - η) / 2
    else if z = (fun _ => !x) then η / 2
    else 0
  nonneg := fun (x, _, z) => by
    dsimp only
    split_ifs <;> linarith
  sum_eq_one := by
    rw [Fintype.sum_prod_type]
    simp_rw [Fintype.sum_prod_type, Fintype.sum_unique]
    have hinner : ∀ x : Bool,
        (∑ z : Fin m → Bool,
          if z = (fun _ => x) then (1 - η) / 2
          else if z = (fun _ => !x) then η / 2
          else 0) = 1 / 2 := by
      intro x
      have hne := const_ne_const_not hm x
      have hsplit : ∀ z : Fin m → Bool,
          (if z = (fun _ => x) then (1 - η) / 2
           else if z = (fun _ => !x) then η / 2
           else 0) =
          (if z = (fun _ => x) then (1 - η) / 2 else 0) +
            (if z = (fun _ => !x) then η / 2 else 0) := by
        intro z
        by_cases h1 : z = (fun _ => x)
        · simp [h1, hne]
        · simp [h1]
      simp_rw [hsplit]
      rw [Finset.sum_add_distrib]
      simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
      ring
    simp_rw [hinner]
    rw [Fintype.sum_bool]
    norm_num

/-- **C8b — Cloned-Judge Convergence Trap (`Ω(m)` Log-Loss vs. Constant Bayes Floor):**
    on `m ≥ 1` cloned judges sharing a binary substrate of error rate `η ∈ (0, 1/2)`:
    1. Every downstream classifier suffers 0–1 Bayes error at least `η`.
    2. True Bayes conditional entropy stays constant at `h₂(η)`.
    3. Naive conditional-independence pooling drives expected log-loss linearly to `+∞`:
       `η · m · ln((1 - η) / η) ≤ expectedLogLoss`. -/
theorem convergence_trap_log_loss_divergence
    (m : ℕ) (hm : 1 ≤ m) (η : ℝ) (hη0 : 0 < η) (hη1 : η < 1 / 2) :
    let P := clonedBinaryJudges m hm η hη0 hη1
    (∀ D : Kernel (Unit × (Fin m → Bool)) Bool,
        η ≤ Pe (D.extend P).margXZ) ∧
      H_cond P = h₂ η ∧
      η * (m : ℝ) * Real.log ((1 - η) / η) ≤
        expectedLogLoss P (naivePoolKernel P) := by
  intro P
  have hneT : (fun _ : Fin m => true) ≠ (fun _ : Fin m => false) := const_ne_const_not hm true
  have hneF : (fun _ : Fin m => false) ≠ (fun _ : Fin m => true) := hneT.symm
  refine ⟨?_, ?_, ?_⟩
  · intro D
    have hPe : Pe (D.extend P).margXZ =
        (D.extend P).margXZ.prob (true, false) + (D.extend P).margXZ.prob (false, true) := by
      simp [Pe, Fintype.sum_prod_type]
    have hsum_z : ∀ (x xhat : Bool),
        (D.extend P).margXZ.prob (x, xhat) =
          ((1 - η) / 2) * D.trans ((), fun _ => x) xhat +
            (η / 2) * D.trans ((), fun _ => !x) xhat := by
      intro x xhat
      have hne := const_ne_const_not hm x
      change (∑ y : Unit × (Fin m → Bool), P.prob (x, y) * D.trans y xhat) = _
      rw [Fintype.sum_prod_type, Fintype.sum_unique]
      have hsplit : ∀ z : Fin m → Bool,
          P.prob (x, (), z) * D.trans ((), z) xhat =
            (if z = (fun _ => x) then ((1 - η) / 2) * D.trans ((), z) xhat else 0) +
              (if z = (fun _ => !x) then (η / 2) * D.trans ((), z) xhat else 0) := by
        intro z
        dsimp only [P, clonedBinaryJudges]
        by_cases h1 : z = (fun _ => x)
        · simp [h1, hne]
        · by_cases h2 : z = (fun _ => !x) <;> simp [h1, h2, hne.symm]
      simp_rw [hsplit]
      rw [Finset.sum_add_distrib]
      simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    rw [hPe, hsum_z true false, hsum_z false true]
    simp only [Bool.not_true, Bool.not_false]
    have hDT : D.trans ((), fun _ => true) true + D.trans ((), fun _ => true) false = 1 := by
      simpa [Fintype.sum_bool] using D.sum_eq_one ((), fun _ => true)
    have hDF : D.trans ((), fun _ => false) true + D.trans ((), fun _ => false) false = 1 := by
      simpa [Fintype.sum_bool] using D.sum_eq_one ((), fun _ => false)
    have hnn1 : 0 ≤ D.trans ((), fun _ => true) false := D.nonneg _ _
    have hnn2 : 0 ≤ D.trans ((), fun _ => false) true := D.nonneg _ _
    nlinarith
  · have hHP : H P = h₂ η + Real.log 2 := by
      have hinner : ∀ x : Bool,
          (∑ z : Fin m → Bool, P.prob (x, (), z) * Real.log (P.prob (x, (), z))) =
            ((1 - η) / 2) * Real.log ((1 - η) / 2) + (η / 2) * Real.log (η / 2) := by
        intro x
        have hne := const_ne_const_not hm x
        have hsplit : ∀ z : Fin m → Bool,
            P.prob (x, (), z) * Real.log (P.prob (x, (), z)) =
              (if z = (fun _ => x) then ((1 - η) / 2) * Real.log ((1 - η) / 2) else 0) +
                (if z = (fun _ => !x) then (η / 2) * Real.log (η / 2) else 0) := by
          intro z
          dsimp only [P, clonedBinaryJudges]
          by_cases h1 : z = (fun _ => x)
          · simp [h1, hne]
          · by_cases h2 : z = (fun _ => !x) <;> simp [h1, h2, hne.symm]
        simp_rw [hsplit]
        rw [Finset.sum_add_distrib]
        simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
      unfold H h₂
      rw [Fintype.sum_prod_type]
      simp_rw [Fintype.sum_prod_type, Fintype.sum_unique, hinner, Fintype.sum_bool]
      rw [Real.log_div (by linarith) (by norm_num), Real.log_div hη0.ne' (by norm_num)]
      ring
    have hHsnd : H P.snd = Real.log 2 := by
      have hsnd_prob : ∀ z : Fin m → Bool,
          P.snd.prob ((), z) =
            (if z = (fun _ => true) then (1 / 2 : ℝ) else 0) +
              (if z = (fun _ => false) then (1 / 2 : ℝ) else 0) := by
        intro z
        change (∑ x : Bool, P.prob (x, (), z)) = _
        rw [Fintype.sum_bool]
        dsimp only [P, clonedBinaryJudges]
        by_cases h1 : z = (fun _ => true)
        · simp only [h1, hneT, ↓reduceIte, Bool.not_false]
          ring
        · by_cases h2 : z = (fun _ => false)
          · simp only [h2, hneF, ↓reduceIte, Bool.not_true]
            ring
          · simp [h1, h2]
      unfold H
      rw [Fintype.sum_prod_type, Fintype.sum_unique]
      have hterm : ∀ z : Fin m → Bool,
          P.snd.prob ((), z) * Real.log (P.snd.prob ((), z)) =
            (if z = (fun _ => true) then (1 / 2 : ℝ) * Real.log (1 / 2) else 0) +
              (if z = (fun _ => false) then (1 / 2 : ℝ) * Real.log (1 / 2) else 0) := by
        intro z
        rw [hsnd_prob z]
        by_cases h1 : z = (fun _ => true)
        · simp [h1, hneT]
        · by_cases h2 : z = (fun _ => false) <;> simp [h1, h2, hneF]
      simp_rw [hterm]
      rw [Finset.sum_add_distrib]
      simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte, one_div, Real.log_inv]
      ring
    unfold H_cond
    rw [hHP, hHsnd]
    ring
  · let P3 : FinDist (Bool × Bool × (Fin m → Bool)) :=
      { prob := fun (x, w, z) =>
          if z = (fun _ => w) then (if w = x then (1 - η) / 2 else η / 2) else 0
        nonneg := fun (x, w, z) => by dsimp only; split_ifs <;> linarith
        sum_eq_one := by
          simp only [Fintype.sum_prod_type, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte,
            Fintype.sum_bool, Bool.true_eq_false, Bool.false_eq_true]
          ring }
    have hmap : P3.map (fun (x, _, z) => (x, (), z)) = P := by
      classical
      ext ⟨x, u, z⟩
      cases u
      simp only [FinDist.map, Fintype.sum_prod_type, Prod.mk.injEq, P3]
      rw [Finset.sum_eq_single x]
      · simp only [true_and]
        have hinner : ∀ w : Bool,
            (∑ z' : Fin m → Bool,
              if z' = z then (if z' = (fun _ => w) then (if w = x then (1 - η) / 2 else η / 2)
                else 0) else 0) =
            if z = (fun _ => w) then (if w = x then (1 - η) / 2 else η / 2) else 0 := by
          intro w
          rw [Finset.sum_eq_single z]
          · simp
          · intro z' _ hne; simp [hne]
          · intro h; exact absurd (Finset.mem_univ _) h
        simp_rw [hinner, Fintype.sum_bool]
        dsimp only [P, clonedBinaryJudges]
        cases x
        · by_cases h1 : z = (fun _ => false)
          · simp [h1, hneF]
          · by_cases h2 : z = (fun _ => true) <;> simp [h1, h2, hneT]
        · by_cases h1 : z = (fun _ => true)
          · simp [h1, hneT]
          · by_cases h2 : z = (fun _ => false) <;> simp [h1, h2, hneF]
      · intro x' _ hne; simp [hne]
      · intro h; exact absurd (Finset.mem_univ _) h
    have hX : ∀ b : Bool, P3.margX.prob b = 1 / 2 := by
      intro b
      change ∑ p : Bool × (Fin m → Bool), P3.prob (b, p) = 1 / 2
      simp only [Fintype.sum_prod_type, P3, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte,
        Fintype.sum_bool]
      cases b <;> simp only [Bool.true_eq_false, Bool.false_eq_true, ↓reduceIte] <;> ring
    have hη_eq : (∑ p : Bool × Bool × (Fin m → Bool), if p.1 ≠ p.2.1 then P3.prob p else 0) = η := by
      simp only [Fintype.sum_prod_type, P3]
      have hinner : ∀ x w : Bool,
          (∑ z : Fin m → Bool,
            if x ≠ w then (if z = (fun _ => w) then (if w = x then (1 - η) / 2 else η / 2) else 0)
            else 0) =
          if x ≠ w then η / 2 else 0 := by
        intro x w
        by_cases hxw : x ≠ w
        · have hwx : w ≠ x := hxw.symm
          simp [hxw, hwx]
        · simp [hxw]
      simp_rw [hinner, Fintype.sum_bool]
      norm_num
    have hη_j_sym : ∀ (j : Fin m) (b : Bool),
        (P3.map (fun (x, _, z) => (x, z j))).prob (b, !b) = η / 2 := by
      intro j b
      classical
      simp only [FinDist.map, Fintype.sum_prod_type, Prod.mk.injEq, P3]
      rw [Finset.sum_eq_single b]
      · simp only [true_and]
        have hinner : ∀ w : Bool,
            (∑ z : Fin m → Bool,
              if z j = !b then (if z = (fun _ => w) then (if w = b then (1 - η) / 2 else η / 2)
                else 0) else 0) =
            if w = !b then η / 2 else 0 := by
          intro w
          rw [Finset.sum_eq_single (fun _ => w)]
          · simp only [↓reduceIte]
            by_cases hw : w = !b
            · simp [hw]
            · simp [hw]
          · intro z _ hne; simp [hne]
          · intro h; exact absurd (Finset.mem_univ _) h
        simp_rw [hinner, Fintype.sum_bool]
        cases b <;> simp
      · intro x' _ hne; simp [hne]
      · intro h; exact absurd (Finset.mem_univ _) h
    have hε : ∀ j : Fin m,
        (∑ p : Bool × Bool × (Fin m → Bool),
          if p.1 ≠ p.2.1 ∧ p.2.2 j ≠ p.2.1 then P3.prob p else 0) ≤ 0 * η := by
      intro j
      have h0 : (∑ p : Bool × Bool × (Fin m → Bool),
          if p.1 ≠ p.2.1 ∧ p.2.2 j ≠ p.2.1 then P3.prob p else 0) = 0 := by
        refine Finset.sum_eq_zero fun ⟨x, w, z⟩ _ => ?_
        dsimp only [P3]
        by_cases hz : z = (fun _ => w)
        · subst hz; simp
        · simp [hz]
      rw [h0, zero_mul]
    have hbound := convergence_trap_noisy_draws P3 η 0 (fun _ => η) hX hη_eq
      (fun _ => ⟨hη0, hη1⟩) hη_j_sym hε
    dsimp only at hbound
    rw [hmap] at hbound
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hbound
    linarith

/-- Recursive `n`-round proxy-RLVR loop condition on `(X_real, (Y, X_sim), T_n)`:
    at every round `t`, both the outgoing policy action `A_t` and the incoming proxy
    verifier/simulator observation `O_t` are conditionally independent of `X_real`
    given `(Y, X_sim)` and prior transcript `T_{t-1}`. -/
def IsProxyRLVRLoop : ∀ {n : ℕ}, FinDist (α × (β × σ) × Transcript δ ω n) → Prop
  | 0, _ => True
  | n + 1, P =>
    let Pr := P.equivMap (roundEquiv α (β × σ) δ ω n)
    IsProxyRLVRLoop Pr.margXY.margXY ∧ Pr.margXY.IsMarkov ∧ Pr.IsMarkov

private theorem proxy_round_prefix_margXY {n : ℕ}
    (Q : FinDist (α × (β × σ) × Transcript δ ω (n + 1))) :
    (Q.equivMap (roundEquiv α (β × σ) δ ω n)).margXY.margXY.margXY = Q.margXY := by
  ext ⟨x, y⟩
  change ∑ t : Transcript δ ω n, ∑ a : δ, ∑ o : ω, Q.prob (x, y, (t, a, o)) =
    ∑ p : Transcript δ ω n × δ × ω, Q.prob (x, y, p)
  simp only [Fintype.sum_prod_type]

private theorem proxy_loop_conservation :
    ∀ {n : ℕ} (Q : FinDist (α × (β × σ) × Transcript δ ω n)),
      IsProxyRLVRLoop Q → I Q = I Q.margXY
  | 0, Q, _ => by
    have hEq : Q.margXY =
        Q.equivMap (Equiv.prodCongr (Equiv.refl α) (Equiv.prodPUnit (β × σ))) := by
      ext ⟨x, y⟩
      change ∑ _ : PUnit, Q.prob (x, y, PUnit.unit) = Q.prob (x, y, PUnit.unit)
      simp
    rw [hEq]
    exact (I_equivMap_snd (Equiv.prodPUnit (β × σ)) Q).symm
  | n + 1, Q, ⟨hPrev, hAct, hObs⟩ => by
    let Pr := Q.equivMap (roundEquiv α (β × σ) δ ω n)
    let eSnd : ((β × σ) × Transcript δ ω (n + 1)) ≃ (((β × σ) × Transcript δ ω n) × δ) × ω :=
      { toFun := fun (y, (t, a, o)) => (((y, t), a), o)
        invFun := fun (((y, t), a), o) => (y, (t, a, o))
        left_inv := fun (_, (_, _, _)) => rfl
        right_inv := fun (((_, _), _), _) => rfl }
    have hIPr : I Pr = I Q := I_equivMap_snd eSnd Q
    have h1 : I Pr = I Pr.margXY := (synthetic_augmentation_zero_gain Pr hObs).1
    have h2 : I Pr.margXY = I Pr.margXY.margXY :=
      (synthetic_augmentation_zero_gain Pr.margXY hAct).1
    have h3 : I Pr.margXY.margXY = I Pr.margXY.margXY.margXY :=
      proxy_loop_conservation Pr.margXY.margXY hPrev
    have hmarg : Pr.margXY.margXY.margXY = Q.margXY := proxy_round_prefix_margXY Q
    rw [hmarg] at h3
    linarith

/-- **C9 — Multi-Round Proxy / Simulator Saturation (Information-Theoretic Goodhart Law):**
    across *any* `n : ℕ` adaptive RLVR / search rounds querying a proxy oracle/simulator
    `X_sim` (`IsProxyRLVRLoop P.margXY`, `P.IsMarkov`), total empirical mutual information
    gain about `X_real` beyond `Y` is uniformly capped by `I(X_real; X_sim | Y)` —
    eliminating the `O(n)` growth of Paper 1's `multi_round_action_observation_conservation` —
    and residual uncertainty stays floored at `H(X_real | Y, X_sim)`. -/
theorem proxy_simulator_saturation {n : ℕ}
    (P : FinDist (α × ((β × σ) × Transcript δ ω n) × γ))
    (hProxy : IsProxyRLVRLoop P.margXY) (hZ : P.IsMarkov) :
    I P.margXZ - I P.margX_Y.margXY ≤ I_cond P.margX_Y ∧
      H_cond P.margX_Y ≤ H_cond P.margXZ := by
  have hdpi : I P.margXZ ≤ I P.margXY := mi_dpi P hZ
  have hsat : I P.margXY = I P.margX_Y := proxy_loop_conservation P.margXY hProxy
  have hchain : I P.margX_Y = I P.margX_Y.margXY + I_cond P.margX_Y := I_chain_rule P.margX_Y
  have h1 := I_eq_H_sub_H_cond P.margXZ
  have h2 := I_eq_H_sub_H_cond P.margX_Y
  have hfst1 : P.margXZ.fst = P.margX := P.margXZ_fst
  have hfst2 : P.margX_Y.fst = P.margX :=
    P.margXY.margXY_fst.trans P.margXY_fst
  rw [hfst1] at h1
  rw [hfst2] at h2
  exact ⟨by linarith, by linarith⟩

/-- **C10 — Intra-Substrate Multi-Sample Recovery vs. Substrate-Ceiling Separation Witness:**
    there exists a finite system `(X, (W₁, W₂), (Z₁, Z₂))` where `Z₁, Z₂` are two
    conditionally i.i.d. draws from a single stochastic kernel `K` on `W₁` alone
    (`X → W₁ → (Z₁, Z₂)`), such that multi-sample single-substrate inference strictly
    recovers additional Shannon MI up to `W₁` (`I(X; Z₁) < I(X; Z₁, Z₂) ≤ I(X; W₁)`),
    while complementary substrates strictly surpass the single-substrate ceiling
    (`I(X; W₁) < I(X; W₁, W₂)`). -/
theorem refinery_vs_substrate_separation_witness :
    ∃ (P_XW : FinDist ((Bool × Bool) × (Bool × Bool))) (K : Kernel Bool (Option Bool)),
      let K2 : Kernel (Bool × Bool) (Option Bool × Option Bool) :=
        { trans := fun (w₁, _) (z₁, z₂) => K.trans w₁ z₁ * K.trans w₁ z₂
          nonneg := fun (w₁, _) (z₁, z₂) => mul_nonneg (K.nonneg w₁ z₁) (K.nonneg w₁ z₂)
          sum_eq_one := fun (w₁, _) => by
            rw [Fintype.sum_prod_type]
            simp_rw [← Finset.mul_sum, K.sum_eq_one, mul_one]
            exact K.sum_eq_one w₁ }
      let P := K2.extend P_XW
      (P.map (fun (x, (w₁, _), z) => (x, w₁, z))).IsMarkov ∧
      I (P.map (fun (x, _, (z₁, _)) => (x, z₁))) < I P.margXZ ∧
      I P.margXZ ≤ I (P.map (fun (x, (w₁, _), _) => (x, w₁))) ∧
      I (P.map (fun (x, (w₁, _), _) => (x, w₁))) < I P.margXY := by
  let P_XW : FinDist ((Bool × Bool) × (Bool × Bool)) :=
    { prob := fun ((x₁, x₂), (w₁, w₂)) => if x₁ = w₁ ∧ x₂ = w₂ then (1 / 4 : ℝ) else 0
      nonneg := fun ((_, _), (_, _)) => by dsimp only; split_ifs <;> norm_num
      sum_eq_one := by
        simp only [Fintype.sum_prod_type, Fintype.sum_bool]
        norm_num }
  let K : Kernel Bool (Option Bool) :=
    { trans := fun w z =>
        match z with
        | none => 1 / 2
        | some b => if b = w then 1 / 2 else 0
      nonneg := fun w z => by
        cases z with
        | none => norm_num
        | some b => dsimp only; split_ifs <;> norm_num
      sum_eq_one := fun w => by
        rw [Fintype.sum_option, Fintype.sum_bool]
        cases w <;> norm_num }
  refine ⟨P_XW, K, ?_⟩
  dsimp only
  let K2 : Kernel (Bool × Bool) (Option Bool × Option Bool) :=
    { trans := fun (w₁, _) (z₁, z₂) => K.trans w₁ z₁ * K.trans w₁ z₂
      nonneg := fun (w₁, _) (z₁, z₂) => mul_nonneg (K.nonneg w₁ z₁) (K.nonneg w₁ z₂)
      sum_eq_one := fun (w₁, _) => by
        rw [Fintype.sum_prod_type]
        simp_rw [← Finset.mul_sum, K.sum_eq_one, mul_one]
        exact K.sum_eq_one w₁ }
  let P := K2.extend P_XW
  let K1 : Kernel Bool (Option Bool × Option Bool) :=
    { trans := fun w₁ (z₁, z₂) => K.trans w₁ z₁ * K.trans w₁ z₂
      nonneg := fun w₁ (z₁, z₂) => mul_nonneg (K.nonneg w₁ z₁) (K.nonneg w₁ z₂)
      sum_eq_one := fun w₁ => by
        rw [Fintype.sum_prod_type]
        simp_rw [← Finset.mul_sum, K.sum_eq_one, mul_one]
        exact K.sum_eq_one w₁ }
  have hQ_eq : P.map (fun (x, (w₁, _), z) => (x, w₁, z)) =
      K1.extend (P_XW.map (fun (x, (w₁, _)) => (x, w₁))) := by
    classical
    ext ⟨x, w₁, z⟩
    simp only [FinDist.map, Kernel.extend]
    trans (∑ w₂ : Bool, P_XW.prob (x, (w₁, w₂))) * K1.trans w₁ z
    · rw [Fintype.sum_prod_type, Finset.sum_eq_single x]
      · rw [Fintype.sum_prod_type, Fintype.sum_prod_type, Finset.sum_eq_single w₁]
        · rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun w₂ _ => ?_
          rw [Finset.sum_eq_single z]
          · simp [P, K2, K1, Kernel.extend]
          · intro z' _ hne; simp [hne]
          · intro h; exact absurd (Finset.mem_univ _) h
        · intro w₁' _ hne
          refine Finset.sum_eq_zero fun w₂ _ => Finset.sum_eq_zero fun z' _ => ?_
          simp [hne]
        · intro h; exact absurd (Finset.mem_univ _) h
      · intro x' _ hne
        refine Finset.sum_eq_zero fun p _ => ?_
        simp [hne]
      · intro h; exact absurd (Finset.mem_univ _) h
    · congr 1
      symm
      rw [Fintype.sum_prod_type, Finset.sum_eq_single x]
      · rw [Fintype.sum_prod_type, Finset.sum_eq_single w₁]
        · simp
        · intro w₁' _ hne
          refine Finset.sum_eq_zero fun w₂ _ => ?_
          simp [hne]
        · intro h; exact absurd (Finset.mem_univ _) h
      · intro x' _ hne
        refine Finset.sum_eq_zero fun w _ => ?_
        simp [hne]
      · intro h; exact absurd (Finset.mem_univ _) h
  have hMarkov : (P.map (fun (x, (w₁, _), z) => (x, w₁, z))).IsMarkov := by
    rw [hQ_eq]
    exact K1.extend_isMarkov _
  have hdpi : I P.margXZ ≤ I (P.map (fun (x, (w₁, _), _) => (x, w₁))) := by
    have h := mi_dpi (P.map (fun (x, (w₁, _), z) => (x, w₁, z))) hMarkov
    have hXZ : (P.map (fun (x, (w₁, _), z) => (x, w₁, z))).margXZ = P.margXZ := by
      rw [margXZ_eq_map, map_comp, margXZ_eq_map]
      rfl
    have hXY : (P.map (fun (x, (w₁, _), z) => (x, w₁, z))).margXY =
        P.map (fun (x, (w₁, _), _) => (x, w₁)) := by
      rw [margXY_eq_map, map_comp]
      rfl
    rwa [hXZ, hXY] at h
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hlog2 : Real.log (1 / 2 : ℝ) = -Real.log 2 := by rw [one_div, Real.log_inv]
  have hlog4 : Real.log (1 / 4 : ℝ) = -2 * Real.log 2 := by
    rw [show (1 / 4 : ℝ) = ((2 : ℝ) ^ 2)⁻¹ by norm_num, Real.log_inv, Real.log_pow]; ring
  have hlog8 : Real.log (1 / 8 : ℝ) = -3 * Real.log 2 := by
    rw [show (1 / 8 : ℝ) = ((2 : ℝ) ^ 3)⁻¹ by norm_num, Real.log_inv, Real.log_pow]; ring
  have hlog16 : Real.log (1 / 16 : ℝ) = -4 * Real.log 2 := by
    rw [show (1 / 16 : ℝ) = ((2 : ℝ) ^ 4)⁻¹ by norm_num, Real.log_inv, Real.log_pow]; ring
  have hP_margXY : P.margXY = P_XW := K2.extend_margXY P_XW
  have hI_XY : I P.margXY = 2 * Real.log 2 := by
    rw [hP_margXY]
    simp only [I, H, FinDist.fst, FinDist.snd, P_XW, Fintype.sum_prod_type, Fintype.sum_bool]
    norm_num [hlog4]
    ring
  have hP_XW1_prob : ∀ (x₁ x₂ w₁ : Bool),
      (P.map (fun (x, (w₁, _), _) => (x, w₁))).prob ((x₁, x₂), w₁) =
        if x₁ = w₁ then (1 / 4 : ℝ) else 0 := by
    intro x₁ x₂ w₁
    have hEq : P.map (fun (x, (w₁, _), _) => (x, w₁)) = P_XW.map (fun (x, (w₁, _)) => (x, w₁)) := by
      have h1 : P.map (fun (x, (w₁, _), _) => (x, w₁)) =
          P.margXY.map (fun (x, (w₁, _)) => (x, w₁)) := by
        rw [margXY_eq_map, map_comp]
        rfl
      rw [h1, hP_margXY]
    rw [hEq]
    cases x₁ <;> cases x₂ <;> cases w₁ <;>
      simp [FinDist.map, P_XW, Fintype.sum_prod_type]
  have hI_XW1 : I (P.map (fun (x, (w₁, _), _) => (x, w₁))) = Real.log 2 := by
    simp only [I, H, FinDist.fst, FinDist.snd, Fintype.sum_prod_type, Fintype.sum_bool, hP_XW1_prob]
    norm_num [hlog2, hlog4]
    ring
  have hP_margXZ_prob : ∀ (x₁ x₂ : Bool) (z₁ z₂ : Option Bool),
      P.margXZ.prob ((x₁, x₂), (z₁, z₂)) = (1 / 4 : ℝ) * (K.trans x₁ z₁ * K.trans x₁ z₂) := by
    intro x₁ x₂ z₁ z₂
    simp only [FinDist.margXZ, P, K2, Kernel.extend, P_XW, Fintype.sum_prod_type, Fintype.sum_bool]
    cases x₁ <;> cases x₂ <;> simp
  have hP_XZ1_prob : ∀ (x₁ x₂ : Bool) (z₁ : Option Bool),
      (P.map (fun (x, _, (z₁, _)) => (x, z₁))).prob ((x₁, x₂), z₁) =
        (1 / 4 : ℝ) * K.trans x₁ z₁ := by
    intro x₁ x₂ z₁
    have hEq : P.map (fun (x, _, (z₁, _)) => (x, z₁)) =
        P.margXZ.map (fun (x, (z₁, _)) => (x, z₁)) := by
      rw [margXZ_eq_map, map_comp]
      rfl
    rw [hEq]
    classical
    simp only [FinDist.map, Fintype.sum_prod_type, Prod.mk.injEq, hP_margXZ_prob]
    rw [Finset.sum_eq_single x₁]
    · rw [Finset.sum_eq_single x₂]
      · rw [Finset.sum_eq_single z₁]
        · simp only [true_and, ↓reduceIte, ← Finset.mul_sum, K.sum_eq_one, mul_one]
        · intro z₁' _ hne; simp [hne]
        · intro h; exact absurd (Finset.mem_univ _) h
      · intro x₂' _ hne; simp [hne]
      · intro h; exact absurd (Finset.mem_univ _) h
    · intro x₁' _ hne; simp [hne]
    · intro h; exact absurd (Finset.mem_univ _) h
  have hI_XZ1 : I (P.map (fun (x, _, (z₁, _)) => (x, z₁))) = (1 / 2) * Real.log 2 := by
    simp only [I, H, FinDist.fst, FinDist.snd, Fintype.sum_prod_type, Fintype.sum_option,
      Fintype.sum_bool, hP_XZ1_prob, K]
    norm_num [hlog2, hlog4, hlog8]
    ring
  have hI_XZ : I P.margXZ = (3 / 4) * Real.log 2 := by
    simp only [I, H, FinDist.fst, FinDist.snd, Fintype.sum_prod_type, Fintype.sum_option,
      Fintype.sum_bool, hP_margXZ_prob, K]
    norm_num [hlog4, hlog8, hlog16]
    ring
  exact ⟨hMarkov, by linarith, hdpi, by linarith⟩

end

end Aggregation
