import Grounding.GroundingBounds

/-!
# Grounding.Refinery — The Refinery Law: Bounded-Observer Gain Under a Hard Ceiling

Formalizes both halves of the refinery law (connected to Xu et al., ICLR 2020,
*A Theory of Usable Information Under Computational Constraints*):

1. **The ceiling (`log_loss_refinery_ceiling`):** for any ungrounded computation
   `X → Y → Z` and any downstream probabilistic predictor `q(x | z)` covering
   the support of `(X, Z)`, expected log-loss is bounded below by `H(X | Y)`.
   The ceiling benchmarks against the true marginal prior `H(X)`, matching
   Xu et al.'s $\mathcal{V}$-information when the predictive family
   $\mathcal{V}$ contains the marginal prior $P_X$.
2. **Refinement gain (`refinery_gain_witness`):** a 4-state XOR witness over a
   single unified representation space `Bool × Bool` with a single-coordinate
   observability restriction (`SingleCoord`) proves deterministic computation
   `Z = (xor Y.1 Y.2, Y.2)` strictly reduces log-loss for downstream
   single-coordinate consumers (from at least `ln 2` down to `0`) while leaving
   Shannon mutual information completely unchanged (`I(X; Z) = I(X; Y) = ln 2`).
-/

namespace Grounding

noncomputable section

variable {α β γ : Type*} [Fintype α] [Fintype β] [Fintype γ]

/-- Expected log-loss (cross-entropy) of a conditional predictor `q(x | z)`
    against a joint distribution `P(x, z)`, in nats. Meaningful under
    `CoversSupport P q`: outside that hypothesis, `Real.log 0 = 0` zeroes out
    infinite cross-entropy penalties. -/
def expectedLogLoss (P : FinDist (α × γ)) (q : Kernel γ α) : ℝ :=
  - ∑ x : α, ∑ z : γ, P.prob (x, z) * Real.log (q.trans z x)

/-- Support coverage: `q(x | z)` assigns positive probability to every pair
    `(x, z)` occurring with positive probability under `P`. Prevents the
    `Real.log 0 = 0` artifact from masking infinite cross-entropy. -/
def CoversSupport (P : FinDist (α × γ)) (q : Kernel γ α) : Prop :=
  ∀ x z, q.trans z x = 0 → P.prob (x, z) = 0

/-- **Cross-entropy lower bound:** no well-supported predictor `q(x | z)` beats
    the true conditional entropy `H(X | Z)`. -/
theorem expectedLogLoss_ge_H_cond (P : FinDist (α × γ)) (q : Kernel γ α)
    (hcov : CoversSupport P q) :
    H_cond P ≤ expectedLogLoss P q := by
  let Q : FinDist (α × γ) :=
    { prob := fun (x, z) => P.snd.prob z * q.trans z x
      nonneg := fun (x, z) => mul_nonneg (P.snd.nonneg z) (q.nonneg z x)
      sum_eq_one := by
        rw [Fintype.sum_prod_type, Finset.sum_comm]
        simp_rw [← Finset.mul_sum, q.sum_eq_one, mul_one]
        exact P.snd.sum_eq_one }
  have hAC : P.AbsCont Q := by
    rintro ⟨x, z⟩ h0
    rcases mul_eq_zero.mp h0 with hz | hq
    · have hle : P.prob (x, z) ≤ P.snd.prob z :=
        Finset.single_le_sum (fun x' _ => P.nonneg (x', z)) (Finset.mem_univ x)
      linarith [P.nonneg (x, z)]
    · exact hcov x z hq
  have hkl : 0 ≤ kl P Q := kl_nonneg hAC
  have hkl_eq : kl P Q = expectedLogLoss P q - H_cond P := by
    unfold kl expectedLogLoss H_cond H
    simp_rw [Fintype.sum_prod_type]
    have hterm : ∀ x z,
        P.prob (x, z) * Real.log (P.prob (x, z) / Q.prob (x, z)) =
          P.prob (x, z) * Real.log (P.prob (x, z)) -
            P.prob (x, z) * Real.log (P.snd.prob z) -
            P.prob (x, z) * Real.log (q.trans z x) := by
      intro x z
      by_cases hp : P.prob (x, z) = 0
      · simp [hp]
      · have hQ : Q.prob (x, z) ≠ 0 := fun h0 => hp (hAC (x, z) h0)
        rcases mul_ne_zero_iff.mp hQ with ⟨hz, hq⟩
        show P.prob (x, z) * Real.log (P.prob (x, z) / (P.snd.prob z * q.trans z x)) = _
        rw [Real.log_div hp hQ, Real.log_mul hz hq]
        ring
    simp_rw [hterm, Finset.sum_sub_distrib]
    have hsnd : (∑ x : α, ∑ z : γ, P.prob (x, z) * Real.log (P.snd.prob z)) =
        ∑ z : γ, P.snd.prob z * Real.log (P.snd.prob z) := by
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun z _ => by rw [← Finset.sum_mul]; rfl
    rw [hsnd]
    ring
  linarith

/-- **The Refinery Ceiling:** for any ungrounded system
    `X → Y → Z` and any downstream predictor `q(x | z)` covering the support of
    `(X, Z)`, expected log-loss is at least `H(X | Y)`, and usable log-score
    gain over the marginal prior `H(X)` never exceeds `I(X; Y)`. -/
theorem log_loss_refinery_ceiling (P : FinDist (α × β × γ)) (hmarkov : P.IsMarkov)
    (q : Kernel γ α) (hcov : CoversSupport P.margXZ q) :
    H_cond P.margXY ≤ expectedLogLoss P.margXZ q ∧
      H P.margX - expectedLogLoss P.margXZ q ≤ I P.margXY := by
  have h1 : H_cond P.margXY ≤ expectedLogLoss P.margXZ q :=
    le_trans (cond_entropy_dpi P hmarkov) (expectedLogLoss_ge_H_cond P.margXZ q hcov)
  refine ⟨h1, ?_⟩
  unfold I H_cond at *
  rw [P.margXY_fst]
  linarith

/-- A predictor on `Bool × Bool` that reads only one coordinate (either the first or the second). -/
def SingleCoord (q : Kernel (Bool × Bool) Bool) : Prop :=
  (∀ a b₁ b₂ x, q.trans (a, b₁) x = q.trans (a, b₂) x) ∨
  (∀ a₁ a₂ b x, q.trans (a₁, b) x = q.trans (a₂, b) x)

/-- Constructive 4-state XOR witness on a unified representation space `Bool × Bool`:
    `Y = (A, B)` uniform on `Bool × Bool`, `X = xor A B`, `Z = (xor A B, B)`. -/
def xorRefineryDist : FinDist (Bool × (Bool × Bool) × (Bool × Bool)) where
  prob
    | (x, (a, b), (z₁, z₂)) =>
      if x = xor a b ∧ z₁ = xor a b ∧ z₂ = b then (1 / 4 : ℝ) else 0
  nonneg
    | (_, (_, _), (_, _)) => by dsimp only; split_ifs <;> norm_num
  sum_eq_one := by
    simp only [Fintype.sum_prod_type, Fintype.sum_bool]
    norm_num

private theorem xorRefineryDist_margXY (x : Bool) (p : Bool × Bool) :
    xorRefineryDist.margXY.prob (x, p) = if x = xor p.1 p.2 then (1 / 4 : ℝ) else 0 := by
  rcases p with ⟨a, b⟩
  cases x <;> cases a <;> cases b <;>
    simp [FinDist.margXY, xorRefineryDist, Fintype.sum_prod_type]

private theorem xorRefineryDist_margXZ (x : Bool) (z : Bool × Bool) :
    xorRefineryDist.margXZ.prob (x, z) = if x = z.1 then (1 / 4 : ℝ) else 0 := by
  rcases z with ⟨z₁, z₂⟩
  cases x <;> cases z₁ <;> cases z₂ <;>
    simp [FinDist.margXZ, xorRefineryDist, Fintype.sum_prod_type]

private theorem singleCoord_ge_log_two (q : Kernel (Bool × Bool) Bool)
    (hcov : CoversSupport xorRefineryDist.margXY q)
    (proj : Bool × Bool → Bool) (emb : Bool → Bool × Bool)
    (hproj : proj = Prod.fst ∨ proj = Prod.snd)
    (hdep : ∀ p x, q.trans p x = q.trans (emb (proj p)) x) :
    Real.log 2 ≤ expectedLogLoss xorRefineryDist.margXY q := by
  let P' : FinDist (Bool × Bool) := xorRefineryDist.margXY.map (fun (x, p) => (x, proj p))
  let q' : Kernel Bool Bool :=
    { trans := fun c x => q.trans (emb c) x
      nonneg := fun c x => q.nonneg (emb c) x
      sum_eq_one := fun c => q.sum_eq_one (emb c) }
  have hP'_unif : ∀ x c, P'.prob (x, c) = 1 / 4 := by
    intro x c
    rcases hproj with rfl | rfl <;>
      cases x <;> cases c <;>
      simp [P', FinDist.map, xorRefineryDist_margXY, Fintype.sum_prod_type]
  have hcov' : CoversSupport P' q' := by
    intro x c hz
    have ⟨p, hp, hx⟩ : ∃ p : Bool × Bool, proj p = c ∧ x = xor p.1 p.2 := by
      rcases hproj with rfl | rfl
      · exact ⟨(c, xor x c), rfl, by cases x <;> cases c <;> rfl⟩
      · exact ⟨(xor x c, c), rfl, by cases x <;> cases c <;> rfl⟩
    have h0 := hcov x p (by rwa [hdep p x, hp])
    simp [xorRefineryDist_margXY, hx] at h0
  have hloss : expectedLogLoss xorRefineryDist.margXY q = expectedLogLoss P' q' := by
    unfold expectedLogLoss
    congr 1
    refine Finset.sum_congr rfl fun x _ => ?_
    rcases hproj with rfl | rfl <;>
      simp only [q', hP'_unif, xorRefineryDist_margXY, Fintype.sum_prod_type, Fintype.sum_bool] <;>
      simp only [hdep (false, false) x, hdep (false, true) x,
        hdep (true, false) x, hdep (true, true) x] <;>
      cases x <;> norm_num; ring
  have hHcond : H_cond P' = Real.log 2 := by
    have hlog2 : Real.log (1 / 2 : ℝ) = -Real.log 2 := by rw [one_div, Real.log_inv]
    have hlog4 : Real.log (1 / 4 : ℝ) = -2 * Real.log 2 := by
      rw [show (1 / 4 : ℝ) = ((2 : ℝ) ^ 2)⁻¹ by norm_num, Real.log_inv, Real.log_pow]; ring
    simp only [H_cond, H, FinDist.snd, hP'_unif, Fintype.sum_prod_type, Fintype.sum_bool]
    norm_num [hlog2, hlog4]
    ring
  calc
    Real.log 2 = H_cond P' := hHcond.symm
    _ ≤ expectedLogLoss P' q' := expectedLogLoss_ge_H_cond P' q' hcov'
    _ = expectedLogLoss xorRefineryDist.margXY q := hloss.symm

/-- **The Refinery Gain Witness ("Is a Refinery"):** on `xorRefineryDist`,
    1. `X → Y → Z` is a closed Markov chain (`Z = (xor Y.1 Y.2, Y.2)` uses no external channel);
    2. every well-supported single-coordinate predictor on `Y` suffers log-loss
       at least `ln 2` (zero usable gain over a fair coin flip);
    3. after the deterministic computation `Z = (xor Y.1 Y.2, Y.2)`, a
       single-coordinate predictor from the **exact same** `SingleCoord` family
       achieves `0` log-loss (full usable gain `ln 2`);
    4. Shannon mutual information never changed (`I(X; Z) = I(X; Y) = ln 2`). -/
theorem refinery_gain_witness :
    xorRefineryDist.IsMarkov ∧
    (∀ q₁ : Kernel (Bool × Bool) Bool,
      CoversSupport xorRefineryDist.margXY q₁ →
      SingleCoord q₁ →
      Real.log 2 ≤ expectedLogLoss xorRefineryDist.margXY q₁) ∧
    (∃ q₂ : Kernel (Bool × Bool) Bool,
      SingleCoord q₂ ∧
      CoversSupport xorRefineryDist.margXZ q₂ ∧
      expectedLogLoss xorRefineryDist.margXZ q₂ = 0) ∧
    (I xorRefineryDist.margXZ = I xorRefineryDist.margXY ∧
      I xorRefineryDist.margXY = Real.log 2) := by
  have hlog2 : Real.log (1 / 2 : ℝ) = -Real.log 2 := by rw [one_div, Real.log_inv]
  have hlog4 : Real.log (1 / 4 : ℝ) = -2 * Real.log 2 := by
    rw [show (1 / 4 : ℝ) = ((2 : ℝ) ^ 2)⁻¹ by norm_num, Real.log_inv, Real.log_pow]; ring
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro x ⟨a, b⟩ ⟨z₁, z₂⟩
    have hYZ : xorRefineryDist.margYZ.prob ((a, b), (z₁, z₂)) =
        if z₁ = xor a b ∧ z₂ = b then (1 / 4 : ℝ) else 0 := by
      cases a <;> cases b <;> cases z₁ <;> cases z₂ <;>
        simp [FinDist.margYZ, FinDist.snd, xorRefineryDist]
    have hY : xorRefineryDist.margY.prob (a, b) = 1 / 4 := by
      cases a <;> cases b <;>
        simp [FinDist.margY, FinDist.fst, FinDist.snd, xorRefineryDist, Fintype.sum_prod_type]
    rw [xorRefineryDist_margXY, hYZ, hY]
    show (if x = xor a b ∧ z₁ = xor a b ∧ z₂ = b then (1 / 4 : ℝ) else 0) * (1 / 4) = _
    by_cases hx : x = xor a b <;> by_cases hz : z₁ = xor a b ∧ z₂ = b <;> simp [hx, hz]
  · intro q₁ hcov hdep
    rcases hdep with hfst | hsnd
    · exact singleCoord_ge_log_two q₁ hcov Prod.fst (fun a => (a, false)) (Or.inl rfl)
        (fun p x => hfst p.1 p.2 false x)
    · exact singleCoord_ge_log_two q₁ hcov Prod.snd (fun b => (false, b)) (Or.inr rfl)
        (fun p x => hsnd p.1 false p.2 x)
  · refine ⟨Kernel.deterministic Prod.fst, Or.inl (fun _ _ _ _ => rfl), ?_, ?_⟩
    · intro x ⟨z₁, z₂⟩ hz
      simp only [Kernel.deterministic, xorRefineryDist_margXZ] at hz ⊢
      by_cases hx : z₁ = x
      · simp [hx] at hz
      · simp [Ne.symm hx]
    · simp only [expectedLogLoss, Kernel.deterministic, xorRefineryDist_margXZ,
        Fintype.sum_prod_type, Fintype.sum_bool]
      norm_num
  · have hI_XY : I xorRefineryDist.margXY = Real.log 2 := by
      simp only [I, H, FinDist.fst, FinDist.snd, xorRefineryDist_margXY,
        Fintype.sum_prod_type, Fintype.sum_bool]
      norm_num [hlog2, hlog4]
      ring
    have hI_XZ : I xorRefineryDist.margXZ = Real.log 2 := by
      simp only [I, H, FinDist.fst, FinDist.snd, xorRefineryDist_margXZ,
        Fintype.sum_prod_type, Fintype.sum_bool]
      norm_num [hlog2, hlog4]
      ring
    exact ⟨by rw [hI_XZ, hI_XY], hI_XY⟩

end

end Grounding
