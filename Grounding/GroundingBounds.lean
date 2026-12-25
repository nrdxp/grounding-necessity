import Grounding.InfoTheory

/-!
# Grounding.GroundingBounds — MI-DPI, Side-Channel Conservation, and Synthetic Non-Expansion

The core information-conservation bounds on closed statistical models (in nats;
all linear inequalities scale identically in bits):

* `mi_dpi` — if `X → Y → Z`, then `I(X; Z) ≤ I(X; Y)`.
* `of_kernel_with_cond_indep_noise` — generalizes `of_kernel_with_noise` from
  joint independence `R ⊥ (X, Y)` to conditional closure `I(X; R | Y) = 0`,
  collapsing `Z = f(Y, R)` into a stochastic kernel `K : Kernel β γ`.
* `cond_entropy_dpi` — equivalently, `H(X | Y) ≤ H(X | Z)`.
* `synthetic_augmentation_zero_gain` — if `X → Y → Z`, retaining `Y` alongside
  synthetic output `Z` adds zero mutual information: `I(X; Y, Z) = I(X; Y)` and
  `H(X | Y, Z) = H(X | Y)`.
* `side_channel_conservation` — for `X → (Y, E) → Z`, every nat (equivalently,
  bit) gained above the corpus must be paid for by the external channel `E`:
  `I(X; Z) - I(X; Y) ≤ I(X; E | Y)`.
* `grounding_necessity` — strict information gain `I(X; Z) > I(X; Y)` forces
  `I(X; E | Y) > 0`.
* `channel_capacity_ceiling` — a finite external channel `ε` supplies at most
  `ln |ε|` nats of information gain.
* `action_observation_conservation` — in a 1-round action–observation loop
  (`X → Y → A` and `X → ((Y, A), O) → Z`), outgoing closed actions contribute
  `0` bits and empirical gain is bounded by `I(X; O | Y, A) ≤ ln |ω|`.
* `multi_round_action_observation_conservation` — inductive `n`-round adaptive
  extension (action-conditioned directed-information conservation): across `n`
  adaptive rounds where each outgoing action `A_t` satisfies `X → (Y, T_{t-1}) → A_t`
  and `X → (Y, T_n) → Z`, outgoing actions contribute `0` nats and
  `I(X; Z) - I(X; Y) ≤ ∑_{t=1}^n I(X; O_t | Y, T_{t-1}, A_t) ≤ n · ln |ω|`.
* `synthetic_chain_mi_mono` — extending a memoryless replacement chain of
  ungrounded synthetic generations never increases mutual information with `X`.
-/

namespace Grounding

noncomputable section

variable {α β ε γ δ ω : Type*}
variable [Fintype α] [Fintype β] [Fintype ε] [Fintype γ] [Fintype δ] [Fintype ω]

/-- **Mutual Information Data Processing Inequality:** if `X → Y → Z`, then
    no ungrounded processing can increase mutual information with `X`. -/
theorem mi_dpi (P : FinDist (α × β × γ)) (h : P.IsMarkov) :
    I P.margXZ ≤ I P.margXY := by
  have h1 := I_chain_rule P
  have h2 := I_chain_rule_swap P
  have h0 := I_cond_eq_zero_of_isMarkov h
  have hnn := I_cond_nonneg P.swapLast
  linarith

/-- **Conditional Entropy DPI:** ungrounded post-processing never reduces
    conditional uncertainty about `X`: `H(X | Y) ≤ H(X | Z)`. -/
theorem cond_entropy_dpi (P : FinDist (α × β × γ)) (h : P.IsMarkov) :
    H_cond P.margXY ≤ H_cond P.margXZ := by
  have hdpi := mi_dpi P h
  have h1 := I_eq_H_sub_H_cond P.margXY
  have h2 := I_eq_H_sub_H_cond P.margXZ
  rw [P.margXY_fst] at h1
  rw [P.margXZ_fst] at h2
  linarith

/-- **Synthetic augmentation adds zero mutual information:** under `X → Y → Z`,
    even retaining the entire real corpus `Y` alongside synthetic output `Z`
    yields `I(X; (Y, Z)) = I(X; Y)` and `H(X | (Y, Z)) = H(X | Y)`. -/
theorem synthetic_augmentation_zero_gain (P : FinDist (α × β × γ)) (h : P.IsMarkov) :
    I P = I P.margXY ∧ H_cond P = H_cond P.margXY := by
  have hI : I P = I P.margXY := by
    rw [I_chain_rule P, I_cond_eq_zero_of_isMarkov h, add_zero]
  refine ⟨hI, ?_⟩
  have h1 := I_eq_H_sub_H_cond P
  have h2 := I_eq_H_sub_H_cond P.margXY
  rw [P.margXY_fst] at h2
  linarith

/-- **Side-Channel Conservation:** on a joint law `P` over `(X, (Y, E), Z)`
    satisfying the Markov chain `X → (Y, E) → Z`, any mutual information gain
    about reality `X` beyond the corpus `Y` is bounded above nat-for-nat
    (equivalently, bit-for-bit) by the conditional mutual information supplied
    by the external grounding channel `E`:
    `I(X; Z) - I(X; Y) ≤ I(X; E | Y)`.

    Note: this theorem takes `P.IsMarkov` as an explicit hypothesis; for an
    interactive system, `E` must be modeled (e.g., as the full interaction
    transcript with independent internal randomness) so that `X → (Y, E) → Z`
    satisfies `IsMarkov`. -/
theorem side_channel_conservation (P : FinDist (α × (β × ε) × γ)) (h : P.IsMarkov) :
    I P.margXZ - I P.margX_Y ≤ I_cond P.margXYE := by
  have hdpi := mi_dpi P h
  have hchain := I_chain_rule P.margXYE
  linarith

/-- **Grounding Necessity:** strictly surpassing the corpus's mutual information
    with reality (`I(X; Z) > I(X; Y)`) requires a strictly informative external
    grounding channel (`I(X; E | Y) > 0`). -/
theorem grounding_necessity (P : FinDist (α × (β × ε) × γ)) (h : P.IsMarkov)
    (hgain : I P.margX_Y < I P.margXZ) :
    0 < I_cond P.margXYE := by
  linarith [side_channel_conservation P h]

/-- **Channel-capacity ceiling:** an external grounding channel taking values in
    finite alphabet `ε` supplies at most `ln |ε|` nats of information gain. -/
theorem channel_capacity_ceiling (P : FinDist (α × (β × ε) × γ)) (h : P.IsMarkov) :
    I P.margXZ - I P.margX_Y ≤ Real.log (Fintype.card ε : ℝ) := by
  calc
    I P.margXZ - I P.margX_Y ≤ I_cond P.margXYE := side_channel_conservation P h
    _ ≤ H P.margXYE.margZ := I_cond_le_H_margZ P.margXYE
    _ ≤ Real.log (Fintype.card ε : ℝ) := H_le_log_card P.margXYE.margZ

/-- **1-round action–observation conservation (RLVR / verifier bound):** on a
    joint law `P` over `(X, ((Y, A), O), Z)` where outgoing action `A` is closed
    (`X → Y → A`, i.e. `P.margX_Y.IsMarkov`) and output `Z` depends only on
    `(Y, A, O)` (`P.IsMarkov`), outgoing actions contribute `0` bits and
    empirical information gain is bounded by the incoming observation `O`:
    `I(X; Z) - I(X; Y) ≤ I(X; O | Y, A) ≤ ln |ω|`. -/
theorem action_observation_conservation
    (P : FinDist (α × ((β × δ) × ω) × γ))
    (hA : P.margX_Y.IsMarkov) (hZ : P.IsMarkov) :
    I P.margXZ - I P.margX_Y.margXY ≤ I_cond P.margXYE ∧
      I_cond P.margXYE ≤ Real.log (Fintype.card ω : ℝ) := by
  have hcons := side_channel_conservation P hZ
  have haug := (synthetic_augmentation_zero_gain P.margX_Y hA).1
  refine ⟨by linarith, ?_⟩
  exact (I_cond_le_H_margZ P.margXYE).trans (H_le_log_card P.margXYE.margZ)

/-- Length-`n` interaction transcript of `(action, observation)` rounds:
    `Transcript δ ω 0 = PUnit`, `Transcript δ ω (n + 1) = Transcript δ ω n × δ × ω`. -/
def Transcript (δ : Type u) (ω : Type v) : ℕ → Type (max u v)
  | 0 => PUnit.{max u v + 1}
  | n + 1 => Transcript δ ω n × δ × ω

instance instFintypeTranscript {δ : Type u} {ω : Type v} [Fintype δ] [Fintype ω] :
    ∀ n : ℕ, Fintype (Transcript δ ω n)
  | 0 => inferInstanceAs (Fintype PUnit)
  | n + 1 =>
    letI : Fintype (Transcript δ ω n) := instFintypeTranscript n
    inferInstanceAs (Fintype (Transcript δ ω n × δ × ω))

/-- Reassociation of the second coordinate `(Y, (T_n, (A, O))) ≃ (((Y, T_n), A), O)`. -/
private def roundSndEquiv (β δ ω : Type*) (n : ℕ) :
    (β × Transcript δ ω (n + 1)) ≃ (((β × Transcript δ ω n) × δ) × ω) where
  toFun | (y, (t, a, o)) => (((y, t), a), o)
  invFun | (((y, t), a), o) => (y, (t, a, o))
  left_inv | (_, (_, _, _)) => rfl
  right_inv | (((_, _), _), _) => rfl

/-- Regroup `(X, (Y, (T_n, (A, O))))` as `(X, (((Y, T_n), A), O))`. -/
def roundEquiv (α β δ ω : Type*) (n : ℕ) :
    (α × β × Transcript δ ω (n + 1)) ≃ (α × ((β × Transcript δ ω n) × δ) × ω) :=
  Equiv.prodCongr (Equiv.refl α) (roundSndEquiv β δ ω n)

private theorem I_equivMap_snd {β₁ β₂ : Type*} [Fintype β₁] [Fintype β₂]
    (e : β₁ ≃ β₂) (P : FinDist (α × β₁)) :
    I (P.equivMap (Equiv.prodCongr (Equiv.refl α) e)) = I P := by
  unfold I
  have hfst : (P.equivMap (Equiv.prodCongr (Equiv.refl α) e)).fst = P.fst := by
    ext x
    exact Fintype.sum_equiv e.symm (fun b₂ => P.prob (x, e.symm b₂))
      (fun b₁ => P.prob (x, b₁)) (fun _ => rfl)
  have hsnd : (P.equivMap (Equiv.prodCongr (Equiv.refl α) e)).snd = P.snd.equivMap e := by
    ext b₂; rfl
  rw [hfst, hsnd, H_equivMap, H_equivMap]

/-- Recursive closed-action condition across `n` adaptive rounds: every round's
    outgoing action `A_t` is conditionally independent of `X` given `(Y, T_{t-1})`
    (`X → (Y, T_{t-1}) → A_t`). Covers arbitrary randomized adaptive policies
    without collider leakage while leaving the environment's observation map
    `O_t` completely unrestricted. -/
def IsAdaptiveLoop : ∀ {n : ℕ}, FinDist (α × β × Transcript δ ω n) → Prop
  | 0, _ => True
  | n + 1, P =>
    let Pr := P.equivMap (roundEquiv α β δ ω n)
    IsAdaptiveLoop Pr.margXY.margXY ∧ Pr.margXY.IsMarkov

/-- Total action-conditioned directed information from incoming observations
    across `n` adaptive rounds: `∑_{t=1}^n I(X; O_t | Y, T_{t-1}, A_t)`. -/
def directedInfo : ∀ {n : ℕ}, FinDist (α × β × Transcript δ ω n) → ℝ
  | 0, _ => 0
  | n + 1, P =>
    let Pr := P.equivMap (roundEquiv α β δ ω n)
    directedInfo Pr.margXY.margXY + I_cond Pr

private theorem roundEquiv_prefix_margXY {n : ℕ}
    (P : FinDist (α × β × Transcript δ ω (n + 1))) :
    (P.equivMap (roundEquiv α β δ ω n)).margXY.margXY.margXY = P.margXY := by
  ext ⟨x, y⟩
  simp only [FinDist.margXY, FinDist.equivMap, roundEquiv, roundSndEquiv,
    Equiv.prodCongr_symm, Equiv.refl_symm, Equiv.prodCongr_apply,
    Equiv.coe_fn_symm_mk]
  change ∑ t : Transcript δ ω n, ∑ a : δ, ∑ o : ω, P.prob (x, y, (t, a, o)) =
    ∑ p : Transcript δ ω n × δ × ω, P.prob (x, y, p)
  simp only [Fintype.sum_prod_type]

private theorem adaptive_transcript_conservation :
    ∀ {n : ℕ} (P : FinDist (α × β × Transcript δ ω n)),
      IsAdaptiveLoop P →
      I P - I P.margXY = directedInfo P ∧
        directedInfo P ≤ (n : ℝ) * Real.log (Fintype.card ω : ℝ)
  | 0, P, _ => by
    have hEq : P.margXY = P.equivMap (Equiv.prodCongr (Equiv.refl α) (Equiv.prodPUnit β)) := by
      ext ⟨x, y⟩
      change ∑ _ : PUnit, P.prob (x, y, PUnit.unit) = P.prob (x, y, PUnit.unit)
      simp
    have hI : I P.margXY = I P := by
      rw [hEq]
      exact I_equivMap_snd (Equiv.prodPUnit β) P
    simp only [directedInfo, Nat.cast_zero, zero_mul]
    exact ⟨by linarith, le_rfl⟩
  | n + 1, P, ⟨hPrev, hAct⟩ => by
    let Pr := P.equivMap (roundEquiv α β δ ω n)
    have hIPr : I Pr = I P := I_equivMap_snd (roundSndEquiv β δ ω n) P
    have hchain := I_chain_rule Pr
    have haug := (synthetic_augmentation_zero_gain Pr.margXY hAct).1
    have hmarg : Pr.margXY.margXY.margXY = P.margXY := roundEquiv_prefix_margXY P
    have ⟨ihEq, ihLe⟩ := adaptive_transcript_conservation Pr.margXY.margXY hPrev
    have hstep : I_cond Pr ≤ Real.log (Fintype.card ω : ℝ) :=
      (I_cond_le_H_margZ Pr).trans (H_le_log_card Pr.margZ)
    simp only [directedInfo, Nat.cast_add, Nat.cast_one]
    refine ⟨?_, ?_⟩
    · rw [hmarg] at ihEq
      linarith
    · nlinarith

/-- **Multi-round adaptive action–observation conservation (action-conditioned
    directed-information bound):** across `n` adaptive interaction rounds
    `(A₁, O₁, ..., Aₙ, Oₙ)` where each outgoing action `A_t` is closed given
    `(Y, T_{t-1})` (`IsAdaptiveLoop P.margXY`) and final output `Z` depends
    only on `(Y, T_n)` (`P.IsMarkov`), all outgoing actions contribute `0` nats
    and total empirical information gain is bounded by the action-conditioned
    directed information of incoming observations, capped at `n · ln |ω|`:
    `I(X; Z) - I(X; Y) ≤ ∑_{t=1}^n I(X; O_t | Y, T_{t-1}, A_t) ≤ n · ln |ω|`. -/
theorem multi_round_action_observation_conservation {n : ℕ}
    (P : FinDist (α × (β × Transcript δ ω n) × γ))
    (hLoop : IsAdaptiveLoop P.margXY) (hZ : P.IsMarkov) :
    I P.margXZ - I P.margX_Y ≤ directedInfo P.margXY ∧
      directedInfo P.margXY ≤ (n : ℝ) * Real.log (Fintype.card ω : ℝ) := by
  have hdpi := mi_dpi P hZ
  have ⟨heq, hle⟩ := adaptive_transcript_conservation P.margXY hLoop
  exact ⟨by linarith, hle⟩

/-- Apply a memoryless replacement chain of ungrounded synthetic kernels
    `K₁, ..., Kₙ` to the second coordinate `(X, Y₀) ↦ (X, Yₙ)` without touching
    reality `X`. -/
def chainExtend (P₀ : FinDist (α × β)) : List (Kernel β β) → FinDist (α × β)
  | [] => P₀
  | K :: Ks => chainExtend (K.extend P₀).margXZ Ks

private theorem chainExtend_append (P₀ : FinDist (α × β)) (Ks₁ Ks₂ : List (Kernel β β)) :
    chainExtend P₀ (Ks₁ ++ Ks₂) = chainExtend (chainExtend P₀ Ks₁) Ks₂ := by
  induction Ks₁ generalizing P₀ with
  | nil => rfl
  | cons K Ks ih => exact ih (K.extend P₀).margXZ

private theorem chainExtend_mi_le (Q : FinDist (α × β)) (Ks : List (Kernel β β)) :
    I (chainExtend Q Ks) ≤ I Q := by
  induction Ks generalizing Q with
  | nil => exact le_rfl
  | cons K Ks ih =>
      have hstep : I (K.extend Q).margXZ ≤ I Q := by
        simpa [K.extend_margXY Q] using mi_dpi (K.extend Q) (K.extend_isMarkov Q)
      exact (ih (K.extend Q).margXZ).trans hstep

/-- **Recursive synthetic MI non-expansion:** extending any memoryless
    replacement chain `Ks₁` by further ungrounded generations `Ks₂` (without
    re-injecting `Y₀` or external verifiers) never increases mutual information
    with reality `X` (`Ks₁ = []` yields `I (chainExtend P₀ Ks₂) ≤ I P₀`). -/
theorem synthetic_chain_mi_mono (P₀ : FinDist (α × β)) (Ks₁ Ks₂ : List (Kernel β β)) :
    I (chainExtend P₀ (Ks₁ ++ Ks₂)) ≤ I (chainExtend P₀ Ks₁) := by
  rw [chainExtend_append]
  exact chainExtend_mi_le (chainExtend P₀ Ks₁) Ks₂

/-- **Conditional-independence randomness factoring:** any deterministic map
    `Z = f(Y, R)` driven by internal randomness `R` conditionally independent of
    `X` given `Y` (`I(X; R | Y) = 0`, allowing prompt-dependent noise where
    `I(Y; R) > 0`, such as GPU batching jitter) collapses into a stochastic
    kernel `K : Kernel β γ` applied to `Y`, and the induced triple `(X, Y, Z)`
    satisfies `X → Y → Z`. Generalizes `of_kernel_with_noise` from joint
    independence `R ⊥ (X, Y)` to conditional closure `I(X; R | Y) = 0`. -/
theorem of_kernel_with_cond_indep_noise {ρ : Type*} [Fintype ρ]
    (P : FinDist (α × β × ρ)) (h : I_cond P = 0) (f : β → ρ → γ) :
    ∃ K : Kernel β γ,
      P.map (fun (x, y, r) => (x, y, f y r)) = K.extend P.margXY ∧
      (P.map (fun (x, y, r) => (x, y, f y r))).IsMarkov := by
  have hP : P.IsMarkov := (I_cond_eq_zero_iff_isMarkov P).mp h
  let Q := P.map (fun (x, y, r) => (x, y, f y r))
  have hQ : Q.IsMarkov := P.isMarkov_map hP (fun x _ => x) f
  have hmarg : Q.margXY = P.margXY := by
    classical
    ext ⟨x, y⟩
    simp only [Q, FinDist.margXY, FinDist.map, Fintype.sum_prod_type, Prod.mk.injEq]
    rw [Finset.sum_comm]
    trans ∑ x' : α, ∑ y' : β, ∑ r : ρ,
        if x' = x ∧ y' = y then P.prob (x', y', r) else 0
    · apply Finset.sum_congr rfl; intro x' _
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl; intro y' _
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl; intro r _
      by_cases hx : x' = x <;> by_cases hy : y' = y <;> simp [hx, hy]
    · trans ∑ x' : α, if x' = x then
          (∑ y' : β, if y' = y then ∑ r : ρ, P.prob (x', y', r) else 0) else 0
      · apply Finset.sum_congr rfl; intro x' _
        by_cases hx : x' = x
        · simp only [hx, true_and, ↓reduceIte]
          apply Finset.sum_congr rfl; intro y' _
          by_cases hy : y' = y <;> simp [hy]
        · simp [hx]
      · simp
  obtain ⟨K, hK⟩ := Q.isMarkov_iff_exists_kernel.mp hQ
  rw [hmarg] at hK
  exact ⟨K, hK, hQ⟩

end

end Grounding
