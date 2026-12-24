import Grounding.InfoTheory

/-!
# Grounding.GroundingBounds — MI-DPI, Side-Channel Conservation, and Synthetic Non-Expansion

The core information-conservation bounds on closed statistical models (in nats;
all linear inequalities scale identically in bits):

* `mi_dpi` — if `X → Y → Z`, then `I(X; Z) ≤ I(X; Y)`.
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

end

end Grounding
