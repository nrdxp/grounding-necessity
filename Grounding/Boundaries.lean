import Grounding.Fano

/-!
# Grounding.Boundaries — Formal Scope-Honesty Witnesses

Explicit counterexamples preventing overclaims and strawman readings:

1. `deterministic_entailment_zero_bound` — when `X = g(Y)` is deterministically
   fixed by `Y` via any function `g : β → α` (abstracting deterministic rules
   or fixed-axiom entailment without complexity constraints), `H(X | Y) = 0`
   and `Kernel.deterministic g` achieves `Pe = 0`. Information conservation
   bounds empirical origination, not deductive refinement.
2. `otp_synergy_counterexample` — a 1-bit One-Time Pad witness on `Bool`
   proving conditional closure (`I(X; E | Y) = 0`) is strictly stronger than
   marginal closure (`I(X; E) = 0`): here `I(X; Y) = 0` and `I(X; E) = 0`,
   yet `I(X; Z) = I(X; E | Y) = ln 2 > 0`.
-/

namespace Grounding

noncomputable section

variable {α β : Type*} [Fintype α] [Fintype β]

/-- **Deductive entailment witness:** if `P(x, y) > 0` implies `x = g(y)`, then
    conditional uncertainty vanishes (`H(X | Y) = 0`) and the deterministic
    kernel `g` achieves zero error probability (`Pe = 0`). -/
theorem deterministic_entailment_zero_bound
    (P : FinDist (α × β)) (g : β → α)
    (hdet : ∀ x y, 0 < P.prob (x, y) → x = g y) :
    H_cond P = 0 ∧ Pe ((Kernel.deterministic g).extend P).margXZ = 0 := by
  refine ⟨(H_cond_eq_zero_iff P).mpr (fun y _ => ⟨g y, fun x hx => hdet x y hx⟩), ?_⟩
  classical
  unfold Pe FinDist.margXZ Kernel.extend Kernel.deterministic
  dsimp only
  refine Finset.sum_eq_zero fun ⟨x, z⟩ _ => ?_
  split_ifs with hne
  · refine Finset.sum_eq_zero fun y _ => ?_
    split_ifs with hg
    · have hzero : P.prob (x, y) = 0 := by
        by_contra h
        have hpos : 0 < P.prob (x, y) := lt_of_le_of_ne (P.nonneg (x, y)) (Ne.symm h)
        exact hne ((hdet x y hpos).trans hg)
      simp [hzero]
    · simp
  · rfl

/-- Constructive 1-bit One-Time Pad joint distribution over `(X, (Y, E), Z)` with
    `X, E ~ Unif(Bool)` independent, `Y = xor X E`, and `Z = xor Y E = X`. -/
def otpDist : FinDist (Bool × (Bool × Bool) × Bool) where
  prob
    | (x, (y, e), z) => if y = xor x e ∧ z = x then (1 / 4 : ℝ) else 0
  nonneg
    | (_, (_, _), _) => by dsimp only; split_ifs <;> norm_num
  sum_eq_one := by
    simp only [Fintype.sum_prod_type, Fintype.sum_bool]
    norm_num

/-- **One-Time Pad synergy counterexample:** `X → (Y, E) → Z` is Markov with
    zero marginal information from either channel alone (`I(X; Y) = 0` and
    `I(X; E) = 0`), yet full signal jointly (`I(X; Z) = I(X; E | Y) = ln 2`).
    Grounding closure requires conditional independence `I(X; E | Y) = 0`,
    not merely marginal independence `I(X; E) = 0`. -/
theorem otp_synergy_counterexample :
    otpDist.IsMarkov ∧
    I otpDist.margX_Y = 0 ∧
    I otpDist.margXE = 0 ∧
    I otpDist.margXZ = Real.log 2 ∧
    I_cond otpDist.margXYE = Real.log 2 := by
  have hlog_half : Real.log (1 / 2 : ℝ) = -Real.log 2 := by
    rw [one_div, Real.log_inv]
  have hlog4 : Real.log (4 : ℝ) = 2 * Real.log 2 := by
    have h4 : (4 : ℝ) = (2 : ℝ) ^ 2 := by norm_num
    rw [h4, Real.log_pow]
    push_cast
    rfl
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro x ⟨y, e⟩ z
    cases x <;> cases y <;> cases e <;> cases z <;>
      simp [FinDist.margY, FinDist.margXY, FinDist.margYZ, FinDist.fst, FinDist.snd,
        otpDist]
  · simp [I, H, FinDist.margXYE, FinDist.margXY, FinDist.fst, FinDist.snd,
      otpDist, Fintype.sum_prod_type]
    norm_num [hlog_half, hlog4]
    ring
  · simp [I, H, FinDist.margXE, FinDist.margXYE, FinDist.margXY, FinDist.margXZ,
      FinDist.fst, FinDist.snd, otpDist, Fintype.sum_prod_type]
    norm_num [hlog_half, hlog4]
    ring
  · simp [I, H, FinDist.margXZ, FinDist.fst, FinDist.snd,
      otpDist, Fintype.sum_prod_type]
    norm_num [hlog_half]
    ring
  · simp [I_cond, H, FinDist.margXYE, FinDist.margXY, FinDist.margYZ, FinDist.margY,
      FinDist.fst, FinDist.snd, otpDist, Fintype.sum_prod_type]
    norm_num [hlog_half, hlog4]
    ring

end

end Grounding
