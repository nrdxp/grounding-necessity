import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Grounding.Defs — Finite Distributions, Stochastic Kernels, and Markov Closure

Elementary finite probability over `[Fintype α]` and `ℝ`:

* `FinDist α` — a finite probability distribution (`nonneg`, `sum_eq_one`).
* `Kernel α β` — a stochastic transition kernel `K(b | a)` modeling any
  closed-channel transformation from input `a` to output `b`.
* `FinDist.IsMarkov` — division-free conditional independence `X → Y → Z`,
  `P(x, y, z) * P_Y(y) = P_{X,Y}(x, y) * P_{Y,Z}(y, z)`.
* `FinDist.isMarkov_iff_exists_kernel` — `IsMarkov` is equivalent to
  realizability by a stochastic kernel `K : Kernel β γ` (`P = K.extend P.margXY`).
* `FinDist.isMarkov_map` — Markov closure localizes to every target feature
  `φ(X, Y)` and every output extractor `ψ(Y, Z)`.
* `of_kernel_with_noise` — any function `Z = f(Y, R)` using finite independent
  internal randomness `R ⊥ (X, Y)` collapses into a stochastic kernel
  `K : Kernel β γ` and satisfies `IsMarkov`.

**Modeling note on `Y` vs. trained weights:** when applying `X → Y → Z` to a
trained statistical model, `Y` denotes the *entire* empirical input entering
the closed pipeline (training corpus `Y_train` plus inference prompt
`Y_prompt`), so trained weights `W = train(Y_train)` are a lossy compression
of `Y_train` (`I(X; W) ≤ I(X; Y_train)`) and `K` is the closed learning-plus-
inference procedure. Any live channel coupled to unobserved reality enters
explicitly as `E` in `Grounding.side_channel_conservation`.
-/

namespace Grounding

noncomputable section

/-- A finite probability distribution on `α` taking values in `ℝ`. -/
@[ext]
structure FinDist (α : Type*) [Fintype α] where
  prob : α → ℝ
  nonneg : ∀ a, 0 ≤ prob a
  sum_eq_one : ∑ a, prob a = 1

/-- A stochastic kernel `K(b | a)` from finite space `α` to finite space `β`. -/
@[ext]
structure Kernel (α β : Type*) [Fintype α] [Fintype β] where
  trans : α → β → ℝ
  nonneg : ∀ a b, 0 ≤ trans a b
  sum_eq_one : ∀ a, ∑ b, trans a b = 1

namespace FinDist

variable {α β ε γ : Type*} [Fintype α] [Fintype β] [Fintype ε] [Fintype γ]

theorem prob_le_one (P : FinDist α) (a : α) : P.prob a ≤ 1 := by
  rw [← P.sum_eq_one]
  exact Finset.single_le_sum (fun x _ => P.nonneg x) (Finset.mem_univ a)

theorem exists_prob_pos (P : FinDist α) : ∃ a, 0 < P.prob a := by
  by_contra h
  have hle : ∀ a, P.prob a ≤ 0 := fun a => not_lt.mp (fun ha => h ⟨a, ha⟩)
  have h0 : ∑ a : α, P.prob a = 0 :=
    Finset.sum_eq_zero (fun a _ => le_antisymm (hle a) (P.nonneg a))
  linarith [P.sum_eq_one]

theorem nonempty (P : FinDist α) : Nonempty α :=
  let ⟨a, _⟩ := P.exists_prob_pos; ⟨a⟩

/-- Uniform distribution on a nonempty finite set `s`. -/
def uniformOn (s : Finset α) (hs : s.Nonempty) : FinDist α where
  prob a := open scoped Classical in if a ∈ s then (s.card : ℝ)⁻¹ else 0
  nonneg a := by
    classical
    split_ifs
    · exact inv_nonneg.mpr (Nat.cast_nonneg _)
    · exact le_rfl
  sum_eq_one := by
    classical
    rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const]
    have hfilter : Finset.univ.filter (· ∈ s) = s := by ext a; simp
    rw [hfilter, nsmul_eq_mul]
    exact mul_inv_cancel₀ (Nat.cast_ne_zero.mpr hs.card_pos.ne')

/-- Left marginal of a joint distribution on `α × β`. -/
def fst (P : FinDist (α × β)) : FinDist α where
  prob a := ∑ b, P.prob (a, b)
  nonneg a := Finset.sum_nonneg (fun b _ => P.nonneg (a, b))
  sum_eq_one := by
    rw [← Fintype.sum_prod_type']
    exact P.sum_eq_one

/-- Right marginal of a joint distribution on `α × β`. -/
def snd (P : FinDist (α × β)) : FinDist β where
  prob b := ∑ a, P.prob (a, b)
  nonneg b := Finset.sum_nonneg (fun a _ => P.nonneg (a, b))
  sum_eq_one := by
    rw [Finset.sum_comm, ← Fintype.sum_prod_type']
    exact P.sum_eq_one

/-- Independent product distribution `P ⊗ Q` on `α × β`. -/
def prod (P : FinDist α) (Q : FinDist β) : FinDist (α × β) where
  prob | (a, b) => P.prob a * Q.prob b
  nonneg | (a, b) => mul_nonneg (P.nonneg a) (Q.nonneg b)
  sum_eq_one := by
    rw [Fintype.sum_prod_type]
    simp_rw [← Finset.mul_sum, Q.sum_eq_one, mul_one]
    exact P.sum_eq_one

/-- Pushforward of a distribution along a deterministic map `f : α → β`. -/
def map (f : α → β) (P : FinDist α) : FinDist β where
  prob b := open scoped Classical in ∑ a, if f a = b then P.prob a else 0
  nonneg b := by
    classical
    exact Finset.sum_nonneg (fun a _ => by split_ifs; exact P.nonneg a; exact le_rfl)
  sum_eq_one := by
    classical
    rw [Finset.sum_comm]
    have hinner : ∀ a : α, (∑ b : β, if f a = b then P.prob a else 0) = P.prob a := by
      intro a; simp
    simp_rw [hinner]
    exact P.sum_eq_one

/-- Pushforward along a bijection `e : α ≃ β`. -/
def equivMap (e : α ≃ β) (P : FinDist α) : FinDist β where
  prob b := P.prob (e.symm b)
  nonneg b := P.nonneg (e.symm b)
  sum_eq_one :=
    (Fintype.sum_equiv e.symm (fun b => P.prob (e.symm b)) P.prob (fun _ => rfl)).trans
      P.sum_eq_one

/-- Marginal on `(X, Y)` of a triple distribution `P` on `α × β × γ`. -/
def margXY (P : FinDist (α × β × γ)) : FinDist (α × β) where
  prob | (x, y) => ∑ z, P.prob (x, y, z)
  nonneg | (x, y) => Finset.sum_nonneg (fun z _ => P.nonneg (x, y, z))
  sum_eq_one := by
    simpa only [Fintype.sum_prod_type] using P.sum_eq_one

/-- Marginal on `(Y, Z)` of a triple distribution `P` on `α × β × γ`. -/
abbrev margYZ (P : FinDist (α × β × γ)) : FinDist (β × γ) := P.snd

/-- Marginal on `(X, Z)` of a triple distribution `P` on `α × β × γ`. -/
def margXZ (P : FinDist (α × β × γ)) : FinDist (α × γ) where
  prob | (x, z) => ∑ y, P.prob (x, y, z)
  nonneg | (x, z) => Finset.sum_nonneg (fun y _ => P.nonneg (x, y, z))
  sum_eq_one := by
    rw [Fintype.sum_prod_type]
    have hcomm : (∑ x : α, ∑ z : γ, ∑ y : β, P.prob (x, y, z)) =
        ∑ x : α, ∑ y : β, ∑ z : γ, P.prob (x, y, z) :=
      Finset.sum_congr rfl (fun _ _ => Finset.sum_comm)
    rw [hcomm]
    simpa only [Fintype.sum_prod_type] using P.sum_eq_one

/-- Marginal on `X` of a triple distribution `P` on `α × β × γ`. -/
abbrev margX (P : FinDist (α × β × γ)) : FinDist α := P.fst

/-- Marginal on `Y` of a triple distribution `P` on `α × β × γ`. -/
abbrev margY (P : FinDist (α × β × γ)) : FinDist β := P.snd.fst

/-- Marginal on `Z` of a triple distribution `P` on `α × β × γ`. -/
abbrev margZ (P : FinDist (α × β × γ)) : FinDist γ := P.snd.snd

/-- Marginal on `(X, Y, E)` of a joint distribution over `(X, (Y, E), Z)`. -/
abbrev margXYE (P : FinDist (α × (β × ε) × γ)) : FinDist (α × β × ε) := P.margXY

/-- Marginal on `(X, Y)` of a joint distribution over `(X, (Y, E), Z)`. -/
abbrev margX_Y (P : FinDist (α × (β × ε) × γ)) : FinDist (α × β) := P.margXYE.margXY

/-- Marginal on `(X, E)` of a joint distribution over `(X, (Y, E), Z)`. -/
abbrev margXE (P : FinDist (α × (β × ε) × γ)) : FinDist (α × ε) := P.margXYE.margXZ

/-- Swap the last two coordinates of a triple distribution: `(X, Y, Z) ↦ (X, Z, Y)`. -/
def swapLast (P : FinDist (α × β × γ)) : FinDist (α × γ × β) :=
  P.equivMap (Equiv.prodCongr (Equiv.refl α) (Equiv.prodComm β γ))

theorem margXY_fst (P : FinDist (α × β × γ)) : P.margXY.fst = P.margX := by
  ext x
  simp only [fst, margXY]
  exact (Fintype.sum_prod_type (fun p : β × γ => P.prob (x, p))).symm

theorem margXY_snd (P : FinDist (α × β × γ)) : P.margXY.snd = P.margY := by
  ext y
  simp only [snd, fst, margXY]
  exact Finset.sum_comm

theorem margXZ_fst (P : FinDist (α × β × γ)) : P.margXZ.fst = P.margX := by
  ext x
  simp only [fst, margXZ]
  rw [Finset.sum_comm]
  exact (Fintype.sum_prod_type (fun p : β × γ => P.prob (x, p))).symm

theorem swapLast_margXY (P : FinDist (α × β × γ)) : P.swapLast.margXY = P.margXZ := by
  ext ⟨x, z⟩; rfl

/-- Conditional distribution `P(· | b)` given `0 < P.snd.prob b`. -/
def condFst (P : FinDist (α × β)) (b : β) (hb : 0 < P.snd.prob b) : FinDist α where
  prob a := P.prob (a, b) / P.snd.prob b
  nonneg a := div_nonneg (P.nonneg (a, b)) hb.le
  sum_eq_one := by
    rw [← Finset.sum_div]
    exact div_self hb.ne'

/-- Absolute continuity `P ≪ Q`: every zero of `Q` is a zero of `P`. -/
def AbsCont (P Q : FinDist α) : Prop :=
  ∀ a, Q.prob a = 0 → P.prob a = 0

/-- Division-free Markov chain `X → Y → Z`:
    `P(x, y, z) * P_Y(y) = P_{X,Y}(x, y) * P_{Y,Z}(y, z)`. -/
def IsMarkov (P : FinDist (α × β × γ)) : Prop :=
  ∀ x y z,
    P.prob (x, y, z) * P.margY.prob y =
    P.margXY.prob (x, y) * P.margYZ.prob (y, z)

/-- **Per-query / per-feature localization of Markov closure:** if `X → Y → Z`,
    then for any target feature `φ(X, Y)` and any output extractor `ψ(Y, Z)`,
    the projected triple `φ(X, Y) → Y → ψ(Y, Z)` is also Markov. This localizes
    all downstream DPI, Fano, and refinery bounds to every individual task or
    fact `φ(X, Y)` independently of irrelevant bits elsewhere in `Y`. -/
theorem isMarkov_map {α' γ' : Type*} [Fintype α'] [Fintype γ']
    (P : FinDist (α × β × γ)) (h : P.IsMarkov)
    (φ : α → β → α') (ψ : β → γ → γ') :
    (P.map (fun (x, y, z) => (φ x y, y, ψ y z))).IsMarkov := by
  classical
  let Q := P.map (fun (x, y, z) => (φ x y, y, ψ y z))
  have hQprob : ∀ u y w, Q.prob (u, y, w) =
      ∑ x : α, ∑ z : γ, if φ x y = u ∧ ψ y z = w then P.prob (x, y, z) else 0 := by
    intro u y w
    simp only [Q, map, Fintype.sum_prod_type, Prod.mk.injEq]
    trans ∑ x : α, ∑ y' : β, ∑ z : γ,
        if y' = y then (if φ x y' = u ∧ ψ y' z = w then P.prob (x, y', z) else 0) else 0
    · apply Finset.sum_congr rfl; intro x _
      apply Finset.sum_congr rfl; intro y' _
      apply Finset.sum_congr rfl; intro z _
      by_cases hy : y' = y <;> simp [hy, and_comm]
    · apply Finset.sum_congr rfl; intro x _
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl; intro z _
      simp
  have hQXY : ∀ u y, Q.margXY.prob (u, y) =
      ∑ x : α, if φ x y = u then P.margXY.prob (x, y) else 0 := by
    intro u y
    simp only [margXY, hQprob]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl; intro x _
    rw [Finset.sum_comm]
    by_cases hφ : φ x y = u
    · simp [hφ]
    · simp [hφ]
  have hQYZ : ∀ y w, Q.margYZ.prob (y, w) =
      ∑ z : γ, if ψ y z = w then P.margYZ.prob (y, z) else 0 := by
    intro y w
    simp only [margYZ, snd, hQprob]
    trans ∑ z : γ, ∑ x : α, ∑ u : α', if φ x y = u ∧ ψ y z = w then P.prob (x, y, z) else 0
    · rw [Finset.sum_comm]
      trans ∑ x : α, ∑ z : γ, ∑ u : α', if φ x y = u ∧ ψ y z = w then P.prob (x, y, z) else 0
      · apply Finset.sum_congr rfl; intro x _
        exact Finset.sum_comm
      · exact Finset.sum_comm
    · apply Finset.sum_congr rfl; intro z _
      by_cases hψ : ψ y z = w
      · simp [hψ]
      · simp [hψ]
  have hQY : ∀ y, Q.margY.prob y = P.margY.prob y := by
    intro y
    rw [← margXY_snd, ← margXY_snd]
    simp only [snd, hQXY]
    rw [Finset.sum_comm]
    simp
  intro u y w
  rw [hQprob, hQXY, hQYZ, hQY, Finset.sum_mul]
  simp_rw [Finset.sum_mul, Finset.mul_sum]
  apply Finset.sum_congr rfl; intro x _
  apply Finset.sum_congr rfl; intro z _
  by_cases hφ : φ x y = u <;> by_cases hψ : ψ y z = w <;> simp [hφ, hψ, h x y z]

end FinDist

namespace Kernel

variable {α β γ : Type*} [Fintype α] [Fintype β] [Fintype γ]

/-- Pushforward of a distribution through a stochastic kernel:
    `(K.push P)(b) = ∑ a, P(a) * K(b | a)`. -/
def push (K : Kernel α β) (P : FinDist α) : FinDist β where
  prob b := ∑ a, P.prob a * K.trans a b
  nonneg b := Finset.sum_nonneg (fun a _ => mul_nonneg (P.nonneg a) (K.nonneg a b))
  sum_eq_one := by
    rw [Finset.sum_comm]
    simp_rw [← Finset.mul_sum, K.sum_eq_one, mul_one]
    exact P.sum_eq_one

/-- Deterministic map viewed as a stochastic kernel. -/
def deterministic (f : α → β) : Kernel α β where
  trans a b := open scoped Classical in if f a = b then 1 else 0
  nonneg a b := by classical split_ifs <;> norm_num
  sum_eq_one a := by classical simp

/-- Extend a joint distribution `P` on `(X, Y)` by an ungrounded kernel `K(z | y)`
    to form the triple distribution on `(X, Y, Z)`. -/
def extend (K : Kernel β γ) (P : FinDist (α × β)) : FinDist (α × β × γ) where
  prob | (x, y, z) => P.prob (x, y) * K.trans y z
  nonneg | (x, y, z) => mul_nonneg (P.nonneg (x, y)) (K.nonneg y z)
  sum_eq_one := by
    rw [Fintype.sum_prod_type]
    simp_rw [Fintype.sum_prod_type, ← Finset.mul_sum, K.sum_eq_one, mul_one]
    rw [← Fintype.sum_prod_type]
    exact P.sum_eq_one

theorem extend_margXY (K : Kernel β γ) (P : FinDist (α × β)) :
    (K.extend P).margXY = P := by
  ext ⟨x, y⟩
  simp only [FinDist.margXY, extend, ← Finset.mul_sum, K.sum_eq_one, mul_one]

theorem extend_isMarkov (K : Kernel β γ) (P : FinDist (α × β)) :
    (K.extend P).IsMarkov := by
  intro x y z
  have hXY : (K.extend P).margXY.prob (x, y) = P.prob (x, y) := by
    rw [extend_margXY]
  have hY : (K.extend P).margY.prob y = ∑ x', P.prob (x', y) := by
    rw [← FinDist.margXY_snd, extend_margXY]; rfl
  have hYZ : (K.extend P).margYZ.prob (y, z) = (∑ x', P.prob (x', y)) * K.trans y z := by
    simp only [FinDist.margYZ, FinDist.snd, extend, Finset.sum_mul]
  rw [hXY, hY, hYZ]
  simp only [extend]
  ring

end Kernel

/-- **Kernel realization of Markov closure:** a triple distribution `P` on
    `(X, Y, Z)` satisfies `IsMarkov` if and only if it is generated by applying
    some stochastic kernel `K : Kernel β γ` to `P.margXY`. -/
theorem FinDist.isMarkov_iff_exists_kernel {α β γ : Type*}
    [Fintype α] [Fintype β] [Fintype γ] (P : FinDist (α × β × γ)) :
    P.IsMarkov ↔ ∃ K : Kernel β γ, P = K.extend P.margXY := by
  constructor
  · intro h
    classical
    obtain ⟨z₀⟩ := P.margZ.nonempty
    let K : Kernel β γ :=
      { trans := fun y z =>
          if P.margY.prob y = 0 then (if z = z₀ then 1 else 0)
          else P.margYZ.prob (y, z) / P.margY.prob y
        nonneg := fun y z => by
          split_ifs
          · norm_num
          · norm_num
          · exact div_nonneg (P.margYZ.nonneg (y, z)) (P.margY.nonneg y)
        sum_eq_one := fun y => by
          by_cases hy : P.margY.prob y = 0
          · simp [hy]
          · simp only [hy, ↓reduceIte, ← Finset.sum_div]
            exact div_self hy }
    refine ⟨K, ?_⟩
    ext ⟨x, y, z⟩
    simp only [Kernel.extend, K]
    by_cases hy : P.margY.prob y = 0
    · have hXY0 : P.margXY.prob (x, y) = 0 := by
        have hle : P.margXY.prob (x, y) ≤ P.margY.prob y := by
          rw [← P.margXY_snd]
          exact Finset.single_le_sum (fun x' _ => P.margXY.nonneg (x', y)) (Finset.mem_univ x)
        linarith [P.margXY.nonneg (x, y)]
      have hP0 : P.prob (x, y, z) = 0 := by
        have hle : P.prob (x, y, z) ≤ P.margXY.prob (x, y) :=
          Finset.single_le_sum (fun z' _ => P.nonneg (x, y, z')) (Finset.mem_univ z)
        linarith [P.nonneg (x, y, z)]
      simp [hy, hXY0, hP0]
    · simp only [hy, ↓reduceIte]
      rw [← mul_div_assoc, eq_div_iff hy]
      exact h x y z
  · rintro ⟨K, hEq⟩
    rw [hEq]
    exact K.extend_isMarkov P.margXY

/-- **Randomness factoring:** any function `Z = f(Y, R)` driven by a finite
    noise source `R` independent of `(X, Y)` (joint law `Pxy ⊗ Pr`) collapses
    into a stochastic kernel `K : Kernel β γ` applied to `Y`, and the induced
    triple `(X, Y, Z)` satisfies the Markov condition `X → Y → Z`. This absorbs
    closed internal stochastic decoding, temperature sampling, and finite-space
    internal tree search (excluding rollouts that query an external environment
    coupled to `X`). -/
theorem of_kernel_with_noise {α β γ ρ : Type*}
    [Fintype α] [Fintype β] [Fintype γ] [Fintype ρ]
    (Pxy : FinDist (α × β)) (Pr : FinDist ρ) (f : β → ρ → γ) :
    ∃ K : Kernel β γ,
      (Pxy.prod Pr).map (fun ((x, y), r) => (x, y, f y r)) = K.extend Pxy ∧
      ((Pxy.prod Pr).map (fun ((x, y), r) => (x, y, f y r))).IsMarkov := by
  let K : Kernel β γ :=
    { trans := fun y z => (Pr.map (f y)).prob z
      nonneg := fun y z => (Pr.map (f y)).nonneg z
      sum_eq_one := fun y => (Pr.map (f y)).sum_eq_one }
  have hEq : (Pxy.prod Pr).map (fun ((x, y), r) => (x, y, f y r)) = K.extend Pxy := by
    classical
    ext ⟨x, y, z⟩
    simp only [FinDist.map, FinDist.prod, Kernel.extend, K, Fintype.sum_prod_type,
      Prod.mk.injEq, ite_and]
    simp [Finset.mul_sum]
  exact ⟨K, hEq, hEq ▸ K.extend_isMarkov Pxy⟩

end

end Grounding
