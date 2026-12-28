import Grounding.Refinery
import Mathlib.Data.Fintype.Pi

/-!
# Complementarity.ClutterWitness — Access-Bounded Clutter Dilution and Narrow-Selector Restoration

The routing dual of `Grounding.Refinery`: a parametric `N`-slot self-tagged
"needle-in-a-haystack" witness where:

* Context `Y : Fin N → Bool × Bool` places `(true, V S)` at one hidden uniform
  slot `S : Fin N` and `(false, V j)` at the remaining `N - 1` distractor slots
  (independent uniform bits `V : Fin N → Bool`), with target `X := V S` and
  narrow pointer `E := S`.
* **`clutter_shannon_invariance`:** Because the target slot carries the explicit
  tag `true`, an unbounded observer recovers `X` with zero uncertainty for every
  `N ≥ 1`: `H(X | Y) = 0`, `I(X; Y) = ln 2`, `I(X; E) = 0`, and `I(X; E | Y) = 0`.
  (The narrow pointer adds literally zero Shannon bits, standalone or conditional.)
* **`clutter_static_slot_budget_floor`:** Under an `m`-slot read budget
  (inspecting any fixed subset `M : Finset (Fin N)` of size `|M| ≤ m`), every
  well-supported predictor `q` suffers expected log-loss at least
  `(1 - m / N) * ln 2` — climbing monotonically toward `ln 2` as distractor
  count `N` grows while Shannon `I(X; Y) = ln 2` stays constant.
* **`clutter_routed_one_slot_zero_loss`:** Under the *same* read budget
  (`m ≥ 1`), an `E`-routed `1`-slot observer reading only slot `E` (`M(E) = {E}`)
  achieves `0` expected log-loss — formalizing pure bounded-observer routing
  synergy (`Δ_V ≥ (1 - 1 / N) * ln 2`) at zero Shannon information gain.
-/

namespace Complementarity

open Grounding

noncomputable section

/-- Underlying uniform source `(V, S)` for the `N`-slot self-tagged clutter
    witness (`V : Fin N → Bool` uniform bits, `S : Fin N` uniform active slot). -/
def clutterSource (N : ℕ) (hN : 0 < N) : FinDist ((Fin N → Bool) × Fin N) :=
  letI : NeZero N := ⟨hN.ne'⟩
  FinDist.uniformOn Finset.univ Finset.univ_nonempty

/-- Self-tagged `N`-slot context encoding: slot `i` carries `(decide (i = S), V i)`. -/
def tagContext {N : ℕ} (v : Fin N → Bool) (s : Fin N) : Fin N → Bool × Bool :=
  fun i => (decide (i = s), v i)

/-- Joint triple `(X, Y, E) = (V S, tagContext V S, S)`. -/
def clutterTriple (N : ℕ) (hN : 0 < N) :
    FinDist (Bool × (Fin N → Bool × Bool) × Fin N) :=
  (clutterSource N hN).map (fun (v, s) => (v s, tagContext v s, s))

/-- Joint distribution `(X, Y|_M)` observed by an unrouted `m`-slot reader that
    inspects the fixed subset `M : Finset (Fin N)` of context slots. -/
def clutterStaticDist (N : ℕ) (hN : 0 < N) (M : Finset (Fin N)) :
    FinDist (Bool × (M → Bool × Bool)) :=
  (clutterSource N hN).map (fun (v, s) => (v s, fun i : M => tagContext v s i.1))

/-- Joint distribution `(X, Y E)` observed by an `E`-routed `1`-slot reader
    that inspects only the single slot `M(E) = {E}` indicated by `E = S`. -/
def clutterRoutedDist (N : ℕ) (hN : 0 < N) :
    FinDist (Bool × (Bool × Bool)) :=
  (clutterSource N hN).map (fun (v, s) => (v s, tagContext v s s))

private def flipAt {N : ℕ} (s : Fin N) (v : Fin N → Bool) : Fin N → Bool :=
  fun i => if i = s then !(v i) else v i

private theorem flipAt_self {N : ℕ} (s : Fin N) (v : Fin N → Bool) :
    flipAt s v s = !(v s) := by
  simp [flipAt]

private theorem flipAt_ne {N : ℕ} {s i : Fin N} (h : i ≠ s) (v : Fin N → Bool) :
    flipAt s v i = v i := by
  simp [flipAt, h]

private theorem flipAt_involutive {N : ℕ} (s : Fin N) (v : Fin N → Bool) :
    flipAt s (flipAt s v) = v := by
  funext i
  by_cases h : i = s <;> simp [flipAt, h]

private def flipAtEquiv {N : ℕ} (s : Fin N) : (Fin N → Bool) ≃ (Fin N → Bool) where
  toFun := flipAt s
  invFun := flipAt s
  left_inv := flipAt_involutive s
  right_inv := flipAt_involutive s

private def flipPairEquiv (N : ℕ) :
    ((Fin N → Bool) × Fin N) ≃ ((Fin N → Bool) × Fin N) where
  toFun p := (flipAt p.2 p.1, p.2)
  invFun p := (flipAt p.2 p.1, p.2)
  left_inv p := Prod.ext (flipAt_involutive p.2 p.1) rfl
  right_inv p := Prod.ext (flipAt_involutive p.2 p.1) rfl

private theorem clutterSource_prob (N : ℕ) (hN : 0 < N) (p : (Fin N → Bool) × Fin N) :
    (clutterSource N hN).prob p = (Fintype.card ((Fin N → Bool) × Fin N) : ℝ)⁻¹ := by
  simp [clutterSource, FinDist.uniformOn]

private theorem clutterSource_sum_v (N : ℕ) (hN : 0 < N) (s : Fin N) :
    ∑ v : Fin N → Bool, (clutterSource N hN).prob (v, s) = (N : ℝ)⁻¹ := by
  have hconst : ∀ s' : Fin N,
      (∑ v : Fin N → Bool, (clutterSource N hN).prob (v, s')) =
        ∑ v : Fin N → Bool, (clutterSource N hN).prob (v, s) := by
    intro s'
    refine Finset.sum_congr rfl fun v _ => ?_
    rw [clutterSource_prob, clutterSource_prob]
  have hsum := (clutterSource N hN).sum_eq_one
  rw [Fintype.sum_prod_type, Finset.sum_comm] at hsum
  simp_rw [hconst, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hsum
  exact eq_inv_of_mul_eq_one_right hsum

private theorem tagContext_injective {N : ℕ} {v₁ v₂ : Fin N → Bool} {s₁ s₂ : Fin N}
    (h : tagContext v₁ s₁ = tagContext v₂ s₂) : v₁ = v₂ ∧ s₁ = s₂ := by
  have hs : s₁ = s₂ := by
    have h1 := congrArg (fun f => (f s₁).1) h
    simpa [tagContext] using h1.symm
  have hv : v₁ = v₂ := by
    funext i
    have h2 := congrArg (fun f => (f i).2) h
    simpa [tagContext] using h2
  exact ⟨hv, hs⟩

private theorem H_uniform_bool (Q : FinDist Bool) (hQ : ∀ b : Bool, Q.prob b = 1 / 2) :
    H Q = Real.log 2 := by
  have hlog2 : Real.log (1 / 2 : ℝ) = -Real.log 2 := by rw [one_div, Real.log_inv]
  simp only [H, Fintype.sum_bool, hQ, hlog2]
  ring

private theorem exists_of_map_prob_pos {α β : Type*} [Fintype α] [Fintype β]
    {P : FinDist α} {f : α → β} {b : β} (hb : 0 < (P.map f).prob b) :
    ∃ a : α, f a = b := by
  classical
  by_contra h
  have hzero : (P.map f).prob b = 0 := by
    simp only [FinDist.map]
    refine Finset.sum_eq_zero fun a _ => ?_
    have hne : f a ≠ b := fun heq => h ⟨a, heq⟩
    simp [hne]
  linarith

private theorem map_snd {α β δ : Type*} [Fintype α] [Fintype β] [Fintype δ]
    (Q : FinDist δ) (f : δ → α × β) :
    (Q.map f).snd = Q.map (fun d => (f d).2) := by
  classical
  ext b
  simp only [FinDist.snd, FinDist.map, Prod.ext_iff]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun d _ => ?_
  by_cases h : (f d).2 = b <;> simp [h]

private theorem map_margXY {α β γ δ : Type*} [Fintype α] [Fintype β] [Fintype γ] [Fintype δ]
    (Q : FinDist δ) (f₁ : δ → α) (f₂ : δ → β) (f₃ : δ → γ) :
    (Q.map (fun d => (f₁ d, f₂ d, f₃ d))).margXY = Q.map (fun d => (f₁ d, f₂ d)) := by
  classical
  ext ⟨x, y⟩
  simp only [FinDist.margXY, FinDist.map, Prod.mk.injEq]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun d _ => ?_
  by_cases h1 : f₁ d = x <;> by_cases h2 : f₂ d = y <;> simp [h1, h2]

private theorem map_margXZ {α β γ δ : Type*} [Fintype α] [Fintype β] [Fintype γ] [Fintype δ]
    (Q : FinDist δ) (f₁ : δ → α) (f₂ : δ → β) (f₃ : δ → γ) :
    (Q.map (fun d => (f₁ d, f₂ d, f₃ d))).margXZ = Q.map (fun d => (f₁ d, f₃ d)) := by
  classical
  ext ⟨x, z⟩
  simp only [FinDist.margXZ, FinDist.map, Prod.mk.injEq]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun d _ => ?_
  by_cases h1 : f₁ d = x <;> by_cases h3 : f₃ d = z <;> simp [h1, h3]

private theorem clutterTriple_margXZ_prob (N : ℕ) (hN : 0 < N) (b : Bool) (s : Fin N) :
    (clutterTriple N hN).margXZ.prob (b, s) = (1 / 2 : ℝ) * (N : ℝ)⁻¹ := by
  classical
  have hmap : (clutterTriple N hN).margXZ =
      (clutterSource N hN).map (fun p => (p.1 p.2, p.2)) :=
    map_margXZ (clutterSource N hN) (fun p => p.1 p.2) (fun p => tagContext p.1 p.2) Prod.snd
  have hval : ∀ x : Bool,
      (clutterTriple N hN).margXZ.prob (x, s) =
        ∑ v : Fin N → Bool, if v s = x then (clutterSource N hN).prob (v, s) else 0 := by
    intro x
    rw [hmap]
    simp only [FinDist.map, Fintype.sum_prod_type, Prod.mk.injEq]
    refine Finset.sum_congr rfl fun v _ => ?_
    rw [Finset.sum_eq_single s]
    · simp
    · intro s' _ hne; simp [hne]
    · intro hmem; exact absurd (Finset.mem_univ s) hmem
  have hsym : (clutterTriple N hN).margXZ.prob (true, s) =
      (clutterTriple N hN).margXZ.prob (false, s) := by
    rw [hval true, hval false]
    refine Fintype.sum_equiv (flipAtEquiv s) _ _ fun v => ?_
    rw [clutterSource_prob, clutterSource_prob]
    change (if v s = true then _ else _) = (if flipAt s v s = false then _ else _)
    rw [flipAt_self]
    cases v s <;> simp
  have hsum : (clutterTriple N hN).margXZ.prob (true, s) +
      (clutterTriple N hN).margXZ.prob (false, s) = (N : ℝ)⁻¹ := by
    rw [hval true, hval false, ← Finset.sum_add_distrib]
    have hpt : ∀ v : Fin N → Bool,
        (if v s = true then (clutterSource N hN).prob (v, s) else 0) +
          (if v s = false then (clutterSource N hN).prob (v, s) else 0) =
          (clutterSource N hN).prob (v, s) := by
      intro v; cases v s <;> simp
    simp_rw [hpt]
    exact clutterSource_sum_v N hN s
  cases b <;> linarith

/-- **Unbounded Shannon invariance across all clutter sizes `N ≥ 1`:** the
    self-tagged context `Y` always determines `X` completely (`H(X | Y) = 0`,
    `I(X; Y) = ln 2`), while the narrow pointer `E = S` carries zero standalone
    and zero conditional Shannon information (`I(X; E) = 0`, `I(X; E | Y) = 0`). -/
theorem clutter_shannon_invariance (N : ℕ) (hN : 0 < N) :
    let P := clutterTriple N hN
    H_cond P.margXY = 0 ∧
      I P.margXY = Real.log 2 ∧
      I P.margXZ = 0 ∧
      I_cond P = 0 := by
  dsimp only
  set P := clutterTriple N hN
  have hXY_map : P.margXY = (clutterSource N hN).map (fun p => (p.1 p.2, tagContext p.1 p.2)) :=
    map_margXY (clutterSource N hN) (fun p => p.1 p.2) (fun p => tagContext p.1 p.2) Prod.snd
  have hHcond : H_cond P.margXY = 0 := by
    rw [H_cond_eq_zero_iff]
    intro y hy
    have hex : ∃ x₀ : Bool, 0 < P.margXY.prob (x₀, y) := by
      by_contra h
      have h0 : P.margXY.snd.prob y = 0 := by
        show ∑ x : Bool, P.margXY.prob (x, y) = 0
        refine Finset.sum_eq_zero fun x _ => ?_
        have hle : P.margXY.prob (x, y) ≤ 0 := not_lt.mp fun hpos => h ⟨x, hpos⟩
        exact le_antisymm hle (P.margXY.nonneg (x, y))
      linarith
    rcases hex with ⟨x₀, hx₀⟩
    refine ⟨x₀, fun x hx => ?_⟩
    rw [hXY_map] at hx₀ hx
    rcases exists_of_map_prob_pos hx₀ with ⟨⟨v₀, s₀⟩, h₀⟩
    rcases exists_of_map_prob_pos hx with ⟨⟨v, s⟩, h₁⟩
    rcases Prod.mk.inj h₀ with ⟨hv₀, hy₀⟩
    rcases Prod.mk.inj h₁ with ⟨hv₁, hy₁⟩
    rcases tagContext_injective (hy₁.trans hy₀.symm) with ⟨rfl, rfl⟩
    exact hv₁.symm.trans hv₀
  have hN_ne : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hN.ne'
  have hXZ : ∀ b s, P.margXZ.prob (b, s) = (1 / 2 : ℝ) * (N : ℝ)⁻¹ :=
    clutterTriple_margXZ_prob N hN
  have hmargX : ∀ b : Bool, P.margX.prob b = 1 / 2 := by
    intro b
    rw [← P.margXZ_fst]
    simp only [FinDist.fst, hXZ, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul]
    rw [← mul_assoc, mul_comm (N : ℝ) (1 / 2 : ℝ), mul_assoc, mul_inv_cancel₀ hN_ne, mul_one]
  have hIXY : I P.margXY = Real.log 2 := by
    rw [I_eq_H_sub_H_cond, P.margXY_fst, hHcond, sub_zero]
    exact H_uniform_bool P.margX hmargX
  have hIXZ : I P.margXZ = 0 := by
    rw [I_eq_kl_prod]
    have hprod : P.margXZ = P.margXZ.fst.prod P.margXZ.snd := by
      ext ⟨b, s⟩
      have hfst : P.margXZ.fst.prob b = 1 / 2 := by
        rw [P.margXZ_fst]
        exact hmargX b
      have hsnd : P.margXZ.snd.prob s = (N : ℝ)⁻¹ := by
        simp only [FinDist.snd, Fintype.sum_bool, hXZ]
        ring
      simp only [FinDist.prod, hXZ, hfst, hsnd]
    rw [← hprod]
    exact (kl_eq_zero_iff (fun _ h => h)).mpr rfl
  have hIcond : I_cond P = 0 := by
    rw [I_cond_eq_zero_iff_isMarkov]
    classical
    let decodeE : (Fin N → Bool × Bool) → Fin N := fun y =>
      if h : ∃ s : Fin N, (y s).1 = true then Classical.choose h else ⟨0, hN⟩
    have hdecode : ∀ (v : Fin N → Bool) (s : Fin N), decodeE (tagContext v s) = s := by
      intro v s
      have hex : ∃ s' : Fin N, (tagContext v s s').1 = true := ⟨s, by simp [tagContext]⟩
      have heq : Classical.choose hex = s := of_decide_eq_true (Classical.choose_spec hex)
      simp only [decodeE, dif_pos hex, heq]
    have hext : P = (Kernel.deterministic decodeE).extend P.margXY := by
      ext ⟨x, y, e⟩
      simp only [Kernel.extend, Kernel.deterministic]
      rw [hXY_map]
      simp only [P, clutterTriple, FinDist.map, Finset.sum_mul]
      refine Finset.sum_congr rfl fun p _ => ?_
      by_cases hxy : (p.1 p.2, tagContext p.1 p.2) = (x, y)
      · rcases Prod.mk.inj hxy with ⟨hx, hy⟩
        rw [← hy, hdecode p.1 p.2]
        by_cases he : p.2 = e <;> simp [hx, hy, he]
      · have hne : (p.1 p.2, tagContext p.1 p.2, p.2) ≠ (x, y, e) := by
          intro heq
          rcases Prod.mk.inj heq with ⟨hx, hye⟩
          rcases Prod.mk.inj hye with ⟨hy, _⟩
          exact hxy (Prod.ext hx hy)
        simp [hxy, hne]
    rw [hext]
    exact (Kernel.deterministic decodeE).extend_isMarkov P.margXY
  exact ⟨hHcond, hIXY, hIXZ, hIcond⟩

/-- **Static `m`-slot clutter dilution floor:** for any static subset
    `M : Finset (Fin N)` of size `|M| ≤ m` and any well-supported predictor
    `q : Kernel (M → Bool × Bool) Bool`, expected log-loss is bounded below by
    `(1 - m / N) * ln 2` (and exactly `(1 - |M| / N) * ln 2` at equality). -/
theorem clutter_static_slot_budget_floor (N m : ℕ) (hN : 0 < N)
    (M : Finset (Fin N)) (hM : M.card ≤ m)
    (q : Kernel (M → Bool × Bool) Bool)
    (hcov : CoversSupport (clutterStaticDist N hN M) q) :
    (1 - (m : ℝ) / (N : ℝ)) * Real.log 2 ≤
      expectedLogLoss (clutterStaticDist N hN M) q := by
  classical
  set Q := clutterStaticDist N hN M
  let proj : (Fin N → Bool) × Fin N → (M → Bool × Bool) :=
    fun p i => tagContext p.1 p.2 i.1
  let Miss : Finset (M → Bool × Bool) :=
    Finset.univ.filter (fun y => ∀ i : M, (y i).1 = false)
  have hmiss_sym : ∀ y ∈ Miss, Q.prob (true, y) = Q.prob (false, y) := by
    intro y hyMiss
    have hy : ∀ i : M, (y i).1 = false := (Finset.mem_filter.mp hyMiss).2
    simp only [Q, clutterStaticDist, FinDist.map]
    refine Fintype.sum_equiv (flipPairEquiv N) _ _ fun ⟨v, s⟩ => ?_
    rw [clutterSource_prob, clutterSource_prob]
    simp only [flipPairEquiv, Equiv.coe_fn_mk]
    have hiff :
        ((v s, fun i : M => tagContext v s i.1) = (true, y)) ↔
          ((flipAt s v s, fun i : M => tagContext (flipAt s v) s i.1) = (false, y)) := by
      simp only [Prod.mk.injEq, flipAt_self]
      constructor
      · rintro ⟨hv, hctx⟩
        refine ⟨by simp [hv], ?_⟩
        funext i
        have hi : tagContext v s i.1 = y i := congrFun hctx i
        have hne : i.1 ≠ s := by
          have htag := congrArg Prod.fst hi
          rw [hy i] at htag
          simpa [tagContext] using htag
        simpa [tagContext, flipAt_ne hne] using hi
      · rintro ⟨hv, hctx⟩
        refine ⟨by cases h : v s <;> simp_all, ?_⟩
        funext i
        have hi : tagContext (flipAt s v) s i.1 = y i := congrFun hctx i
        have hne : i.1 ≠ s := by
          have htag := congrArg Prod.fst hi
          rw [hy i] at htag
          simpa [tagContext] using htag
        simpa [tagContext, flipAt_ne hne] using hi
    by_cases h1 : (v s, fun i : M => tagContext v s i.1) = (true, y)
    · rw [if_pos h1, if_pos (hiff.mp h1)]
    · rw [if_neg h1, if_neg (mt hiff.mpr h1)]
  have hterm_miss : ∀ y ∈ Miss,
      (if hy : 0 < Q.snd.prob y then Q.snd.prob y * H (Q.condFst y hy) else 0) =
        Q.snd.prob y * Real.log 2 := by
    intro y hyMiss
    by_cases hy : 0 < Q.snd.prob y
    · rw [dif_pos hy]
      congr 1
      apply H_uniform_bool
      have hsym := hmiss_sym y hyMiss
      have hsnd : Q.snd.prob y = Q.prob (true, y) + Q.prob (false, y) := by
        simp [FinDist.snd]
      intro b
      show Q.prob (b, y) / Q.snd.prob y = 1 / 2
      rw [div_eq_iff hy.ne']
      cases b <;> linarith
    · rw [dif_neg hy]
      have hy0 : Q.snd.prob y = 0 := le_antisymm (not_lt.mp hy) (Q.snd.nonneg y)
      rw [hy0, zero_mul]
  have hmiss_mass : ∑ y ∈ Miss, Q.snd.prob y = 1 - (M.card : ℝ) / (N : ℝ) := by
    have hsnd_map : Q.snd = (clutterSource N hN).map proj :=
      map_snd (clutterSource N hN) (fun p => (p.1 p.2, proj p))
    rw [hsnd_map]
    simp only [FinDist.map]
    rw [Finset.sum_comm]
    trans ∑ p : (Fin N → Bool) × Fin N, if p.2 ∉ M then (clutterSource N hN).prob p else 0
    · refine Finset.sum_congr rfl fun ⟨v, s⟩ _ => ?_
      have hmem : proj (v, s) ∈ Miss ↔ s ∉ M := by
        simp only [Miss, Finset.mem_filter, Finset.mem_univ, true_and, proj, tagContext,
          decide_eq_false_iff_not]
        constructor
        · intro h hs
          exact h ⟨s, hs⟩ rfl
        · intro hs i heq
          exact hs (heq ▸ i.2)
      by_cases hs : s ∉ M
      · rw [if_pos hs, Finset.sum_eq_single (proj (v, s))]
        · simp
        · intro y _ hne; simp [Ne.symm hne]
        · intro hnot; exact absurd (hmem.mpr hs) hnot
      · rw [if_neg hs]
        refine Finset.sum_eq_zero fun y hy => ?_
        have hne : proj (v, s) ≠ y := fun heq => hs (hmem.mp (heq ▸ hy))
        simp [hne]
    rw [Fintype.sum_prod_type, Finset.sum_comm]
    have hsum_s : ∀ s : Fin N,
        (∑ v : Fin N → Bool, if s ∉ M then (clutterSource N hN).prob (v, s) else 0) =
          if s ∉ M then (N : ℝ)⁻¹ else 0 := by
      intro s
      by_cases hs : s ∉ M
      · simp only [if_pos hs]
        exact clutterSource_sum_v N hN s
      · simp only [if_neg hs, Finset.sum_const_zero]
    simp_rw [hsum_s]
    rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul]
    have hfilt : Finset.univ.filter (fun s : Fin N => s ∉ M) = Finset.univ \ M := by
      ext s; simp
    rw [hfilt, Finset.card_sdiff, Finset.inter_univ, Finset.card_univ, Fintype.card_fin]
    have hM_le_N : M.card ≤ N := by
      simpa only [Finset.card_univ, Fintype.card_fin] using Finset.card_le_univ M
    rw [Nat.cast_sub hM_le_N, sub_mul, mul_inv_cancel₀ (Nat.cast_ne_zero.mpr hN.ne'),
      div_eq_mul_inv]
  have hHcond_ge : (1 - (M.card : ℝ) / (N : ℝ)) * Real.log 2 ≤ H_cond Q := by
    rw [H_cond_eq_sum]
    calc
      (1 - (M.card : ℝ) / (N : ℝ)) * Real.log 2
        = (∑ y ∈ Miss, Q.snd.prob y) * Real.log 2 := by rw [hmiss_mass]
      _ = ∑ y ∈ Miss, Q.snd.prob y * Real.log 2 := Finset.sum_mul _ _ _
      _ = ∑ y ∈ Miss, (if hy : 0 < Q.snd.prob y then Q.snd.prob y * H (Q.condFst y hy) else 0) :=
          (Finset.sum_congr rfl hterm_miss).symm
      _ ≤ ∑ y : M → Bool × Bool,
            (if hy : 0 < Q.snd.prob y then Q.snd.prob y * H (Q.condFst y hy) else 0) := by
          refine Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ Miss) ?_
          intro y _ _
          split_ifs with hy
          · exact mul_nonneg hy.le (H_nonneg (Q.condFst y hy))
          · exact le_rfl
  have hmono : (1 - (m : ℝ) / (N : ℝ)) * Real.log 2 ≤ (1 - (M.card : ℝ) / (N : ℝ)) * Real.log 2 := by
    have hlog2_nonneg : 0 ≤ Real.log 2 := Real.log_nonneg (by norm_num)
    have hdiv : (M.card : ℝ) / (N : ℝ) ≤ (m : ℝ) / (N : ℝ) :=
      div_le_div_of_nonneg_right (Nat.cast_le.mpr hM) (Nat.cast_nonneg N)
    exact mul_le_mul_of_nonneg_right (by linarith) hlog2_nonneg
  exact le_trans hmono (le_trans hHcond_ge (expectedLogLoss_ge_H_cond Q q hcov))

/-- **Narrow-selector `1`-slot restoration:** under a `1`-slot read budget
    (reading only `Y E`), the trivial slot decoder `fun slot => slot.2` covers
    support and achieves `0` expected log-loss for every `N ≥ 1`, yielding
    usable-information gain at least `(1 - 1 / N) * ln 2` at `I(X; E | Y) = 0`. -/
theorem clutter_routed_one_slot_zero_loss (N : ℕ) (hN : 0 < N) :
    let q : Kernel (Bool × Bool) Bool := Kernel.deterministic Prod.snd
    CoversSupport (clutterRoutedDist N hN) q ∧
      expectedLogLoss (clutterRoutedDist N hN) q = 0 := by
  dsimp only
  let q : Kernel (Bool × Bool) Bool := Kernel.deterministic Prod.snd
  have hzero : ∀ (x : Bool) (slot : Bool × Bool),
      slot.2 ≠ x → (clutterRoutedDist N hN).prob (x, slot) = 0 := by
    intro x slot hne
    classical
    simp only [clutterRoutedDist, FinDist.map]
    refine Finset.sum_eq_zero fun p _ => ?_
    split_ifs with h
    · exfalso
      have h1 : p.1 p.2 = x := congrArg Prod.fst h
      have h2 : (tagContext p.1 p.2 p.2).2 = slot.2 := congrArg (Prod.snd ∘ Prod.snd) h
      exact hne (by simpa [tagContext, h1] using h2.symm)
    · rfl
  refine ⟨?_, ?_⟩
  · intro x slot hq
    apply hzero x slot
    intro heq
    have h1 : q.trans slot x = 1 := by simp [q, Kernel.deterministic, heq]
    linarith
  · unfold expectedLogLoss
    rw [neg_eq_zero]
    refine Finset.sum_eq_zero fun x _ => Finset.sum_eq_zero fun slot _ => ?_
    by_cases h : slot.2 = x
    · have h1 : q.trans slot x = 1 := by simp [q, Kernel.deterministic, h]
      rw [h1, Real.log_one, mul_zero]
    · rw [hzero x slot h, zero_mul]

end

end Complementarity
