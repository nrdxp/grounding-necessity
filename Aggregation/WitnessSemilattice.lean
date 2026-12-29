import Grounding.Bridge
import Complementarity.RoutingCapacity
import Aggregation.VoucherImpossibility
import Mathlib.Topology.Instances.Real.Lemmas
import Mathlib.Analysis.SpecificLimits.Basic

/-!
# Aggregation.WitnessSemilattice — Two-Sided Sound Witnesses, Join-Semilattice Dominance,
  the `α = 0` Phase Transition, and Route-Then-Verify Flood Defense

Connects `Grounding.Bridge` (`DeterminedOnSupport`, `selectiveErr`, `abstainProb`) and
`Complementarity.RoutingCapacity` (`pGuess`) to multi-agent verification and aggregation:

* `IsSoundWitness` (`IsSoundCertifier := IsSoundWitness true`,
  `IsSoundRefuter := IsSoundWitness false`) & `soundWitness_implies_determined_on_fiber` (`C16`) —
  the two one-sided sound admission endpoints (Bounded/Mathematical `β = 0` vs.
  Defeasible/Scientific `α = 0`), each forcing fiber-wise `DeterminedOnSupport` when a
  witness fires, and together yielding `H(φ | R) = 0` via `Grounding.Bridge`.
* `ambiguous_fiber_blocks_both_closed_gates` & `twoSided_soundGate_abstention_bridge` (`C17`) —
  Paper 1 Grounding Honesty + direct `Grounding.Bridge` selective-abstention bridge:
  on any undetermined fiber `r`, *neither* closed sound gate can fire, and any two-sided
  sound witness gate on `R` has `selectiveErr = 0` and must abstain with probability `1`
  on every ambiguous record (`c ≤ abstainProb`).
* `soundWitness_monotone_under_extension` (`C18`) — Support-Shrinking Monotonicity under
  `AbsCont` (covering both joint record extensions `R ↦ (R, E)` and conditioned posteriors),
  contrasted with `provisional_unrefuted_nonmonotone_witness`.
* `joinWitnessOn` & `joinWitnessOn_image_invariance` / `joinWitness_clone_invariance` (`C19`) —
  algebraic Sybil/clone immunity (`v ∨ v = v`) for join-semilattice aggregation over any
  subset `S : Finset ι`.
* `joinWitnessOn_zero_false_alarm` (`C20`) — unified zero-false-alarm theorem parameterized
  by target truth value `b : Bool` and arbitrary noisy router `A : E → Finset ι`: covers
  sound refutation (`α = 0`), sound certification (`β = 0`), AND pre-verification routing
  in one universal law.
* `joinRefute_exponential_defect_suppression` (`C21`) — heterogeneous `indepBernoulli`
  challengers (`q_j ≥ q`) drive missed-defect probability to
  `p_mono · ∏ j, (1 - q_j) ≤ p_mono · (1 - q)^d`.
* `noisy_veto_risk_eq` (`C22`), `veto_zero_error_iff_sound` (`C23`),
  `unsound_veto_floor_and_paralysis` + `fixed_quorum_unsound_veto_paralysis` (`C24`), and
  `unsound_veto_threshold_and_turning_point` (`C25`) — exact `α = 0` vs. `α > 0` phase
  transition: `lim_{d→∞} R_veto(d) = 0 ↔ α = 0`, strictly positive uniform floor
  `0 < min((1 - p₀) p_mono, p₀ α)`, asymptotic vetocracy paralysis `→ p₀` (persisting even
  for any fixed `k`-of-`d` quorum `k ≥ 1`!), exact `d = 1` likelihood-ratio threshold,
  and least finite optimal challenger horizon `D`.
* `route_then_verify_asymmetry`, `route_then_verify_card_ceiling`,
  `verifier_budget_flooding_floor`, and `bucket_triage_dominance_witness` (`C26`) —
  Brandolini/Sybil flooding ceiling (`≤ r / K` unrouted, `≤ min 1 (r · P_guess(S | E)) ≤
  min 1 (r · |E| · M)` routed) and exact `m`-bucket dominance witness achieving
  `min 1 (r / b)` detection while preserving `α = 0` via `C20`.
-/

namespace Aggregation

open Grounding Complementarity Filter Topology

noncomputable section

variable {R X W E ι : Type*}
variable [Fintype R] [Fintype X] [Fintype W] [Fintype E] [Fintype ι] [DecidableEq ι]

/-- Unified one-sided sound witness predicate targeting truth value `b : Bool`:
    an accepted witness `V r π = true` guarantees `φ r x = b` everywhere on the
    positive-probability support of fiber `r`. -/
def IsSoundWitness (b : Bool) (P : FinDist (R × X)) (φ : R → X → Bool) (V : R → W → Bool) :
    Prop :=
  ∀ r π, V r π = true → ∀ x, 0 < P.prob (r, x) → φ r x = b

/-- One-sided sound certification gate (Bounded / Mathematical endpoint, `β = 0`). -/
abbrev IsSoundCertifier (P : FinDist (R × X)) (φ : R → X → Bool) (V : R → W → Bool) : Prop :=
  IsSoundWitness true P φ V

/-- One-sided sound refutation gate (Defeasible / Scientific endpoint, `α = 0`). -/
abbrev IsSoundRefuter (P : FinDist (R × X)) (φ : R → X → Bool) (V : R → W → Bool) : Prop :=
  IsSoundWitness false P φ V

omit [Fintype W] in
/-- Exact Boolean duality between sound refuters and sound certifiers. -/
theorem isSoundRefuter_iff_certifier_not (P : FinDist (R × X)) (φ : R → X → Bool)
    (V : R → W → Bool) :
    IsSoundRefuter P φ V ↔ IsSoundCertifier P (fun r x => !(φ r x)) V := by
  simp [IsSoundRefuter, IsSoundCertifier, IsSoundWitness]

omit [Fintype W] in
/-- **C16 — Two-Sided Sound Witness Determination Bridge (`Grounding.Bridge`):**
    1. Whenever `IsSoundWitness b P φ V` accepts `(r, π)`, `φ r x = b` is constant on
       `supp(P_{X | R = r})`.
    2. If every positive-probability record `r` admits either a sound certifying witness
       or a sound refuting witness, then `DeterminedOnSupport P φ` and
       `H_cond (claimDist P φ) = 0`. -/
theorem soundWitness_implies_determined_on_fiber
    (P : FinDist (R × X)) (φ : R → X → Bool) (V_c V_r : R → W → Bool)
    (hc : IsSoundCertifier P φ V_c) (hr : IsSoundRefuter P φ V_r) :
    (∀ (b : Bool) (V : R → W → Bool), IsSoundWitness b P φ V →
      ∀ r π, V r π = true →
        ∀ x₁ x₂, 0 < P.prob (r, x₁) → 0 < P.prob (r, x₂) → φ r x₁ = b ∧ φ r x₁ = φ r x₂) ∧
    ((∀ r, 0 < P.fst.prob r → (∃ π, V_c r π = true) ∨ (∃ π, V_r r π = true)) →
      DeterminedOnSupport P φ ∧ H_cond (claimDist P φ) = 0) := by
  refine ⟨?_, ?_⟩
  · intro b V hV r π hπ x₁ x₂ hx₁ hx₂
    have h1 := hV r π hπ x₁ hx₁
    have h2 := hV r π hπ x₂ hx₂
    exact ⟨h1, h1.trans h2.symm⟩
  · intro hcov
    have hdet : DeterminedOnSupport P φ := by
      intro r x₁ x₂ hx₁ hx₂
      have hr_pos : 0 < P.fst.prob r :=
        lt_of_lt_of_le hx₁
          (Finset.single_le_sum (fun x _ => P.nonneg (r, x)) (Finset.mem_univ x₁))
      rcases hcov r hr_pos with ⟨π, hπ⟩ | ⟨π, hπ⟩
      · exact (hc r π hπ x₁ hx₁).trans (hc r π hπ x₂ hx₂).symm
      · exact (hr r π hπ x₁ hx₁).trans (hr r π hπ x₂ hx₂).symm
    exact ⟨hdet, (H_cond_claim_eq_zero_iff_determinedOnSupport P φ).mpr hdet⟩

omit [Fintype W] in
/-- **C17a — Grounding Honesty of Closed Sound Gates:** on any record fiber `r` where
    `φ(r, X)` is undetermined on support (positive probability for both `true` and `false`),
    *neither* a closed sound certifier *nor* a closed sound refuter can accept any witness.
    Sound empirical certification or refutation strictly requires extending `R` with an
    external grounding observation `E_ver`. -/
theorem ambiguous_fiber_blocks_both_closed_gates
    (P : FinDist (R × X)) (φ : R → X → Bool) (V_c V_r : R → W → Bool)
    (hc : IsSoundCertifier P φ V_c) (hr : IsSoundRefuter P φ V_r)
    (r : R) (x₁ x₂ : X)
    (h1 : 0 < P.prob (r, x₁)) (h2 : 0 < P.prob (r, x₂)) (hne : φ r x₁ ≠ φ r x₂) :
    (∀ π, V_c r π = false) ∧ (∀ π, V_r r π = false) := by
  refine ⟨fun π => ?_, fun π => ?_⟩
  · cases h : V_c r π with
    | false => rfl
    | true => exact absurd ((hc r π h x₁ h1).trans (hc r π h x₂ h2).symm) hne
  · cases h : V_r r π with
    | false => rfl
    | true => exact absurd ((hr r π h x₁ h1).trans (hr r π h x₂ h2).symm) hne

omit [Fintype W] in
private theorem claimDist_prob_eq_zero_of_soundWitness
    (b : Bool) (P : FinDist (R × X)) (φ : R → X → Bool) (V : R → W → Bool)
    (hV : IsSoundWitness b P φ V) (r : R) (π : W) (hπ : V r π = true) :
    (claimDist P φ).prob (!b, r) = 0 := by
  classical
  simp only [claimDist, FinDist.map]
  refine Finset.sum_eq_zero fun ⟨r', x⟩ _ => ?_
  split_ifs with h
  · rcases Prod.mk.inj h with ⟨hφ, hr'⟩
    subst hr'
    by_contra hne
    have hpos : 0 < P.prob (r', x) := lt_of_le_of_ne (P.nonneg _) (Ne.symm hne)
    have hb := hV r' π hπ x hpos
    rw [hb] at hφ
    cases b <;> cases hφ
  · rfl

omit [Fintype W] in
/-- **C17b — Direct Selective-Abstention Bridge (`Grounding.Bridge`):**
    any selective gate `K : Kernel R (Option Bool)` that commits to `some true` only on
    records admitting a sound certifying witness `V_c` and commits to `some false` only
    on records admitting a sound refuting witness `V_r` achieves `selectiveErr P φ K = 0`;
    consequently, whenever `¬ DeterminedOnSupport P φ`, there is a strictly positive
    floor `c > 0` depending only on `(P, φ)` such that every such gate abstains with
    probability `1` on every ambiguous record and satisfies `c ≤ abstainProb P K`. -/
theorem twoSided_soundGate_abstention_bridge
    (P : FinDist (R × X)) (φ : R → X → Bool) (V_c V_r : R → W → Bool)
    (hc : IsSoundCertifier P φ V_c) (hr : IsSoundRefuter P φ V_r)
    (hnd : ¬ DeterminedOnSupport P φ) :
    ∃ c > 0, ∀ K : Kernel R (Option Bool),
      (∀ r, 0 < K.trans r (some true) → ∃ π, V_c r π = true) →
      (∀ r, 0 < K.trans r (some false) → ∃ π, V_r r π = true) →
      selectiveErr P φ K = 0 ∧
      (∀ r, 0 < (claimDist P φ).prob (true, r) → 0 < (claimDist P φ).prob (false, r) →
        K.trans r none = 1) ∧
      c ≤ abstainProb P K := by
  obtain ⟨c, hcpos, hbridge⟩ := undetermined_zero_error_forces_abstain P φ hnd
  refine ⟨c, hcpos, fun K hKt hKf => ?_⟩
  have hzero : selectiveErr P φ K = 0 := by
    unfold selectiveErr
    refine Finset.sum_eq_zero fun r _ => ?_
    have hterm1 : (claimDist P φ).prob (true, r) * K.trans r (some false) = 0 := by
      by_cases hkf : K.trans r (some false) = 0
      · rw [hkf, mul_zero]
      · have hkpos : 0 < K.trans r (some false) :=
          lt_of_le_of_ne (K.nonneg r (some false)) (Ne.symm hkf)
        obtain ⟨π, hπ⟩ := hKf r hkpos
        have hq0 := claimDist_prob_eq_zero_of_soundWitness false P φ V_r hr r π hπ
        simp only [Bool.not_false] at hq0
        rw [hq0, zero_mul]
    have hterm2 : (claimDist P φ).prob (false, r) * K.trans r (some true) = 0 := by
      by_cases hkt : K.trans r (some true) = 0
      · rw [hkt, mul_zero]
      · have hkpos : 0 < K.trans r (some true) :=
          lt_of_le_of_ne (K.nonneg r (some true)) (Ne.symm hkt)
        obtain ⟨π, hπ⟩ := hKt r hkpos
        have hq0 := claimDist_prob_eq_zero_of_soundWitness true P φ V_c hc r π hπ
        simp only [Bool.not_true] at hq0
        rw [hq0, zero_mul]
    rw [hterm1, hterm2, add_zero]
  have ⟨habst, hfloor⟩ := hbridge K hzero
  exact ⟨hzero, habst, hfloor⟩

omit [Fintype W] in
/-- **C18a — Support-Shrinking Monotonicity Under Record Extension & Conditioning (`M`):**
    whenever `P_ext : FinDist ((R × E) × X)` has `(R, X)` marginal absolutely continuous
    with respect to `P` (covering both marginal-preserving joint extensions `R ↦ (R, E)`
    and conditioned posteriors `P(· | E = e₀)`), any sound witness gate on `R` remains
    sound on `(R, E)`. -/
theorem soundWitness_monotone_under_extension
    (b : Bool) (P : FinDist (R × X)) (P_ext : FinDist ((R × E) × X))
    (hsupp : (P_ext.map (fun ((r, _), x) => (r, x))).AbsCont P)
    (φ : R → X → Bool) (V : R → W → Bool) :
    IsSoundWitness b P φ V →
      IsSoundWitness b P_ext (fun (r, _) x => φ r x) (fun (r, _) π => V r π) := by
  classical
  intro hV ⟨r, e⟩ π hπ x hpos
  have hmap_pos : 0 < (P_ext.map (fun ((r, _), x) => (r, x))).prob (r, x) := by
    simp only [FinDist.map]
    refine lt_of_lt_of_le hpos ?_
    have hle := Finset.single_le_sum
      (f := fun p : (R × E) × X => if (p.1.1, p.2) = (r, x) then P_ext.prob p else 0)
      (fun p _ => by dsimp only; split_ifs; exact P_ext.nonneg p; exact le_rfl)
      (Finset.mem_univ ((r, e), x))
    simpa using hle
  have hP_ne : P.prob (r, x) ≠ 0 := fun h0 => hmap_pos.ne' (hsupp (r, x) h0)
  have hP_pos : 0 < P.prob (r, x) := lt_of_le_of_ne (P.nonneg (r, x)) (Ne.symm hP_ne)
  exact hV r π hπ x hP_pos

/-- **C18b — Non-Monotonicity Witness for Provisional "Unrefuted" Status:**
    an ambiguous record `r` blocks every closed sound refuter on `R`, yet an extension
    `(r, e)` shrinks support into a false fiber where a sound refuter fires. -/
theorem provisional_unrefuted_nonmonotone_witness :
    ∃ (P_ext : FinDist ((Unit × Bool) × Bool)) (φ : Unit → Bool → Bool)
      (V_ext : (Unit × Bool) → Unit → Bool),
      let P := P_ext.map (fun ((r, _), x) => (r, x))
      (∀ (V : Unit → Unit → Bool), IsSoundRefuter P φ V → ∀ π, V () π = false) ∧
      IsSoundRefuter P_ext (fun (r, _) x => φ r x) V_ext ∧
      ∃ e : Bool, 0 < P_ext.fst.prob ((), e) ∧ V_ext ((), e) () = true := by
  let P_ext : FinDist ((Unit × Bool) × Bool) :=
    { prob := fun ((_, e), x) => if e = x then (1 / 2 : ℝ) else 0
      nonneg := fun ⟨⟨_, e⟩, x⟩ => by dsimp only; split_ifs <;> norm_num
      sum_eq_one := by
        rw [Fintype.sum_prod_type]
        simp }
  refine ⟨P_ext, fun _ x => x, fun (_, e) _ => !e, ?_, ?_, ?_⟩
  · intro V hV π
    have hT : 0 < (P_ext.map (fun ((r, _), x) => (r, x))).prob ((), true) := by
      simp only [FinDist.map, P_ext, Fintype.sum_prod_type, Fintype.sum_unique, Fintype.sum_bool]
      norm_num
    cases h : V () π with
    | false => rfl
    | true =>
      have hbad := hV () π h true hT
      cases hbad
  · intro ⟨(), e⟩ π hV x hpos
    dsimp only at hV hpos ⊢
    cases e
    · cases x
      · rfl
      · simp [P_ext] at hpos
    · simp at hV
  · refine ⟨false, ?_, rfl⟩
    simp only [FinDist.fst, P_ext, Fintype.sum_bool]
    norm_num

/-- Unified join-semilattice witness aggregation over an inspected subset `S : Finset ι`:
    `⋁_{j ∈ S} V(r, z_j)`. Specializes to full-pool `joinWitness` (`S = Finset.univ`)
    and routed `r`-budget verification (`S = A e`). -/
def joinWitnessOn {ι : Type*} (V : R → W → Bool) (S : Finset ι)
    (r : R) (z : ι → W) : Bool :=
  decide (∃ j ∈ S, V r (z j) = true)

/-- Full-pool join-semilattice aggregation across `n` candidate witnesses. -/
abbrev joinWitness {n : ℕ} (V : R → W → Bool) (r : R) (z : Fin n → W) : Bool :=
  joinWitnessOn V Finset.univ r z

omit [Fintype R] [Fintype W] in
/-- **C19a — Idempotent Join-Semilattice Image Invariance (`v ∨ v = v`):**
    any two inspected subsets and witness tuples with the same image of distinct witnesses
    produce the exact same join-semilattice output (giving clone invariance, deduplication,
    and permutation invariance in one law). -/
theorem joinWitnessOn_image_invariance {ι₁ ι₂ : Type*}
    (V : R → W → Bool) (r : R)
    (S₁ : Finset ι₁) (z₁ : ι₁ → W) (S₂ : Finset ι₂) (z₂ : ι₂ → W)
    (himg : ∀ π, (∃ j ∈ S₁, z₁ j = π) ↔ (∃ k ∈ S₂, z₂ k = π)) :
    joinWitnessOn V S₁ r z₁ = joinWitnessOn V S₂ r z₂ := by
  unfold joinWitnessOn
  rw [decide_eq_decide]
  constructor
  · rintro ⟨j, hj, hV⟩
    obtain ⟨k, hk, hzk⟩ := (himg (z₁ j)).mp ⟨j, hj, rfl⟩
    exact ⟨k, hk, hzk.symm ▸ hV⟩
  · rintro ⟨k, hk, hV⟩
    obtain ⟨j, hj, hzj⟩ := (himg (z₂ k)).mpr ⟨k, hk, rfl⟩
    exact ⟨j, hj, hzj.symm ▸ hV⟩

omit [Fintype R] [Fintype W] in
/-- **C19b — Concrete `m₀`-Clone Immunity Corollary:** duplicating a monoculture agent
    `m₀ ≥ 1` times alongside `d` challengers leaves the join-semilattice output identical
    to keeping `1` copy alongside those `d` challengers. -/
theorem joinWitness_clone_invariance {m₀ d : ℕ} (hm₀ : 1 ≤ m₀)
    (V : R → W → Bool) (r : R) (w₀ : W) (chal : Fin d → W) :
    joinWitness V r (fun k : Fin (m₀ + d) =>
        if h : k.1 < m₀ then w₀ else chal ⟨k.1 - m₀, by omega⟩) =
      joinWitness V r (fun k : Fin (1 + d) =>
        if h : k.1 < 1 then w₀ else chal ⟨k.1 - 1, by omega⟩) := by
  refine joinWitnessOn_image_invariance V r Finset.univ _ Finset.univ _ fun π => ?_
  constructor
  · rintro ⟨j, _, rfl⟩
    by_cases hj : j.1 < m₀
    · refine ⟨⟨0, by omega⟩, Finset.mem_univ _, ?_⟩
      simp [hj]
    · refine ⟨⟨1 + (j.1 - m₀), by omega⟩, Finset.mem_univ _, ?_⟩
      have h1 : ¬ 1 + (j.1 - m₀) < 1 := by omega
      simp [hj, h1]
  · rintro ⟨k, _, rfl⟩
    by_cases hk : k.1 < 1
    · refine ⟨⟨0, by omega⟩, Finset.mem_univ _, ?_⟩
      have h0 : 0 < m₀ := by omega
      simp [hk, h0]
    · refine ⟨⟨m₀ + (k.1 - 1), by omega⟩, Finset.mem_univ _, ?_⟩
      have hm : ¬ m₀ + (k.1 - 1) < m₀ := by omega
      simp [hk, hm]

/-- **C20 — Unified Zero-False-Alarm Immunity (Refutation, Certification, & Routed Triage):**
    under `IsSoundWitness b P φ V`, for *any* index set `ι`, *any* arbitrary noisy router
    `A : E → Finset ι` (including full-pool `A _ = Finset.univ`), and *any* joint law `Q`
    whose `(R, X)` marginal equals `P`, the probability that `joinWitnessOn V (A e) r z`
    fires on a state where `φ r x = !b` is identically `0`.
    - `b = false` (`IsSoundRefuter`): zero false rejections (`α = 0`), preserved under
      arbitrary noisy pre-verification routing `A` and arbitrary ungrounded challengers.
    - `b = true` (`IsSoundCertifier`): zero false acceptances (`β = 0`), preserved under
      arbitrary clones and noisy routing. -/
theorem joinWitnessOn_zero_false_alarm
    (b : Bool) (P : FinDist (R × X)) (Q : FinDist ((R × X) × E × (ι → W)))
    (hmarg : Q.fst = P) (φ : R → X → Bool) (V : R → W → Bool)
    (hV : IsSoundWitness b P φ V) (A : E → Finset ι) :
    (∑ p : (R × X) × E × (ι → W),
      if φ p.1.1 p.1.2 = !b ∧ joinWitnessOn V (A p.2.1) p.1.1 p.2.2 = true
      then Q.prob p else 0) = 0 := by
  refine Finset.sum_eq_zero fun ⟨⟨r, x⟩, ⟨e, z⟩⟩ _ => ?_
  split_ifs with h
  · rcases h with ⟨hφ, hjoin⟩
    simp only [joinWitnessOn, decide_eq_true_eq] at hjoin
    rcases hjoin with ⟨j, _, hVj⟩
    by_contra hne
    have hQpos : 0 < Q.prob ((r, x), (e, z)) := lt_of_le_of_ne (Q.nonneg _) (Ne.symm hne)
    have hPpos : 0 < P.prob (r, x) := by
      rw [← hmarg]
      exact lt_of_lt_of_le hQpos
        (Finset.single_le_sum (fun p _ => Q.nonneg ((r, x), p)) (Finset.mem_univ (e, z)))
    have hb := hV r (z j) hVj x hPpos
    rw [hb] at hφ
    cases b <;> cases hφ
  · rfl

/-- Independent heterogeneous Bernoulli product over `Fin d → Bool` with per-coordinate
    success probabilities `q_chal : Fin d → ℝ`. -/
def indepBernoulli (d : ℕ) (q_chal : Fin d → ℝ)
    (hq0 : ∀ j, 0 ≤ q_chal j) (hq1 : ∀ j, q_chal j ≤ 1) : FinDist (Fin d → Bool) where
  prob v := ∏ j : Fin d, if v j then q_chal j else 1 - q_chal j
  nonneg v := Finset.prod_nonneg fun j _ => by
    split_ifs <;> linarith [hq0 j, hq1 j]
  sum_eq_one := by
    rw [← Fintype.prod_sum (fun (j : Fin d) (b : Bool) => if b then q_chal j else 1 - q_chal j)]
    refine Finset.prod_eq_one fun j _ => ?_
    rw [Fintype.sum_bool]
    simp only [↓reduceIte, Bool.false_eq_true]
    ring

private theorem indepBernoulli_sum_allFalse (d : ℕ) (q_chal : Fin d → ℝ)
    (hq0 : ∀ j, 0 ≤ q_chal j) (hq1 : ∀ j, q_chal j ≤ 1) :
    (∑ v : Fin d → Bool,
      if decide (∃ j : Fin d, v j = true) = false
      then (indepBernoulli d q_chal hq0 hq1).prob v else 0) =
      ∏ j : Fin d, (1 - q_chal j) := by
  have hiff : ∀ v : Fin d → Bool,
      decide (∃ j : Fin d, v j = true) = false ↔ v = fun _ => false := by
    intro v
    simp [funext_iff]
  simp_rw [hiff]
  simp [indepBernoulli]

private theorem indepBernoulli_sum_anyTrue (d : ℕ) (q_chal : Fin d → ℝ)
    (hq0 : ∀ j, 0 ≤ q_chal j) (hq1 : ∀ j, q_chal j ≤ 1) :
    (∑ v : Fin d → Bool,
      if decide (∃ j : Fin d, v j = true) = true
      then (indepBernoulli d q_chal hq0 hq1).prob v else 0) =
      1 - ∏ j : Fin d, (1 - q_chal j) := by
  have htot := (indepBernoulli d q_chal hq0 hq1).sum_eq_one
  have hsplit :
      (∑ v : Fin d → Bool, if decide (∃ j : Fin d, v j = true) = true
        then (indepBernoulli d q_chal hq0 hq1).prob v else 0) +
      (∑ v : Fin d → Bool, if decide (∃ j : Fin d, v j = true) = false
        then (indepBernoulli d q_chal hq0 hq1).prob v else 0) =
      ∑ v : Fin d → Bool, (indepBernoulli d q_chal hq0 hq1).prob v := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun v _ => ?_
    cases decide (∃ j : Fin d, v j = true) <;> simp
  linarith [indepBernoulli_sum_allFalse d q_chal hq0 hq1]

/-- **C21 — Exponential Defect Suppression Under Heterogeneous Independent Challengers:**
    on a defective state where a monoculture substrate misses with probability `p_mono`
    and `d` conditionally independent challengers each discover a valid witness with
    probability `q_chal j ≥ q`, the exact missed-defect probability equals
    `p_mono · ∏ j, (1 - q_chal j)` and is bounded above by `p_mono · (1 - q)^d`. -/
theorem joinRefute_exponential_defect_suppression (d : ℕ)
    (p_mono : ℝ) (hm0 : 0 ≤ p_mono) (hm1 : p_mono ≤ 1)
    (q : ℝ) (q_chal : Fin d → ℝ)
    (hq_lo : ∀ j, q ≤ q_chal j) (hq0 : ∀ j, 0 ≤ q_chal j) (hq1 : ∀ j, q_chal j ≤ 1) :
    let P_mono : FinDist Bool :=
      { prob := fun m => if m then 1 - p_mono else p_mono
        nonneg := fun m => by cases m <;> dsimp <;> linarith
        sum_eq_one := by simp }
    let Q := P_mono.prod (indepBernoulli d q_chal hq0 hq1)
    let missProb := ∑ p : Bool × (Fin d → Bool),
      if p.1 = false ∧ decide (∃ j : Fin d, p.2 j = true) = false then Q.prob p else 0
    missProb = p_mono * (∏ j : Fin d, (1 - q_chal j)) ∧
      missProb ≤ p_mono * (1 - q) ^ d := by
  dsimp only
  have hmiss :
      (∑ p : Bool × (Fin d → Bool),
        if p.1 = false ∧ decide (∃ j : Fin d, p.2 j = true) = false
        then (({ prob := fun m => if m then 1 - p_mono else p_mono
                 nonneg := fun m => by cases m <;> dsimp <;> linarith
                 sum_eq_one := by simp } : FinDist Bool).prod
              (indepBernoulli d q_chal hq0 hq1)).prob p
        else 0) = p_mono * (∏ j : Fin d, (1 - q_chal j)) := by
    rw [Fintype.sum_prod_type, Fintype.sum_bool]
    simp only [Bool.true_eq_false, Bool.false_eq_true, false_and, ↓reduceIte,
      Finset.sum_const_zero, zero_add, true_and, FinDist.prod]
    rw [← indepBernoulli_sum_allFalse d q_chal hq0 hq1, Finset.mul_sum]
    refine Finset.sum_congr rfl fun v _ => ?_
    split_ifs <;> simp
  refine ⟨hmiss, ?_⟩
  rw [hmiss]
  refine mul_le_mul_of_nonneg_left ?_ hm0
  have hpow : (1 - q) ^ d = ∏ _j : Fin d, (1 - q) := by
    simp [Finset.prod_const]
  rw [hpow]
  exact Finset.prod_le_prod (fun j _ => by linarith [hq1 j]) (fun j _ => by linarith [hq_lo j])

/-- Exact Bayes risk of unilateral veto across `d` independent challengers with
    valid prior `p₀`, monoculture defect-miss rate `p_mono`, per-challenger false
    refutation rate `α`, and per-challenger defect detection rate `q`. -/
def noisyVetoRisk (p₀ p_mono α q : ℝ) (d : ℕ) : ℝ :=
  p₀ * (1 - (1 - α) ^ d) + (1 - p₀) * p_mono * (1 - q) ^ d

/-- Finite joint model `(valid : Bool, mono_refutes : Bool, chal_refutes : Fin d → Bool)`
    for unilateral veto under false-refutation rate `α` and detection rate `q`. -/
def noisyVetoDist (d : ℕ) (p₀ p_mono α q : ℝ)
    (hp₀0 : 0 ≤ p₀) (hp₀1 : p₀ ≤ 1)
    (hm0 : 0 ≤ p_mono) (hm1 : p_mono ≤ 1)
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hq0 : 0 ≤ q) (hq1 : q ≤ 1) :
    FinDist (Bool × Bool × (Fin d → Bool)) where
  prob := fun (valid, mono, chal) =>
    if valid then
      p₀ * (if mono then 0 else 1) * (indepBernoulli d (fun _ => α) (fun _ => hα0) (fun _ => hα1)).prob chal
    else
      (1 - p₀) * (if mono then 1 - p_mono else p_mono) *
        (indepBernoulli d (fun _ => q) (fun _ => hq0) (fun _ => hq1)).prob chal
  nonneg := fun ⟨valid, mono, chal⟩ => by
    cases valid <;> cases mono <;> simp only [↓reduceIte, Bool.false_eq_true] <;>
      refine mul_nonneg (mul_nonneg ?_ ?_) (FinDist.nonneg _ _) <;> linarith
  sum_eq_one := by
    rw [Fintype.sum_prod_type, Fintype.sum_bool]
    simp only [Fintype.sum_prod_type, Fintype.sum_bool, ↓reduceIte, Bool.false_eq_true,
      mul_zero, zero_mul, Finset.sum_const_zero, mul_one, ← Finset.mul_sum,
      FinDist.sum_eq_one]
    ring

/-- **C22 — Exact Noisy-Veto Risk Identity:** over `noisyVetoDist`, the exact error
    probability of unilateral veto (`mono ∨ ⋁ j chal_j`) equals `noisyVetoRisk p₀ p_mono α q d`. -/
theorem noisy_veto_risk_eq (d : ℕ) (p₀ p_mono α q : ℝ)
    (hp₀0 : 0 ≤ p₀) (hp₀1 : p₀ ≤ 1)
    (hm0 : 0 ≤ p_mono) (hm1 : p_mono ≤ 1)
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hq0 : 0 ≤ q) (hq1 : q ≤ 1) :
    let Q := noisyVetoDist d p₀ p_mono α q hp₀0 hp₀1 hm0 hm1 hα0 hα1 hq0 hq1
    (∑ p : Bool × Bool × (Fin d → Bool),
      let veto := p.2.1 || decide (∃ j : Fin d, p.2.2 j = true)
      if (p.1 = true ∧ veto = true) ∨ (p.1 = false ∧ veto = false) then Q.prob p else 0) =
      noisyVetoRisk p₀ p_mono α q d := by
  dsimp only [noisyVetoDist, noisyVetoRisk]
  rw [Fintype.sum_prod_type, Fintype.sum_bool]
  simp only [Fintype.sum_prod_type, Fintype.sum_bool, Bool.true_or, Bool.false_or,
    Bool.true_eq_false, Bool.false_eq_true, true_and, false_and, or_false, false_or,
    ↓reduceIte, mul_zero, zero_mul, mul_one, Finset.sum_const_zero, zero_add]
  have h1 :
      (∑ chal : Fin d → Bool,
        if decide (∃ j : Fin d, chal j = true) = true
        then p₀ * (indepBernoulli d (fun _ => α) (fun _ => hα0) (fun _ => hα1)).prob chal
        else 0) = p₀ * (1 - (1 - α) ^ d) := by
    have hsum := indepBernoulli_sum_anyTrue d (fun _ => α) (fun _ => hα0) (fun _ => hα1)
    simp only [Finset.prod_const, Finset.card_univ, Fintype.card_fin] at hsum
    rw [← hsum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun chal _ => ?_
    split_ifs <;> simp
  have h2 :
      (∑ chal : Fin d → Bool,
        if decide (∃ j : Fin d, chal j = true) = false
        then (1 - p₀) * p_mono *
          (indepBernoulli d (fun _ => q) (fun _ => hq0) (fun _ => hq1)).prob chal
        else 0) = (1 - p₀) * p_mono * (1 - q) ^ d := by
    have hsum := indepBernoulli_sum_allFalse d (fun _ => q) (fun _ => hq0) (fun _ => hq1)
    simp only [Finset.prod_const, Finset.card_univ, Fintype.card_fin] at hsum
    rw [← hsum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun chal _ => ?_
    split_ifs <;> simp
  rw [h1, h2]

private theorem tendsto_noisyVetoRisk_of_pos (p₀ p_mono α q : ℝ)
    (hα0 : 0 < α) (hα1 : α ≤ 1) (hq0 : 0 < q) (hq1 : q ≤ 1) :
    Tendsto (noisyVetoRisk p₀ p_mono α q) atTop (𝓝 p₀) := by
  have hα_lim : Tendsto (fun d : ℕ => (1 - α) ^ d) atTop (𝓝 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one (by linarith) (by linarith)
  have hq_lim : Tendsto (fun d : ℕ => (1 - q) ^ d) atTop (𝓝 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one (by linarith) (by linarith)
  have h1 : Tendsto (fun d : ℕ => p₀ * (1 - (1 - α) ^ d)) atTop (𝓝 (p₀ * (1 - 0))) :=
    (tendsto_const_nhds.sub hα_lim).const_mul p₀
  have h2 : Tendsto (fun d : ℕ => (1 - p₀) * p_mono * (1 - q) ^ d) atTop
      (𝓝 ((1 - p₀) * p_mono * 0)) :=
    hq_lim.const_mul ((1 - p₀) * p_mono)
  have hsum := h1.add h2
  simpa [noisyVetoRisk] using hsum

/-- **C23 — Sharp `α = 0` Bifurcation Theorem:** open unilateral refutation drives
    error to `0` as challengers `d → ∞` *if and only if* the gate is strictly sound
    (`α = 0`). -/
theorem veto_zero_error_iff_sound (p₀ p_mono α q : ℝ)
    (hp₀0 : 0 < p₀) (hα0 : 0 ≤ α) (hα1 : α ≤ 1) (hq0 : 0 < q) (hq1 : q ≤ 1) :
    Tendsto (noisyVetoRisk p₀ p_mono α q) atTop (𝓝 0) ↔ α = 0 := by
  constructor
  · intro h0
    by_contra hα_ne
    have hα_pos : 0 < α := lt_of_le_of_ne hα0 (Ne.symm hα_ne)
    have hp₀_lim := tendsto_noisyVetoRisk_of_pos p₀ p_mono α q hα_pos hα1 hq0 hq1
    have heq : (0 : ℝ) = p₀ := tendsto_nhds_unique h0 hp₀_lim
    linarith
  · rintro rfl
    have hq_lim : Tendsto (fun d : ℕ => (1 - q) ^ d) atTop (𝓝 0) :=
      tendsto_pow_atTop_nhds_zero_of_lt_one (by linarith) (by linarith)
    have h2 : Tendsto (fun d : ℕ => (1 - p₀) * p_mono * (1 - q) ^ d) atTop
        (𝓝 ((1 - p₀) * p_mono * 0)) :=
      hq_lim.const_mul ((1 - p₀) * p_mono)
    have heq : noisyVetoRisk p₀ p_mono 0 q = fun d : ℕ => (1 - p₀) * p_mono * (1 - q) ^ d := by
      funext d
      simp [noisyVetoRisk]
    rw [heq]
    simpa using h2

/-- **C24a — Unsound Veto Strictly Positive Floor & Asymptotic Vetocracy Collapse:**
    for any unsound gate (`α > 0`):
    1. Error stays uniformly bounded above `0` for all `d`:
       `0 < min ((1 - p₀) * p_mono) (p₀ * α) ≤ noisyVetoRisk p₀ p_mono α q d`.
    2. As `d → ∞`, unilateral veto collapses to rejecting every valid claim (`→ p₀`). -/
theorem unsound_veto_floor_and_paralysis (p₀ p_mono α q : ℝ)
    (hp₀0 : 0 < p₀) (hp₀1 : p₀ < 1) (hm0 : 0 < p_mono)
    (hα0 : 0 < α) (hα1 : α ≤ 1) (hq0 : 0 < q) (hq1 : q ≤ 1) :
    0 < min ((1 - p₀) * p_mono) (p₀ * α) ∧
    (∀ d : ℕ, min ((1 - p₀) * p_mono) (p₀ * α) ≤ noisyVetoRisk p₀ p_mono α q d) ∧
    Tendsto (noisyVetoRisk p₀ p_mono α q) atTop (𝓝 p₀) := by
  refine ⟨lt_min (mul_pos (by linarith) hm0) (mul_pos hp₀0 hα0), ?_,
    tendsto_noisyVetoRisk_of_pos p₀ p_mono α q hα0 hα1 hq0 hq1⟩
  intro d
  cases d with
  | zero =>
    have h0 : noisyVetoRisk p₀ p_mono α q 0 = (1 - p₀) * p_mono := by
      simp [noisyVetoRisk]
    rw [h0]
    exact min_le_left _ _
  | succ n =>
    have hpow : (1 - α) ^ (n + 1) ≤ 1 - α := by
      rw [pow_succ']
      calc (1 - α) * (1 - α) ^ n ≤ (1 - α) * 1 :=
            mul_le_mul_of_nonneg_left (pow_le_one₀ (by linarith) (by linarith)) (by linarith)
        _ = 1 - α := mul_one _
    have hterm1 : p₀ * α ≤ p₀ * (1 - (1 - α) ^ (n + 1)) :=
      mul_le_mul_of_nonneg_left (by linarith) hp₀0.le
    have hterm2 : 0 ≤ (1 - p₀) * p_mono * (1 - q) ^ (n + 1) :=
      mul_nonneg (mul_nonneg (by linarith) hm0.le) (pow_nonneg (by linarith) _)
    calc min ((1 - p₀) * p_mono) (p₀ * α)
        ≤ p₀ * α := min_le_right _ _
      _ ≤ noisyVetoRisk p₀ p_mono α q (n + 1) := by
          unfold noisyVetoRisk
          linarith

/-- Exact probability that at least `k` of `d` i.i.d. `Bernoulli(p)` challengers fire. -/
def quorumFireProb (k : ℕ) (p : ℝ) (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (d : ℕ) : ℝ :=
  ∑ v : Fin d → Bool,
    if k ≤ (voteCount v).1 then (indepBernoulli d (fun _ => p) (fun _ => hp0) (fun _ => hp1)).prob v
    else 0

private theorem tendsto_nat_pow_mul_pow_zero (j : ℕ) :
    ∀ r : ℝ, 0 < r → r < 1 → Tendsto (fun d : ℕ => (d : ℝ) ^ j * r ^ d) atTop (𝓝 0) := by
  induction j with
  | zero =>
    intro r hr0 hr1
    simpa using tendsto_pow_atTop_nhds_zero_of_lt_one hr0.le hr1
  | succ j ih =>
    intro r hr0 hr1
    let s : ℝ := (1 + r) / 2
    have hs0 : 0 < s := by simp only [s]; linarith
    have hs1 : s < 1 := by simp only [s]; linarith
    have hrs : r < s := by simp only [s]; linarith
    let ρ : ℝ := r / s
    have hρ0 : 0 < ρ := div_pos hr0 hs0
    have hρ1 : ρ < 1 := (div_lt_one hs0).mpr hrs
    let δ : ℝ := ρ⁻¹ - 1
    have hδ0 : 0 < δ := by
      have h1 : 1 < ρ⁻¹ := (one_lt_inv₀ hρ0).mpr hρ1
      linarith
    have hbound : ∀ d : ℕ, (d : ℝ) * ρ ^ d ≤ δ⁻¹ := by
      intro d
      have hbern : 1 + (d : ℝ) * δ ≤ (1 + δ) ^ d := one_add_mul_le_pow (by linarith) d
      have h1δ : 1 + δ = ρ⁻¹ := by simp [δ]
      rw [h1δ, inv_pow] at hbern
      have hdδ : (d : ℝ) * δ ≤ (ρ ^ d)⁻¹ := by linarith
      have hmul : (d : ℝ) * δ * ρ ^ d ≤ 1 := by
        calc (d : ℝ) * δ * ρ ^ d
            ≤ (ρ ^ d)⁻¹ * ρ ^ d := mul_le_mul_of_nonneg_right hdδ (pow_nonneg hρ0.le d)
          _ = 1 := inv_mul_cancel₀ (pow_ne_zero d hρ0.ne')
      rw [inv_eq_one_div, le_div_iff₀ hδ0]
      linarith
    have hupper : Tendsto (fun d : ℕ => δ⁻¹ * ((d : ℝ) ^ j * s ^ d)) atTop (𝓝 0) := by
      simpa using (ih s hs0 hs1).const_mul δ⁻¹
    refine squeeze_zero (fun d => mul_nonneg (pow_nonneg (Nat.cast_nonneg d) _) (pow_nonneg hr0.le d))
      (fun d => ?_) hupper
    have hr_eq : r = ρ * s := by
      simp only [ρ]
      exact (div_mul_cancel₀ r hs0.ne').symm
    have hfact : (d : ℝ) ^ (j + 1) * r ^ d = ((d : ℝ) * ρ ^ d) * ((d : ℝ) ^ j * s ^ d) := by
      rw [hr_eq, mul_pow, pow_succ]
      ring
    rw [hfact]
    exact mul_le_mul_of_nonneg_right (hbound d)
      (mul_nonneg (pow_nonneg (Nat.cast_nonneg d) j) (pow_nonneg hs0.le d))

private theorem card_voteCount_eq_le_pow (d j : ℕ) :
    (Finset.univ.filter fun v : Fin d → Bool => (voteCount v).1 = j).card ≤ d ^ j := by
  have hle_choose :
      (Finset.univ.filter fun v : Fin d → Bool => (voteCount v).1 = j).card ≤ d.choose j := by
    let f : (Fin d → Bool) → Finset (Fin d) := fun v => Finset.univ.filter fun i => v i = true
    have hcard_target : (Finset.powersetCard j (Finset.univ : Finset (Fin d))).card = d.choose j := by
      rw [Finset.card_powersetCard, Finset.card_univ, Fintype.card_fin]
    rw [← hcard_target]
    refine Finset.card_le_card_of_injOn f (fun v hv => ?_) (fun v₁ _ v₂ _ hEq => ?_)
    · rw [Finset.mem_coe, Finset.mem_filter] at hv
      rw [Finset.mem_coe, Finset.mem_powersetCard]
      exact ⟨Finset.subset_univ _, hv.2⟩
    · funext i
      have hi : i ∈ f v₁ ↔ i ∈ f v₂ := by rw [hEq]
      simp only [f, Finset.mem_filter, Finset.mem_univ, true_and] at hi
      cases h1 : v₁ i <;> cases h2 : v₂ i <;> simp_all
  have hchoose_le : d.choose j ≤ d ^ j := by
    have h1 : d.choose j ≤ j.factorial * d.choose j :=
      Nat.le_mul_of_pos_left _ (Nat.factorial_pos j)
    rw [← Nat.descFactorial_eq_factorial_mul_choose] at h1
    exact h1.trans (Nat.descFactorial_le_pow d j)
  exact hle_choose.trans hchoose_le

private theorem tendsto_quorumFireProb_one (k : ℕ) (p : ℝ) (hp0 : 0 < p) (hp1 : p ≤ 1) :
    Tendsto (quorumFireProb k p hp0.le hp1) atTop (𝓝 1) := by
  by_cases hp_eq : p = 1
  · subst hp_eq
    refine tendsto_const_nhds.congr' ?_
    refine Filter.eventually_atTop.mpr ⟨k, fun d hd => ?_⟩
    symm
    unfold quorumFireProb
    rw [Finset.sum_eq_single (fun _ : Fin d => true)]
    · have hvc : (voteCount (fun _ : Fin d => true)).1 = d := by
        simp [voteCount]
      rw [if_pos (by rw [hvc]; exact hd)]
      simp [indepBernoulli]
    · intro v _ hv
      split_ifs
      · have hex : ∃ j : Fin d, v j = false := by
          by_contra hall
          apply hv
          funext j
          cases h : v j
          · exact absurd ⟨j, h⟩ hall
          · rfl
        rcases hex with ⟨j, hj⟩
        simp only [indepBernoulli]
        exact Finset.prod_eq_zero (Finset.mem_univ j) (by simp [hj])
      · rfl
    · intro hmem
      exact absurd (Finset.mem_univ _) hmem
  · have hp_lt : p < 1 := lt_of_le_of_ne hp1 hp_eq
    have hq0 : 0 < 1 - p := by linarith
    have hq1 : 1 - p < 1 := by linarith
    have hsub_eq : ∀ d : ℕ, 1 - quorumFireProb k p hp0.le hp1 d =
        ∑ v : Fin d → Bool,
          if (voteCount v).1 < k
          then (indepBernoulli d (fun _ => p) (fun _ => hp0.le) (fun _ => hp1)).prob v
          else 0 := by
      intro d
      have htot := (indepBernoulli d (fun _ => p) (fun _ => hp0.le) (fun _ => hp1)).sum_eq_one
      have hsplit :
          quorumFireProb k p hp0.le hp1 d +
          (∑ v : Fin d → Bool,
            if (voteCount v).1 < k
            then (indepBernoulli d (fun _ => p) (fun _ => hp0.le) (fun _ => hp1)).prob v
            else 0) =
          ∑ v : Fin d → Bool,
            (indepBernoulli d (fun _ => p) (fun _ => hp0.le) (fun _ => hp1)).prob v := by
        unfold quorumFireProb
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun v _ => ?_
        by_cases h : k ≤ (voteCount v).1
        · have hlt : ¬ (voteCount v).1 < k := not_lt.mpr h
          simp [h, hlt]
        · have hlt : (voteCount v).1 < k := lt_of_not_ge h
          simp [h, hlt]
      linarith
    have hprob_le : ∀ (d : ℕ) (v : Fin d → Bool),
        (indepBernoulli d (fun _ => p) (fun _ => hp0.le) (fun _ => hp1)).prob v ≤
          (1 - p) ^ (d - (voteCount v).1) := by
      intro d v
      have hprod :
          (indepBernoulli d (fun _ => p) (fun _ => hp0.le) (fun _ => hp1)).prob v =
            p ^ (voteCount v).1 * (1 - p) ^ (d - (voteCount v).1) := by
        simp only [indepBernoulli]
        rw [Finset.prod_ite, Finset.prod_const, Finset.prod_const]
        congr 2
        have hsum := Finset.card_filter_add_card_filter_not
          (s := (Finset.univ : Finset (Fin d))) (p := fun j : Fin d => v j = true)
        simp only [Finset.card_univ, Fintype.card_fin] at hsum
        have hvc : (voteCount v).1 = (Finset.univ.filter fun j : Fin d => v j = true).card := rfl
        omega
      rw [hprod]
      calc p ^ (voteCount v).1 * (1 - p) ^ (d - (voteCount v).1)
          ≤ 1 * (1 - p) ^ (d - (voteCount v).1) :=
            mul_le_mul_of_nonneg_right (pow_le_one₀ hp0.le hp1) (pow_nonneg hq0.le _)
        _ = (1 - p) ^ (d - (voteCount v).1) := one_mul _
    let g : ℕ → ℝ := fun d =>
      ∑ j ∈ Finset.range k, ((1 - p) ^ j)⁻¹ * ((d : ℝ) ^ j * (1 - p) ^ d)
    have hg_lim : Tendsto g atTop (𝓝 0) := by
      have hsum : Tendsto g atTop (𝓝 (∑ _j ∈ Finset.range k, (0 : ℝ))) :=
        tendsto_finset_sum (Finset.range k) fun j _ => by
          simpa using (tendsto_nat_pow_mul_pow_zero j (1 - p) hq0 hq1).const_mul ((1 - p) ^ j)⁻¹
      simpa using hsum
    have hlow : ∀ᶠ d in atTop, (0 : ℝ) ≤ 1 - quorumFireProb k p hp0.le hp1 d :=
      Eventually.of_forall fun d => by
        rw [hsub_eq d]
        refine Finset.sum_nonneg fun v _ => ?_
        split_ifs
        · exact (indepBernoulli d (fun _ => p) (fun _ => hp0.le) (fun _ => hp1)).nonneg v
        · exact le_rfl
    have hhigh : ∀ᶠ d in atTop, 1 - quorumFireProb k p hp0.le hp1 d ≤ g d := by
      refine Filter.eventually_atTop.mpr ⟨k, fun d hd => ?_⟩
      rw [hsub_eq d, ← Finset.sum_filter]
      rw [← Finset.sum_fiberwise_of_maps_to
        (g := fun v : Fin d → Bool => (voteCount v).1)
        (t := Finset.range k)
        (fun v hv => Finset.mem_range.mpr (Finset.mem_filter.mp hv).2)]
      refine Finset.sum_le_sum fun j hj => ?_
      have hjk : j < k := Finset.mem_range.mp hj
      have hjd : j ≤ d := le_trans hjk.le hd
      have hfilt :
          ((Finset.univ.filter fun v : Fin d → Bool => (voteCount v).1 < k).filter
            fun v : Fin d → Bool => (voteCount v).1 = j) =
          Finset.univ.filter fun v : Fin d → Bool => (voteCount v).1 = j := by
        ext v
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, and_iff_right_iff_imp]
        intro hEq
        exact hEq ▸ hjk
      rw [hfilt]
      calc ∑ v ∈ Finset.univ.filter fun v : Fin d → Bool => (voteCount v).1 = j,
              (indepBernoulli d (fun _ => p) (fun _ => hp0.le) (fun _ => hp1)).prob v
          ≤ ∑ _v ∈ Finset.univ.filter fun v : Fin d → Bool => (voteCount v).1 = j,
              (1 - p) ^ (d - j) := by
            refine Finset.sum_le_sum fun v hv => ?_
            have hvj : (voteCount v).1 = j := (Finset.mem_filter.mp hv).2
            rw [← hvj]
            exact hprob_le d v
        _ = ((Finset.univ.filter fun v : Fin d → Bool => (voteCount v).1 = j).card : ℝ) *
              (1 - p) ^ (d - j) := by
            rw [Finset.sum_const, nsmul_eq_mul]
        _ ≤ ((d ^ j : ℕ) : ℝ) * (1 - p) ^ (d - j) :=
            mul_le_mul_of_nonneg_right (Nat.cast_le.mpr (card_voteCount_eq_le_pow d j))
              (pow_nonneg hq0.le _)
        _ = ((1 - p) ^ j)⁻¹ * ((d : ℝ) ^ j * (1 - p) ^ d) := by
            rw [Nat.cast_pow]
            have hpow : (1 - p) ^ d = (1 - p) ^ j * (1 - p) ^ (d - j) := by
              rw [← pow_add, Nat.add_sub_cancel' hjd]
            rw [hpow]
            have hne : (1 - p) ^ j ≠ 0 := pow_ne_zero j hq0.ne'
            field_simp [hne]
    have hsub_lim : Tendsto (fun d => 1 - quorumFireProb k p hp0.le hp1 d) atTop (𝓝 0) :=
      squeeze_zero' hlow hhigh hg_lim
    have h1 := tendsto_const_nhds (x := (1 : ℝ)).sub hsub_lim
    simpa using h1

/-- **C24b — Fixed-Quorum `k`-of-`d` Unsound Veto Still Collapses (`→ p₀`):**
    raising the veto quorum from `1` to any fixed `k : ℕ` does *not* rescue an unsound
    gate (`α > 0`) as open challengers `d → ∞`: `P(Bin(d, α) ≥ k) → 1` and
    `P(Bin(d, q) < k) → 0`, so total Bayes risk still converges to `p₀` (avoiding
    paralysis when `α > 0` requires a fractional quorum `k / d ∈ (α, q)`, not fixed `k`). -/
theorem fixed_quorum_unsound_veto_paralysis (k : ℕ) (p₀ p_mono α q : ℝ)
    (hα0 : 0 < α) (hα1 : α ≤ 1) (hq0 : 0 < q) (hq1 : q ≤ 1) :
    Tendsto (fun d => p₀ * quorumFireProb k α hα0.le hα1 d +
        (1 - p₀) * p_mono * (1 - quorumFireProb k q hq0.le hq1 d)) atTop (𝓝 p₀) := by
  have hα := tendsto_quorumFireProb_one k α hα0 hα1
  have hq := tendsto_quorumFireProb_one k q hq0 hq1
  have h1 : Tendsto (fun d => p₀ * quorumFireProb k α hα0.le hα1 d) atTop (𝓝 (p₀ * 1)) :=
    hα.const_mul p₀
  have h2 : Tendsto (fun d => (1 - p₀) * p_mono * (1 - quorumFireProb k q hq0.le hq1 d)) atTop
      (𝓝 ((1 - p₀) * p_mono * (1 - 1))) :=
    (tendsto_const_nhds.sub hq).const_mul ((1 - p₀) * p_mono)
  simpa using h1.add h2

/-- **C25 — Exact Improvement Threshold & Least Finite Optimal Challenger Horizon:**
    1. Adding a first challenger reduces risk iff `p₀ · α < (1 - p₀) · p_mono · q`.
    2. Whenever `0 < α < q ≤ 1` and `p₀ · α < (1 - p₀) · p_mono · q`, there exists a
       finite optimal horizon `D ≥ 1` (the least global minimizer) such that risk
       strictly decreases up to `D`, attains its global minimum at `D`, and is
       non-decreasing for all `d ≥ D`. -/
theorem unsound_veto_threshold_and_turning_point (p₀ p_mono α q : ℝ)
    (hp₀0 : 0 < p₀) (hα0 : 0 < α) (hαq : α < q) (hq1 : q ≤ 1) :
    (noisyVetoRisk p₀ p_mono α q 1 < noisyVetoRisk p₀ p_mono α q 0 ↔
        p₀ * α < (1 - p₀) * p_mono * q) ∧
    (p₀ * α < (1 - p₀) * p_mono * q →
      ∃ D : ℕ, 1 ≤ D ∧
        (∀ d < D, noisyVetoRisk p₀ p_mono α q (d + 1) < noisyVetoRisk p₀ p_mono α q d) ∧
        (∀ d ≥ D, noisyVetoRisk p₀ p_mono α q d ≤ noisyVetoRisk p₀ p_mono α q (d + 1)) ∧
        (∀ d : ℕ, noisyVetoRisk p₀ p_mono α q D ≤ noisyVetoRisk p₀ p_mono α q d)) := by
  let R : ℕ → ℝ := noisyVetoRisk p₀ p_mono α q
  let A : ℝ := p₀ * α
  let B : ℝ := (1 - p₀) * p_mono * q
  have hdiff : ∀ d : ℕ, R (d + 1) - R d = A * (1 - α) ^ d - B * (1 - q) ^ d := by
    intro d
    dsimp only [R, A, B, noisyVetoRisk]
    rw [pow_succ, pow_succ]
    ring
  have h1 : R 1 < R 0 ↔ A < B := by
    have h0 := hdiff 0
    simp only [pow_zero, mul_one] at h0
    constructor <;> intro h <;> linarith
  refine ⟨h1, fun himp => ?_⟩
  classical
  have hApos : 0 < A := mul_pos hp₀0 hα0
  have hBpos : 0 < B := lt_trans hApos himp
  have h1α_pos : 0 < 1 - α := by linarith
  have h1q_nonneg : 0 ≤ 1 - q := by linarith
  have h1q_lt : 1 - q < 1 - α := by linarith
  have hstep : ∀ d : ℕ, R d ≤ R (d + 1) → R (d + 1) ≤ R (d + 2) := by
    intro d hd
    have hle : B * (1 - q) ^ d ≤ A * (1 - α) ^ d := by linarith [hdiff d]
    have hnext : B * (1 - q) ^ (d + 1) ≤ A * (1 - α) ^ (d + 1) := by
      rw [pow_succ, pow_succ, ← mul_assoc, ← mul_assoc]
      calc B * (1 - q) ^ d * (1 - q)
          ≤ B * (1 - q) ^ d * (1 - α) :=
            mul_le_mul_of_nonneg_left h1q_lt.le (mul_nonneg hBpos.le (pow_nonneg h1q_nonneg d))
        _ ≤ A * (1 - α) ^ d * (1 - α) :=
            mul_le_mul_of_nonneg_right hle h1α_pos.le
    linarith [hdiff (d + 1)]
  have hex : ∃ d : ℕ, R d ≤ R (d + 1) := by
    let ρ : ℝ := (1 - q) / (1 - α)
    have hρ0 : 0 ≤ ρ := div_nonneg h1q_nonneg h1α_pos.le
    have hρ1 : ρ < 1 := (div_lt_one h1α_pos).mpr h1q_lt
    have hlim := tendsto_pow_atTop_nhds_zero_of_lt_one hρ0 hρ1
    have hev : ∀ᶠ d in atTop, ρ ^ d < A / B :=
      (tendsto_order.mp hlim).2 (A / B) (div_pos hApos hBpos)
    obtain ⟨d, hd⟩ := hev.exists
    refine ⟨d, ?_⟩
    rw [show ρ ^ d = (1 - q) ^ d / (1 - α) ^ d by simp [ρ, div_pow]] at hd
    have hαd_pos : 0 < (1 - α) ^ d := pow_pos h1α_pos d
    have h1' : (1 - q) ^ d < A / B * (1 - α) ^ d := (div_lt_iff₀ hαd_pos).mp hd
    have h2' : B * (1 - q) ^ d < A * (1 - α) ^ d := by
      have := mul_lt_mul_of_pos_left h1' hBpos
      have hBA : B * (A / B * (1 - α) ^ d) = A * (1 - α) ^ d := by
        field_simp [hBpos.ne']
      linarith
    linarith [hdiff d]
  let D : ℕ := Nat.find hex
  have hD_spec : R D ≤ R (D + 1) := Nat.find_spec hex
  have hD_pos : 1 ≤ D := by
    by_contra hlt
    have hD0 : D = 0 := by omega
    rw [hD0] at hD_spec
    have hR1 : R 1 < R 0 := h1.mpr himp
    linarith
  have hdec : ∀ d < D, R (d + 1) < R d := fun d hd =>
    lt_of_not_ge (Nat.find_min hex hd)
  have hinc : ∀ d ≥ D, R d ≤ R (d + 1) := by
    intro d hd
    obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le hd
    clear hd
    induction n with
    | zero => simpa using hD_spec
    | succ n ih => exact hstep (D + n) ih
  have hmin : ∀ d : ℕ, R D ≤ R d := by
    intro d
    rcases le_total d D with hd | hd
    · obtain ⟨n, hDn⟩ := Nat.exists_eq_add_of_le hd
      have haux : ∀ k : ℕ, d + k ≤ D → R (d + k) ≤ R d := by
        intro k
        induction k with
        | zero => intro _; simp
        | succ k ih =>
          intro hk
          have hstep' : R (d + k + 1) < R (d + k) := hdec (d + k) (by omega)
          exact le_trans hstep'.le (ih (by omega))
      rw [hDn]
      exact haux n (by omega)
    · obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le hd
      clear hd
      induction n with
      | zero => simp
      | succ n ih =>
        exact le_trans ih (hinc (D + n) (Nat.le_add_right D n))
  exact ⟨D, hD_pos, hdec, hinc, hmin⟩

/-- **C26a — Route-Then-Verify Budget Ceiling (`pGuess` & `|E|` Triage Multiplier):**
    for any hidden witness index `S : ι`, triage clue `E`, and `r`-budget router
    `A : E → Finset ι` (`∀ e, (A e).card ≤ r`):
    1. Detection probability obeys `P(S ∈ A E) ≤ min 1 (r · P_guess(S | E))`.
    2. Whenever `∀ s, P_S(s) ≤ M`, `P(S ∈ A E) ≤ min 1 (r · |E| · M)`, exposing the exact
       `|E| = 2^{log₂ |E|}` multiplicative boost on sound-verifier budget.
    (By `C20`, pairing any such noisy router with an `α = 0` sound gate keeps false
    rejections identically `0`.) -/
theorem route_then_verify_asymmetry [Nonempty ι] (r : ℕ)
    (P_SE : FinDist (ι × E)) (A : E → Finset ι)
    (hA : ∀ e : E, (A e).card ≤ r) :
    (∑ p : ι × E, if p.1 ∈ A p.2 then P_SE.prob p else 0) ≤
      min 1 ((r : ℝ) * pGuess P_SE) ∧
    ∀ M : ℝ, (∀ s : ι, P_SE.fst.prob s ≤ M) →
      (∑ p : ι × E, if p.1 ∈ A p.2 then P_SE.prob p else 0) ≤
        min 1 ((r : ℝ) * ((Fintype.card E : ℝ) * M)) := by
  have hle_one : (∑ p : ι × E, if p.1 ∈ A p.2 then P_SE.prob p else 0) ≤ 1 := by
    rw [← P_SE.sum_eq_one]
    refine Finset.sum_le_sum fun p _ => ?_
    split_ifs
    · exact le_rfl
    · exact P_SE.nonneg p
  have hle_guess :
      (∑ p : ι × E, if p.1 ∈ A p.2 then P_SE.prob p else 0) ≤ (r : ℝ) * pGuess P_SE := by
    rw [Fintype.sum_prod_type, Finset.sum_comm, pGuess, Finset.mul_sum]
    refine Finset.sum_le_sum fun e _ => ?_
    dsimp only
    rw [Finset.sum_ite_mem, Finset.univ_inter]
    obtain ⟨i₀⟩ := ‹Nonempty ι›
    have hsup_nn : 0 ≤ Finset.univ.sup' Finset.univ_nonempty (fun i : ι => P_SE.prob (i, e)) :=
      le_trans (P_SE.nonneg (i₀, e))
        (Finset.le_sup' (fun i : ι => P_SE.prob (i, e)) (Finset.mem_univ i₀))
    calc ∑ s ∈ A e, P_SE.prob (s, e)
        ≤ ∑ _s ∈ A e, Finset.univ.sup' Finset.univ_nonempty (fun i : ι => P_SE.prob (i, e)) :=
          Finset.sum_le_sum fun s _ =>
            Finset.le_sup' (fun i : ι => P_SE.prob (i, e)) (Finset.mem_univ s)
      _ = ((A e).card : ℝ) *
            Finset.univ.sup' Finset.univ_nonempty (fun i : ι => P_SE.prob (i, e)) := by
          rw [Finset.sum_const, nsmul_eq_mul]
      _ ≤ (r : ℝ) *
            Finset.univ.sup' Finset.univ_nonempty (fun i : ι => P_SE.prob (i, e)) :=
          mul_le_mul_of_nonneg_right (Nat.cast_le.mpr (hA e)) hsup_nn
  refine ⟨le_min hle_one hle_guess, fun M hM => le_min hle_one ?_⟩
  exact hle_guess.trans
    (mul_le_mul_of_nonneg_left (pGuess_le_card_mul_bound P_SE M hM) (Nat.cast_nonneg r))

/-- **C26b — Unrouted Verifier-Budget Flooding Floor (Brandolini's Law / Sybil DoS):**
    `E = Unit` specialization of `C26a`: an unrouted `r`-slot verifier facing `1` valid
    witness among `K ≥ 1` uniform submissions detects it with probability at most `r / K`. -/
theorem verifier_budget_flooding_floor {K : ℕ} (hK : 0 < K) (r : ℕ)
    (A : Finset (Fin K)) (hA : A.card ≤ r) :
    letI : NeZero K := ⟨hK.ne'⟩
    let U : FinDist (Fin K) := FinDist.uniformOn Finset.univ Finset.univ_nonempty
    (∑ s : Fin K, if s ∈ A then U.prob s else 0) ≤ (r : ℝ) / (K : ℝ) := by
  letI : NeZero K := ⟨hK.ne'⟩
  dsimp only
  simp only [FinDist.uniformOn, Finset.mem_univ, ↓reduceIte, Finset.card_univ, Fintype.card_fin]
  rw [Finset.sum_ite_mem, Finset.univ_inter, Finset.sum_const, nsmul_eq_mul, div_eq_mul_inv]
  exact mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hA) (inv_nonneg.mpr (Nat.cast_nonneg K))

/-- **C26c — Bucket-Triage Tightness & Dominance Witness:**
    over `K = m · b` (`m, b ≥ 1`) submissions with uniform hidden witness `S` and bucket
    triage signal `E : Fin m`, an `E`-routed `r`-budget router achieves exact detection
    probability `min 1 (r / b)` — saturating the `C26a` upper bound `min 1 (r · P_guess)`
    with an `m×` multiplicative gain over unrouted `r / (m · b)` flooding (while `C20`
    preserves `α = 0` false rejections). -/
theorem bucket_triage_dominance_witness (m b r : ℕ) (hm : 0 < m) (hb : 0 < b) :
    letI : NeZero m := ⟨hm.ne'⟩
    letI : NeZero b := ⟨hb.ne'⟩
    let P_SE : FinDist ((Fin m × Fin b) × Fin m) :=
      (FinDist.uniformOn (Finset.univ : Finset (Fin m × Fin b)) Finset.univ_nonempty).map
        (fun p => (p, p.1))
    ∃ A : Fin m → Finset (Fin m × Fin b),
      (∀ e : Fin m, (A e).card ≤ r) ∧
      (∑ p : (Fin m × Fin b) × Fin m, if p.1 ∈ A p.2 then P_SE.prob p else 0) =
        min 1 ((r : ℝ) / (b : ℝ)) := by
  letI : NeZero m := ⟨hm.ne'⟩
  letI : NeZero b := ⟨hb.ne'⟩
  dsimp only
  let A : Fin m → Finset (Fin m × Fin b) :=
    fun e => (Finset.univ.filter fun j : Fin b => j.1 < min r b).image (fun j => (e, j))
  have hcard_filter : (Finset.univ.filter fun j : Fin b => j.1 < min r b).card = min r b := by
    have himg : (Finset.univ.filter fun j : Fin b => j.1 < min r b).image Fin.val =
        Finset.range (min r b) := by
      ext n
      simp only [Finset.mem_image, Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_range]
      constructor
      · rintro ⟨j, hj, rfl⟩; exact hj
      · intro hn
        exact ⟨⟨n, lt_of_lt_of_le hn (min_le_right r b)⟩, hn, rfl⟩
    calc (Finset.univ.filter fun j : Fin b => j.1 < min r b).card
        = ((Finset.univ.filter fun j : Fin b => j.1 < min r b).image Fin.val).card :=
          (Finset.card_image_of_injective _ Fin.val_injective).symm
      _ = (Finset.range (min r b)).card := by rw [himg]
      _ = min r b := Finset.card_range (min r b)
  have hcardA : ∀ e : Fin m, (A e).card = min r b := fun e => by
    simp only [A]
    rw [Finset.card_image_of_injective _ (fun _ _ h => (Prod.mk.inj h).2), hcard_filter]
  refine ⟨A, fun e => (hcardA e).le.trans (min_le_left r b), ?_⟩
  have hprob : ∀ (s : Fin m × Fin b) (e : Fin m),
      ((FinDist.uniformOn (Finset.univ : Finset (Fin m × Fin b)) Finset.univ_nonempty).map
        (fun p => (p, p.1))).prob (s, e) =
      if s.1 = e then ((m : ℝ) * (b : ℝ))⁻¹ else 0 := by
    intro s e
    classical
    simp only [FinDist.map, FinDist.uniformOn, Finset.mem_univ, ↓reduceIte,
      Finset.card_univ, Fintype.card_prod, Fintype.card_fin, Nat.cast_mul, Prod.mk.injEq]
    trans ∑ p : Fin m × Fin b, if p = s then (if p.1 = e then ((m : ℝ) * (b : ℝ))⁻¹ else 0) else 0
    · refine Finset.sum_congr rfl fun p _ => ?_
      by_cases h1 : p = s <;> by_cases h2 : p.1 = e <;> simp [h1, h2]
    · simp
  rw [Fintype.sum_prod_type, Finset.sum_comm]
  have hinner : ∀ e : Fin m,
      (∑ s : Fin m × Fin b,
        if s ∈ A e
        then ((FinDist.uniformOn (Finset.univ : Finset (Fin m × Fin b)) Finset.univ_nonempty).map
          (fun p => (p, p.1))).prob (s, e)
        else 0) = ((min r b : ℕ) : ℝ) * ((m : ℝ) * (b : ℝ))⁻¹ := by
    intro e
    simp_rw [hprob]
    rw [Finset.sum_ite_mem, Finset.univ_inter]
    have hcongr : ∀ s ∈ A e, (if s.1 = e then ((m : ℝ) * (b : ℝ))⁻¹ else 0) =
        ((m : ℝ) * (b : ℝ))⁻¹ := by
      intro s hs
      rcases Finset.mem_image.mp hs with ⟨j, _, rfl⟩
      simp
    rw [Finset.sum_congr rfl hcongr, Finset.sum_const, nsmul_eq_mul, hcardA e]
  simp_rw [hinner, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
  have hb_pos : (0 : ℝ) < (b : ℝ) := Nat.cast_pos.mpr hb
  have hsimp : (m : ℝ) * (((min r b : ℕ) : ℝ) * ((m : ℝ) * (b : ℝ))⁻¹) =
      ((min r b : ℕ) : ℝ) / (b : ℝ) := by
    field_simp [hm_ne, hb_pos.ne']
  rw [hsimp]
  by_cases hrb : r ≤ b
  · rw [min_eq_left hrb]
    have hle1 : (r : ℝ) / (b : ℝ) ≤ 1 := (div_le_one hb_pos).mpr (Nat.cast_le.mpr hrb)
    exact (min_eq_right hle1).symm
  · have hbr : b ≤ r := Nat.le_of_not_ge hrb
    rw [min_eq_right hbr, div_self hb_pos.ne']
    have hge1 : 1 ≤ (r : ℝ) / (b : ℝ) := (one_le_div hb_pos).mpr (Nat.cast_le.mpr hbr)
    exact (min_eq_left hge1).symm

end

end Aggregation
