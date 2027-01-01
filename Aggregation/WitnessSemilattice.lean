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
  Defeasible/Scientific `α = 0`) relative to declared record `R`, each forcing fiber-wise
  `DeterminedOnSupport` when a witness fires, and together yielding `H(φ | R) = 0` via
  `Grounding.Bridge`.
* `ambiguous_fiber_blocks_both_closed_gates` (`C17a`), `twoSided_soundGate_zero_selectiveErr`,
  `twoSided_soundGate_abstention_bridge` (`C17b`), `record_coarsening_determination_loss`
  (`C17c`), & `observer_relative_defeasibility_witness` (`C17d`) — Paper 1 Grounding Honesty,
  direct `Grounding.Bridge` selective-abstention bridge, and observer-relative defeasibility:
  coarsening a record via any stochastic or deterministic disclosure channel
  `M : Kernel R_int R_pub` incurs exact conditional-entropy loss `I(φ(X); R_int | R_pub) ≥ 0`
  (vanishing iff `R_pub` is a sufficient statistic for `φ(X)` relative to `R_int`), lifts
  determination and sound witnesses one-way (strict non-invertibility witnessed by `C17d`),
  forces uniform abstention, selective-tradeoff, and Bayes error floors on any undetermined
  public projection (over arbitrary finite or infinite witness spaces), and exhibits for *any*
  full-support correlated binary world `P₀` on `(E_int, X_ext)` a bilateral observer
  separation where neither a closed lab (`E_int`) nor an excluded public (`X_ext`) can ever
  certify composite alignment `E_int ∧ X_ext` and each is completely blind to the other's
  isolated failure mode, while only the open shared record `(E_int, X_ext)` determines all
  three claims (`φ_int`, `φ_ext`, `φ_both`) with zero error and zero abstention.
* `soundWitness_monotone_under_extension` (`C18a`) — Support-Shrinking Monotonicity
  relative to fixed support (`AbsCont`, covering joint record extensions `R ↦ (R, E)` and
  conditioned posteriors), contrasted with `provisional_unrefuted_nonmonotone_witness` (`C18b`).
* `joinWitnessOn` & `joinWitnessOn_image_invariance` / `joinWitness_clone_invariance` (`C19`) —
  algebraic duplicate/clone immunity (`v ∨ v = v`) for join-semilattice aggregation over any
  subset `S : Finset ι` (Sybil false-alarm immunity is `C20`; Sybil budget flooding is `C26b`).
* `joinWitnessOn_zero_false_alarm` (`C20`) & `routed_sound_join_safety_and_detection` (`C20b`) —
  unified zero-false-alarm theorem parameterized by target truth value `b : Bool` and
  arbitrary content-aware noisy router `A : R → E → (ι → W) → Finset ι`, paired with the
  coupled safety-plus-detection composite bound.
* `joinRefute_exponential_defect_suppression` (`C21`) & `shared_substrate_challenger_floor`
  (`C21b`) — heterogeneous `indepBernoulli` challengers (`q_j ≥ q`) drive missed-defect
  probability to `p_mono · ∏ j, (1 - q_j) ≤ p_mono · (1 - q)^d`, contrasted with the shared
  substrate blind-spot floor where all `d` challengers remain silent on event `B`.
* `noisy_veto_risk_eq` (`C22`), `veto_zero_error_iff_sound` (`C23`),
  `unsound_veto_floor_and_paralysis` (`C24a`), `quorum_veto_risk_eq` +
  `fixed_quorum_unsound_veto_paralysis` (`C24b`), `proportional_quorum_risk_tendsto_zero`
  (`C24c`), and `unsound_veto_threshold_and_turning_point` (`C25`) — exact error probability
  of unilateral and fixed-`k` veto rules with incumbent false-rejection rate `α_mono ∈ [0, 1]`,
  sharp `α_mono = 0 ∧ α = 0` bifurcation, strictly positive uniform floor, asymptotic
  vetocracy paralysis `→ p₀` for unilateral and fixed-`k` quorums, scope-honesty witness
  that proportional quorum `⌈c · d⌉₊` (`α < c < q`) escapes paralysis under honest i.i.d.
  noise, and exact `d = 1` likelihood-ratio threshold + finite optimal horizon `D`.
* `route_then_verify_asymmetry` (`C26a`), `verifier_budget_flooding_floor` (`C26b`),
  `bucket_triage_dominance_witness` (`C26c`), and `routed_bucket_sound_witness_dominance`
  (`C26d`) — Brandolini/Sybil flooding ceiling (`≤ r / K` unrouted, `≤ min 1 (r · P_guess(S | E)) ≤
  min 1 (r · |E| · M)` routed), noiseless `m`-bucket dominance witness saturating
  `P_guess = 1 / b` and `min 1 (r / b)` detection, and coupled sound-refuter dominance witness
  simultaneously achieving `α = 0` on valid records and exact `(1 / 2) · min 1 (r / b)`
  detection on defective records.
-/

namespace Aggregation

open Grounding Complementarity Filter Topology

noncomputable section

variable {R X W E ι : Type*}
variable [Fintype R] [Fintype X] [Fintype W] [Fintype E] [Fintype ι] [DecidableEq ι]

/-- Unified one-sided sound witness predicate targeting truth value `b : Bool`, relative
    to the declared record `R`: an accepted witness `V r π = true` guarantees `φ r x = b`
    everywhere on the positive-probability support of fiber `r`. Evidence-bearing witnesses
    that carry new external observations enter via record extension `R ↦ (R, E)` (`C18a`–`C18b`). -/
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

/-- **C17a — Grounding Honesty of Closed Sound Gates:** soundness is relative to the
    declared record `R`: on any record fiber `r` where `φ(r, X)` is undetermined on support
    (positive probability for both `true` and `false`), *neither* a closed sound certifier
    *nor* a closed sound refuter on `R` (over arbitrary finite or infinite witness spaces
    `W_c`, `W_r`) can accept any witness. Evidence-bearing witnesses strictly require
    extending the declared record `R ↦ (R, E)` with an external grounding observation
    (`C18a`–`C18b`). -/
theorem ambiguous_fiber_blocks_both_closed_gates
    {W_c W_r : Type*} (P : FinDist (R × X)) (φ : R → X → Bool)
    (V_c : R → W_c → Bool) (V_r : R → W_r → Bool)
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

/-- Unconditional zero selective error for any two-sided sound witness gate
    `K : Kernel R (Option Bool)` committing to `some true` only on records admitting a sound
    certifier `V_c` and to `some false` only on records admitting a sound refuter `V_r`
    (over arbitrary finite or infinite witness spaces `W_c`, `W_r`). -/
theorem twoSided_soundGate_zero_selectiveErr
    {W_c W_r : Type*} (P : FinDist (R × X)) (φ : R → X → Bool)
    (V_c : R → W_c → Bool) (V_r : R → W_r → Bool)
    (hc : IsSoundCertifier P φ V_c) (hr : IsSoundRefuter P φ V_r)
    (K : Kernel R (Option Bool))
    (hKc : ∀ r, 0 < K.trans r (some true) → ∃ π, V_c r π = true)
    (hKr : ∀ r, 0 < K.trans r (some false) → ∃ π, V_r r π = true) :
    selectiveErr P φ K = 0 := by
  unfold selectiveErr
  refine Finset.sum_eq_zero fun r _ => ?_
  have hterm1 : (claimDist P φ).prob (true, r) * K.trans r (some false) = 0 := by
    by_cases hkf : K.trans r (some false) = 0
    · rw [hkf, mul_zero]
    · have hkpos : 0 < K.trans r (some false) :=
        lt_of_le_of_ne (K.nonneg r (some false)) (Ne.symm hkf)
      obtain ⟨π, hπ⟩ := hKr r hkpos
      have hq0 := claimDist_prob_eq_zero_of_soundWitness false P φ V_r hr r π hπ
      simp only [Bool.not_false] at hq0
      rw [hq0, zero_mul]
  have hterm2 : (claimDist P φ).prob (false, r) * K.trans r (some true) = 0 := by
    by_cases hkt : K.trans r (some true) = 0
    · rw [hkt, mul_zero]
    · have hkpos : 0 < K.trans r (some true) :=
        lt_of_le_of_ne (K.nonneg r (some true)) (Ne.symm hkt)
      obtain ⟨π, hπ⟩ := hKc r hkpos
      have hq0 := claimDist_prob_eq_zero_of_soundWitness true P φ V_c hc r π hπ
      simp only [Bool.not_true] at hq0
      rw [hq0, zero_mul]
  rw [hterm1, hterm2, add_zero]

/-- **C17b — Direct Selective-Abstention Bridge (`Grounding.Bridge`):**
    whenever `¬ DeterminedOnSupport P φ`, there is a strictly positive floor `c > 0`
    depending *only* on `(P, φ)` — syntactically quantified outside `(W_c, W_r, V_c, V_r, K)`
    and valid over arbitrary (finite or infinite) witness spaces `W_c, W_r` — such that
    every selective gate `K : Kernel R (Option Bool)` committing to `some true` only on
    records admitting a sound certifying witness `V_c` and to `some false` only on records
    admitting a sound refuting witness `V_r` achieves `selectiveErr P φ K = 0`, abstains
    with probability `1` on every ambiguous record, and satisfies `c ≤ abstainProb P K`. -/
theorem twoSided_soundGate_abstention_bridge
    (P : FinDist (R × X)) (φ : R → X → Bool)
    (hnd : ¬ DeterminedOnSupport P φ) :
    ∃ c > 0, ∀ {W_c W_r : Type*} (V_c : R → W_c → Bool) (V_r : R → W_r → Bool),
      IsSoundCertifier P φ V_c → IsSoundRefuter P φ V_r →
      ∀ K : Kernel R (Option Bool),
        (∀ r, 0 < K.trans r (some true) → ∃ π, V_c r π = true) →
        (∀ r, 0 < K.trans r (some false) → ∃ π, V_r r π = true) →
        selectiveErr P φ K = 0 ∧
        (∀ r, 0 < (claimDist P φ).prob (true, r) → 0 < (claimDist P φ).prob (false, r) →
          K.trans r none = 1) ∧
        c ≤ abstainProb P K := by
  obtain ⟨c, hcpos, hbridge⟩ := undetermined_zero_error_forces_abstain P φ hnd
  refine ⟨c, hcpos, fun {_W_c _W_r} V_c V_r hc hr K hKt hKf => ?_⟩
  have hzero := twoSided_soundGate_zero_selectiveErr P φ V_c V_r hc hr K hKt hKf
  have ⟨habst, hfloor⟩ := hbridge K hzero
  exact ⟨hzero, habst, hfloor⟩

private theorem map_comp_dist {α β γ : Type*} [Fintype α] [Fintype β] [Fintype γ]
    (D : FinDist α) (f : α → β) (g : β → γ) :
    (D.map f).map g = D.map (g ∘ f) := by
  classical
  ext c
  simp only [FinDist.map, Function.comp_apply]
  trans ∑ b : β, ∑ a : α, if g b = c then (if f a = b then D.prob a else 0) else 0
  · refine Finset.sum_congr rfl fun b _ => ?_
    split_ifs <;> simp
  · rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun a _ => ?_
    trans ∑ b : β, if f a = b then (if g b = c then D.prob a else 0) else 0
    · refine Finset.sum_congr rfl fun b _ => ?_
      by_cases h1 : g b = c <;> by_cases h2 : f a = b <;> simp [h1, h2]
    · simp

private theorem claimDist_true_add_false_local {R' X' : Type*} [Fintype R'] [Fintype X']
    (P : FinDist (R' × X')) (φ : R' → X' → Bool) (r : R') :
    (claimDist P φ).prob (true, r) + (claimDist P φ).prob (false, r) = P.fst.prob r := by
  classical
  have hsnd : (claimDist P φ).prob (true, r) + (claimDist P φ).prob (false, r) =
      ∑ b : Bool, (claimDist P φ).prob (b, r) := by
    rw [Fintype.sum_bool, add_comm]
  rw [hsnd]
  simp only [claimDist, FinDist.map, FinDist.fst]
  rw [Finset.sum_comm, Fintype.sum_prod_type]
  trans ∑ r' : R', if r' = r then ∑ x : X', P.prob (r', x) else 0
  · refine Finset.sum_congr rfl fun r' _ => ?_
    by_cases hr : r' = r
    · simp only [hr, ↓reduceIte]
      refine Finset.sum_congr rfl fun x _ => ?_
      rw [Fintype.sum_bool]; cases φ r x <;> simp
    · simp only [hr, ↓reduceIte]
      refine Finset.sum_eq_zero fun x _ => ?_
      rw [Fintype.sum_bool]; simp [hr]
  · simp

private theorem bayesErrFloor_bounds {R' X' : Type*} [Fintype R'] [Fintype X']
    (P : FinDist (R' × X')) (φ : R' → X' → Bool) :
    (∀ K : Kernel R' (Option Bool),
      (∑ r : R', min ((claimDist P φ).prob (true, r)) ((claimDist P φ).prob (false, r))) ≤
        selectiveErr P φ K + (1 / 2 : ℝ) * abstainProb P K) ∧
    (∀ D : Kernel R' Bool,
      (∑ r : R', min ((claimDist P φ).prob (true, r)) ((claimDist P φ).prob (false, r))) ≤
        Pe (D.extend (claimDist P φ)).margXZ) := by
  set Q := claimDist P φ
  refine ⟨fun K => ?_, fun D => ?_⟩
  · unfold selectiveErr abstainProb
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun r _ => ?_
    have hsumQ := claimDist_true_add_false_local P φ r
    have hKsum : K.trans r none + K.trans r (some false) + K.trans r (some true) = 1 := by
      have h := K.sum_eq_one r
      rw [Fintype.sum_option, Fintype.sum_bool] at h
      linarith
    have hmin_half : min (Q.prob (true, r)) (Q.prob (false, r)) ≤ (1 / 2 : ℝ) * P.fst.prob r := by
      have h1 := min_le_left (Q.prob (true, r)) (Q.prob (false, r))
      have h2 := min_le_right (Q.prob (true, r)) (Q.prob (false, r))
      linarith
    have h1 := mul_le_mul_of_nonneg_right (min_le_left (Q.prob (true, r)) (Q.prob (false, r)))
      (K.nonneg r (some false))
    have h2 := mul_le_mul_of_nonneg_right (min_le_right (Q.prob (true, r)) (Q.prob (false, r)))
      (K.nonneg r (some true))
    have h3 := mul_le_mul_of_nonneg_right hmin_half (K.nonneg r none)
    have h4 : min (Q.prob (true, r)) (Q.prob (false, r)) =
        min (Q.prob (true, r)) (Q.prob (false, r)) *
          (K.trans r none + K.trans r (some false) + K.trans r (some true)) := by
      rw [hKsum, mul_one]
    linarith
  · have hPe : Pe (D.extend Q).margXZ =
        ∑ r : R', (Q.prob (true, r) * D.trans r false + Q.prob (false, r) * D.trans r true) := by
      unfold Pe FinDist.margXZ Kernel.extend
      simp [Fintype.sum_prod_type, Finset.sum_add_distrib, add_comm]
    rw [hPe]
    refine Finset.sum_le_sum fun r _ => ?_
    have hDsum : D.trans r false + D.trans r true = 1 := by
      simpa [Fintype.sum_bool, add_comm] using D.sum_eq_one r
    have h1 := mul_le_mul_of_nonneg_right (min_le_left (Q.prob (true, r)) (Q.prob (false, r)))
      (D.nonneg r false)
    have h2 := mul_le_mul_of_nonneg_right (min_le_right (Q.prob (true, r)) (Q.prob (false, r)))
      (D.nonneg r true)
    have h3 : min (Q.prob (true, r)) (Q.prob (false, r)) =
        min (Q.prob (true, r)) (Q.prob (false, r)) * (D.trans r false + D.trans r true) := by
      rw [hDsum, mul_one]
    linarith

private theorem disclose_prob {R₁ R₂ X' : Type*} [Fintype R₁] [Fintype R₂] [Fintype X']
    (P : FinDist (R₁ × X')) (M : Kernel R₁ R₂) (r₂ : R₂) (x : X') :
    ((M.extend (P.equivMap (Equiv.prodComm R₁ X'))).margXZ.equivMap
      (Equiv.prodComm X' R₂)).prob (r₂, x) =
    ∑ r₁ : R₁, P.prob (r₁, x) * M.trans r₁ r₂ := by
  simp [FinDist.equivMap, FinDist.margXZ, Kernel.extend]

private theorem disclose_prob_pos_of_pos {R₁ R₂ X' : Type*} [Fintype R₁] [Fintype R₂] [Fintype X']
    (P : FinDist (R₁ × X')) (M : Kernel R₁ R₂) (r₁ : R₁) (r₂ : R₂) (x : X')
    (hP : 0 < P.prob (r₁, x)) (hM : 0 < M.trans r₁ r₂) :
    0 < ((M.extend (P.equivMap (Equiv.prodComm R₁ X'))).margXZ.equivMap
      (Equiv.prodComm X' R₂)).prob (r₂, x) := by
  rw [disclose_prob]
  exact lt_of_lt_of_le (mul_pos hP hM)
    (Finset.single_le_sum (fun r _ => mul_nonneg (P.nonneg (r, x)) (M.nonneg r r₂))
      (Finset.mem_univ r₁))

private theorem kernel_exists_pos {α β : Type*} [Fintype α] [Fintype β] (M : Kernel α β) (a : α) :
    ∃ b : β, 0 < M.trans a b := by
  have hpos : (0 : ℝ) < ∑ b : β, M.trans a b := by rw [M.sum_eq_one a]; norm_num
  rcases (Finset.sum_pos_iff_of_nonneg (fun b _ => M.nonneg a b)).mp hpos with ⟨b, _, hb⟩
  exact ⟨b, hb⟩

/-- **C17c — Record Coarsening & Observer-Relative Determination Loss:**
    soundness and determination are strictly relative to the observer's visible record.
    For any insider distribution `P : FinDist (R_int × X)`, arbitrary stochastic or
    deterministic disclosure/redaction kernel `M : Kernel R_int R_pub` inducing the
    publicly observed distribution `P_pub` under `X → R_int → R_pub` (subsuming
    deterministic projections `π : R_int → R_pub` via `Kernel.deterministic π`, randomized
    redaction, and noisy/DP audit summaries), and world-state claim `φ : X → Bool`
    (with any insider-dependent provenance embedded in the full latent state `X`, as in
    `C17d`):
    1. **Exact Sufficiency-Gap Identity:** coarsening incurs exact conditional-entropy loss
       `H(φ(X) | R_pub) - H(φ(X) | R_int) = I(φ(X); R_int | R_pub) ≥ 0`, which vanishes
       if and only if `R_pub` is a sufficient statistic for `φ(X)` relative to `R_int`
       (`φ(X) → R_pub → R_int`).
    2. **One-Way Determination Lift:** `DeterminedOnSupport` lifts from `R_pub` to `R_int`
       (with strict failure of the converse witnessed by `C17d`).
    3. **One-Way Sound Witness Lift:** every sound witness gate `V_pub : R_pub → W → Bool`
       (over arbitrary finite or infinite `W`) lifts to a sound witness gate `V_int` on
       `R_int` accepting every witness accepted on any reachable disclosure `r_pub`.
    4. **Undetermined Public Projection Floors:** whenever `¬ DeterminedOnSupport P_pub φ`,
       there exist strictly positive floors `c_abst > 0` and `c_err > 0` depending only on
       `(P_pub, φ)` such that every two-sided sound witness gate on `R_pub` (over arbitrary
       `W_c, W_r`) has `selectiveErr = 0`, abstains with probability `1` on every ambiguous
       public record, and satisfies `c_abst ≤ abstainProb P_pub K`; every selective rule
       `K` obeys `c_err ≤ selectiveErr + (1 / 2) * abstainProb`; and every forced-choice
       rule `D` suffers Bayes error at least `c_err`. -/
theorem record_coarsening_determination_loss
    {R_int R_pub X : Type*} [Fintype R_int] [Fintype R_pub] [Fintype X]
    (P : FinDist (R_int × X)) (M : Kernel R_int R_pub) (φ : X → Bool) :
    let P_pub : FinDist (R_pub × X) :=
      (M.extend (P.equivMap (Equiv.prodComm R_int X))).margXZ.equivMap (Equiv.prodComm X R_pub)
    let φ_int : R_int → X → Bool := fun _ x => φ x
    let φ_pub : R_pub → X → Bool := fun _ x => φ x
    let T_fwd : FinDist (Bool × R_int × R_pub) := M.extend (claimDist P φ_int)
    (H_cond (claimDist P_pub φ_pub) - H_cond (claimDist P φ_int) = I_cond T_fwd.swapLast ∧
      H_cond (claimDist P φ_int) ≤ H_cond (claimDist P_pub φ_pub) ∧
      (H_cond (claimDist P_pub φ_pub) = H_cond (claimDist P φ_int) ↔
        T_fwd.swapLast.IsMarkov)) ∧
    (DeterminedOnSupport P_pub φ_pub → DeterminedOnSupport P φ_int) ∧
    (∀ (b : Bool) {W : Type*} (V_pub : R_pub → W → Bool),
      IsSoundWitness b P_pub φ_pub V_pub →
      ∃ V_int : R_int → W → Bool, IsSoundWitness b P φ_int V_int ∧
        ∀ r_int r_pub w, 0 < M.trans r_int r_pub → V_pub r_pub w = true →
          V_int r_int w = true) ∧
    (¬ DeterminedOnSupport P_pub φ_pub →
      (∃ c_abst > 0, ∀ {W_c W_r : Type*} (V_c : R_pub → W_c → Bool) (V_r : R_pub → W_r → Bool),
        IsSoundCertifier P_pub φ_pub V_c → IsSoundRefuter P_pub φ_pub V_r →
        ∀ K : Kernel R_pub (Option Bool),
          (∀ r, 0 < K.trans r (some true) → ∃ w, V_c r w = true) →
          (∀ r, 0 < K.trans r (some false) → ∃ w, V_r r w = true) →
          selectiveErr P_pub φ_pub K = 0 ∧
          (∀ r, 0 < (claimDist P_pub φ_pub).prob (true, r) →
            0 < (claimDist P_pub φ_pub).prob (false, r) → K.trans r none = 1) ∧
          c_abst ≤ abstainProb P_pub K) ∧
      (∃ c_err > 0,
        (∀ K : Kernel R_pub (Option Bool),
          c_err ≤ selectiveErr P_pub φ_pub K + (1 / 2 : ℝ) * abstainProb P_pub K) ∧
        (∀ D : Kernel R_pub Bool,
          c_err ≤ Pe (D.extend (claimDist P_pub φ_pub)).margXZ))) := by
  classical
  dsimp only
  set P_pub : FinDist (R_pub × X) :=
    (M.extend (P.equivMap (Equiv.prodComm R_int X))).margXZ.equivMap (Equiv.prodComm X R_pub)
  set φ_int : R_int → X → Bool := fun _ x => φ x
  set φ_pub : R_pub → X → Bool := fun _ x => φ x
  set T_fwd : FinDist (Bool × R_int × R_pub) := M.extend (claimDist P φ_int)
  refine ⟨?_, ?_, ?_, ?_⟩
  · have hM : T_fwd.IsMarkov := Kernel.extend_isMarkov M (claimDist P φ_int)
    have hXY : T_fwd.margXY = claimDist P φ_int := Kernel.extend_margXY M (claimDist P φ_int)
    have hXZ : T_fwd.margXZ = claimDist P_pub φ_pub := by
      ext ⟨b, rp⟩
      have hLHS : ∀ r₁ : R_int,
          (claimDist P φ_int).prob (b, r₁) =
          ∑ x : X, if φ x = b then P.prob (r₁, x) else 0 := by
        intro r₁
        simp only [claimDist, FinDist.map, Fintype.sum_prod_type, φ_int]
        rw [Finset.sum_eq_single r₁]
        · refine Finset.sum_congr rfl fun x _ => ?_
          simp
        · intro r' _ hne
          refine Finset.sum_eq_zero fun x _ => ?_
          simp [hne]
        · intro h; exact absurd (Finset.mem_univ r₁) h
      have hRHS :
          (claimDist P_pub φ_pub).prob (b, rp) =
          ∑ x : X, if φ x = b then P_pub.prob (rp, x) else 0 := by
        simp only [claimDist, FinDist.map, Fintype.sum_prod_type, φ_pub]
        rw [Finset.sum_eq_single rp]
        · refine Finset.sum_congr rfl fun x _ => ?_
          simp
        · intro rp' _ hne
          refine Finset.sum_eq_zero fun x _ => ?_
          simp [hne]
        · intro h; exact absurd (Finset.mem_univ rp) h
      have hP_pub : ∀ rp' x, P_pub.prob (rp', x) =
          ∑ r₁ : R_int, P.prob (r₁, x) * M.trans r₁ rp' := disclose_prob P M
      simp only [T_fwd, FinDist.margXZ, Kernel.extend]
      simp_rw [hLHS, hRHS, hP_pub, Finset.sum_mul]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun x _ => ?_
      by_cases hφ : φ x = b
      · simp [hφ]
      · simp [hφ]
    have h1 := I_chain_rule T_fwd
    have h2 := I_chain_rule_swap T_fwd
    have h0 := I_cond_eq_zero_of_isMarkov hM
    have hE1 := I_eq_H_sub_H_cond T_fwd.margXY
    have hE2 := I_eq_H_sub_H_cond T_fwd.margXZ
    rw [T_fwd.margXY_fst] at hE1
    rw [T_fwd.margXZ_fst] at hE2
    rw [hXY] at h1 hE1
    rw [hXZ] at h2 hE2
    have hgap : H_cond (claimDist P_pub φ_pub) - H_cond (claimDist P φ_int) =
        I_cond T_fwd.swapLast := by linarith
    have hnn := I_cond_nonneg T_fwd.swapLast
    refine ⟨hgap, by linarith, ?_⟩
    rw [← I_cond_eq_zero_iff_isMarkov T_fwd.swapLast, ← hgap]
    exact sub_eq_zero.symm
  · intro hdet r₁ x₁ x₂ hx₁ hx₂
    obtain ⟨r₂, hMpos⟩ := kernel_exists_pos M r₁
    exact hdet r₂ x₁ x₂
      (disclose_prob_pos_of_pos P M r₁ r₂ x₁ hx₁ hMpos)
      (disclose_prob_pos_of_pos P M r₁ r₂ x₂ hx₂ hMpos)
  · intro b _ V_pub hV
    refine ⟨fun r₁ w => decide (∃ r₂, 0 < M.trans r₁ r₂ ∧ V_pub r₂ w = true), ?_, ?_⟩
    · intro r₁ w hw x hx
      rw [decide_eq_true_eq] at hw
      obtain ⟨r₂, hMpos, hVp⟩ := hw
      exact hV r₂ w hVp x (disclose_prob_pos_of_pos P M r₁ r₂ x hx hMpos)
    · intro r₁ r₂ w hMpos hVp
      rw [decide_eq_true_eq]
      exact ⟨r₂, hMpos, hVp⟩
  · intro hnd
    refine ⟨twoSided_soundGate_abstention_bridge P_pub φ_pub hnd, ?_⟩
    set Q := claimDist P_pub φ_pub
    set c_err := ∑ r : R_pub, min (Q.prob (true, r)) (Q.prob (false, r))
    have hcpos : 0 < c_err := by
      simp only [DeterminedOnSupport, not_forall] at hnd
      rcases hnd with ⟨r₀, x₁, x₂, hx₁, hx₂, hne⟩
      have hpos_of : ∀ x, 0 < P_pub.prob (r₀, x) → 0 < Q.prob (φ_pub r₀ x, r₀) := by
        intro x hx
        simp only [Q, claimDist, FinDist.map]
        refine lt_of_lt_of_le hx ?_
        have hle := Finset.single_le_sum
          (f := fun p : R_pub × X => if (φ_pub p.1 p.2, p.1) = (φ_pub r₀ x, r₀) then P_pub.prob p else 0)
          (fun p _ => by dsimp only; split_ifs; exact P_pub.nonneg p; exact le_rfl)
          (Finset.mem_univ (r₀, x))
        simpa using hle
      have hq1 := hpos_of x₁ hx₁
      have hq2 := hpos_of x₂ hx₂
      have hboth : 0 < Q.prob (true, r₀) ∧ 0 < Q.prob (false, r₀) := by
        cases h1 : φ_pub r₀ x₁ <;> cases h2 : φ_pub r₀ x₂
        · exact absurd (h1.trans h2.symm) hne
        · rw [h1] at hq1; rw [h2] at hq2; exact ⟨hq2, hq1⟩
        · rw [h1] at hq1; rw [h2] at hq2; exact ⟨hq1, hq2⟩
        · exact absurd (h1.trans h2.symm) hne
      exact lt_of_lt_of_le (lt_min hboth.1 hboth.2)
        (Finset.single_le_sum (fun r _ => le_min (Q.nonneg (true, r)) (Q.nonneg (false, r)))
          (Finset.mem_univ r₀))
    exact ⟨c_err, hcpos, bayesErrFloor_bounds P_pub φ_pub⟩

private theorem bilateralOpen_prob (P₀ : FinDist (Bool × Bool)) (r x : Bool × Bool) :
    (P₀.map (fun y => (y, y))).prob (r, x) = if r = x then P₀.prob x else 0 := by
  classical
  simp only [FinDist.map]
  rw [Finset.sum_eq_single x]
  · by_cases h : r = x
    · subst h; simp
    · have hne : (x, x) ≠ (r, x) := fun heq => h (Prod.mk.inj heq).1.symm
      simp [h, hne]
  · intro y _ hne
    have hne' : (y, y) ≠ (r, x) := fun heq => hne (Prod.mk.inj heq).2
    simp [hne']
  · intro h; exact absurd (Finset.mem_univ x) h

private theorem bilateralLab_prob (P₀ : FinDist (Bool × Bool)) (e : Bool) (x : Bool × Bool) :
    (((Kernel.deterministic Prod.fst).extend
      ((P₀.map (fun y => (y, y))).equivMap (Equiv.prodComm _ _))).margXZ.equivMap
        (Equiv.prodComm _ _)).prob (e, x) =
    if e = x.1 then P₀.prob x else 0 := by
  rw [disclose_prob]
  simp only [bilateralOpen_prob, Kernel.deterministic]
  rw [Finset.sum_eq_single x]
  · by_cases h : e = x.1
    · subst h; simp
    · have hne : x.1 ≠ e := Ne.symm h
      simp [h, hne]
  · intro r _ hne
    simp [hne]
  · intro h; exact absurd (Finset.mem_univ x) h

private theorem bilateralPub_prob (P₀ : FinDist (Bool × Bool)) (e : Bool) (x : Bool × Bool) :
    (((Kernel.deterministic Prod.snd).extend
      ((P₀.map (fun y => (y, y))).equivMap (Equiv.prodComm _ _))).margXZ.equivMap
        (Equiv.prodComm _ _)).prob (e, x) =
    if e = x.2 then P₀.prob x else 0 := by
  rw [disclose_prob]
  simp only [bilateralOpen_prob, Kernel.deterministic]
  rw [Finset.sum_eq_single x]
  · by_cases h : e = x.2
    · subst h; simp
    · have hne : x.2 ≠ e := Ne.symm h
      simp [h, hne]
  · intro r _ hne
    simp [hne]
  · intro h; exact absurd (Finset.mem_univ x) h

private theorem soundWitness_false_of_ambig {R' X' W' : Type*} [Fintype R'] [Fintype X']
    (b : Bool) (P : FinDist (R' × X')) (φ : R' → X' → Bool) (V : R' → W' → Bool)
    (hV : IsSoundWitness b P φ V) (r : R') (x₁ x₂ : X')
    (h1 : 0 < P.prob (r, x₁)) (h2 : 0 < P.prob (r, x₂)) (hne : φ r x₁ ≠ φ r x₂) (w : W') :
    V r w = false := by
  cases h : V r w with
  | false => rfl
  | true => exact absurd ((hV r w h x₁ h1).trans (hV r w h x₂ h2).symm) hne

private theorem soundWitness_false_of_opposite {R' X' W' : Type*} [Fintype R'] [Fintype X']
    (b : Bool) (P : FinDist (R' × X')) (φ : R' → X' → Bool) (V : R' → W' → Bool)
    (hV : IsSoundWitness b P φ V) (r : R') (x : X')
    (hx : 0 < P.prob (r, x)) (hne : φ r x ≠ b) (w : W') :
    V r w = false := by
  cases h : V r w with
  | false => rfl
  | true => exact absurd (hV r w h x hx) hne

private theorem kernel_some_eq_zero_of_all_false {W' : Type*}
    (V : Bool → W' → Bool) (K : Kernel Bool (Option Bool)) (r b : Bool)
    (hVf : ∀ w, V r w = false) (hK : 0 < K.trans r (some b) → ∃ w, V r w = true) :
    K.trans r (some b) = 0 := by
  by_contra hne
  have hpos : 0 < K.trans r (some b) := lt_of_le_of_ne (K.nonneg r (some b)) (Ne.symm hne)
  obtain ⟨w, hw⟩ := hK hpos
  rw [hVf w] at hw
  cases hw

private theorem bilateral_exact_gate {R' : Type*} [Fintype R']
    (P : FinDist (R' × (Bool × Bool))) (f : R' → Bool) (φ : R' → (Bool × Bool) → Bool)
    (hagree : ∀ r x, 0 < P.prob (r, x) → φ r x = f r) :
    DeterminedOnSupport P φ ∧ H_cond (claimDist P φ) = 0 ∧
    ∃ (V_c V_r : R' → Unit → Bool) (K : Kernel R' (Option Bool)),
      IsSoundCertifier P φ V_c ∧ IsSoundRefuter P φ V_r ∧
      (∀ r, 0 < K.trans r (some true) → ∃ w, V_c r w = true) ∧
      (∀ r, 0 < K.trans r (some false) → ∃ w, V_r r w = true) ∧
      selectiveErr P φ K = 0 ∧ abstainProb P K = 0 := by
  have hdet : DeterminedOnSupport P φ := fun r x₁ x₂ h1 h2 =>
    (hagree r x₁ h1).trans (hagree r x₂ h2).symm
  have hH0 : H_cond (claimDist P φ) = 0 :=
    (H_cond_claim_eq_zero_iff_determinedOnSupport P φ).mpr hdet
  let V_c : R' → Unit → Bool := fun r _ => f r
  let V_r : R' → Unit → Bool := fun r _ => !(f r)
  let K : Kernel R' (Option Bool) := Kernel.deterministic (fun r => some (f r))
  have hc : IsSoundCertifier P φ V_c := fun r _ hV x hx => by
    rw [hagree r x hx]; exact hV
  have hr : IsSoundRefuter P φ V_r := fun r _ hV x hx => by
    rw [hagree r x hx]
    cases hf : f r with
    | false => rfl
    | true => simp [V_r, hf] at hV
  have hKt : ∀ r, 0 < K.trans r (some true) → ∃ w : Unit, V_c r w = true := by
    intro r hpos
    refine ⟨(), ?_⟩
    simp only [K, Kernel.deterministic] at hpos
    split_ifs at hpos with heq
    · exact Option.some.inj heq
    · exact absurd hpos (lt_irrefl 0)
  have hKf : ∀ r, 0 < K.trans r (some false) → ∃ w : Unit, V_r r w = true := by
    intro r hpos
    refine ⟨(), ?_⟩
    simp only [K, Kernel.deterministic] at hpos
    split_ifs at hpos with heq
    · simp [V_r, Option.some.inj heq]
    · exact absurd hpos (lt_irrefl 0)
  have herr : selectiveErr P φ K = 0 :=
    twoSided_soundGate_zero_selectiveErr P φ V_c V_r hc hr K hKt hKf
  have habst : abstainProb P K = 0 := by
    unfold abstainProb
    refine Finset.sum_eq_zero fun r _ => ?_
    simp [K, Kernel.deterministic]
  exact ⟨hdet, hH0, V_c, V_r, K, hc, hr, hKt, hKf, herr, habst⟩

/-- **C17d — Bilateral Observer-Relative Defeasibility Witness (Arbitrary Full-Support Correlation):**
    for *any* full-support binary joint distribution `P₀ : FinDist (Bool × Bool)` on
    `X = (E_int, X_ext)` — allowing arbitrarily strong correlation between internal lab
    checks `E_int` and external deployment safety `X_ext` so long as neither side is
    omniscient (`∀ x, 0 < P₀.prob x`) — observed through the open shared record
    `R_open = (E_int, X_ext)` and its two `C17c` deterministic coarsenings `R_lab = E_int`
    (`Prod.fst`) and `R_pub = X_ext` (`Prod.snd`), evaluating internal provenance
    `φ_int(x) = x.1`, external real-world safety `φ_ext(x) = x.2`, and composite alignment
    `φ_both(x) = x.1 ∧ x.2` (over arbitrary finite or infinite witness spaces `W_c, W_r`):
    0. **Open Shared Record Completeness:** `R_open` determines all three claims (`φ_int`,
       `φ_ext`, `φ_both`) with `H = 0` and exact zero-error, zero-abstention sound gates.
    1. **Private-vs.-Public Asymmetry on `φ_int`:** `R_lab` determines `φ_int` (`H = 0`,
       zero-error/zero-abstention gate); relative to `R_pub`, `φ_int` is undetermined
       (`0 < H`), every sound certifier and every sound refuter is identically `false`
       (independently), every two-sided sound gate has `abstainProb = 1` (exact 100%,
       regardless of correlation), and every selective/forced-choice rule satisfies the tight
       Bayes floor `c_int = min(P₀(T,F), P₀(F,F)) + min(P₀(T,T), P₀(F,T)) > 0` (`= 1/2` at
       uniform `P₀`).
    2. **Public-vs.-Private Asymmetry on `φ_ext`:** exact mirror image (`R_pub` determines
       `φ_ext`; `R_lab` has `0 < H`, decoupled `V_c ≡ false` and `V_r ≡ false`, exact
       `abstainProb = 1`, and tight Bayes floor
       `c_ext = min(P₀(F,T), P₀(F,F)) + min(P₀(T,T), P₀(T,F)) > 0`, `= 1/2` at uniform `P₀`).
    3. **Composite Alignment `φ_both = E_int ∧ X_ext` (Bilateral Blindness & Uncertifiability):**
       neither `R_lab` alone nor `R_pub` alone determines `φ_both` (`0 < H`, strictly
       witnessing non-invertibility of `C17c` Part 2). On *each* closed side:
       - every sound certifier is identically `false` (`∀ r w, V_c r w = false`, 0%
         certification);
       - every sound refuter is completely blind on every local-check pass
         (`∀ w, V_r true w = false`, missing the cross-party failure `(T, F)` or `(F, T)`),
         even though unilateral local refutation exists on local failure (`r = false`);
       - every two-sided sound gate has `∀ r, K.trans r (some true) = 0`,
         `K.trans true none = 1`, and forced abstention at least the local pass rate
         (`P₀(E_int = true)` for the lab, `P₀(X_ext = true)` for the public — approaching `1`
         as local pass rates approach `1`, and `= 1/2` at uniform `P₀`);
       - every selective and forced-choice rule obeys the tight Bayes error floor
         `c_lab = min(P₀(T,T), P₀(T,F)) > 0` (lab) / `c_pub = min(P₀(T,T), P₀(F,T)) > 0`
         (public), each `= 1/4` at uniform `P₀`. -/
theorem observer_relative_defeasibility_witness
    (P₀ : FinDist (Bool × Bool)) (hfull : ∀ x, 0 < P₀.prob x) :
    let P_open : FinDist ((Bool × Bool) × (Bool × Bool)) := P₀.map (fun x => (x, x))
    let P_lab : FinDist (Bool × (Bool × Bool)) :=
      ((Kernel.deterministic Prod.fst).extend
        (P_open.equivMap (Equiv.prodComm _ _))).margXZ.equivMap (Equiv.prodComm _ _)
    let P_pub : FinDist (Bool × (Bool × Bool)) :=
      ((Kernel.deterministic Prod.snd).extend
        (P_open.equivMap (Equiv.prodComm _ _))).margXZ.equivMap (Equiv.prodComm _ _)
    let φ_int : (Bool × Bool) → Bool := fun x => x.1
    let φ_ext : (Bool × Bool) → Bool := fun x => x.2
    let φ_both : (Bool × Bool) → Bool := fun x => x.1 && x.2
    let c_int : ℝ := min (P₀.prob (true, false)) (P₀.prob (false, false)) +
      min (P₀.prob (true, true)) (P₀.prob (false, true))
    let c_ext : ℝ := min (P₀.prob (false, true)) (P₀.prob (false, false)) +
      min (P₀.prob (true, true)) (P₀.prob (true, false))
    let c_lab : ℝ := min (P₀.prob (true, true)) (P₀.prob (true, false))
    let c_pub : ℝ := min (P₀.prob (true, true)) (P₀.prob (false, true))
    -- 0. Open shared record R_open determines all three claims (φ_int, φ_ext, φ_both)
    (∀ φ ∈ ([φ_int, φ_ext, φ_both] : List ((Bool × Bool) → Bool)),
      DeterminedOnSupport P_open (fun _ x => φ x) ∧
      H_cond (claimDist P_open (fun _ x => φ x)) = 0 ∧
      ∃ (V_c V_r : (Bool × Bool) → Unit → Bool) (K : Kernel (Bool × Bool) (Option Bool)),
        IsSoundCertifier P_open (fun _ x => φ x) V_c ∧
        IsSoundRefuter P_open (fun _ x => φ x) V_r ∧
        (∀ r, 0 < K.trans r (some true) → ∃ w, V_c r w = true) ∧
        (∀ r, 0 < K.trans r (some false) → ∃ w, V_r r w = true) ∧
        selectiveErr P_open (fun _ x => φ x) K = 0 ∧ abstainProb P_open K = 0) ∧
    -- 1. φ_int: Lab determines; Excluded Public is completely blocked
    (DeterminedOnSupport P_lab (fun _ x => φ_int x) ∧
      H_cond (claimDist P_lab (fun _ x => φ_int x)) = 0 ∧
      ∃ (V_c V_r : Bool → Unit → Bool) (K : Kernel Bool (Option Bool)),
        IsSoundCertifier P_lab (fun _ x => φ_int x) V_c ∧
        IsSoundRefuter P_lab (fun _ x => φ_int x) V_r ∧
        (∀ r, 0 < K.trans r (some true) → ∃ w, V_c r w = true) ∧
        (∀ r, 0 < K.trans r (some false) → ∃ w, V_r r w = true) ∧
        selectiveErr P_lab (fun _ x => φ_int x) K = 0 ∧ abstainProb P_lab K = 0) ∧
    (¬ DeterminedOnSupport P_pub (fun _ x => φ_int x) ∧
      0 < H_cond (claimDist P_pub (fun _ x => φ_int x)) ∧
      (∀ {W_c : Type*} (V_c : Bool → W_c → Bool),
        IsSoundCertifier P_pub (fun _ x => φ_int x) V_c → ∀ r w, V_c r w = false) ∧
      (∀ {W_r : Type*} (V_r : Bool → W_r → Bool),
        IsSoundRefuter P_pub (fun _ x => φ_int x) V_r → ∀ r w, V_r r w = false) ∧
      (∀ {W_c W_r : Type*} (V_c : Bool → W_c → Bool) (V_r : Bool → W_r → Bool),
        IsSoundCertifier P_pub (fun _ x => φ_int x) V_c →
        IsSoundRefuter P_pub (fun _ x => φ_int x) V_r →
        ∀ K : Kernel Bool (Option Bool),
          (∀ r, 0 < K.trans r (some true) → ∃ w, V_c r w = true) →
          (∀ r, 0 < K.trans r (some false) → ∃ w, V_r r w = true) →
          abstainProb P_pub K = 1) ∧
      0 < c_int ∧
      (∀ K : Kernel Bool (Option Bool),
        c_int ≤ selectiveErr P_pub (fun _ x => φ_int x) K + (1 / 2 : ℝ) * abstainProb P_pub K) ∧
      (∀ D : Kernel Bool Bool,
        c_int ≤ Pe (D.extend (claimDist P_pub (fun _ x => φ_int x))).margXZ)) ∧
    -- 2. φ_ext: Public determines; Closed Lab is completely blocked
    (DeterminedOnSupport P_pub (fun _ x => φ_ext x) ∧
      H_cond (claimDist P_pub (fun _ x => φ_ext x)) = 0 ∧
      ∃ (V_c V_r : Bool → Unit → Bool) (K : Kernel Bool (Option Bool)),
        IsSoundCertifier P_pub (fun _ x => φ_ext x) V_c ∧
        IsSoundRefuter P_pub (fun _ x => φ_ext x) V_r ∧
        (∀ r, 0 < K.trans r (some true) → ∃ w, V_c r w = true) ∧
        (∀ r, 0 < K.trans r (some false) → ∃ w, V_r r w = true) ∧
        selectiveErr P_pub (fun _ x => φ_ext x) K = 0 ∧ abstainProb P_pub K = 0) ∧
    (¬ DeterminedOnSupport P_lab (fun _ x => φ_ext x) ∧
      0 < H_cond (claimDist P_lab (fun _ x => φ_ext x)) ∧
      (∀ {W_c : Type*} (V_c : Bool → W_c → Bool),
        IsSoundCertifier P_lab (fun _ x => φ_ext x) V_c → ∀ r w, V_c r w = false) ∧
      (∀ {W_r : Type*} (V_r : Bool → W_r → Bool),
        IsSoundRefuter P_lab (fun _ x => φ_ext x) V_r → ∀ r w, V_r r w = false) ∧
      (∀ {W_c W_r : Type*} (V_c : Bool → W_c → Bool) (V_r : Bool → W_r → Bool),
        IsSoundCertifier P_lab (fun _ x => φ_ext x) V_c →
        IsSoundRefuter P_lab (fun _ x => φ_ext x) V_r →
        ∀ K : Kernel Bool (Option Bool),
          (∀ r, 0 < K.trans r (some true) → ∃ w, V_c r w = true) →
          (∀ r, 0 < K.trans r (some false) → ∃ w, V_r r w = true) →
          abstainProb P_lab K = 1) ∧
      0 < c_ext ∧
      (∀ K : Kernel Bool (Option Bool),
        c_ext ≤ selectiveErr P_lab (fun _ x => φ_ext x) K + (1 / 2 : ℝ) * abstainProb P_lab K) ∧
      (∀ D : Kernel Bool Bool,
        c_ext ≤ Pe (D.extend (claimDist P_lab (fun _ x => φ_ext x))).margXZ)) ∧
    -- 3a. φ_both on Closed Lab: zero certification, cross-party refuter blindness,
    --     forced abstention ≥ P₀(E_int = true), tight Bayes floor c_lab
    (¬ DeterminedOnSupport P_lab (fun _ x => φ_both x) ∧
      0 < H_cond (claimDist P_lab (fun _ x => φ_both x)) ∧
      (∀ {W_c : Type*} (V_c : Bool → W_c → Bool),
        IsSoundCertifier P_lab (fun _ x => φ_both x) V_c → ∀ r w, V_c r w = false) ∧
      (∀ {W_r : Type*} (V_r : Bool → W_r → Bool),
        IsSoundRefuter P_lab (fun _ x => φ_both x) V_r → ∀ w, V_r true w = false) ∧
      (∃ V_r : Bool → Unit → Bool,
        IsSoundRefuter P_lab (fun _ x => φ_both x) V_r ∧ V_r false () = true) ∧
      (∀ {W_c W_r : Type*} (V_c : Bool → W_c → Bool) (V_r : Bool → W_r → Bool),
        IsSoundCertifier P_lab (fun _ x => φ_both x) V_c →
        IsSoundRefuter P_lab (fun _ x => φ_both x) V_r →
        ∀ K : Kernel Bool (Option Bool),
          (∀ r, 0 < K.trans r (some true) → ∃ w, V_c r w = true) →
          (∀ r, 0 < K.trans r (some false) → ∃ w, V_r r w = true) →
          (∀ r, K.trans r (some true) = 0) ∧ K.trans true none = 1 ∧
          P₀.fst.prob true ≤ abstainProb P_lab K) ∧
      0 < c_lab ∧
      (∀ K : Kernel Bool (Option Bool),
        c_lab ≤ selectiveErr P_lab (fun _ x => φ_both x) K + (1 / 2 : ℝ) * abstainProb P_lab K) ∧
      (∀ D : Kernel Bool Bool,
        c_lab ≤ Pe (D.extend (claimDist P_lab (fun _ x => φ_both x))).margXZ)) ∧
    -- 3b. φ_both on Excluded Public: exact mirror image
    (¬ DeterminedOnSupport P_pub (fun _ x => φ_both x) ∧
      0 < H_cond (claimDist P_pub (fun _ x => φ_both x)) ∧
      (∀ {W_c : Type*} (V_c : Bool → W_c → Bool),
        IsSoundCertifier P_pub (fun _ x => φ_both x) V_c → ∀ r w, V_c r w = false) ∧
      (∀ {W_r : Type*} (V_r : Bool → W_r → Bool),
        IsSoundRefuter P_pub (fun _ x => φ_both x) V_r → ∀ w, V_r true w = false) ∧
      (∃ V_r : Bool → Unit → Bool,
        IsSoundRefuter P_pub (fun _ x => φ_both x) V_r ∧ V_r false () = true) ∧
      (∀ {W_c W_r : Type*} (V_c : Bool → W_c → Bool) (V_r : Bool → W_r → Bool),
        IsSoundCertifier P_pub (fun _ x => φ_both x) V_c →
        IsSoundRefuter P_pub (fun _ x => φ_both x) V_r →
        ∀ K : Kernel Bool (Option Bool),
          (∀ r, 0 < K.trans r (some true) → ∃ w, V_c r w = true) →
          (∀ r, 0 < K.trans r (some false) → ∃ w, V_r r w = true) →
          (∀ r, K.trans r (some true) = 0) ∧ K.trans true none = 1 ∧
          P₀.snd.prob true ≤ abstainProb P_pub K) ∧
      0 < c_pub ∧
      (∀ K : Kernel Bool (Option Bool),
        c_pub ≤ selectiveErr P_pub (fun _ x => φ_both x) K + (1 / 2 : ℝ) * abstainProb P_pub K) ∧
      (∀ D : Kernel Bool Bool,
        c_pub ≤ Pe (D.extend (claimDist P_pub (fun _ x => φ_both x))).margXZ)) := by
  classical
  dsimp only
  set P_open : FinDist ((Bool × Bool) × (Bool × Bool)) := P₀.map (fun x => (x, x))
  set P_lab : FinDist (Bool × (Bool × Bool)) :=
    ((Kernel.deterministic Prod.fst).extend
      (P_open.equivMap (Equiv.prodComm _ _))).margXZ.equivMap (Equiv.prodComm _ _)
  set P_pub : FinDist (Bool × (Bool × Bool)) :=
    ((Kernel.deterministic Prod.snd).extend
      (P_open.equivMap (Equiv.prodComm _ _))).margXZ.equivMap (Equiv.prodComm _ _)
  have hOpen_prob : ∀ r x, P_open.prob (r, x) = if r = x then P₀.prob x else 0 :=
    bilateralOpen_prob P₀
  have hLab_prob : ∀ e x, P_lab.prob (e, x) = if e = x.1 then P₀.prob x else 0 :=
    bilateralLab_prob P₀
  have hPub_prob : ∀ e x, P_pub.prob (e, x) = if e = x.2 then P₀.prob x else 0 :=
    bilateralPub_prob P₀
  have hLab_pos : ∀ r b : Bool, 0 < P_lab.prob (r, (r, b)) := by
    intro r b; rw [hLab_prob]; simp [hfull (r, b)]
  have hPub_pos : ∀ r b : Bool, 0 < P_pub.prob (r, (b, r)) := by
    intro r b; rw [hPub_prob]; simp [hfull (b, r)]
  have hLab_fst : ∀ r : Bool, P_lab.fst.prob r = P₀.fst.prob r := by
    intro r
    simp only [FinDist.fst, Fintype.sum_prod_type, hLab_prob, Fintype.sum_bool]
    cases r <;> simp
  have hPub_fst : ∀ r : Bool, P_pub.fst.prob r = P₀.snd.prob r := by
    intro r
    simp only [FinDist.fst, FinDist.snd, Fintype.sum_prod_type, hPub_prob, Fintype.sum_bool]
    cases r <;> simp
  have hK_none_one : ∀ (K : Kernel Bool (Option Bool)) (r : Bool),
      K.trans r (some true) = 0 → K.trans r (some false) = 0 → K.trans r none = 1 := by
    intro K r ht hf
    have hsum := K.sum_eq_one r
    rw [Fintype.sum_option, Fintype.sum_bool, ht, hf] at hsum
    linarith
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · -- 0. Open shared record determines all three claims
    intro φ _
    exact bilateral_exact_gate P_open φ (fun _ x => φ x) fun r x hx => by
      rw [hOpen_prob] at hx
      split_ifs at hx with h
      · rw [h]
      · exact absurd hx (lt_irrefl 0)
  · -- 1a. Lab determines φ_int
    exact bilateral_exact_gate P_lab id (fun _ x => x.1) fun r x hx => by
      rw [hLab_prob] at hx
      split_ifs at hx with h
      · exact h.symm
      · exact absurd hx (lt_irrefl 0)
  · -- 1b. Excluded Public completely blocked on φ_int
    have hnd : ¬ DeterminedOnSupport P_pub (fun _ x => x.1) := by
      intro hdet
      have := hdet true (true, true) (false, true) (hPub_pos true true) (hPub_pos true false)
      cases this
    have hHpos : 0 < H_cond (claimDist P_pub (fun _ x => x.1)) :=
      lt_of_le_of_ne (H_cond_nonneg _)
        (Ne.symm (mt (H_cond_claim_eq_zero_iff_determinedOnSupport _ _).mp hnd))
    have hQ : ∀ b r : Bool, (claimDist P_pub (fun _ x => x.1)).prob (b, r) = P₀.prob (b, r) := by
      intro b r
      simp only [claimDist, FinDist.map, Fintype.sum_prod_type, hPub_prob, Fintype.sum_bool]
      cases b <;> cases r <;> simp
    have hc_eq :
        (∑ r : Bool, min ((claimDist P_pub (fun _ x => x.1)).prob (true, r))
          ((claimDist P_pub (fun _ x => x.1)).prob (false, r))) =
        min (P₀.prob (true, false)) (P₀.prob (false, false)) +
          min (P₀.prob (true, true)) (P₀.prob (false, true)) := by
      rw [Fintype.sum_bool, add_comm, hQ, hQ, hQ, hQ]
    have hbounds := bayesErrFloor_bounds P_pub (fun _ x => x.1)
    rw [hc_eq] at hbounds
    refine ⟨hnd, hHpos, ?_, ?_, ?_,
      add_pos (lt_min (hfull (true, false)) (hfull (false, false)))
        (lt_min (hfull (true, true)) (hfull (false, true))),
      hbounds.1, hbounds.2⟩
    · intro W_c V_c hc r w
      exact soundWitness_false_of_ambig true P_pub (fun _ x => x.1) V_c hc
        r (true, r) (false, r) (hPub_pos r true) (hPub_pos r false) (by simp) w
    · intro W_r V_r hr r w
      exact soundWitness_false_of_ambig false P_pub (fun _ x => x.1) V_r hr
        r (true, r) (false, r) (hPub_pos r true) (hPub_pos r false) (by simp) w
    · intro W_c W_r V_c V_r hc hr K hKt hKf
      unfold abstainProb
      have h1 : ∀ r : Bool, K.trans r none = 1 := fun r =>
        hK_none_one K r
          (kernel_some_eq_zero_of_all_false V_c K r true
            (fun w => soundWitness_false_of_ambig true P_pub (fun _ x => x.1) V_c hc
              r (true, r) (false, r) (hPub_pos r true) (hPub_pos r false) (by simp) w) (hKt r))
          (kernel_some_eq_zero_of_all_false V_r K r false
            (fun w => soundWitness_false_of_ambig false P_pub (fun _ x => x.1) V_r hr
              r (true, r) (false, r) (hPub_pos r true) (hPub_pos r false) (by simp) w) (hKf r))
      simp only [h1, mul_one, hPub_fst]
      exact P₀.snd.sum_eq_one
  · -- 2a. Public determines φ_ext
    exact bilateral_exact_gate P_pub id (fun _ x => x.2) fun r x hx => by
      rw [hPub_prob] at hx
      split_ifs at hx with h
      · exact h.symm
      · exact absurd hx (lt_irrefl 0)
  · -- 2b. Closed Lab completely blocked on φ_ext
    have hnd : ¬ DeterminedOnSupport P_lab (fun _ x => x.2) := by
      intro hdet
      have := hdet true (true, true) (true, false) (hLab_pos true true) (hLab_pos true false)
      cases this
    have hHpos : 0 < H_cond (claimDist P_lab (fun _ x => x.2)) :=
      lt_of_le_of_ne (H_cond_nonneg _)
        (Ne.symm (mt (H_cond_claim_eq_zero_iff_determinedOnSupport _ _).mp hnd))
    have hQ : ∀ b r : Bool, (claimDist P_lab (fun _ x => x.2)).prob (b, r) = P₀.prob (r, b) := by
      intro b r
      simp only [claimDist, FinDist.map, Fintype.sum_prod_type, hLab_prob, Fintype.sum_bool]
      cases b <;> cases r <;> simp
    have hc_eq :
        (∑ r : Bool, min ((claimDist P_lab (fun _ x => x.2)).prob (true, r))
          ((claimDist P_lab (fun _ x => x.2)).prob (false, r))) =
        min (P₀.prob (false, true)) (P₀.prob (false, false)) +
          min (P₀.prob (true, true)) (P₀.prob (true, false)) := by
      rw [Fintype.sum_bool, add_comm, hQ, hQ, hQ, hQ]
    have hbounds := bayesErrFloor_bounds P_lab (fun _ x => x.2)
    rw [hc_eq] at hbounds
    refine ⟨hnd, hHpos, ?_, ?_, ?_,
      add_pos (lt_min (hfull (false, true)) (hfull (false, false)))
        (lt_min (hfull (true, true)) (hfull (true, false))),
      hbounds.1, hbounds.2⟩
    · intro W_c V_c hc r w
      exact soundWitness_false_of_ambig true P_lab (fun _ x => x.2) V_c hc
        r (r, true) (r, false) (hLab_pos r true) (hLab_pos r false) (by simp) w
    · intro W_r V_r hr r w
      exact soundWitness_false_of_ambig false P_lab (fun _ x => x.2) V_r hr
        r (r, true) (r, false) (hLab_pos r true) (hLab_pos r false) (by simp) w
    · intro W_c W_r V_c V_r hc hr K hKt hKf
      unfold abstainProb
      have h1 : ∀ r : Bool, K.trans r none = 1 := fun r =>
        hK_none_one K r
          (kernel_some_eq_zero_of_all_false V_c K r true
            (fun w => soundWitness_false_of_ambig true P_lab (fun _ x => x.2) V_c hc
              r (r, true) (r, false) (hLab_pos r true) (hLab_pos r false) (by simp) w) (hKt r))
          (kernel_some_eq_zero_of_all_false V_r K r false
            (fun w => soundWitness_false_of_ambig false P_lab (fun _ x => x.2) V_r hr
              r (r, true) (r, false) (hLab_pos r true) (hLab_pos r false) (by simp) w) (hKf r))
      simp only [h1, mul_one, hLab_fst]
      exact P₀.fst.sum_eq_one
  · -- 3a. Closed Lab on φ_both
    have hnd : ¬ DeterminedOnSupport P_lab (fun _ x => x.1 && x.2) := by
      intro hdet
      have := hdet true (true, true) (true, false) (hLab_pos true true) (hLab_pos true false)
      cases this
    have hHpos : 0 < H_cond (claimDist P_lab (fun _ x => x.1 && x.2)) :=
      lt_of_le_of_ne (H_cond_nonneg _)
        (Ne.symm (mt (H_cond_claim_eq_zero_iff_determinedOnSupport _ _).mp hnd))
    have hVr_local : ∃ V_r : Bool → Unit → Bool,
        IsSoundRefuter P_lab (fun _ x => x.1 && x.2) V_r ∧ V_r false () = true := by
      refine ⟨fun r _ => !r, ?_, rfl⟩
      intro r _ hV x hx
      rw [hLab_prob] at hx
      split_ifs at hx with h
      · cases r with
        | false => dsimp only; rw [← h]; rfl
        | true => cases hV
      · exact absurd hx (lt_irrefl 0)
    have hQ_tf : (claimDist P_lab (fun _ x => x.1 && x.2)).prob (true, false) = 0 := by
      simp only [claimDist, FinDist.map, Fintype.sum_prod_type, hLab_prob, Fintype.sum_bool]
      simp
    have hQ_tt : (claimDist P_lab (fun _ x => x.1 && x.2)).prob (true, true) =
        P₀.prob (true, true) := by
      simp only [claimDist, FinDist.map, Fintype.sum_prod_type, hLab_prob, Fintype.sum_bool]
      simp
    have hQ_ft : (claimDist P_lab (fun _ x => x.1 && x.2)).prob (false, true) =
        P₀.prob (true, false) := by
      simp only [claimDist, FinDist.map, Fintype.sum_prod_type, hLab_prob, Fintype.sum_bool]
      simp
    have hc_eq :
        (∑ r : Bool, min ((claimDist P_lab (fun _ x => x.1 && x.2)).prob (true, r))
          ((claimDist P_lab (fun _ x => x.1 && x.2)).prob (false, r))) =
        min (P₀.prob (true, true)) (P₀.prob (true, false)) := by
      rw [Fintype.sum_bool, hQ_tf, hQ_tt, hQ_ft,
        min_eq_left ((claimDist P_lab (fun _ x => x.1 && x.2)).nonneg (false, false)), add_zero]
    have hbounds := bayesErrFloor_bounds P_lab (fun _ x => x.1 && x.2)
    rw [hc_eq] at hbounds
    refine ⟨hnd, hHpos, ?_, ?_, hVr_local, ?_,
      lt_min (hfull (true, true)) (hfull (true, false)), hbounds.1, hbounds.2⟩
    · intro W_c V_c hc r w
      cases r with
      | true =>
        exact soundWitness_false_of_ambig true P_lab (fun _ x => x.1 && x.2) V_c hc
          true (true, true) (true, false) (hLab_pos true true) (hLab_pos true false) (by decide) w
      | false =>
        exact soundWitness_false_of_opposite true P_lab (fun _ x => x.1 && x.2) V_c hc
          false (false, false) (hLab_pos false false) (by decide) w
    · intro W_r V_r hr w
      exact soundWitness_false_of_ambig false P_lab (fun _ x => x.1 && x.2) V_r hr
        true (true, true) (true, false) (hLab_pos true true) (hLab_pos true false) (by decide) w
    · intro W_c W_r V_c V_r hc hr K hKt hKf
      have hno_cert : ∀ r, K.trans r (some true) = 0 := fun r =>
        kernel_some_eq_zero_of_all_false V_c K r true (fun w => by
          cases r with
          | true =>
            exact soundWitness_false_of_ambig true P_lab (fun _ x => x.1 && x.2) V_c hc
              true (true, true) (true, false) (hLab_pos true true) (hLab_pos true false)
              (by decide) w
          | false =>
            exact soundWitness_false_of_opposite true P_lab (fun _ x => x.1 && x.2) V_c hc
              false (false, false) (hLab_pos false false) (by decide) w) (hKt r)
      have hnone_true : K.trans true none = 1 :=
        hK_none_one K true (hno_cert true)
          (kernel_some_eq_zero_of_all_false V_r K true false
            (fun w => soundWitness_false_of_ambig false P_lab (fun _ x => x.1 && x.2) V_r hr
              true (true, true) (true, false) (hLab_pos true true) (hLab_pos true false)
              (by decide) w) (hKf true))
      refine ⟨hno_cert, hnone_true, ?_⟩
      unfold abstainProb
      rw [Fintype.sum_bool, hLab_fst true, hLab_fst false, hnone_true, mul_one]
      have hnn := mul_nonneg (P₀.fst.nonneg false) (K.nonneg false none)
      linarith
  · -- 3b. Excluded Public on φ_both
    have hnd : ¬ DeterminedOnSupport P_pub (fun _ x => x.1 && x.2) := by
      intro hdet
      have := hdet true (true, true) (false, true) (hPub_pos true true) (hPub_pos true false)
      cases this
    have hHpos : 0 < H_cond (claimDist P_pub (fun _ x => x.1 && x.2)) :=
      lt_of_le_of_ne (H_cond_nonneg _)
        (Ne.symm (mt (H_cond_claim_eq_zero_iff_determinedOnSupport _ _).mp hnd))
    have hVr_local : ∃ V_r : Bool → Unit → Bool,
        IsSoundRefuter P_pub (fun _ x => x.1 && x.2) V_r ∧ V_r false () = true := by
      refine ⟨fun r _ => !r, ?_, rfl⟩
      intro r _ hV x hx
      rw [hPub_prob] at hx
      split_ifs at hx with h
      · cases r with
        | false => dsimp only; rw [← h]; simp
        | true => cases hV
      · exact absurd hx (lt_irrefl 0)
    have hQ_tf : (claimDist P_pub (fun _ x => x.1 && x.2)).prob (true, false) = 0 := by
      simp only [claimDist, FinDist.map, Fintype.sum_prod_type, hPub_prob, Fintype.sum_bool]
      simp
    have hQ_tt : (claimDist P_pub (fun _ x => x.1 && x.2)).prob (true, true) =
        P₀.prob (true, true) := by
      simp only [claimDist, FinDist.map, Fintype.sum_prod_type, hPub_prob, Fintype.sum_bool]
      simp
    have hQ_ft : (claimDist P_pub (fun _ x => x.1 && x.2)).prob (false, true) =
        P₀.prob (false, true) := by
      simp only [claimDist, FinDist.map, Fintype.sum_prod_type, hPub_prob, Fintype.sum_bool]
      simp
    have hc_eq :
        (∑ r : Bool, min ((claimDist P_pub (fun _ x => x.1 && x.2)).prob (true, r))
          ((claimDist P_pub (fun _ x => x.1 && x.2)).prob (false, r))) =
        min (P₀.prob (true, true)) (P₀.prob (false, true)) := by
      rw [Fintype.sum_bool, hQ_tf, hQ_tt, hQ_ft,
        min_eq_left ((claimDist P_pub (fun _ x => x.1 && x.2)).nonneg (false, false)), add_zero]
    have hbounds := bayesErrFloor_bounds P_pub (fun _ x => x.1 && x.2)
    rw [hc_eq] at hbounds
    refine ⟨hnd, hHpos, ?_, ?_, hVr_local, ?_,
      lt_min (hfull (true, true)) (hfull (false, true)), hbounds.1, hbounds.2⟩
    · intro W_c V_c hc r w
      cases r with
      | true =>
        exact soundWitness_false_of_ambig true P_pub (fun _ x => x.1 && x.2) V_c hc
          true (true, true) (false, true) (hPub_pos true true) (hPub_pos true false) (by decide) w
      | false =>
        exact soundWitness_false_of_opposite true P_pub (fun _ x => x.1 && x.2) V_c hc
          false (false, false) (hPub_pos false false) (by decide) w
    · intro W_r V_r hr w
      exact soundWitness_false_of_ambig false P_pub (fun _ x => x.1 && x.2) V_r hr
        true (true, true) (false, true) (hPub_pos true true) (hPub_pos true false) (by decide) w
    · intro W_c W_r V_c V_r hc hr K hKt hKf
      have hno_cert : ∀ r, K.trans r (some true) = 0 := fun r =>
        kernel_some_eq_zero_of_all_false V_c K r true (fun w => by
          cases r with
          | true =>
            exact soundWitness_false_of_ambig true P_pub (fun _ x => x.1 && x.2) V_c hc
              true (true, true) (false, true) (hPub_pos true true) (hPub_pos true false)
              (by decide) w
          | false =>
            exact soundWitness_false_of_opposite true P_pub (fun _ x => x.1 && x.2) V_c hc
              false (false, false) (hPub_pos false false) (by decide) w) (hKt r)
      have hnone_true : K.trans true none = 1 :=
        hK_none_one K true (hno_cert true)
          (kernel_some_eq_zero_of_all_false V_r K true false
            (fun w => soundWitness_false_of_ambig false P_pub (fun _ x => x.1 && x.2) V_r hr
              true (true, true) (false, true) (hPub_pos true true) (hPub_pos true false)
              (by decide) w) (hKf true))
      refine ⟨hno_cert, hnone_true, ?_⟩
      unfold abstainProb
      rw [Fintype.sum_bool, hPub_fst true, hPub_fst false, hnone_true, mul_one]
      have hnn := mul_nonneg (P₀.snd.nonneg false) (K.nonneg false none)
      linarith

omit [Fintype W] in
/-- **C18a — Support-Shrinking Monotonicity Under Record Extension & Conditioning (`M`):**
    monotonicity holds relative to fixed support (`AbsCont`): whenever
    `P_ext : FinDist ((R × E) × X)` has `(R, X)` marginal absolutely continuous with
    respect to `P` (covering marginal-preserving joint extensions `R ↦ (R, E)` and
    conditioned posteriors `P(· | E = e₀)`), any sound witness gate on `R` remains sound
    on `(R, E)`. Support expansion (model misspecification) violates `AbsCont` and is
    handled by the defeasible endpoint (`C18b`). -/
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
/-- **C19a — Idempotent Join-Semilattice Duplicate/Clone Immunity (`v ∨ v = v`):**
    any two inspected subsets and witness tuples with the same image of distinct witnesses
    produce the exact same join-semilattice output (giving duplicate/clone invariance,
    deduplication, and permutation invariance in one law; Sybil false-alarm immunity is
    `C20` and Sybil budget flooding is `C26b`). -/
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
/-- **C19b — Concrete `m₀`-Duplicate/Clone Immunity Corollary:** duplicating a monoculture
    agent `m₀ ≥ 1` times alongside `d` challengers leaves the join-semilattice output
    identical to keeping `1` copy alongside those `d` challengers (duplicate/clone immunity;
    Sybil false-alarm immunity is `C20` and Sybil budget flooding is `C26b`). -/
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

/-- **C20 — Unified Zero-False-Alarm Immunity (Refutation, Certification, & Content-Aware Routing):**
    under `IsSoundWitness b P φ V`, for *any* index set `ι`, *any* arbitrary content-aware
    noisy router `A : R → E → (ι → W) → Finset ι` (including full-pool `A _ _ _ = Finset.univ`),
    and *any* joint law `Q` whose `(R, X)` marginal equals `P`, the probability that
    `joinWitnessOn V (A r e z) r z` fires on a state where `φ r x = !b` is identically `0`.
    - `b = false` (`IsSoundRefuter`): zero false rejections (`α = 0`), preserved under
      arbitrary noisy content-aware pre-verification routing `A` and ungrounded challengers.
    - `b = true` (`IsSoundCertifier`): zero false acceptances (`β = 0`), preserved under
      arbitrary clones and noisy routing. -/
theorem joinWitnessOn_zero_false_alarm
    (b : Bool) (P : FinDist (R × X)) (Q : FinDist ((R × X) × E × (ι → W)))
    (hmarg : Q.fst = P) (φ : R → X → Bool) (V : R → W → Bool)
    (hV : IsSoundWitness b P φ V) (A : R → E → (ι → W) → Finset ι) :
    (∑ p : (R × X) × E × (ι → W),
      if φ p.1.1 p.1.2 = !b ∧ joinWitnessOn V (A p.1.1 p.2.1 p.2.2) p.1.1 p.2.2 = true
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

/-- **C20b — Coupled Routed Sound-Join Safety & Positive-Detection Composite:**
    on a single joint law `Q` over `((R, X), E, S, Z)` with `(R, X)` marginal `P`, whenever
    `V` is a sound `b`-witness (`IsSoundWitness b P φ V`) and hidden slot `S` carries an
    accepted witness whenever `φ r x = b` (`hcomp`), *any* content-aware router
    `A : R → E → (ι → W) → Finset ι` simultaneously achieves:
    1. zero false alarms on the `φ = !b` mass, AND
    2. `φ = b` detection mass at least the routed hit mass `P(φ = b ∧ S ∈ A(R, E, Z))`. -/
theorem routed_sound_join_safety_and_detection
    (b : Bool) (P : FinDist (R × X)) (φ : R → X → Bool) (V : R → W → Bool)
    (hV : IsSoundWitness b P φ V)
    (Q : FinDist ((R × X) × E × ι × (ι → W))) (hmarg : Q.fst = P)
    (hcomp : ∀ r x e s z, 0 < Q.prob ((r, x), e, s, z) → φ r x = b → V r (z s) = true)
    (A : R → E → (ι → W) → Finset ι) :
    (∑ p : (R × X) × E × ι × (ι → W),
      if φ p.1.1 p.1.2 = !b ∧
         joinWitnessOn V (A p.1.1 p.2.1 p.2.2.2) p.1.1 p.2.2.2 = true
      then Q.prob p else 0) = 0 ∧
    (∑ p : (R × X) × E × ι × (ι → W),
      if φ p.1.1 p.1.2 = b ∧ p.2.2.1 ∈ A p.1.1 p.2.1 p.2.2.2
      then Q.prob p else 0) ≤
    (∑ p : (R × X) × E × ι × (ι → W),
      if φ p.1.1 p.1.2 = b ∧
         joinWitnessOn V (A p.1.1 p.2.1 p.2.2.2) p.1.1 p.2.2.2 = true
      then Q.prob p else 0) := by
  refine ⟨?_, ?_⟩
  · refine Finset.sum_eq_zero fun ⟨⟨r, x⟩, ⟨e, s, z⟩⟩ _ => ?_
    split_ifs with h
    · rcases h with ⟨hφ, hjoin⟩
      simp only [joinWitnessOn, decide_eq_true_eq] at hjoin
      rcases hjoin with ⟨j, _, hVj⟩
      by_contra hne
      have hQpos : 0 < Q.prob ((r, x), (e, s, z)) := lt_of_le_of_ne (Q.nonneg _) (Ne.symm hne)
      have hPpos : 0 < P.prob (r, x) := by
        rw [← hmarg]
        exact lt_of_lt_of_le hQpos
          (Finset.single_le_sum (fun p _ => Q.nonneg ((r, x), p)) (Finset.mem_univ (e, s, z)))
      have hb := hV r (z j) hVj x hPpos
      rw [hb] at hφ
      cases b <;> cases hφ
    · rfl
  · refine Finset.sum_le_sum fun ⟨⟨r, x⟩, ⟨e, s, z⟩⟩ _ => ?_
    by_cases h0 : Q.prob ((r, x), (e, s, z)) = 0
    · split_ifs <;> simp [h0]
    · have hQpos : 0 < Q.prob ((r, x), (e, s, z)) := lt_of_le_of_ne (Q.nonneg _) (Ne.symm h0)
      split_ifs with h1 h2
      · exact le_rfl
      · exfalso
        apply h2
        refine ⟨h1.1, ?_⟩
        simp only [joinWitnessOn, decide_eq_true_eq]
        exact ⟨s, h1.2, hcomp r x e s z hQpos h1.1⟩
      · exact Q.nonneg _
      · exact le_rfl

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

/-- **C21b — Shared-Substrate Challenger Blind-Spot Floor:**
    resolves the conditional-independence idealization of `C21` against `C6`/`C14`: whenever
    `d` challengers are driven through a shared substrate channel `M : Kernel ω (Fin d → Bool)`
    that leaves every challenger silent (`fun _ => false`) with probability `1` on a blind-spot
    event `B : Finset ω`, the all-silent miss probability is uniformly bounded below by
    `∑ w ∈ B, Q.prob w`, invariant to challenger count `d`. -/
theorem shared_substrate_challenger_floor {ω : Type*} [Fintype ω] {d : ℕ}
    (Q : FinDist ω) (M : Kernel ω (Fin d → Bool)) (B : Finset ω)
    (hB : ∀ w ∈ B, M.trans w (fun _ => false) = 1) :
    (∑ w ∈ B, Q.prob w) ≤ (M.push Q).prob (fun _ => false) := by
  calc ∑ w ∈ B, Q.prob w
      = ∑ w ∈ B, Q.prob w * M.trans w (fun _ => false) :=
        Finset.sum_congr rfl fun w hw => by rw [hB w hw, mul_one]
    _ ≤ ∑ w : ω, Q.prob w * M.trans w (fun _ => false) :=
        Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ B)
          (fun w _ _ => mul_nonneg (Q.nonneg w) (M.nonneg w _))
    _ = (M.push Q).prob (fun _ => false) := rfl

/-- Exact error probability of the unilateral-veto rule (not Bayes-optimal risk) across
    `d` independent challengers with valid prior `p₀`, incumbent false-rejection rate
    `α_mono`, monoculture defect-miss rate `p_mono`, per-challenger false-refutation rate
    `α`, and per-challenger defect-detection rate `q`. -/
def noisyVetoRisk (p₀ α_mono p_mono α q : ℝ) (d : ℕ) : ℝ :=
  p₀ * (1 - (1 - α_mono) * (1 - α) ^ d) + (1 - p₀) * p_mono * (1 - q) ^ d

/-- Finite joint model `(valid : Bool, mono_refutes : Bool, chal_refutes : Fin d → Bool)`
    for unilateral or quorum veto under incumbent false-rejection rate `α_mono`,
    monoculture defect-miss rate `p_mono`, per-challenger false-refutation rate `α`, and
    per-challenger detection rate `q`. -/
def noisyVetoDist (d : ℕ) (p₀ α_mono p_mono α q : ℝ)
    (hp₀0 : 0 ≤ p₀) (hp₀1 : p₀ ≤ 1)
    (hαm0 : 0 ≤ α_mono) (hαm1 : α_mono ≤ 1)
    (hm0 : 0 ≤ p_mono) (hm1 : p_mono ≤ 1)
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hq0 : 0 ≤ q) (hq1 : q ≤ 1) :
    FinDist (Bool × Bool × (Fin d → Bool)) where
  prob := fun (valid, mono, chal) =>
    if valid then
      p₀ * (if mono then α_mono else 1 - α_mono) *
        (indepBernoulli d (fun _ => α) (fun _ => hα0) (fun _ => hα1)).prob chal
    else
      (1 - p₀) * (if mono then 1 - p_mono else p_mono) *
        (indepBernoulli d (fun _ => q) (fun _ => hq0) (fun _ => hq1)).prob chal
  nonneg := fun ⟨valid, mono, chal⟩ => by
    cases valid <;> cases mono <;> simp only [↓reduceIte, Bool.false_eq_true] <;>
      refine mul_nonneg (mul_nonneg ?_ ?_) (FinDist.nonneg _ _) <;> linarith
  sum_eq_one := by
    rw [Fintype.sum_prod_type, Fintype.sum_bool]
    simp only [Fintype.sum_prod_type, Fintype.sum_bool, ↓reduceIte, Bool.false_eq_true,
      ← Finset.mul_sum, FinDist.sum_eq_one]
    ring

/-- **C22 — Exact Noisy-Veto Risk Identity:** over `noisyVetoDist`, the exact error
    probability of the unilateral-veto rule (not Bayes-optimal risk),
    `mono ∨ ⋁ j chal_j`, equals `noisyVetoRisk p₀ α_mono p_mono α q d`. -/
theorem noisy_veto_risk_eq (d : ℕ) (p₀ α_mono p_mono α q : ℝ)
    (hp₀0 : 0 ≤ p₀) (hp₀1 : p₀ ≤ 1)
    (hαm0 : 0 ≤ α_mono) (hαm1 : α_mono ≤ 1)
    (hm0 : 0 ≤ p_mono) (hm1 : p_mono ≤ 1)
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hq0 : 0 ≤ q) (hq1 : q ≤ 1) :
    let Q := noisyVetoDist d p₀ α_mono p_mono α q hp₀0 hp₀1 hαm0 hαm1 hm0 hm1 hα0 hα1 hq0 hq1
    (∑ p : Bool × Bool × (Fin d → Bool),
      let veto := p.2.1 || decide (∃ j : Fin d, p.2.2 j = true)
      if (p.1 = true ∧ veto = true) ∨ (p.1 = false ∧ veto = false) then Q.prob p else 0) =
      noisyVetoRisk p₀ α_mono p_mono α q d := by
  dsimp only [noisyVetoDist, noisyVetoRisk]
  rw [Fintype.sum_prod_type, Fintype.sum_bool]
  simp only [Fintype.sum_prod_type, Fintype.sum_bool, Bool.true_or, Bool.false_or,
    Bool.true_eq_false, Bool.false_eq_true, true_and, false_and, or_false, false_or,
    ↓reduceIte, Finset.sum_const_zero, zero_add]
  have h0 :
      (∑ chal : Fin d → Bool,
        p₀ * α_mono *
          (indepBernoulli d (fun _ => α) (fun _ => hα0) (fun _ => hα1)).prob chal) =
        p₀ * α_mono := by
    rw [← Finset.mul_sum, FinDist.sum_eq_one, mul_one]
  have h1 :
      (∑ chal : Fin d → Bool,
        if decide (∃ j : Fin d, chal j = true) = true
        then p₀ * (1 - α_mono) *
          (indepBernoulli d (fun _ => α) (fun _ => hα0) (fun _ => hα1)).prob chal
        else 0) = p₀ * (1 - α_mono) * (1 - (1 - α) ^ d) := by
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
  rw [h0, h1, h2]
  ring

private theorem tendsto_noisyVetoRisk_of_pos (p₀ α_mono p_mono α q : ℝ)
    (hα0 : 0 < α) (hα1 : α ≤ 1) (hq0 : 0 < q) (hq1 : q ≤ 1) :
    Tendsto (noisyVetoRisk p₀ α_mono p_mono α q) atTop (𝓝 p₀) := by
  have hα_lim : Tendsto (fun d : ℕ => (1 - α) ^ d) atTop (𝓝 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one (by linarith) (by linarith)
  have hq_lim : Tendsto (fun d : ℕ => (1 - q) ^ d) atTop (𝓝 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one (by linarith) (by linarith)
  have h1 : Tendsto (fun d : ℕ => p₀ * (1 - (1 - α_mono) * (1 - α) ^ d)) atTop
      (𝓝 (p₀ * (1 - (1 - α_mono) * 0))) :=
    (tendsto_const_nhds.sub (hα_lim.const_mul (1 - α_mono))).const_mul p₀
  have h2 : Tendsto (fun d : ℕ => (1 - p₀) * p_mono * (1 - q) ^ d) atTop
      (𝓝 ((1 - p₀) * p_mono * 0)) :=
    hq_lim.const_mul ((1 - p₀) * p_mono)
  have hsum := h1.add h2
  simpa [noisyVetoRisk] using hsum

/-- **C23 — Sharp `α_mono = 0 ∧ α = 0` Bifurcation Theorem:** open unilateral refutation
    drives error probability to `0` as challengers `d → ∞` *if and only if* both the
    incumbent gate and the challengers are strictly sound (`α_mono = 0 ∧ α = 0`). -/
theorem veto_zero_error_iff_sound (p₀ α_mono p_mono α q : ℝ)
    (hp₀0 : 0 < p₀) (hαm0 : 0 ≤ α_mono) (hαm1 : α_mono ≤ 1)
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1) (hq0 : 0 < q) (hq1 : q ≤ 1) :
    Tendsto (noisyVetoRisk p₀ α_mono p_mono α q) atTop (𝓝 0) ↔ α_mono = 0 ∧ α = 0 := by
  constructor
  · intro h0
    have hα_eq : α = 0 := by
      by_contra hα_ne
      have hα_pos : 0 < α := lt_of_le_of_ne hα0 (Ne.symm hα_ne)
      have hp₀_lim := tendsto_noisyVetoRisk_of_pos p₀ α_mono p_mono α q hα_pos hα1 hq0 hq1
      have heq : (0 : ℝ) = p₀ := tendsto_nhds_unique h0 hp₀_lim
      linarith
    subst hα_eq
    have hq_lim : Tendsto (fun d : ℕ => (1 - q) ^ d) atTop (𝓝 0) :=
      tendsto_pow_atTop_nhds_zero_of_lt_one (by linarith) (by linarith)
    have hlim : Tendsto (noisyVetoRisk p₀ α_mono p_mono 0 q) atTop (𝓝 (p₀ * α_mono)) := by
      have hconst : Tendsto (fun d : ℕ => p₀ * α_mono + (1 - p₀) * p_mono * (1 - q) ^ d)
          atTop (𝓝 (p₀ * α_mono + (1 - p₀) * p_mono * 0)) :=
        tendsto_const_nhds.add (hq_lim.const_mul ((1 - p₀) * p_mono))
      have heq : noisyVetoRisk p₀ α_mono p_mono 0 q =
          fun d : ℕ => p₀ * α_mono + (1 - p₀) * p_mono * (1 - q) ^ d := by
        funext d
        unfold noisyVetoRisk
        ring
      rw [heq]
      simpa using hconst
    have hprod0 : p₀ * α_mono = 0 := tendsto_nhds_unique hlim h0
    have hαm_eq : α_mono = 0 := (mul_eq_zero.mp hprod0).resolve_left hp₀0.ne'
    exact ⟨hαm_eq, rfl⟩
  · rintro ⟨rfl, rfl⟩
    have hq_lim : Tendsto (fun d : ℕ => (1 - q) ^ d) atTop (𝓝 0) :=
      tendsto_pow_atTop_nhds_zero_of_lt_one (by linarith) (by linarith)
    have h2 : Tendsto (fun d : ℕ => (1 - p₀) * p_mono * (1 - q) ^ d) atTop
        (𝓝 ((1 - p₀) * p_mono * 0)) :=
      hq_lim.const_mul ((1 - p₀) * p_mono)
    have heq : noisyVetoRisk p₀ 0 p_mono 0 q = fun d : ℕ => (1 - p₀) * p_mono * (1 - q) ^ d := by
      funext d
      simp [noisyVetoRisk]
    rw [heq]
    simpa using h2

/-- **C24a — Unsound Veto Strictly Positive Floor & Asymptotic Vetocracy Collapse:**
    for any unsound challenger gate (`α > 0`) and incumbent false-rejection rate
    `α_mono ∈ [0, 1]`:
    1. Error probability stays uniformly bounded above `0` for all `d`:
       `0 < min ((1 - p₀) * p_mono + p₀ * α_mono) (p₀ * (α_mono + (1 - α_mono) * α)) ≤ noisyVetoRisk p₀ α_mono p_mono α q d`.
    2. As `d → ∞`, unilateral veto collapses to rejecting every valid claim (`→ p₀`). -/
theorem unsound_veto_floor_and_paralysis (p₀ α_mono p_mono α q : ℝ)
    (hp₀0 : 0 < p₀) (hp₀1 : p₀ < 1) (hαm0 : 0 ≤ α_mono) (hαm1 : α_mono ≤ 1)
    (hm0 : 0 < p_mono) (hα0 : 0 < α) (hα1 : α ≤ 1) (hq0 : 0 < q) (hq1 : q ≤ 1) :
    0 < min ((1 - p₀) * p_mono + p₀ * α_mono) (p₀ * (α_mono + (1 - α_mono) * α)) ∧
    (∀ d : ℕ, min ((1 - p₀) * p_mono + p₀ * α_mono) (p₀ * (α_mono + (1 - α_mono) * α)) ≤
      noisyVetoRisk p₀ α_mono p_mono α q d) ∧
    Tendsto (noisyVetoRisk p₀ α_mono p_mono α q) atTop (𝓝 p₀) := by
  have hpos1 : 0 < (1 - p₀) * p_mono + p₀ * α_mono := by
    nlinarith
  have hpos2 : 0 < p₀ * (α_mono + (1 - α_mono) * α) := by
    have hinner : 0 < α_mono + (1 - α_mono) * α := by nlinarith
    exact mul_pos hp₀0 hinner
  refine ⟨lt_min hpos1 hpos2, ?_,
    tendsto_noisyVetoRisk_of_pos p₀ α_mono p_mono α q hα0 hα1 hq0 hq1⟩
  intro d
  cases d with
  | zero =>
    have h0 : noisyVetoRisk p₀ α_mono p_mono α q 0 = (1 - p₀) * p_mono + p₀ * α_mono := by
      unfold noisyVetoRisk
      ring
    rw [h0]
    exact min_le_left _ _
  | succ n =>
    have hpow : (1 - α) ^ (n + 1) ≤ 1 - α := by
      rw [pow_succ']
      calc (1 - α) * (1 - α) ^ n ≤ (1 - α) * 1 :=
            mul_le_mul_of_nonneg_left (pow_le_one₀ (by linarith) (by linarith)) (by linarith)
        _ = 1 - α := mul_one _
    have hmul_pow : (1 - α_mono) * (1 - α) ^ (n + 1) ≤ (1 - α_mono) * (1 - α) :=
      mul_le_mul_of_nonneg_left hpow (by linarith)
    have hterm1 : p₀ * (α_mono + (1 - α_mono) * α) ≤
        p₀ * (1 - (1 - α_mono) * (1 - α) ^ (n + 1)) :=
      mul_le_mul_of_nonneg_left (by linarith) hp₀0.le
    have hterm2 : 0 ≤ (1 - p₀) * p_mono * (1 - q) ^ (n + 1) :=
      mul_nonneg (mul_nonneg (by linarith) hm0.le) (pow_nonneg (by linarith) _)
    calc min ((1 - p₀) * p_mono + p₀ * α_mono) (p₀ * (α_mono + (1 - α_mono) * α))
        ≤ p₀ * (α_mono + (1 - α_mono) * α) := min_le_right _ _
      _ ≤ noisyVetoRisk p₀ α_mono p_mono α q (n + 1) := by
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

private theorem one_sub_quorumFireProb (k : ℕ) (p : ℝ) (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (d : ℕ) :
    1 - quorumFireProb k p hp0 hp1 d =
      ∑ v : Fin d → Bool,
        if (voteCount v).1 < k
        then (indepBernoulli d (fun _ => p) (fun _ => hp0) (fun _ => hp1)).prob v
        else 0 := by
  have htot := (indepBernoulli d (fun _ => p) (fun _ => hp0) (fun _ => hp1)).sum_eq_one
  have hsplit :
      quorumFireProb k p hp0 hp1 d +
      (∑ v : Fin d → Bool,
        if (voteCount v).1 < k
        then (indepBernoulli d (fun _ => p) (fun _ => hp0) (fun _ => hp1)).prob v
        else 0) =
      ∑ v : Fin d → Bool,
        (indepBernoulli d (fun _ => p) (fun _ => hp0) (fun _ => hp1)).prob v := by
    unfold quorumFireProb
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun v _ => ?_
    by_cases h : k ≤ (voteCount v).1
    · have hlt : ¬ (voteCount v).1 < k := not_lt.mpr h
      simp [h, hlt]
    · have hlt : (voteCount v).1 < k := lt_of_not_ge h
      simp [h, hlt]
  linarith

/-- **C24b (Risk Identity) — Exact Quorum-Veto Error Probability:**
    over `noisyVetoDist`, the exact error probability of the fixed-`k` quorum veto rule
    `mono || decide (k ≤ (voteCount chal).1)` (not Bayes-optimal risk; note `k = 0` is the
    degenerate always-veto case, while `k ≥ 1` is the substantive quorum case) equals
    `p₀ * (α_mono + (1 - α_mono) * quorumFireProb k α d) + (1 - p₀) * p_mono * (1 - quorumFireProb k q d)`. -/
theorem quorum_veto_risk_eq (k d : ℕ) (p₀ α_mono p_mono α q : ℝ)
    (hp₀0 : 0 ≤ p₀) (hp₀1 : p₀ ≤ 1)
    (hαm0 : 0 ≤ α_mono) (hαm1 : α_mono ≤ 1)
    (hm0 : 0 ≤ p_mono) (hm1 : p_mono ≤ 1)
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hq0 : 0 ≤ q) (hq1 : q ≤ 1) :
    let Q := noisyVetoDist d p₀ α_mono p_mono α q hp₀0 hp₀1 hαm0 hαm1 hm0 hm1 hα0 hα1 hq0 hq1
    (∑ p : Bool × Bool × (Fin d → Bool),
      let veto := p.2.1 || decide (k ≤ (voteCount p.2.2).1)
      if (p.1 = true ∧ veto = true) ∨ (p.1 = false ∧ veto = false) then Q.prob p else 0) =
      p₀ * (α_mono + (1 - α_mono) * quorumFireProb k α hα0 hα1 d) +
      (1 - p₀) * p_mono * (1 - quorumFireProb k q hq0 hq1 d) := by
  dsimp only [noisyVetoDist]
  rw [Fintype.sum_prod_type, Fintype.sum_bool]
  simp only [Fintype.sum_prod_type, Fintype.sum_bool, Bool.true_or, Bool.false_or,
    Bool.true_eq_false, Bool.false_eq_true, true_and, false_and, or_false, false_or,
    ↓reduceIte, Finset.sum_const_zero, zero_add]
  have h0 :
      (∑ chal : Fin d → Bool,
        p₀ * α_mono *
          (indepBernoulli d (fun _ => α) (fun _ => hα0) (fun _ => hα1)).prob chal) =
        p₀ * α_mono := by
    rw [← Finset.mul_sum, FinDist.sum_eq_one, mul_one]
  have h1 :
      (∑ chal : Fin d → Bool,
        if decide (k ≤ (voteCount chal).1) = true
        then p₀ * (1 - α_mono) *
          (indepBernoulli d (fun _ => α) (fun _ => hα0) (fun _ => hα1)).prob chal
        else 0) = p₀ * (1 - α_mono) * quorumFireProb k α hα0 hα1 d := by
    unfold quorumFireProb
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun chal _ => ?_
    by_cases h : k ≤ (voteCount chal).1 <;> simp [h]
  have h2 :
      (∑ chal : Fin d → Bool,
        if decide (k ≤ (voteCount chal).1) = false
        then (1 - p₀) * p_mono *
          (indepBernoulli d (fun _ => q) (fun _ => hq0) (fun _ => hq1)).prob chal
        else 0) = (1 - p₀) * p_mono * (1 - quorumFireProb k q hq0 hq1 d) := by
    rw [one_sub_quorumFireProb k q hq0 hq1 d, Finset.mul_sum]
    refine Finset.sum_congr rfl fun chal _ => ?_
    by_cases h : k ≤ (voteCount chal).1
    · have hlt : ¬ (voteCount chal).1 < k := not_lt.mpr h
      simp [h, hlt]
    · have hlt : (voteCount chal).1 < k := lt_of_not_ge h
      simp [h, hlt]
  rw [h0, h1, h2]
  ring

/-- **C24b — Fixed-Quorum `k`-of-`d` Unsound Veto Still Collapses (`→ p₀`):**
    raising the veto quorum from `1` to any fixed `k : ℕ` (`k = 0` is the degenerate
    always-veto case; `k ≥ 1` is the substantive quorum case) does *not* rescue an unsound
    challenger gate (`α > 0`) as open challengers `d → ∞`: `P(Bin(d, α) ≥ k) → 1` and
    `P(Bin(d, q) < k) → 0`, so the error probability of the fixed-`k` veto rule still
    converges to `p₀` for every incumbent false-rejection rate `α_mono ∈ [0, 1]`. -/
theorem fixed_quorum_unsound_veto_paralysis (k : ℕ) (p₀ α_mono p_mono α q : ℝ)
    (hαm0 : 0 ≤ α_mono) (hαm1 : α_mono ≤ 1)
    (hα0 : 0 < α) (hα1 : α ≤ 1) (hq0 : 0 < q) (hq1 : q ≤ 1) :
    Tendsto (fun d => p₀ * (α_mono + (1 - α_mono) * quorumFireProb k α hα0.le hα1 d) +
        (1 - p₀) * p_mono * (1 - quorumFireProb k q hq0.le hq1 d)) atTop (𝓝 p₀) := by
  have _ := hαm0
  have _ := hαm1
  have hα := tendsto_quorumFireProb_one k α hα0 hα1
  have hq := tendsto_quorumFireProb_one k q hq0 hq1
  have h1 : Tendsto (fun d => p₀ * (α_mono + (1 - α_mono) * quorumFireProb k α hα0.le hα1 d))
      atTop (𝓝 (p₀ * (α_mono + (1 - α_mono) * 1))) :=
    (tendsto_const_nhds.add (hα.const_mul (1 - α_mono))).const_mul p₀
  have h2 : Tendsto (fun d => (1 - p₀) * p_mono * (1 - quorumFireProb k q hq0.le hq1 d)) atTop
      (𝓝 ((1 - p₀) * p_mono * (1 - 1))) :=
    (tendsto_const_nhds.sub hq).const_mul ((1 - p₀) * p_mono)
  simpa using h1.add h2

private theorem indepBernoulli_voteCount_var (d : ℕ) (p : ℝ) (hp0 : 0 ≤ p) (hp1 : p ≤ 1) :
    let P := indepBernoulli d (fun _ => p) (fun _ => hp0) (fun _ => hp1)
    (∑ v : Fin d → Bool, P.prob v * (((voteCount v).1 : ℝ) - (d : ℝ) * p) ^ 2) =
      (d : ℝ) * (p * (1 - p)) := by
  dsimp only
  let P := indepBernoulli d (fun _ => p) (fun _ => hp0) (fun _ => hp1)
  let w : Bool → ℝ := fun b => if b then p else 1 - p
  let cx : Bool → ℝ := fun b => (if b = true then (1 : ℝ) else 0) - p
  have hw_sum : ∑ b : Bool, w b = 1 := by
    rw [Fintype.sum_bool]; simp only [w, ↓reduceIte, Bool.false_eq_true]; ring
  have hw_mean : ∑ b : Bool, w b * cx b = 0 := by
    rw [Fintype.sum_bool]; simp only [w, cx, ↓reduceIte, Bool.false_eq_true]; ring
  have hw_var : ∑ b : Bool, w b * (cx b * cx b) = p * (1 - p) := by
    rw [Fintype.sum_bool]; simp only [w, cx, ↓reduceIte, Bool.false_eq_true]; ring
  have hdiff : ∀ v : Fin d → Bool,
      ((voteCount v).1 : ℝ) - (d : ℝ) * p = ∑ j : Fin d, cx (v j) := by
    intro v
    have hvc : ((voteCount v).1 : ℝ) = ∑ j : Fin d, if v j = true then (1 : ℝ) else 0 := by
      rw [Finset.sum_boole]
      rfl
    have hdp : (d : ℝ) * p = ∑ _j : Fin d, p := by
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [hvc, hdp, ← Finset.sum_sub_distrib]
  have hdiag : ∀ i : Fin d,
      (∑ v : Fin d → Bool, P.prob v * (cx (v i) * cx (v i))) = p * (1 - p) := by
    intro i
    let F : Fin d → Bool → ℝ := fun k b => if k = i then w b * (cx b * cx b) else w b
    have hterm : ∀ v : Fin d → Bool,
        P.prob v * (cx (v i) * cx (v i)) = ∏ k : Fin d, F k (v k) := by
      intro v
      change (∏ k : Fin d, w (v k)) * (cx (v i) * cx (v i)) = ∏ k : Fin d, F k (v k)
      rw [← Finset.mul_prod_erase Finset.univ (fun k => F k (v k)) (Finset.mem_univ i),
          ← Finset.mul_prod_erase Finset.univ (fun k => w (v k)) (Finset.mem_univ i)]
      have hrest : ∏ k ∈ Finset.univ.erase i, F k (v k) =
          ∏ k ∈ Finset.univ.erase i, w (v k) :=
        Finset.prod_congr rfl fun k hk => by simp [F, (Finset.mem_erase.mp hk).1]
      rw [hrest]
      simp only [F, ↓reduceIte]
      ring
    simp_rw [hterm]
    rw [← Fintype.prod_sum F, ← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ i)]
    have hrest : ∏ k ∈ Finset.univ.erase i, (∑ b : Bool, F k b) = 1 :=
      Finset.prod_eq_one fun k hk => by
        simp only [F, (Finset.mem_erase.mp hk).1, ↓reduceIte]
        exact hw_sum
    rw [hrest, mul_one]
    simp only [F, ↓reduceIte]
    exact hw_var
  have hoff : ∀ i j : Fin d, i ≠ j →
      (∑ v : Fin d → Bool, P.prob v * (cx (v i) * cx (v j))) = 0 := by
    intro i j hij
    let G : Fin d → Bool → ℝ :=
      fun k b => if k = i then w b * cx b else if k = j then w b * cx b else w b
    have hterm : ∀ v : Fin d → Bool,
        P.prob v * (cx (v i) * cx (v j)) = ∏ k : Fin d, G k (v k) := by
      intro v
      change (∏ k : Fin d, w (v k)) * (cx (v i) * cx (v j)) = ∏ k : Fin d, G k (v k)
      have hj_mem : j ∈ Finset.univ.erase i := Finset.mem_erase.mpr ⟨hij.symm, Finset.mem_univ j⟩
      rw [← Finset.mul_prod_erase Finset.univ (fun k => G k (v k)) (Finset.mem_univ i),
          ← Finset.mul_prod_erase (Finset.univ.erase i) (fun k => G k (v k)) hj_mem,
          ← Finset.mul_prod_erase Finset.univ (fun k => w (v k)) (Finset.mem_univ i),
          ← Finset.mul_prod_erase (Finset.univ.erase i) (fun k => w (v k)) hj_mem]
      have hrest : ∏ k ∈ (Finset.univ.erase i).erase j, G k (v k) =
          ∏ k ∈ (Finset.univ.erase i).erase j, w (v k) :=
        Finset.prod_congr rfl fun k hk => by
          have hkj : k ≠ j := (Finset.mem_erase.mp hk).1
          have hki : k ≠ i := (Finset.mem_erase.mp (Finset.mem_erase.mp hk).2).1
          simp [G, hki, hkj]
      rw [hrest]
      simp only [G, ↓reduceIte, hij.symm]
      ring
    simp_rw [hterm]
    rw [← Fintype.prod_sum G]
    exact Finset.prod_eq_zero (Finset.mem_univ i) (by simp only [G, ↓reduceIte]; exact hw_mean)
  calc ∑ v : Fin d → Bool, P.prob v * (((voteCount v).1 : ℝ) - (d : ℝ) * p) ^ 2
      = ∑ v : Fin d → Bool, ∑ i : Fin d, ∑ j : Fin d, P.prob v * (cx (v i) * cx (v j)) := by
        refine Finset.sum_congr rfl fun v _ => ?_
        rw [hdiff v, sq, Finset.sum_mul_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.mul_sum]
    _ = ∑ i : Fin d, ∑ j : Fin d, ∑ v : Fin d → Bool, P.prob v * (cx (v i) * cx (v j)) := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun i _ => Finset.sum_comm
    _ = ∑ i : Fin d, (p * (1 - p)) := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.sum_eq_single i (fun j _ hji => hoff i j hji.symm)
          (fun h => absurd (Finset.mem_univ i) h)]
        exact hdiag i
    _ = (d : ℝ) * (p * (1 - p)) := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]

private theorem indepBernoulli_chebyshev (d : ℕ) (hd : 0 < d) (p δ : ℝ)
    (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (hδ : 0 < δ) :
    let P := indepBernoulli d (fun _ => p) (fun _ => hp0) (fun _ => hp1)
    (∑ v : Fin d → Bool,
      if δ * (d : ℝ) ≤ |((voteCount v).1 : ℝ) - (d : ℝ) * p| then P.prob v else 0) ≤
      (p * (1 - p)) / (δ ^ 2 * (d : ℝ)) := by
  dsimp only
  let P := indepBernoulli d (fun _ => p) (fun _ => hp0) (fun _ => hp1)
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  have hδd_pos : 0 < δ * (d : ℝ) := mul_pos hδ hd_pos
  have hmul :
      (δ * (d : ℝ)) ^ 2 *
        (∑ v : Fin d → Bool,
          if δ * (d : ℝ) ≤ |((voteCount v).1 : ℝ) - (d : ℝ) * p| then P.prob v else 0) ≤
        (d : ℝ) * (p * (1 - p)) := by
    rw [← indepBernoulli_voteCount_var d p hp0 hp1, Finset.mul_sum]
    refine Finset.sum_le_sum fun v _ => ?_
    split_ifs with h
    · have hsq : (δ * (d : ℝ)) ^ 2 ≤ (((voteCount v).1 : ℝ) - (d : ℝ) * p) ^ 2 := by
        rw [← sq_abs (((voteCount v).1 : ℝ) - (d : ℝ) * p)]
        exact pow_le_pow_left₀ hδd_pos.le h 2
      rw [mul_comm]
      exact mul_le_mul_of_nonneg_left hsq (P.nonneg v)
    · rw [mul_zero]
      exact mul_nonneg (P.nonneg v) (sq_nonneg _)
  have hden_pos : 0 < δ ^ 2 * (d : ℝ) := mul_pos (sq_pos_of_pos hδ) hd_pos
  rw [le_div_iff₀ hden_pos]
  have hkey :
      (∑ v : Fin d → Bool,
        if δ * (d : ℝ) ≤ |((voteCount v).1 : ℝ) - (d : ℝ) * p| then P.prob v else 0) *
      (δ ^ 2 * (d : ℝ)) * (d : ℝ) ≤ (p * (1 - p)) * (d : ℝ) := by
    calc (∑ v : Fin d → Bool,
            if δ * (d : ℝ) ≤ |((voteCount v).1 : ℝ) - (d : ℝ) * p| then P.prob v else 0) *
          (δ ^ 2 * (d : ℝ)) * (d : ℝ)
        = (δ * (d : ℝ)) ^ 2 *
            (∑ v : Fin d → Bool,
              if δ * (d : ℝ) ≤ |((voteCount v).1 : ℝ) - (d : ℝ) * p| then P.prob v else 0) := by
          ring
      _ ≤ (d : ℝ) * (p * (1 - p)) := hmul
      _ = (p * (1 - p)) * (d : ℝ) := by ring
  exact le_of_mul_le_mul_right hkey hd_pos

/-- **C24c — Scope-Honesty Witness: Proportional Quorum Escapes Paralysis Under Honest I.I.D. Noise:**
    when the incumbent is sound (`α_mono = 0`) and challengers are *honest i.i.d.* with
    known rates `0 ≤ α < c < q ≤ 1`, the proportional quorum `k_d = ⌈c · d⌉₊` drives error
    to `0` as `d → ∞` (by Chebyshev's inequality). Thus `C23`–`C24b` characterize unilateral
    and fixed-`k` veto rules; what forces `α = 0` against arbitrary open challengers is
    adversarial/Sybil injection (`sybil_injection_trips_count_quorum`) or unknown `α`. -/
theorem proportional_quorum_risk_tendsto_zero (p₀ p_mono α q c : ℝ)
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1) (hq0 : 0 ≤ q) (hq1 : q ≤ 1)
    (hαc : α < c) (hcq : c < q) :
    Tendsto (fun d : ℕ =>
        p₀ * quorumFireProb ⌈c * (d : ℝ)⌉₊ α hα0 hα1 d +
        (1 - p₀) * p_mono * (1 - quorumFireProb ⌈c * (d : ℝ)⌉₊ q hq0 hq1 d))
      atTop (𝓝 0) := by
  have hinv_lim : Tendsto (fun d : ℕ => (d : ℝ)⁻¹) atTop (𝓝 0) :=
    tendsto_inv_atTop_zero.comp tendsto_natCast_atTop_atTop
  have hα_lim : Tendsto (fun d : ℕ => quorumFireProb ⌈c * (d : ℝ)⌉₊ α hα0 hα1 d) atTop (𝓝 0) := by
    let δ : ℝ := c - α
    have hδ : 0 < δ := by simp only [δ]; linarith
    have hupper_lim : Tendsto (fun d : ℕ => (α * (1 - α)) / (δ ^ 2 * (d : ℝ))) atTop (𝓝 0) := by
      have hrew : (fun d : ℕ => (α * (1 - α)) / (δ ^ 2 * (d : ℝ))) =
          fun d : ℕ => ((α * (1 - α)) / δ ^ 2) * (d : ℝ)⁻¹ := by
        funext d
        rw [div_mul_eq_div_div, div_eq_mul_inv]
      rw [hrew]
      simpa using hinv_lim.const_mul ((α * (1 - α)) / δ ^ 2)
    refine squeeze_zero' ?_ ?_ hupper_lim
    · refine Eventually.of_forall fun d => Finset.sum_nonneg fun v _ => ?_
      split_ifs
      · exact FinDist.nonneg _ _
      · exact le_rfl
    · refine Filter.eventually_atTop.mpr ⟨1, fun d hd => ?_⟩
      refine le_trans ?_ (indepBernoulli_chebyshev d hd α δ hα0 hα1 hδ)
      refine Finset.sum_le_sum fun v _ => ?_
      split_ifs with h1 h2
      · exact le_rfl
      · exfalso
        apply h2
        have hceil : c * (d : ℝ) ≤ (⌈c * (d : ℝ)⌉₊ : ℝ) := Nat.le_ceil _
        have hcast : (⌈c * (d : ℝ)⌉₊ : ℝ) ≤ ((voteCount v).1 : ℝ) := Nat.cast_le.mpr h1
        have hdiff : δ * (d : ℝ) ≤ ((voteCount v).1 : ℝ) - (d : ℝ) * α := by
          simp only [δ]
          linarith
        exact le_trans hdiff (le_abs_self _)
      · exact FinDist.nonneg _ _
      · exact le_rfl
  have hq_lim :
      Tendsto (fun d : ℕ => 1 - quorumFireProb ⌈c * (d : ℝ)⌉₊ q hq0 hq1 d) atTop (𝓝 0) := by
    let δ : ℝ := (q - c) / 2
    have hδ : 0 < δ := by simp only [δ]; linarith
    have hc0 : 0 ≤ c := by linarith
    have hupper_lim : Tendsto (fun d : ℕ => (q * (1 - q)) / (δ ^ 2 * (d : ℝ))) atTop (𝓝 0) := by
      have hrew : (fun d : ℕ => (q * (1 - q)) / (δ ^ 2 * (d : ℝ))) =
          fun d : ℕ => ((q * (1 - q)) / δ ^ 2) * (d : ℝ)⁻¹ := by
        funext d
        rw [div_mul_eq_div_div, div_eq_mul_inv]
      rw [hrew]
      simpa using hinv_lim.const_mul ((q * (1 - q)) / δ ^ 2)
    refine squeeze_zero' ?_ ?_ hupper_lim
    · refine Eventually.of_forall fun d => ?_
      rw [one_sub_quorumFireProb]
      refine Finset.sum_nonneg fun v _ => ?_
      split_ifs
      · exact FinDist.nonneg _ _
      · exact le_rfl
    · refine Filter.eventually_atTop.mpr ⟨max 1 ⌈δ⁻¹⌉₊, fun d hd => ?_⟩
      have hd1 : 1 ≤ d := le_trans (le_max_left _ _) hd
      have hd_inv : δ⁻¹ ≤ (d : ℝ) :=
        le_trans (Nat.le_ceil δ⁻¹) (Nat.cast_le.mpr (le_trans (le_max_right _ _) hd))
      have h1_le : (1 : ℝ) ≤ δ * (d : ℝ) := by
        calc (1 : ℝ) = δ * δ⁻¹ := (mul_inv_cancel₀ hδ.ne').symm
          _ ≤ δ * (d : ℝ) := mul_le_mul_of_nonneg_left hd_inv hδ.le
      rw [one_sub_quorumFireProb]
      refine le_trans ?_ (indepBernoulli_chebyshev d hd1 q δ hq0 hq1 hδ)
      refine Finset.sum_le_sum fun v _ => ?_
      split_ifs with h1 h2
      · exact le_rfl
      · exfalso
        apply h2
        have hlt_cast : ((voteCount v).1 : ℝ) < (⌈c * (d : ℝ)⌉₊ : ℝ) := Nat.cast_lt.mpr h1
        have hceil_lt : (⌈c * (d : ℝ)⌉₊ : ℝ) < c * (d : ℝ) + 1 :=
          Nat.ceil_lt_add_one (mul_nonneg hc0 (Nat.cast_nonneg d))
        have hneg : δ * (d : ℝ) ≤ -(((voteCount v).1 : ℝ) - (d : ℝ) * q) := by
          have hqc : q - c = 2 * δ := by simp only [δ]; ring
          nlinarith
        exact le_trans hneg (neg_le_abs _)
      · exact FinDist.nonneg _ _
      · exact le_rfl
  have h1 : Tendsto (fun d : ℕ => p₀ * quorumFireProb ⌈c * (d : ℝ)⌉₊ α hα0 hα1 d)
      atTop (𝓝 (p₀ * 0)) := hα_lim.const_mul p₀
  have h2 : Tendsto (fun d : ℕ =>
      (1 - p₀) * p_mono * (1 - quorumFireProb ⌈c * (d : ℝ)⌉₊ q hq0 hq1 d))
      atTop (𝓝 ((1 - p₀) * p_mono * 0)) := hq_lim.const_mul ((1 - p₀) * p_mono)
  simpa using h1.add h2

/-- **C25 — Exact Improvement Threshold & Least Finite Optimal Challenger Horizon:**
    for incumbent false-rejection rate `α_mono ∈ [0, 1)`:
    1. Adding a first challenger reduces error probability iff
       `p₀ · (1 - α_mono) · α < (1 - p₀) · p_mono · q`.
    2. Whenever `0 < α < q ≤ 1` and `p₀ · (1 - α_mono) · α < (1 - p₀) · p_mono · q`, there
       exists a finite optimal horizon `D ≥ 1` (the least global minimizer) such that error
       probability strictly decreases up to `D`, attains its global minimum at `D`, and is
       non-decreasing for all `d ≥ D`. -/
theorem unsound_veto_threshold_and_turning_point (p₀ α_mono p_mono α q : ℝ)
    (hp₀0 : 0 < p₀) (hαm0 : 0 ≤ α_mono) (hαm1 : α_mono < 1)
    (hα0 : 0 < α) (hαq : α < q) (hq1 : q ≤ 1) :
    (noisyVetoRisk p₀ α_mono p_mono α q 1 < noisyVetoRisk p₀ α_mono p_mono α q 0 ↔
        p₀ * (1 - α_mono) * α < (1 - p₀) * p_mono * q) ∧
    (p₀ * (1 - α_mono) * α < (1 - p₀) * p_mono * q →
      ∃ D : ℕ, 1 ≤ D ∧
        (∀ d < D, noisyVetoRisk p₀ α_mono p_mono α q (d + 1) <
            noisyVetoRisk p₀ α_mono p_mono α q d) ∧
        (∀ d ≥ D, noisyVetoRisk p₀ α_mono p_mono α q d ≤
            noisyVetoRisk p₀ α_mono p_mono α q (d + 1)) ∧
        (∀ d : ℕ, noisyVetoRisk p₀ α_mono p_mono α q D ≤
            noisyVetoRisk p₀ α_mono p_mono α q d)) := by
  have _ := hαm0
  let R : ℕ → ℝ := noisyVetoRisk p₀ α_mono p_mono α q
  let A : ℝ := p₀ * (1 - α_mono) * α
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
  have hApos : 0 < A := mul_pos (mul_pos hp₀0 (by linarith)) hα0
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

/-- **C26a — Route-Then-Verify Budget Ceiling (`pGuess` & `|E|` Upper-Bound Multiplier):**
    for any hidden witness index `S : ι`, triage clue `E`, and `r`-budget router
    `A : E → Finset ι` (`∀ e, (A e).card ≤ r`):
    1. Detection probability obeys `P(S ∈ A E) ≤ min 1 (r · P_guess(S | E))`.
    2. Whenever `∀ s, P_S(s) ≤ M`, `P(S ∈ A E) ≤ min 1 (r · |E| · M)`, where `|E| = 2^{log₂ |E|}`
       is an upper-bound multiplier on the sound-verifier budget.
    By convexity over mixtures of deterministic `r`-budget routers, both ceilings extend
    directly to randomized `r`-budget routers; and by `C20`, pairing any such noisy router
    with an `α = 0` sound gate keeps false rejections identically `0`. -/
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
    direct counting proof that an unrouted `r`-slot verifier facing `1` valid witness
    among `K ≥ 1` uniform submissions detects it with probability at most `r / K`. -/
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

private def bucketP_SE (m b : ℕ) [NeZero m] [NeZero b] : FinDist ((Fin m × Fin b) × Fin m) :=
  (FinDist.uniformOn (Finset.univ : Finset (Fin m × Fin b)) Finset.univ_nonempty).map
    (fun p => (p, p.1))

private def bucketRouter (m b r : ℕ) : Fin m → Finset (Fin m × Fin b) :=
  fun e => (Finset.univ.filter fun j : Fin b => j.1 < min r b).image (fun j => (e, j))

private theorem bucketRouter_card (m b r : ℕ) (e : Fin m) :
    (bucketRouter m b r e).card = min r b := by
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
  simp only [bucketRouter]
  rw [Finset.card_image_of_injective _ (fun _ _ h => (Prod.mk.inj h).2), hcard_filter]

private theorem bucketP_SE_prob (m b : ℕ) [NeZero m] [NeZero b]
    (s : Fin m × Fin b) (e : Fin m) :
    (bucketP_SE m b).prob (s, e) = if s.1 = e then ((m : ℝ) * (b : ℝ))⁻¹ else 0 := by
  classical
  simp only [bucketP_SE, FinDist.map, FinDist.uniformOn, Finset.mem_univ, ↓reduceIte,
    Finset.card_univ, Fintype.card_prod, Fintype.card_fin, Nat.cast_mul, Prod.mk.injEq]
  trans ∑ p : Fin m × Fin b, if p = s then (if p.1 = e then ((m : ℝ) * (b : ℝ))⁻¹ else 0) else 0
  · refine Finset.sum_congr rfl fun p _ => ?_
    by_cases h1 : p = s <;> by_cases h2 : p.1 = e <;> simp [h1, h2]
  · simp

private theorem bucketP_SE_pGuess (m b : ℕ) (hm : 0 < m) (hb : 0 < b) :
    letI : NeZero m := ⟨hm.ne'⟩
    letI : NeZero b := ⟨hb.ne'⟩
    pGuess (bucketP_SE m b) = 1 / (b : ℝ) := by
  letI : NeZero m := ⟨hm.ne'⟩
  letI : NeZero b := ⟨hb.ne'⟩
  unfold pGuess
  have hsup : ∀ e : Fin m,
      Finset.univ.sup' Finset.univ_nonempty (fun s : Fin m × Fin b => (bucketP_SE m b).prob (s, e)) =
        ((m : ℝ) * (b : ℝ))⁻¹ := by
    intro e
    apply le_antisymm
    · refine Finset.sup'_le _ _ fun s _ => ?_
      rw [bucketP_SE_prob]
      split_ifs
      · exact le_rfl
      · exact inv_nonneg.mpr (mul_nonneg (Nat.cast_nonneg m) (Nat.cast_nonneg b))
    · have hle := Finset.le_sup'
        (f := fun s : Fin m × Fin b => (bucketP_SE m b).prob (s, e))
        (Finset.mem_univ (e, ⟨0, hb⟩))
      simpa [bucketP_SE_prob] using hle
  simp_rw [hsup, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
  have hb_ne : (b : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hb.ne'
  field_simp [hm_ne, hb_ne]

private theorem bucketRouter_hit_prob (m b r : ℕ) (hm : 0 < m) (hb : 0 < b) :
    letI : NeZero m := ⟨hm.ne'⟩
    letI : NeZero b := ⟨hb.ne'⟩
    (∑ p : (Fin m × Fin b) × Fin m,
      if p.1 ∈ bucketRouter m b r p.2 then (bucketP_SE m b).prob p else 0) =
      min 1 ((r : ℝ) / (b : ℝ)) := by
  letI : NeZero m := ⟨hm.ne'⟩
  letI : NeZero b := ⟨hb.ne'⟩
  rw [Fintype.sum_prod_type, Finset.sum_comm]
  have hinner : ∀ e : Fin m,
      (∑ s : Fin m × Fin b,
        if s ∈ bucketRouter m b r e then (bucketP_SE m b).prob (s, e) else 0) =
        ((min r b : ℕ) : ℝ) * ((m : ℝ) * (b : ℝ))⁻¹ := by
    intro e
    simp_rw [bucketP_SE_prob]
    rw [Finset.sum_ite_mem, Finset.univ_inter]
    have hcongr : ∀ s ∈ bucketRouter m b r e,
        (if s.1 = e then ((m : ℝ) * (b : ℝ))⁻¹ else 0) = ((m : ℝ) * (b : ℝ))⁻¹ := by
      intro s hs
      rcases Finset.mem_image.mp hs with ⟨j, _, rfl⟩
      simp
    rw [Finset.sum_congr rfl hcongr, Finset.sum_const, nsmul_eq_mul, bucketRouter_card]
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

/-- **C26c — Bucket-Triage Tightness & Dominance Witness:**
    over `K = m · b` (`m, b ≥ 1`) submissions with uniform hidden witness `S` and noiseless
    bucket clue `E = S.1 : Fin m`, `P_guess(S | E) = 1 / b` and an `E`-routed `r`-budget
    router achieves exact detection probability `min 1 (r / b)` — saturating the `C26a`
    upper bound `min 1 (r · P_guess)` with an `m×` multiplicative gain over unrouted
    `r / (m · b)` flooding (while `C20` preserves `α = 0` false rejections). -/
theorem bucket_triage_dominance_witness (m b r : ℕ) (hm : 0 < m) (hb : 0 < b) :
    letI : NeZero m := ⟨hm.ne'⟩
    letI : NeZero b := ⟨hb.ne'⟩
    let P_SE : FinDist ((Fin m × Fin b) × Fin m) :=
      (FinDist.uniformOn (Finset.univ : Finset (Fin m × Fin b)) Finset.univ_nonempty).map
        (fun p => (p, p.1))
    ∃ A : Fin m → Finset (Fin m × Fin b),
      (∀ e : Fin m, (A e).card ≤ r) ∧
      pGuess P_SE = 1 / (b : ℝ) ∧
      (∑ p : (Fin m × Fin b) × Fin m, if p.1 ∈ A p.2 then P_SE.prob p else 0) =
        min 1 ((r : ℝ) / (b : ℝ)) := by
  letI : NeZero m := ⟨hm.ne'⟩
  letI : NeZero b := ⟨hb.ne'⟩
  exact ⟨bucketRouter m b r,
    fun e => (bucketRouter_card m b r e).le.trans (min_le_left r b),
    bucketP_SE_pGuess m b hm hb,
    bucketRouter_hit_prob m b r hm hb⟩

private theorem sum_ite_map {α β : Type*} [Fintype α] [Fintype β]
    (D : FinDist α) (f : α → β) (q : β → Prop) [DecidablePred q] :
    (∑ b : β, if q b then (D.map f).prob b else 0) =
      ∑ a : α, if q (f a) then D.prob a else 0 := by
  classical
  simp only [FinDist.map]
  trans ∑ b : β, ∑ a : α, if q b then (if f a = b then D.prob a else 0) else 0
  · refine Finset.sum_congr rfl fun b _ => ?_
    split_ifs <;> simp
  · rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun a _ => ?_
    trans ∑ b : β, if f a = b then (if q b then D.prob a else 0) else 0
    · refine Finset.sum_congr rfl fun b _ => ?_
      by_cases h1 : q b <;> by_cases h2 : f a = b <;> simp [h1, h2]
    · simp

private theorem map_fst_eq {α β γ : Type*} [Fintype α] [Fintype β] [Fintype γ]
    (D : FinDist α) (f : α → β × γ) :
    (D.map f).fst = D.map (fun a => (f a).1) := by
  classical
  ext b
  simp only [FinDist.fst, FinDist.map]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun a _ => ?_
  trans ∑ c : γ, if (f a).1 = b then (if (f a).2 = c then D.prob a else 0) else 0
  · refine Finset.sum_congr rfl fun c _ => ?_
    by_cases h1 : (f a).1 = b <;> by_cases h2 : (f a).2 = c <;>
      simp [Prod.ext_iff, h1, h2]
  · by_cases h1 : (f a).1 = b <;> simp [h1]

/-- **C26d — Coupled Routed Sound-Witness Dominance Witness:**
    instantiates `C20b` on balanced valid/defective records `R = Bool` (`1/2` valid, `1/2`
    defective), `X = Unit`, `W = Bool`, `φ r _ = r`, `V r w = (!r) && w`, `ι = Fin m × Fin b`,
    and noiseless bucket clue `E = Fin m`, placing a witness `true` at uniform hidden slot
    `s : Fin m × Fin b` with `e = s.1` (and `false` at all other slots). Proves simultaneously
    on ONE coupled `(P, Q, φ, V, A)` that:
    1. `IsSoundRefuter P φ V` with `Q.fst = P` and balanced `1/2`-mass valid/defective records,
    2. `∀ e, (A e).card ≤ r`,
    3. `pGuess (Q.map (fun p => (p.2.2.1, p.2.1))) = 1 / b`,
    4. false-rejection mass on the `1/2`-mass valid records equals `0`, AND
    5. defective detection mass via `joinWitnessOn V (A e) r_rec z` equals
       `(1 / 2) * min 1 (r / b)` (exact conditional detection probability `min 1 (r / b)`
       on defective records, strictly ruling out vacuous `V ≡ false` whenever `r ≥ 1`). -/
theorem routed_bucket_sound_witness_dominance (m b r : ℕ) (hm : 0 < m) (hb : 0 < b) :
    letI : NeZero m := ⟨hm.ne'⟩
    letI : NeZero b := ⟨hb.ne'⟩
    ∃ (P : FinDist (Bool × Unit))
      (Q : FinDist ((Bool × Unit) × Fin m × (Fin m × Fin b) × ((Fin m × Fin b) → Bool)))
      (φ : Bool → Unit → Bool)
      (V : Bool → Bool → Bool)
      (A : Fin m → Finset (Fin m × Fin b)),
      Q.fst = P ∧
      P.prob (true, ()) = 1 / 2 ∧
      P.prob (false, ()) = 1 / 2 ∧
      (∀ r_rec x, φ r_rec x = r_rec) ∧
      IsSoundRefuter P φ V ∧
      (∀ e : Fin m, (A e).card ≤ r) ∧
      pGuess (Q.map (fun p => (p.2.2.1, p.2.1))) = 1 / (b : ℝ) ∧
      (∑ p : (Bool × Unit) × Fin m × (Fin m × Fin b) × ((Fin m × Fin b) → Bool),
        if φ p.1.1 p.1.2 = true ∧ joinWitnessOn V (A p.2.1) p.1.1 p.2.2.2 = true
        then Q.prob p else 0) = 0 ∧
      (∑ p : (Bool × Unit) × Fin m × (Fin m × Fin b) × ((Fin m × Fin b) → Bool),
        if φ p.1.1 p.1.2 = false ∧ joinWitnessOn V (A p.2.1) p.1.1 p.2.2.2 = true
        then Q.prob p else 0) = (1 / 2 : ℝ) * min 1 ((r : ℝ) / (b : ℝ)) := by
  letI : NeZero m := ⟨hm.ne'⟩
  letI : NeZero b := ⟨hb.ne'⟩
  let P : FinDist (Bool × Unit) :=
    { prob := fun _ => (1 / 2 : ℝ)
      nonneg := fun _ => by norm_num
      sum_eq_one := by
        rw [Fintype.sum_prod_type]
        simp }
  let U_r : FinDist Bool :=
    { prob := fun _ => (1 / 2 : ℝ)
      nonneg := fun _ => by norm_num
      sum_eq_one := by simp }
  let U_s : FinDist (Fin m × Fin b) := FinDist.uniformOn Finset.univ Finset.univ_nonempty
  let f : Bool × (Fin m × Fin b) →
      (Bool × Unit) × Fin m × (Fin m × Fin b) × ((Fin m × Fin b) → Bool) :=
    fun (r_rec, s) => ((r_rec, ()), s.1, s, fun i => decide (i = s))
  let Q := (U_r.prod U_s).map f
  let φ : Bool → Unit → Bool := fun r_rec _ => r_rec
  let V : Bool → Bool → Bool := fun r_rec w => (!r_rec) && w
  let A : Fin m → Finset (Fin m × Fin b) := bucketRouter m b r
  have hmarg : Q.fst = P := by
    classical
    rw [show Q.fst = (U_r.prod U_s).map (fun a => (f a).1) from map_fst_eq (U_r.prod U_s) f]
    ext ⟨r_rec, u⟩
    cases u
    simp only [FinDist.map, FinDist.prod, f, P, U_r, Prod.mk.injEq, and_true]
    rw [Fintype.sum_prod_type]
    have hinner : ∀ r' : Bool,
        (∑ s : Fin m × Fin b, if r' = r_rec then (1 / 2 : ℝ) * U_s.prob s else 0) =
          if r' = r_rec then (1 / 2 : ℝ) else 0 := by
      intro r'
      by_cases hr' : r' = r_rec
      · simp [hr', ← Finset.mul_sum, U_s.sum_eq_one]
      · simp [hr']
    simp_rw [hinner]
    simp
  have hV : IsSoundRefuter P φ V := by
    intro r_rec w hw x _
    simp only [V, Bool.and_eq_true, Bool.not_eq_true'] at hw
    exact hw.1
  have hcomp : ∀ r_rec x e s z, 0 < Q.prob ((r_rec, x), e, s, z) → φ r_rec x = false →
      V r_rec (z s) = true := by
    classical
    intro r_rec x e s z hpos hφ
    have hrec : r_rec = false := hφ
    have hex : ∃ a : Bool × (Fin m × Fin b), f a = ((r_rec, x), e, s, z) := by
      by_contra hno
      have h0 : Q.prob ((r_rec, x), e, s, z) = 0 := by
        simp only [Q, FinDist.map]
        exact Finset.sum_eq_zero fun a _ => if_neg (fun ha => hno ⟨a, ha⟩)
      linarith
    rcases hex with ⟨⟨r', s'⟩, hf⟩
    simp only [f, Prod.mk.injEq] at hf
    rcases hf with ⟨_, _, hs, hz⟩
    subst hs
    subst hz
    simp [V, hrec]
  have hSE : Q.map (fun p => (p.2.2.1, p.2.1)) = bucketP_SE m b := by
    classical
    rw [show Q.map (fun p => (p.2.2.1, p.2.1)) =
        (U_r.prod U_s).map ((fun p => (p.2.2.1, p.2.1)) ∘ f)
        from map_comp_dist (U_r.prod U_s) f (fun p => (p.2.2.1, p.2.1))]
    ext ⟨s, e⟩
    simp only [FinDist.map, FinDist.prod, Function.comp_apply, f, bucketP_SE, U_r, U_s]
    rw [Fintype.sum_prod_type, Fintype.sum_bool, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun s' _ => ?_
    split_ifs <;> ring
  have hsafe := (routed_sound_join_safety_and_detection false P φ V hV Q hmarg hcomp
    (fun _ e _ => A e)).1
  have hdet :
      (∑ p : (Bool × Unit) × Fin m × (Fin m × Fin b) × ((Fin m × Fin b) → Bool),
        if φ p.1.1 p.1.2 = false ∧ joinWitnessOn V (A p.2.1) p.1.1 p.2.2.2 = true
        then Q.prob p else 0) = (1 / 2 : ℝ) * min 1 ((r : ℝ) / (b : ℝ)) := by
    rw [show Q = (U_r.prod U_s).map f from rfl,
      sum_ite_map (U_r.prod U_s) f
        (fun p => φ p.1.1 p.1.2 = false ∧ joinWitnessOn V (A p.2.1) p.1.1 p.2.2.2 = true)]
    rw [Fintype.sum_prod_type, Fintype.sum_bool]
    simp only [f, φ, Bool.true_eq_false, false_and, ↓reduceIte, Finset.sum_const_zero, zero_add,
      true_and, FinDist.prod, U_r]
    have hjoin_iff : ∀ s : Fin m × Fin b,
        joinWitnessOn V (A s.1) false (fun i => decide (i = s)) = true ↔ s ∈ A s.1 := by
      intro s
      simp only [joinWitnessOn, V, Bool.not_false, Bool.true_and, decide_eq_true_eq]
      constructor
      · rintro ⟨j, hj, rfl⟩; exact hj
      · intro hs; exact ⟨s, hs, rfl⟩
    have hsum_eq :
        (∑ s : Fin m × Fin b,
          if joinWitnessOn V (A s.1) false (fun i => decide (i = s)) = true
          then (1 / 2 : ℝ) * U_s.prob s else 0) =
        (1 / 2 : ℝ) * (∑ s : Fin m × Fin b, if s ∈ A s.1 then U_s.prob s else 0) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun s _ => ?_
      by_cases hs : s ∈ A s.1
      · simp [hjoin_iff s, hs]
      · simp [hjoin_iff s, hs]
    rw [hsum_eq]
    have hhit : (∑ s : Fin m × Fin b, if s ∈ A s.1 then U_s.prob s else 0) =
        min 1 ((r : ℝ) / (b : ℝ)) := by
      rw [← sum_ite_map U_s (fun s => (s, s.1)) (fun p => p.1 ∈ A p.2)]
      exact bucketRouter_hit_prob m b r hm hb
    rw [hhit]
  refine ⟨P, Q, φ, V, A, hmarg, rfl, rfl, fun _ _ => rfl, hV,
    fun e => (bucketRouter_card m b r e).le.trans (min_le_left r b),
    by rw [hSE]; exact bucketP_SE_pGuess m b hm hb,
    by simpa using hsafe, hdet⟩

end

end Aggregation
