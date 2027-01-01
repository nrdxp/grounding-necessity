import Complementarity.TotalCorrelation
import Grounding.GroundingBounds
import Grounding.Fano
import Mathlib.Topology.Order.IntermediateValue

/-!
# Aggregation.TopologyBounds — Honest Informational-Topology Bounds & Scope Witnesses

Imports `Complementarity` directly (no duplicate re-proving of Paper 2) and proves
four scope-honesty bounds separating *delegation of decision rights to local
information* from *channel topology* and *legal ownership*:

* `non_delegated_hub_dilution` (`C27`) — clean corollary of `Complementarity.exists_I_le_avg`
  for `m` mutually independent local realities funneled through a *non-delegated*
  fixed-capacity hub `Z_hub` (defined explicitly as: each site's action `A_i` factors
  through `Z_hub` alone without local `X_i`, i.e., `X_i → Z_hub → A_i`). Bounds
  non-delegated bottlenecks, not corporate ownership or delegated hubs.
* `sharded_local_protocol_dominance_witness` (`C28`) — three-arm controlled witness
  with matched `1`-bit channels on coupled targets `T_i = xor (X_i) U`:
  1. *Non-delegated `1`-bit hub* (`A_i` factors through `Z_hub` alone without local
     `X_i`): every hub `K_hub` and decoder family `D_i(Z_hub)` suffers
     `I(T_i; Z_hub) ≤ (ln 2) / m < ln 2` and `0 < Pe` on some site `i`.
  2. *Delegated `1`-bit protocol broadcast* (`K_proto : Kernel Bool Bool` seeing *only*
     `U` — zero upward site-to-hub telemetry — paired with local decoders
     `D_loc i (X_i, Z_proto)`): achieves `H_cond = 0` and `Pe = 0` on *every* site `i`.
  3. *Delegated `1`-bit central-hub control arm* (`K_hub : Kernel ((Fin m → Bool) × Bool) Bool`
     whose decoders `D_ctrl i` also retain local `X_i`): *likewise* achieves
     `H_cond = 0` and `Pe = 0` on *every* site `i`.
  Together, arms 1–3 isolate **delegation of decision rights to local information `X_i`**
  as the load-bearing separator, independent of channel topology or legal ownership.
* `coupled_joint_action_local_floor` (`C29`) — non-separable global coupling witness
  (`G = xor X₁ X₂`) proving that a *single* purely local policy `A₁(X₁)` with zero
  cross-site communication suffers `I(G; X₁) = 0`, `H(G | X₁) = ln 2`, and Bayes error
  `≥ 1/2` (whereas a single broadcast bit of `X₂` suffices, cf. `C28`).
* `budget_split_concentration_witness` (`C30`) — resource-matched single-shot
  observation-budget witness sharing the same target prior `P_X`
  (`P_split.fst = P_conc.fst`): contrasts one noiseless observer (`I(X; Z_conc) = ln 2`)
  against two conditionally independent (`Z₁ ⊥ Z₂ | X`) noisy *observers of the same
  single-shot target `X`* whose per-observation mutual informations sum to `ln 2`
  (`I(X; Z₁) = I(X; Z₂) = (1/2) ln 2`, BSC crossover `η ≈ 0.110`), losing joint
  information (`I(X; Z₁, Z₂) < ln 2`, `0 < H(X | Z₁, Z₂)`, `0 < Pe`) because their
  observations are redundant (`TC(Z) > 0`) — *not* coded parallel-channel capacity,
  which is additive.
-/

namespace Aggregation

open Grounding Complementarity

noncomputable section

private theorem H_uniform_bool (Q : FinDist Bool) (hQ : ∀ b : Bool, Q.prob b = 1 / 2) :
    H Q = Real.log 2 := by
  have hlog2 : Real.log (1 / 2 : ℝ) = -Real.log 2 := by rw [one_div, Real.log_inv]
  simp only [H, Fintype.sum_bool, hQ, hlog2]
  ring

private theorem map_pair_fst {α β δ : Type*} [Fintype α] [Fintype β] [Fintype δ]
    (P : FinDist α) (f : α → β) (g : α → δ) :
    (P.map (fun a => (f a, g a))).fst = P.map f := by
  classical
  ext b
  simp only [FinDist.fst, FinDist.map, Prod.mk.injEq]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun a _ => ?_
  by_cases h : f a = b <;> simp [h]

private theorem xor_eq_iff_eq_xor (a b u : Bool) : xor a u = b ↔ a = xor b u := by
  cases a <;> cases b <;> cases u <;> decide

private def flipAt {m : ℕ} (i : Fin m) (f : Fin m → Bool) : Fin m → Bool :=
  fun j => if j = i then !(f j) else f j

private theorem flipAt_involutive {m : ℕ} (i : Fin m) (f : Fin m → Bool) :
    flipAt i (flipAt i f) = f := by
  funext j
  by_cases h : j = i <;> simp [flipAt, h]

private def flipAtEquiv {m : ℕ} (i : Fin m) : (Fin m → Bool) ≃ (Fin m → Bool) where
  toFun := flipAt i
  invFun := flipAt i
  left_inv := flipAt_involutive i
  right_inv := flipAt_involutive i

private theorem uniform_fin_bool_coord_prob (m : ℕ) (i : Fin m) (b : Bool) :
    ((FinDist.uniformOn (Finset.univ : Finset (Fin m → Bool)) Finset.univ_nonempty).map
      (fun f => f i)).prob b = 1 / 2 := by
  classical
  let U : FinDist (Fin m → Bool) := FinDist.uniformOn Finset.univ Finset.univ_nonempty
  have hsym : (U.map (fun f => f i)).prob true = (U.map (fun f => f i)).prob false := by
    simp only [FinDist.map, U, FinDist.uniformOn, Finset.mem_univ, ↓reduceIte]
    refine Fintype.sum_equiv (flipAtEquiv i) _ _ fun f => ?_
    change (if f i = true then _ else _) = (if flipAt i f i = false then _ else _)
    simp only [flipAt, ↓reduceIte]
    cases f i <;> simp
  have hsum := (U.map (fun f => f i)).sum_eq_one
  rw [Fintype.sum_bool] at hsum
  cases b <;> linarith

private theorem uniform_fin_bool_TC_zero (m : ℕ) :
    TC (FinDist.uniformOn (Finset.univ : Finset (Fin m → Bool)) Finset.univ_nonempty) = 0 := by
  rw [TC_eq_zero_iff]
  ext x
  change (FinDist.uniformOn (Finset.univ : Finset (Fin m → Bool)) Finset.univ_nonempty).prob x =
    ∏ i : Fin m, ((FinDist.uniformOn (Finset.univ : Finset (Fin m → Bool))
      Finset.univ_nonempty).map (fun f => f i)).prob (x i)
  simp_rw [uniform_fin_bool_coord_prob m]
  simp only [FinDist.uniformOn, Finset.mem_univ, ↓reduceIte, Finset.prod_const,
    Finset.card_univ, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin]
  rw [one_div, inv_pow]
  norm_cast

private theorem exists_bsc_half_bit :
    ∃ η : ℝ, 0 < η ∧ η < 1 / 2 ∧ h₂ η = (1 / 2 : ℝ) * Real.log 2 := by
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hlog_half : Real.log (1 / 2 : ℝ) = -Real.log 2 := by rw [one_div, Real.log_inv]
  have hlog2_ge : (1 / 2 : ℝ) ≤ Real.log 2 := by
    have h := Real.log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 1 / 2)
    rw [hlog_half] at h
    linarith
  have hh_half : h₂ (1 / 2 : ℝ) = Real.log 2 := by
    unfold h₂
    have h1 : (1 : ℝ) - 1 / 2 = 1 / 2 := by norm_num
    rw [h1, hlog_half]
    ring
  have hh_low : h₂ (1 / 16 : ℝ) < (1 / 2 : ℝ) * Real.log 2 := by
    unfold h₂
    have h1 : (1 : ℝ) - 1 / 16 = 15 / 16 := by norm_num
    have hlog16 : Real.log (1 / 16 : ℝ) = -(4 * Real.log 2) := by
      have hpow : (1 / 16 : ℝ) = ((2 : ℝ) ^ (4 : ℕ))⁻¹ := by norm_num
      rw [hpow, Real.log_inv, Real.log_pow]
      norm_num
    have hlog1516 : Real.log (15 / 16 : ℝ) = -Real.log (16 / 15 : ℝ) := by
      have hinv : (15 / 16 : ℝ) = (16 / 15 : ℝ)⁻¹ := by norm_num
      rw [hinv, Real.log_inv]
    have hlog1615_le : Real.log (16 / 15 : ℝ) ≤ 1 / 15 := by
      have h := Real.log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 16 / 15)
      linarith
    rw [h1, hlog16, hlog1516]
    linarith
  have hcont : ContinuousOn h₂ (Set.Icc (1 / 16 : ℝ) (1 / 2)) := by
    unfold h₂
    have hlog_id : ContinuousOn (fun p : ℝ => Real.log p) (Set.Icc (1 / 16 : ℝ) (1 / 2)) :=
      Real.continuousOn_log.mono fun p hp => by
        simp only [Set.mem_compl_iff, Set.mem_singleton_iff]
        linarith [hp.1]
    have hlog_sub : ContinuousOn (fun p : ℝ => Real.log (1 - p)) (Set.Icc (1 / 16 : ℝ) (1 / 2)) :=
      Real.continuousOn_log.comp (continuousOn_const.sub continuousOn_id) fun p hp => by
        simp only [Set.mem_compl_iff, Set.mem_singleton_iff]
        linarith [hp.2]
    exact ((continuousOn_id.mul hlog_id).add
      ((continuousOn_const.sub continuousOn_id).mul hlog_sub)).neg
  have hmem : (1 / 2 : ℝ) * Real.log 2 ∈ Set.Icc (h₂ (1 / 16 : ℝ)) (h₂ (1 / 2 : ℝ)) :=
    ⟨hh_low.le, by rw [hh_half]; linarith⟩
  obtain ⟨η, hη_mem, hη_eq⟩ :=
    intermediate_value_Icc (by norm_num : (1 / 16 : ℝ) ≤ 1 / 2) hcont hmem
  have hη_lt : η < 1 / 2 := lt_of_le_of_ne hη_mem.2 fun hEq => by
    rw [hEq, hh_half] at hη_eq
    linarith
  exact ⟨η, by linarith [hη_mem.1], hη_lt, hη_eq⟩

private theorem zero_H_cond_and_Pe_of_xor_supp
    (P : FinDist (Bool × (Bool × Bool)))
    (hsupp : ∀ t b z : Bool, t ≠ xor b z → P.prob (t, (b, z)) = 0) :
    H_cond P = 0 ∧
      Pe ((Kernel.deterministic (fun q : Bool × Bool => xor q.1 q.2)).extend P).margXZ = 0 := by
  refine ⟨?_, ?_⟩
  · rw [H_cond_eq_zero_iff]
    intro q _
    refine ⟨xor q.1 q.2, fun t ht => ?_⟩
    by_contra hne
    exact ht.ne' (hsupp t q.1 q.2 hne)
  · unfold Pe FinDist.margXZ Kernel.extend
    simp only [Kernel.deterministic]
    refine Finset.sum_eq_zero fun p _ => ?_
    split_ifs with hne
    · refine Finset.sum_eq_zero fun q _ => ?_
      split_ifs with hq
      · rw [hsupp p.1 q.1 q.2 (by rw [hq]; exact hne), zero_mul]
      · rw [mul_zero]
    · rfl

/-- **C27 — Non-Delegated Scalar-Hub Dilution:** when `m ≥ 1` mutually independent local
    realities `X : Fin m → α` (`TC(X) = 0`) report through a *non-delegated*
    fixed-capacity hub `Z_hub : γ` — meaning each site's action `A_i` factors through
    `Z_hub` alone without local `X_i` (`X_i → Z_hub → A_i`) — some site `i` suffers
    mutual information at most `ln |γ| / m`. Bounds non-delegated hubs strictly; does
    not apply to delegated hubs or horizontally sharded M-form organizations whose
    local actuators retain `X_i` (cf. `C28`, arms 2–3). -/
theorem non_delegated_hub_dilution {m : ℕ} {α γ δ : Type*}
    [Fintype α] [Fintype γ] [Fintype δ] (hm : 0 < m)
    (P : FinDist ((Fin m → α) × γ))
    (hTC : TC P.fst = 0)
    (K : Fin m → Kernel γ δ) :
    ∃ i : Fin m,
      I (((K i).extend (P.map (fun (x, z) => (x i, z)))).margXZ) ≤
        Real.log (Fintype.card γ : ℝ) / (m : ℝ) := by
  haveI : Nonempty (Fin m) := ⟨⟨0, hm⟩⟩
  obtain ⟨i, h1, h2⟩ := Complementarity.exists_I_le_avg P hTC
  refine ⟨i, ?_⟩
  have hdpi := Grounding.mi_dpi ((K i).extend (P.map (fun (x, z) => (x i, z))))
    ((K i).extend_isMarkov _)
  rw [(K i).extend_margXY] at hdpi
  rw [Fintype.card_fin] at h1 h2
  exact hdpi.trans (h1.trans h2)

/-- **C28 — Controlled Local-Delegation Dominance Witness (3-Arm):** for `m ≥ 2`
    independent uniform binary local sites `X : Fin m → Bool`, shared uniform binary
    global invariant `U : Bool`, and coupled site targets `T_i = xor (X_i) U`:
    1. *Non-delegated `1`-bit hub* (`A_i` factors through `Z_hub` alone without local
       `X_i`): every `K_hub : Kernel ((Fin m → Bool) × Bool) Bool` and decoder family
       `D_i(Z_hub)` suffers `I(T_i; Z_hub) ≤ (ln 2) / m < ln 2` and `0 < Pe` on some
       site `i`.
    2. *Delegated `1`-bit protocol broadcast* (zero upward site-to-hub telemetry):
       there exist `K_proto : Kernel Bool Bool` seeing *only* `U` and local decoders
       `D_loc i` seeing `(X_i, Z_proto)` achieving `H(T_i | X_i, Z_proto) = 0` and
       `Pe = 0` on *every* site `i`.
    3. *Delegated `1`-bit central-hub control arm*: there also exist a `1`-bit central
       hub `K_hub : Kernel ((Fin m → Bool) × Bool) Bool` and decoders `D_ctrl i`
       retaining local `X_i` (seeing `(X_i, Z_hub)`) achieving `H(T_i | X_i, Z_hub) = 0`
       and `Pe = 0` on *every* site `i`.

    Arms 1–3 prove explicitly that the separation is **delegation of decision rights to
    local information `X_i`**, *not* channel topology (central hub vs. zero-telemetry
    protocol broadcast) or legal ownership (sharded M-form firm vs. open-protocol
    commons). -/
theorem sharded_local_protocol_dominance_witness (m : ℕ) (hm : 2 ≤ m) :
    let P_XU : FinDist ((Fin m → Bool) × Bool) :=
      FinDist.uniformOn Finset.univ Finset.univ_nonempty
    (∀ (K_hub : Kernel ((Fin m → Bool) × Bool) Bool) (D : Fin m → Kernel Bool Bool),
      let P_TZ := (K_hub.extend (P_XU.map (fun (x, u) => (fun i => xor (x i) u, (x, u))))).margXZ
      ∃ i : Fin m,
        I (P_TZ.map (fun (t, z) => (t i, z))) ≤ Real.log 2 / (m : ℝ) ∧
        Real.log 2 / (m : ℝ) < Real.log 2 ∧
        0 < Pe ((D i).extend (P_TZ.map (fun (t, z) => (t i, z)))).margXZ) ∧
    (∃ (K_proto : Kernel Bool Bool)
       (D_loc : Fin m → Kernel (Bool × Bool) Bool),
      let P_proto := K_proto.extend P_XU
      ∀ i : Fin m,
        let P_Ti := P_proto.map (fun (x, u, z) => (xor (x i) u, (x i, z)))
        H_cond P_Ti = 0 ∧ Pe ((D_loc i).extend P_Ti).margXZ = 0) ∧
    (∃ (K_hub : Kernel ((Fin m → Bool) × Bool) Bool)
       (D_ctrl : Fin m → Kernel (Bool × Bool) Bool),
      let P_hub := K_hub.extend (P_XU.map (fun (x, u) => (fun i => xor (x i) u, (x, u))))
      ∀ i : Fin m,
        let P_Ti := P_hub.map (fun (t, (x, _), z) => (t i, (x i, z)))
        H_cond P_Ti = 0 ∧ Pe ((D_ctrl i).extend P_Ti).margXZ = 0) := by
  classical
  dsimp only
  set P_XU : FinDist ((Fin m → Bool) × Bool) :=
    FinDist.uniformOn Finset.univ Finset.univ_nonempty
  refine ⟨?_, ?_, ?_⟩
  · intro K_hub D
    set P_in := P_XU.map (fun (x, u) => (fun i => xor (x i) u, (x, u)))
    set P_TZ := (K_hub.extend P_in).margXZ
    let U_T : FinDist (Fin m → Bool) := FinDist.uniformOn Finset.univ Finset.univ_nonempty
    have hPTZ_fst : P_TZ.fst = U_T := by
      have hfst1 : P_TZ.fst = P_in.fst := by
        change (K_hub.extend P_in).margXZ.fst = P_in.fst
        rw [FinDist.margXZ_fst, ← FinDist.margXY_fst, K_hub.extend_margXY]
      have hfst2 : P_in.fst = P_XU.map (fun (x, u) => fun i => xor (x i) u) :=
        map_pair_fst P_XU (fun (x, u) => fun i => xor (x i) u) (fun p => p)
      rw [hfst1, hfst2]
      ext t
      simp only [FinDist.map, P_XU, U_T, FinDist.uniformOn, Finset.mem_univ, ↓reduceIte,
        Fintype.sum_prod_type]
      rw [Finset.sum_comm]
      have hinner : ∀ u : Bool,
          (∑ x : Fin m → Bool,
            if (fun i => xor (x i) u) = t then
              ((Finset.univ : Finset ((Fin m → Bool) × Bool)).card : ℝ)⁻¹
            else 0) =
          ((Finset.univ : Finset ((Fin m → Bool) × Bool)).card : ℝ)⁻¹ := by
        intro u
        rw [Finset.sum_eq_single (fun i => xor (t i) u)]
        · have heq : (fun i => xor (xor (t i) u) u) = t := by
            funext i
            exact (xor_eq_iff_eq_xor (xor (t i) u) (t i) u).mpr rfl
          rw [if_pos heq]
        · intro x _ hne
          refine if_neg fun heq => hne ?_
          funext i
          exact (xor_eq_iff_eq_xor (x i) (t i) u).mp (congrFun heq i)
        · intro hmem
          exact absurd (Finset.mem_univ _) hmem
      simp_rw [hinner, Fintype.sum_bool, Finset.card_univ, Fintype.card_prod, Fintype.card_bool]
      push_cast
      rw [mul_inv]
      ring
    have hTC : TC P_TZ.fst = 0 := by
      rw [hPTZ_fst]
      exact uniform_fin_bool_TC_zero m
    haveI : Nonempty (Fin m) := ⟨⟨0, by omega⟩⟩
    obtain ⟨i, h1, h2⟩ := Complementarity.exists_I_le_avg P_TZ hTC
    simp only [Fintype.card_bool, Fintype.card_fin, Nat.cast_ofNat] at h1 h2
    have hI_le : I (P_TZ.map (fun (t, z) => (t i, z))) ≤ Real.log 2 / (m : ℝ) := h1.trans h2
    have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
    have hm_gt1 : (1 : ℝ) < (m : ℝ) := by exact_mod_cast (by omega : 1 < m)
    have hdiv_lt : Real.log 2 / (m : ℝ) < Real.log 2 := div_lt_self hlog2_pos hm_gt1
    refine ⟨i, hI_le, hdiv_lt, ?_⟩
    set P_i := P_TZ.map (fun (t, z) => (t i, z))
    have hPi_fst : P_i.fst = U_T.map (fun t => t i) := by
      rw [← hPTZ_fst]
      ext b
      simp only [P_i, FinDist.map, FinDist.fst, Fintype.sum_prod_type, Prod.mk.injEq]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun t _ => ?_
      rw [Finset.sum_comm]
      by_cases hti : t i = b
      · simp only [hti, true_and, ↓reduceIte]
        refine Finset.sum_congr rfl fun z _ => by simp
      · simp [hti]
    have hH_fst : H P_i.fst = Real.log 2 := by
      rw [hPi_fst]
      exact H_uniform_bool _ (uniform_fin_bool_coord_prob m i)
    have hHcond_pos : 0 < H_cond P_i := by
      have hI := I_eq_H_sub_H_cond P_i
      linarith
    refine Grounding.fano_ungrounded_error_pos ((D i).extend P_i) ((D i).extend_isMarkov P_i) ?_
    rw [(D i).extend_margXY]
    exact hHcond_pos
  · let K_proto : Kernel Bool Bool := Kernel.deterministic id
    let D_loc : Fin m → Kernel (Bool × Bool) Bool :=
      fun _ => Kernel.deterministic (fun q => xor q.1 q.2)
    refine ⟨K_proto, D_loc, ?_⟩
    dsimp only
    set P_proto := K_proto.extend P_XU
    intro i
    set P_Ti := P_proto.map (fun (x, u, z) => (xor (x i) u, (x i, z)))
    have hsupp : ∀ (t b z : Bool), t ≠ xor b z → P_Ti.prob (t, (b, z)) = 0 := by
      intro t b z hne
      simp only [P_Ti, FinDist.map, P_proto, Kernel.extend, K_proto, Kernel.deterministic, id_eq]
      refine Finset.sum_eq_zero fun w _ => ?_
      rcases w with ⟨x, u, z'⟩
      dsimp only
      split_ifs with h1 h2
      · rcases Prod.mk.inj h1 with ⟨ht, hbz⟩
        rcases Prod.mk.inj hbz with ⟨hb, hz⟩
        exfalso
        exact hne (by rw [← ht, ← hb, ← hz, h2])
      · simp
      · rfl
    exact zero_H_cond_and_Pe_of_xor_supp P_Ti hsupp
  · let K_hub : Kernel ((Fin m → Bool) × Bool) Bool := Kernel.deterministic Prod.snd
    let D_ctrl : Fin m → Kernel (Bool × Bool) Bool :=
      fun _ => Kernel.deterministic (fun q => xor q.1 q.2)
    refine ⟨K_hub, D_ctrl, ?_⟩
    dsimp only
    set P_in := P_XU.map (fun (x, u) => (fun j => xor (x j) u, (x, u)))
    set P_hub := K_hub.extend P_in
    have hPin_zero : ∀ (t : Fin m → Bool) (x : Fin m → Bool) (u : Bool),
        t ≠ (fun j => xor (x j) u) → P_in.prob (t, (x, u)) = 0 := by
      intro t x u hne
      simp only [P_in, FinDist.map, Prod.mk.injEq]
      refine Finset.sum_eq_zero fun p _ => ?_
      refine if_neg fun ⟨ht, hx, hu⟩ => ?_
      exact hne (by rw [← ht, hx, hu])
    intro i
    set P_Ti := P_hub.map (fun (t, (x, _), z) => (t i, (x i, z)))
    have hsupp : ∀ (t b z : Bool), t ≠ xor b z → P_Ti.prob (t, (b, z)) = 0 := by
      intro t b z hne
      simp only [P_Ti, FinDist.map, P_hub, Kernel.extend, K_hub, Kernel.deterministic]
      refine Finset.sum_eq_zero fun w _ => ?_
      rcases w with ⟨t', ⟨x', u'⟩, z'⟩
      dsimp only
      split_ifs with h1 h2
      · rcases Prod.mk.inj h1 with ⟨ht, hbz⟩
        rcases Prod.mk.inj hbz with ⟨hb, hz⟩
        by_cases ht' : t' = (fun j => xor (x' j) u')
        · exfalso
          have hti : t' i = xor (x' i) u' := congrFun ht' i
          exact hne (by rw [← ht, hti, hb, h2, hz])
        · rw [hPin_zero t' x' u' ht', zero_mul]
      · simp
      · rfl
    exact zero_H_cond_and_Pe_of_xor_supp P_Ti hsupp

/-- **C29 — Coupled Non-Separable Joint-Action Floor:** for two independent uniform
    local states `(X₁, X₂) : Bool × Bool` and non-separable global target `G = xor X₁ X₂`,
    a *single* purely local policy `A₁(X₁)` (`K : Kernel Bool Bool`) with zero cross-site
    communication leaves `I(G; X₁) = 0`, `H(G | X₁) = ln 2`, and forces 0–1 Bayes error
    `≥ 1 / 2`. This demarcates where cross-site coordination is strictly required —
    note that a single broadcast bit of `X₂` suffices to reduce error to zero (cf. `C28`). -/
theorem coupled_joint_action_local_floor :
    let P_base : FinDist (Bool × Bool) := FinDist.uniformOn Finset.univ Finset.univ_nonempty
    let P_GX₁ : FinDist (Bool × Bool) := P_base.map (fun (x₁, x₂) => (xor x₁ x₂, x₁))
    I P_GX₁ = 0 ∧
      H_cond P_GX₁ = Real.log 2 ∧
      ∀ K : Kernel Bool Bool,
        (1 / 2 : ℝ) ≤ Pe (K.extend P_GX₁).margXZ := by
  dsimp only
  set P_base : FinDist (Bool × Bool) := FinDist.uniformOn Finset.univ Finset.univ_nonempty
  set P_GX₁ : FinDist (Bool × Bool) := P_base.map (fun (x₁, x₂) => (xor x₁ x₂, x₁))
  have hprob : ∀ g x₁ : Bool, P_GX₁.prob (g, x₁) = 1 / 4 := by
    intro g x₁
    cases g <;> cases x₁ <;>
      simp [P_GX₁, P_base, FinDist.map, FinDist.uniformOn, Fintype.sum_prod_type]
  have hfst : ∀ g : Bool, P_GX₁.fst.prob g = 1 / 2 := by
    intro g
    simp only [FinDist.fst, Fintype.sum_bool, hprob]
    norm_num
  have hsnd : ∀ x₁ : Bool, P_GX₁.snd.prob x₁ = 1 / 2 := by
    intro x₁
    simp only [FinDist.snd, Fintype.sum_bool, hprob]
    norm_num
  have hI : I P_GX₁ = 0 := by
    rw [Complementarity.I_eq_zero_iff_eq_prod]
    ext ⟨g, x₁⟩
    simp only [FinDist.prod, hprob, hfst, hsnd]
    norm_num
  have hHcond : H_cond P_GX₁ = Real.log 2 := by
    have h1 := I_eq_H_sub_H_cond P_GX₁
    have h2 : H P_GX₁.fst = Real.log 2 := H_uniform_bool P_GX₁.fst hfst
    linarith
  refine ⟨hI, hHcond, fun K => ?_⟩
  have hPe : Pe (K.extend P_GX₁).margXZ = 1 / 2 := by
    have hKtrue : K.trans true true + K.trans true false = 1 := by
      simpa [Fintype.sum_bool] using K.sum_eq_one true
    have hKfalse : K.trans false true + K.trans false false = 1 := by
      simpa [Fintype.sum_bool] using K.sum_eq_one false
    unfold Pe FinDist.margXZ Kernel.extend
    simp only [Fintype.sum_prod_type, Fintype.sum_bool, hprob, ne_eq, not_true_eq_false,
      ↓reduceIte, Bool.true_eq_false, not_false_eq_true, Bool.false_eq_true]
    linarith
  linarith

/-- **C30 — Resource-Matched Single-Shot Observation-Budget Split Witness:** over the
    *same* target prior (`P_split.fst = P_conc.fst`), contrasts one noiseless observer
    (`I(X; Z_conc) = ln 2`, `H_cond = 0`, `Pe = 0`) against two conditionally independent
    (`Z₁ ⊥ Z₂ | X`) noisy *observers of the same single-shot target `X`* whose
    per-observation mutual informations sum to `ln 2`
    (`I(X; Z₁) = I(X; Z₂) = (1/2) ln 2`, BSC crossover `η ≈ 0.110`). Splitting the
    observation budget across two uncoded noisy observers of the same target strictly
    loses joint mutual information (`I(X; Z₁, Z₂) < ln 2`) because their observations
    are redundant (`TC(Z) = I(Z₁; Z₂) > 0`), leaving residual uncertainty
    (`0 < H(X | Z₁, Z₂)`) and strictly positive Bayes error (`0 < Pe`) for every
    downstream decoder. (Applies to uncoded single-shot observations of a shared target,
    *not* coded parallel-channel capacity, which is additive.) -/
theorem budget_split_concentration_witness :
    ∃ (P_conc : FinDist (Bool × Bool)) (P_split : FinDist (Bool × (Bool × Bool))),
      P_split.fst = P_conc.fst ∧
      (P_split.map (fun (x, (z₁, z₂)) => (z₁, x, z₂))).IsMarkov ∧
      I P_conc = Real.log 2 ∧
      H_cond P_conc = 0 ∧
      Pe P_conc = 0 ∧
      I (P_split.map (fun (x, (z₁, _)) => (x, z₁))) = (1 / 2 : ℝ) * Real.log 2 ∧
      I (P_split.map (fun (x, (_, z₂)) => (x, z₂))) = (1 / 2 : ℝ) * Real.log 2 ∧
      I P_split < Real.log 2 ∧
      0 < H_cond P_split ∧
      ∀ K : Kernel (Bool × Bool) Bool,
        0 < Pe (K.extend P_split).margXZ := by
  classical
  obtain ⟨η, hη_pos, hη_lt, hh₂_eq⟩ := exists_bsc_half_bit
  have h1mη_pos : 0 < 1 - η := by linarith
  let bsc : Bool → Bool → ℝ := fun x z => if z = x then 1 - η else η
  have hbsc_pos : ∀ x z : Bool, 0 < bsc x z := fun x z => by
    dsimp only [bsc]; split_ifs <;> linarith
  let P_conc : FinDist (Bool × Bool) :=
    { prob := fun (x, z) => if x = z then 1 / 2 else 0
      nonneg := fun (x, z) => by dsimp only; split_ifs <;> norm_num
      sum_eq_one := by simp [Fintype.sum_prod_type] }
  let P_split : FinDist (Bool × (Bool × Bool)) :=
    { prob := fun (x, (z₁, z₂)) => (1 / 2 : ℝ) * bsc x z₁ * bsc x z₂
      nonneg := fun (x, (z₁, z₂)) =>
        mul_nonneg (mul_nonneg (by norm_num) (hbsc_pos x z₁).le) (hbsc_pos x z₂).le
      sum_eq_one := by
        simp [Fintype.sum_prod_type, bsc]
        ring }
  have hPconc_fst : ∀ x : Bool, P_conc.fst.prob x = 1 / 2 := fun x => by
    cases x <;> simp [FinDist.fst, P_conc]
  have hfst_eq : P_split.fst = P_conc.fst := by
    ext x
    cases x <;> simp [FinDist.fst, P_split, P_conc, Fintype.sum_prod_type, bsc] <;> ring
  have hPconc_Hcond : H_cond P_conc = 0 := by
    rw [H_cond_eq_zero_iff]
    intro z _
    refine ⟨z, fun x hx => ?_⟩
    by_contra hne
    simp [P_conc, hne] at hx
  have hPconc_H_fst : H P_conc.fst = Real.log 2 := H_uniform_bool P_conc.fst hPconc_fst
  have hPconc_I : I P_conc = Real.log 2 := by
    rw [I_eq_H_sub_H_cond, hPconc_H_fst, hPconc_Hcond, sub_zero]
  have hPconc_Pe : Pe P_conc = 0 := by
    unfold Pe
    simp [P_conc, Fintype.sum_prod_type]
  have hMarkov : (P_split.map (fun (x, (z₁, z₂)) => (z₁, x, z₂))).IsMarkov := by
    set Q := P_split.map (fun (x, (z₁, z₂)) => (z₁, x, z₂))
    have hQprob : ∀ z₁ x z₂ : Bool, Q.prob (z₁, x, z₂) = (1 / 2 : ℝ) * bsc x z₁ * bsc x z₂ := by
      intro z₁ x z₂
      cases z₁ <;> cases x <;> cases z₂ <;>
        simp [Q, FinDist.map, Fintype.sum_prod_type, P_split, bsc]
    have hQXY : ∀ z₁ x : Bool, Q.margXY.prob (z₁, x) = (1 / 2 : ℝ) * bsc x z₁ := by
      intro z₁ x
      simp only [FinDist.margXY, Fintype.sum_bool, hQprob]
      cases x <;> cases z₁ <;> simp [bsc] <;> ring
    have hQYZ : ∀ x z₂ : Bool, Q.margYZ.prob (x, z₂) = (1 / 2 : ℝ) * bsc x z₂ := by
      intro x z₂
      simp only [FinDist.margYZ, FinDist.snd, Fintype.sum_bool, hQprob]
      cases x <;> cases z₂ <;> simp [bsc] <;> ring
    have hQY : ∀ x : Bool, Q.margY.prob x = 1 / 2 := by
      intro x
      simp only [FinDist.margY, FinDist.fst, Fintype.sum_bool]
      change Q.margYZ.prob (x, true) + Q.margYZ.prob (x, false) = 1 / 2
      rw [hQYZ, hQYZ]
      cases x <;> simp [bsc] <;> ring
    intro z₁ x z₂
    rw [hQprob, hQXY, hQYZ, hQY]
    ring
  set Q₁ := P_split.map (fun (x, (z₁, _)) => (x, z₁))
  set Q₂ := P_split.map (fun (x, (_, z₂)) => (x, z₂))
  have hQ₁_prob : ∀ x z : Bool, Q₁.prob (x, z) = (1 / 2 : ℝ) * bsc x z := by
    intro x z
    cases x <;> cases z <;>
      simp [Q₁, FinDist.map, Fintype.sum_prod_type, P_split, bsc] <;> ring
  have hQ₂_eq : Q₂ = Q₁ := by
    ext ⟨x, z⟩
    rw [hQ₁_prob]
    cases x <;> cases z <;>
      simp [Q₂, FinDist.map, Fintype.sum_prod_type, P_split, bsc] <;> ring
  have hQ₁_I : I Q₁ = (1 / 2 : ℝ) * Real.log 2 := by
    have hQ₁_fst : ∀ x : Bool, Q₁.fst.prob x = 1 / 2 := fun x => by
      simp only [FinDist.fst, Fintype.sum_bool, hQ₁_prob]
      cases x <;> simp [bsc] <;> ring
    have hQ₁_snd : ∀ z : Bool, Q₁.snd.prob z = 1 / 2 := fun z => by
      simp only [FinDist.snd, Fintype.sum_bool, hQ₁_prob]
      cases z <;> simp [bsc] <;> ring
    have hQ₁_Hcond : H_cond Q₁ = h₂ η := by
      rw [H_cond_eq_sum]
      rw [Fintype.sum_bool]
      have ht : 0 < Q₁.snd.prob true := by rw [hQ₁_snd]; norm_num
      have hf : 0 < Q₁.snd.prob false := by rw [hQ₁_snd]; norm_num
      rw [dif_pos ht, dif_pos hf, hQ₁_snd true, hQ₁_snd false]
      have hHt : H (Q₁.condFst true ht) = h₂ η := by
        simp only [H, FinDist.condFst, Fintype.sum_bool, hQ₁_prob, hQ₁_snd, bsc, h₂]
        have hcancel : ∀ r : ℝ, (1 / 2 : ℝ) * r / (1 / 2 : ℝ) = r := fun r => by ring
        simp only [↓reduceIte, Bool.true_eq_false, hcancel]
        ring
      have hHf : H (Q₁.condFst false hf) = h₂ η := by
        simp only [H, FinDist.condFst, Fintype.sum_bool, hQ₁_prob, hQ₁_snd, bsc, h₂]
        have hcancel : ∀ r : ℝ, (1 / 2 : ℝ) * r / (1 / 2 : ℝ) = r := fun r => by ring
        simp only [↓reduceIte, Bool.false_eq_true, hcancel]
      rw [hHt, hHf]
      ring
    rw [I_eq_H_sub_H_cond, H_uniform_bool Q₁.fst hQ₁_fst, hQ₁_Hcond, hh₂_eq]
    ring
  have hHcond_pos : 0 < H_cond P_split := by
    refine lt_of_le_of_ne (H_cond_nonneg P_split) (Ne.symm fun h0 => ?_)
    have hdet := (H_cond_eq_zero_iff P_split).mp h0
    have hT : 0 < P_split.prob (true, (true, true)) :=
      mul_pos (mul_pos (by norm_num) (hbsc_pos true true)) (hbsc_pos true true)
    have hF : 0 < P_split.prob (false, (true, true)) :=
      mul_pos (mul_pos (by norm_num) (hbsc_pos false true)) (hbsc_pos false true)
    have hsnd : 0 < P_split.snd.prob (true, true) := by
      simp only [FinDist.snd, Fintype.sum_bool]
      linarith
    obtain ⟨x₀, hx₀⟩ := hdet (true, true) hsnd
    have h1 := hx₀ true hT
    have h2 := hx₀ false hF
    exact Bool.noConfusion (h1.trans h2.symm)
  have hI_lt : I P_split < Real.log 2 := by
    rw [I_eq_H_sub_H_cond, hfst_eq, hPconc_H_fst]
    linarith
  have hQ₂_I : I Q₂ = (1 / 2 : ℝ) * Real.log 2 := by rw [hQ₂_eq, hQ₁_I]
  refine ⟨P_conc, P_split, hfst_eq, hMarkov, hPconc_I, hPconc_Hcond, hPconc_Pe,
    hQ₁_I, hQ₂_I, hI_lt, hHcond_pos, fun K => ?_⟩
  refine Grounding.fano_ungrounded_error_pos (K.extend P_split) (K.extend_isMarkov P_split) ?_
  rw [K.extend_margXY]
  exact hHcond_pos

end

end Aggregation
