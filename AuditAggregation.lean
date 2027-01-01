import Aggregation
import Lean.Elab.Command
import Lean.Util.CollectAxioms
import Lean.Compiler.ExternAttr
import Lean.Compiler.ImplementedByAttr

/-!
# AuditAggregation — Axiom Footprint and Trust-Escape Verification Gate (Paper 3)

Mechanically verifies that `Aggregation` is non-empty and that every
declaration in `Aggregation`:

1. Depends on at most Lean's standard three axioms
   (`propext`, `Classical.choice`, `Quot.sound`) — catching any `sorryAx` or
   custom axiom anywhere in the library.
2. Declares no `axiom`, `opaque`, `partial`, `unsafe`, `@[extern]`, or
   `@[implemented_by]` trust escapes (permitting only Lean's own compiler-generated
   `._unsafe_rec` auxiliary for safe structural recursion).
3. Prints the axiom footprint of every public theorem explicitly (53/53).
-/

namespace Aggregation.Audit

open Lean Elab Command

private def ownedByAggregation (env : Environment) (n : Name) : Bool :=
  match env.getModuleIdxFor? n with
  | some idx => env.header.moduleNames[idx]!.getRoot == `Aggregation
  | none => false

private def allowedAxioms : List Name :=
  [``propext, ``Classical.choice, ``Quot.sound]

private def aggregationDecls (env : Environment) : Array Name :=
  env.constants.toList.toArray.filterMap fun (n, _) =>
    if ownedByAggregation env n then some n else none

private def isBenignUnsafeRec (env : Environment) (n : Name) : Bool :=
  if let .str p "_unsafe_rec" := n then
    if let some (.defnInfo dp) := env.find? p then
      dp.safety matches .safe
    else
      false
  else
    false

elab "#aggregation_axiom_scan" : command => do
  let env ← getEnv
  let decls := aggregationDecls env
  if decls.isEmpty then
    throwError "aggregation_axiom_scan: no Aggregation declarations found (vacuous scan)"
  let (_, shared) := ((decls.forM CollectAxioms.collect).run env).run {}
  if shared.axioms.all allowedAxioms.contains then
    logInfo m!"scanned {decls.size} Aggregation declarations: at most propext, Classical.choice, Quot.sound"
  else
    let mut offenders : Array (Name × Name) := #[]
    for n in decls do
      let axs ← Lean.collectAxioms n
      for a in axs do
        unless allowedAxioms.contains a do
          offenders := offenders.push (n, a)
    let lines := offenders.toList.map fun (n, a) => m!"{n} depends on axiom {a}"
    throwError m!"aggregation_axiom_scan: {offenders.size} declaration(s) depend on a foreign axiom:\n\
      {MessageData.joinSep lines "\n"}"

elab "#aggregation_trust_escape_scan" : command => do
  let env ← getEnv
  let decls := aggregationDecls env
  if decls.isEmpty then
    throwError "aggregation_trust_escape_scan: no Aggregation declarations found (vacuous scan)"
  let mut offenders : Array (Name × String) := #[]
  for (n, ci) in env.constants.toList do
    if ownedByAggregation env n then
      match ci with
      | .axiomInfo _ => offenders := offenders.push (n, "axiom")
      | .opaqueInfo _ => offenders := offenders.push (n, "opaque/partial")
      | .defnInfo d =>
        -- User `partial def` elaborates to `.opaqueInfo` (caught above); Lean's
        -- own compiler emits `._unsafe_rec` auxiliaries with `.partial` for
        -- benign structural recursion on a `.safe` parent definition.
        match d.safety with
        | .safe => pure ()
        | .unsafe => offenders := offenders.push (n, "unsafe")
        | .partial =>
          unless isBenignUnsafeRec env n do
            offenders := offenders.push (n, "partial")
      | .inductInfo i =>
        if i.isUnsafe then offenders := offenders.push (n, "unsafe inductive")
      | _ => pure ()
      if (Lean.Compiler.getImplementedBy? env n).isSome then
        offenders := offenders.push (n, "@[implemented_by]")
      if Lean.isExtern env n then
        offenders := offenders.push (n, "@[extern]")
  unless offenders.isEmpty do
    let lines := offenders.toList.map fun (n, k) => m!"{n} is {k}"
    throwError m!"aggregation_trust_escape_scan: {offenders.size} declaration(s) escape the kernel:\n\
      {MessageData.joinSep lines "\n"}"
  logInfo m!"scanned {decls.size} Aggregation declarations: no axiom, opaque, partial, unsafe, @[extern], or @[implemented_by]"

#aggregation_axiom_scan
#aggregation_trust_escape_scan

#print axioms Aggregation.conditional_watanabe_eq
#print axioms Aggregation.sum_I_eq_of_conditional_watanabe
#print axioms Aggregation.dual_watanabe_eq
#print axioms Aggregation.fanin_fanout_conservation
#print axioms Aggregation.substrate_signal_ceiling
#print axioms Aggregation.upstream_pipeline_monoculture
#print axioms Aggregation.upstream_pipeline_monoculture_cond
#print axioms Aggregation.substrate_error_coupling_eq
#print axioms Aggregation.substrate_coupling_linear_growth
#print axioms Aggregation.naive_pooling_excess_log_loss_eq
#print axioms Aggregation.convergence_trap_noisy_draws
#print axioms Aggregation.convergence_trap_symmetric_linear
#print axioms Aggregation.convergence_trap_log_loss_divergence
#print axioms Aggregation.proxy_simulator_saturation
#print axioms Aggregation.refinery_vs_substrate_separation_witness
#print axioms Aggregation.permInvariant_iff_factors_through_count
#print axioms Aggregation.anonymous_bare_vote_impossibility
#print axioms Aggregation.epistemic_sybil_threshold_dilemma
#print axioms Aggregation.sybil_injection_trips_count_quorum
#print axioms Aggregation.tv_eq_one_sub_sum_min
#print axioms Aggregation.shared_blind_spot_consensus_floor
#print axioms Aggregation.Pe_mixKernel_linear
#print axioms Aggregation.unverified_mixing_degradation_witness
#print axioms Aggregation.isSoundRefuter_iff_certifier_not
#print axioms Aggregation.soundWitness_implies_determined_on_fiber
#print axioms Aggregation.ambiguous_fiber_blocks_both_closed_gates
#print axioms Aggregation.twoSided_soundGate_zero_selectiveErr
#print axioms Aggregation.twoSided_soundGate_abstention_bridge
#print axioms Aggregation.record_coarsening_determination_loss
#print axioms Aggregation.observer_relative_defeasibility_witness
#print axioms Aggregation.soundWitness_monotone_under_extension
#print axioms Aggregation.provisional_unrefuted_nonmonotone_witness
#print axioms Aggregation.joinWitnessOn_image_invariance
#print axioms Aggregation.joinWitness_clone_invariance
#print axioms Aggregation.joinWitnessOn_zero_false_alarm
#print axioms Aggregation.routed_sound_join_safety_and_detection
#print axioms Aggregation.joinRefute_exponential_defect_suppression
#print axioms Aggregation.shared_substrate_challenger_floor
#print axioms Aggregation.noisy_veto_risk_eq
#print axioms Aggregation.veto_zero_error_iff_sound
#print axioms Aggregation.unsound_veto_floor_and_paralysis
#print axioms Aggregation.quorum_veto_risk_eq
#print axioms Aggregation.fixed_quorum_unsound_veto_paralysis
#print axioms Aggregation.proportional_quorum_risk_tendsto_zero
#print axioms Aggregation.unsound_veto_threshold_and_turning_point
#print axioms Aggregation.route_then_verify_asymmetry
#print axioms Aggregation.verifier_budget_flooding_floor
#print axioms Aggregation.bucket_triage_dominance_witness
#print axioms Aggregation.routed_bucket_sound_witness_dominance
#print axioms Aggregation.non_delegated_hub_dilution
#print axioms Aggregation.sharded_local_protocol_dominance_witness
#print axioms Aggregation.coupled_joint_action_local_floor
#print axioms Aggregation.budget_split_concentration_witness

end Aggregation.Audit
