import Grounding
import Lean.Elab.Command
import Lean.Util.CollectAxioms
import Lean.Compiler.ExternAttr
import Lean.Compiler.ImplementedByAttr

/-!
# Audit — Axiom Footprint and Trust-Escape Verification Gate

Mechanically verifies that `Grounding` is non-empty and that every declaration
in `Grounding`:

1. Depends on at most Lean's standard three axioms
   (`propext`, `Classical.choice`, `Quot.sound`) — catching any `sorryAx` or
   custom axiom anywhere in the library, whether reachable from a flagship or not.
2. Declares no `axiom`, `opaque`, `partial`, `unsafe`, `@[extern]`, or
   `@[implemented_by]` trust escapes.
3. Prints the axiom footprint of every headline theorem explicitly.
-/

namespace Grounding.Audit

open Lean Elab Command

private def ownedByGrounding (env : Environment) (n : Name) : Bool :=
  match env.getModuleIdxFor? n with
  | some idx => env.header.moduleNames[idx]!.getRoot == `Grounding
  | none => false

private def allowedAxioms : List Name :=
  [``propext, ``Classical.choice, ``Quot.sound]

private def groundingDecls (env : Environment) : Array Name :=
  env.constants.toList.toArray.filterMap fun (n, _) =>
    if ownedByGrounding env n then some n else none

elab "#grounding_axiom_scan" : command => do
  let env ← getEnv
  let decls := groundingDecls env
  if decls.isEmpty then
    throwError "grounding_axiom_scan: no Grounding declarations found (vacuous scan)"
  let (_, shared) := ((decls.forM CollectAxioms.collect).run env).run {}
  if shared.axioms.all allowedAxioms.contains then
    logInfo m!"scanned {decls.size} Grounding declarations: at most propext, Classical.choice, Quot.sound"
  else
    let mut offenders : Array (Name × Name) := #[]
    for n in decls do
      let axs ← Lean.collectAxioms n
      for a in axs do
        unless allowedAxioms.contains a do
          offenders := offenders.push (n, a)
    let lines := offenders.toList.map fun (n, a) => m!"{n} depends on axiom {a}"
    throwError m!"grounding_axiom_scan: {offenders.size} declaration(s) depend on a foreign axiom:\n\
      {MessageData.joinSep lines "\n"}"

elab "#grounding_trust_escape_scan" : command => do
  let env ← getEnv
  let decls := groundingDecls env
  if decls.isEmpty then
    throwError "grounding_trust_escape_scan: no Grounding declarations found (vacuous scan)"
  let mut offenders : Array (Name × String) := #[]
  for (n, ci) in env.constants.toList do
    if ownedByGrounding env n then
      match ci with
      | .axiomInfo _ => offenders := offenders.push (n, "axiom")
      | .opaqueInfo _ => offenders := offenders.push (n, "opaque/partial")
      | .defnInfo d =>
        -- User `partial def` elaborates to `.opaqueInfo` (caught above); Lean's
        -- own compiler emits `._unsafe_rec` auxiliaries with `.partial` for
        -- benign structural recursion, so here we flag `.unsafe` specifically.
        if d.safety matches .unsafe then offenders := offenders.push (n, "unsafe")
      | .inductInfo i =>
        if i.isUnsafe then offenders := offenders.push (n, "unsafe inductive")
      | _ => pure ()
      if (Lean.Compiler.getImplementedBy? env n).isSome then
        offenders := offenders.push (n, "@[implemented_by]")
      if Lean.isExtern env n then
        offenders := offenders.push (n, "@[extern]")
  unless offenders.isEmpty do
    let lines := offenders.toList.map fun (n, k) => m!"{n} is {k}"
    throwError m!"grounding_trust_escape_scan: {offenders.size} declaration(s) escape the kernel:\n\
      {MessageData.joinSep lines "\n"}"
  logInfo m!"scanned {decls.size} Grounding declarations: no axiom, opaque, partial, unsafe, @[extern], or @[implemented_by]"

#grounding_axiom_scan
#grounding_trust_escape_scan

#print axioms Grounding.FinDist.isMarkov_iff_exists_kernel
#print axioms Grounding.FinDist.isMarkov_map
#print axioms Grounding.of_kernel_with_noise
#print axioms Grounding.tv_dpi
#print axioms Grounding.le_cam_coin_flip_ceiling
#print axioms Grounding.indistinguishable_ceiling
#print axioms Grounding.le_cam_minimax_error
#print axioms Grounding.synthetic_chain_tv_mono
#print axioms Grounding.kl_nonneg
#print axioms Grounding.kl_eq_zero_iff
#print axioms Grounding.log_sum_ineq
#print axioms Grounding.kl_dpi
#print axioms Grounding.I_cond_eq_zero_iff_isMarkov
#print axioms Grounding.mi_dpi
#print axioms Grounding.cond_entropy_dpi
#print axioms Grounding.synthetic_augmentation_zero_gain
#print axioms Grounding.side_channel_conservation
#print axioms Grounding.grounding_necessity
#print axioms Grounding.channel_capacity_ceiling
#print axioms Grounding.action_observation_conservation
#print axioms Grounding.multi_round_action_observation_conservation
#print axioms Grounding.synthetic_chain_mi_mono
#print axioms Grounding.of_kernel_with_cond_indep_noise
#print axioms Grounding.fano_base
#print axioms Grounding.fano_ungrounded
#print axioms Grounding.fano_ungrounded_floor
#print axioms Grounding.fano_ungrounded_error_lb
#print axioms Grounding.fano_ungrounded_error_pos
#print axioms Grounding.expectedLogLoss_ge_H_cond
#print axioms Grounding.log_loss_refinery_ceiling
#print axioms Grounding.refinery_gain_witness
#print axioms Grounding.H_cond_claim_eq_I_cond
#print axioms Grounding.H_cond_claim_eq_zero_iff_determinedOnSupport
#print axioms Grounding.H_cond_claim_eq_zero_iff_determined_of_fullSupport
#print axioms Grounding.undetermined_forces_error_floor
#print axioms Grounding.selective_error_abstain_tradeoff
#print axioms Grounding.undetermined_zero_error_forces_abstain
#print axioms Grounding.deterministic_entailment_zero_bound
#print axioms Grounding.otp_synergy_counterexample

end Grounding.Audit
