import Complementarity
import Lean.Elab.Command
import Lean.Util.CollectAxioms
import Lean.Compiler.ExternAttr
import Lean.Compiler.ImplementedByAttr

/-!
# AuditComplementarity — Axiom Footprint and Trust-Escape Verification Gate (Paper 2)

Mechanically verifies that `Complementarity` is non-empty and that every
declaration in `Complementarity`:

1. Depends on at most Lean's standard three axioms
   (`propext`, `Classical.choice`, `Quot.sound`) — catching any `sorryAx` or
   custom axiom anywhere in the library.
2. Declares no `axiom`, `opaque`, `partial`, `unsafe`, `@[extern]`, or
   `@[implemented_by]` trust escapes.
3. Prints the axiom footprint of every headline theorem explicitly.
-/

namespace Complementarity.Audit

open Lean Elab Command

private def ownedByComplementarity (env : Environment) (n : Name) : Bool :=
  match env.getModuleIdxFor? n with
  | some idx => env.header.moduleNames[idx]!.getRoot == `Complementarity
  | none => false

private def allowedAxioms : List Name :=
  [``propext, ``Classical.choice, ``Quot.sound]

private def complementarityDecls (env : Environment) : Array Name :=
  env.constants.toList.toArray.filterMap fun (n, _) =>
    if ownedByComplementarity env n then some n else none

elab "#complementarity_axiom_scan" : command => do
  let env ← getEnv
  let decls := complementarityDecls env
  if decls.isEmpty then
    throwError "complementarity_axiom_scan: no Complementarity declarations found (vacuous scan)"
  let (_, shared) := ((decls.forM CollectAxioms.collect).run env).run {}
  if shared.axioms.all allowedAxioms.contains then
    logInfo m!"scanned {decls.size} Complementarity declarations: at most propext, Classical.choice, Quot.sound"
  else
    let mut offenders : Array (Name × Name) := #[]
    for n in decls do
      let axs ← Lean.collectAxioms n
      for a in axs do
        unless allowedAxioms.contains a do
          offenders := offenders.push (n, a)
    let lines := offenders.toList.map fun (n, a) => m!"{n} depends on axiom {a}"
    throwError m!"complementarity_axiom_scan: {offenders.size} declaration(s) depend on a foreign axiom:\n\
      {MessageData.joinSep lines "\n"}"

elab "#complementarity_trust_escape_scan" : command => do
  let env ← getEnv
  let decls := complementarityDecls env
  if decls.isEmpty then
    throwError "complementarity_trust_escape_scan: no Complementarity declarations found (vacuous scan)"
  let mut offenders : Array (Name × String) := #[]
  for (n, ci) in env.constants.toList do
    if ownedByComplementarity env n then
      match ci with
      | .axiomInfo _ => offenders := offenders.push (n, "axiom")
      | .opaqueInfo _ => offenders := offenders.push (n, "opaque/partial")
      | .defnInfo d =>
        if !(d.safety matches .safe) then offenders := offenders.push (n, "unsafe/partial")
      | .inductInfo i =>
        if i.isUnsafe then offenders := offenders.push (n, "unsafe inductive")
      | _ => pure ()
      if (Lean.Compiler.getImplementedBy? env n).isSome then
        offenders := offenders.push (n, "@[implemented_by]")
      if Lean.isExtern env n then
        offenders := offenders.push (n, "@[extern]")
  unless offenders.isEmpty do
    let lines := offenders.toList.map fun (n, k) => m!"{n} is {k}"
    throwError m!"complementarity_trust_escape_scan: {offenders.size} declaration(s) escape the kernel:\n\
      {MessageData.joinSep lines "\n"}"
  logInfo m!"scanned {decls.size} Complementarity declarations: no axiom, opaque, partial, unsafe, @[extern], or @[implemented_by]"

#complementarity_axiom_scan
#complementarity_trust_escape_scan

#print axioms Complementarity.I_le_H_snd
#print axioms Complementarity.I_eq_zero_iff_eq_prod
#print axioms Complementarity.TC_eq_kl_prodMarginals
#print axioms Complementarity.TC_nonneg
#print axioms Complementarity.TC_eq_zero_iff
#print axioms Complementarity.TC_cond_eq_sum
#print axioms Complementarity.TC_cond_nonneg
#print axioms Complementarity.TC_cond_eq_zero_iff
#print axioms Complementarity.sum_I_eq
#print axioms Complementarity.capacity_conservation
#print axioms Complementarity.sum_H_cond_ge
#print axioms Complementarity.exists_I_le_avg
#print axioms Complementarity.exists_H_cond_pos_and_fano
#print axioms Complementarity.indep_pair_iff_indep_and_markov
#print axioms Complementarity.pGuess_nonneg
#print axioms Complementarity.pGuess_le_one
#print axioms Complementarity.pGuess_le_card_mul_bound
#print axioms Complementarity.ctr_I_cond_eq_weighted_sum
#print axioms Complementarity.ctr_capacity_ceiling
#print axioms Complementarity.routing_capacity_conservation
#print axioms Complementarity.ctr_log_loss_floor
#print axioms Complementarity.ctr_fano_floor
#print axioms Complementarity.rtc_achievability
#print axioms Complementarity.bucket_routing_tightness
#print axioms Complementarity.non_commutation_gap
#print axioms Complementarity.shared_latent_zero_breadth_penalty
#print axioms Complementarity.blind_selector_zero_error_forces_H_S
#print axioms Complementarity.blind_selector_insufficient_forces_error
#print axioms Complementarity.ungrounded_active_target_collision_floor
#print axioms Complementarity.clutter_shannon_invariance
#print axioms Complementarity.clutter_static_slot_budget_floor
#print axioms Complementarity.clutter_routed_one_slot_zero_loss

end Complementarity.Audit
