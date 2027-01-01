#!/usr/bin/env -S uv run --python 3.12 --with numpy
"""Mechanically audit every empirical run in ``experiments_paper3/results/exp{1,2,3}.json``
against the machine-checked Paper 3 Lean 4 bounds (C4-C10, C13b, C19-C29) and Pinsker's
excess-accuracy inequality.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

RESULTS_DIR = Path(__file__).resolve().parent / "results"
LN2 = math.log(2.0)


def load(name: str) -> dict[str, Any]:
    path = RESULTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Missing required result artifact: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def audit_exp1(failures: list[str]) -> None:
    exp1 = load("exp1.json")
    cfg = exp1["config"]
    i_u = float(cfg["i_x_u_nats"])
    h_x_given_u = float(cfg["h_x_given_u_nats"])

    n_runs = 0
    max_same_meta_excess = -1e9
    max_cont_meta_excess = -1e9
    max_distill_meta_excess = -1e9
    min_c8a_same = 1e9
    min_c8a_cloned = 1e9
    min_c8a_distill = 1e9

    for run in exp1["runs"]:
        seed = run["seed"]
        by_m = run["by_m"]

        # Per-seed C10 intra-substrate refinery gain check
        ce_m1 = by_m["1"]["same_substrate_calibrated_meta"]["ce_nats"]
        ce_m4 = by_m["4"]["same_substrate_calibrated_meta"]["ce_nats"]
        if not (ce_m4 < ce_m1 - 0.01):
            failures.append(
                f"exp1 C10 per-seed refinement missing: seed={seed} m=1 {ce_m1:.4f}, m=4 {ce_m4:.4f}"
            )

        for m_str, entry in by_m.items():
            n_runs += 1
            # C4: single-substrate nonlinear hard-vote AND continuous-logit meta MI <= I(X; U_1)
            same_mi = entry["same_substrate_calibrated_meta"]["mi_nats"]
            excess_same = same_mi - i_u
            max_same_meta_excess = max(max_same_meta_excess, excess_same)
            if excess_same > 0.025:
                failures.append(
                    f"exp1 C4 violation (same_meta): seed={seed} m={m_str} "
                    f"MI={same_mi:.4f} > I(X;U)={i_u:.4f}"
                )

            cont_mi = entry["same_substrate_continuous_meta"]["mi_nats"]
            excess_cont = cont_mi - i_u
            max_cont_meta_excess = max(max_cont_meta_excess, excess_cont)
            if excess_cont > 0.025:
                failures.append(
                    f"exp1 C4 violation (continuous_meta): seed={seed} m={m_str} "
                    f"MI={cont_mi:.4f} > I(X;U)={i_u:.4f}"
                )

            # C5: single-teacher distilled students calibrated meta MI <= I(X; U_1) & CE >= H(X|U)
            dist_mi = entry["distilled_calibrated_meta"]["mi_nats"]
            dist_ce = entry["distilled_calibrated_meta"]["ce_nats"]
            excess_dist = dist_mi - i_u
            max_distill_meta_excess = max(max_distill_meta_excess, excess_dist)
            if excess_dist > 0.025 or dist_ce < h_x_given_u - 0.025:
                failures.append(
                    f"exp1 C5 violation (distill_meta): seed={seed} m={m_str} "
                    f"MI={dist_mi:.4f}, CE={dist_ce:.4f}"
                )

            # C8a/C8b/C5 exact finite-distribution audit on empirical test law (<= 1e-6)
            for arm_key, label in (
                ("same_substrate_naive", "same"),
                ("cloned_naive", "cloned"),
                ("distilled_naive", "distill"),
            ):
                node = entry[arm_key]
                margin = node["exact_naive_ce_nats"] - node["c8a_lower_bound_nats"]
                if label == "same":
                    min_c8a_same = min(min_c8a_same, margin)
                elif label == "cloned":
                    min_c8a_cloned = min(min_c8a_cloned, margin)
                else:
                    min_c8a_distill = min(min_c8a_distill, margin)
                if margin < -1e-6:
                    failures.append(
                        f"exp1 C8a exact finite-law violation ({label}): seed={seed} m={m_str} "
                        f"exact_CE={node['exact_naive_ce_nats']:.6f} < LB={node['c8a_lower_bound_nats']:.6f}"
                    )

    s1 = exp1["summary"]
    same_naive_32 = s1["same_substrate_naive"]["ce_nats"]["32"]["mean"]
    dist_naive_32 = s1["distilled_naive"]["ce_nats"]["32"]["mean"]
    same_meta_32 = s1["same_substrate_calibrated_meta"]["ce_nats"]["32"]["mean"]
    cont_meta_32 = s1["same_substrate_continuous_meta"]["ce_nats"]["32"]["mean"]
    dec_32 = s1["decorrelated_naive"]["ce_nats"]["32"]["mean"]

    if same_naive_32 < 3.0:
        failures.append(f"exp1 same_substrate_naive m=32 failed to diverge: {same_naive_32:.3f}")
    if dist_naive_32 < 5.0:
        failures.append(f"exp1 distilled_naive m=32 failed to diverge: {dist_naive_32:.3f}")
    if same_meta_32 < h_x_given_u - 0.02 or cont_meta_32 < h_x_given_u - 0.02:
        failures.append(
            f"exp1 meta m=32 fell below H(X|U): hard={same_meta_32:.4f}, cont={cont_meta_32:.4f}"
        )
    if dec_32 > 0.05:
        failures.append(f"exp1 decorrelated_naive m=32 failed to converge: {dec_32:.4f}")

    print(
        f"[OK] exp1: checked {n_runs} (seed,m) cells (per-seed C10 passed) | "
        f"max MI - I(X;U) (hard/cont/distill) = "
        f"{max_same_meta_excess:+.4f}/{max_cont_meta_excess:+.4f}/{max_distill_meta_excess:+.4f} | "
        f"min C8a margin (same/cloned/dist) = {min_c8a_same:+.4f}/{min_c8a_cloned:+.4f}/{min_c8a_distill:+.4f} | "
        f"CE(32): same={same_naive_32:.2f}, dist={dist_naive_32:.2f}, cont_meta={cont_meta_32:.3f}, decorr={dec_32:.4f}"
    )


def audit_exp2(failures: list[str]) -> None:
    exp2 = load("exp2.json")
    n_2a_cells = 0
    max_c22_dev = 0.0
    max_c24b_dev = 0.0
    max_c23_dev = 0.0
    max_sound_fa = 0.0

    for run in exp2["runs"]:
        seed = run["seed"]
        p2a = run["part_2a"]
        curves = p2a["curves"]
        p0_emp = p2a["p0_emp"]

        # C25 interior turning-point check for all three alpha operating points
        for a_key in ("alpha_0.01", "alpha_0.05", "alpha_0.15"):
            tp = int(p2a["emp_rates"][a_key]["turning_point_D"])
            if not (1 <= tp < 128):
                failures.append(f"exp2a C25 turning point out of range: seed={seed} {a_key} D={tp}")

        for d_str, cell in curves["sound_witness_join"].items():
            n_2a_cells += 1
            max_sound_fa = max(max_sound_fa, cell["false_alarm"])
            if cell["false_alarm"] != 0.0:
                failures.append(
                    f"exp2a C20 violation: sound_witness_join FA={cell['false_alarm']} seed={seed} d={d_str}"
                )
        for d_str, cell in curves["sound_witness_sybil_flood"].items():
            max_sound_fa = max(max_sound_fa, cell["false_alarm"])
            if cell["false_alarm"] != 0.0:
                failures.append(
                    f"exp2a C19/C20 live Sybil violation: FA={cell['false_alarm']} seed={seed} d={d_str}"
                )

        for key in ("unilateral_alpha_0.01", "unilateral_alpha_0.05", "unilateral_alpha_0.15"):
            for d_str, cell in curves[key].items():
                dev = abs(cell["error"] - cell["lean_theory"])
                max_c22_dev = max(max_c22_dev, dev)
                if dev > 0.035:
                    failures.append(
                        f"exp2a C22 deviation > 0.035: {key} seed={seed} d={d_str} "
                        f"emp={cell['error']:.4f} theory={cell['lean_theory']:.4f}"
                    )

        for d_str, cell in curves["fixed_quorum_k3_alpha_0.05"].items():
            dev = abs(cell["error"] - cell["lean_theory"])
            max_c24b_dev = max(max_c24b_dev, dev)
            if dev > 0.035:
                failures.append(
                    f"exp2a C24b deviation > 0.035: seed={seed} d={d_str} "
                    f"emp={cell['error']:.4f} theory={cell['lean_theory']:.4f}"
                )

        # C23 unsound incumbent check (non-zero floor p0 * alpha_mono ≈ 0.035 at d = 128)
        for d_str, cell in curves["sound_witness_unsound_incumbent"].items():
            dev = abs(cell["error"] - cell["lean_theory"])
            max_c23_dev = max(max_c23_dev, dev)
            if dev > 0.025:
                failures.append(
                    f"exp2a C23 deviation > 0.025: seed={seed} d={d_str} "
                    f"emp={cell['error']:.4f} theory={cell['lean_theory']:.4f}"
                )

        # C13b observed-pool Sybil check: s_sybil >= tau_obs and error == p0_emp identically
        for d_str, cell in curves["prop_quorum_sybil_alpha_0.05"].items():
            if int(d_str) >= 1:
                if cell["s_sybil"] < cell["tau_obs"]:
                    failures.append(
                        f"exp2a C13b observed-pool hypothesis broken: seed={seed} d={d_str}"
                    )
                if abs(cell["error"] - p0_emp) > 1e-9:
                    failures.append(
                        f"exp2a C13b Sybil collapse mismatch: seed={seed} d={d_str} "
                        f"err={cell['error']:.4f} != p0={p0_emp:.4f}"
                    )

        # C21b blind-spot sound join error >= exact empirical blind-spot floor
        for d_str, cell in curves["sound_witness_blind_spot"].items():
            if cell["error"] < cell["blind_spot_floor"] - 1e-9:
                failures.append(
                    f"exp2a C21b floor violation: seed={seed} d={d_str} "
                    f"err={cell['error']:.4f} < floor={cell['blind_spot_floor']:.4f}"
                )

    s2a = exp2["summary_2a"]["curves"]
    if s2a["unilateral_alpha_0.05"]["128"]["error"]["mean"] < 0.65:
        failures.append("exp2a C24a unilateral alpha=0.05 failed to paralyze toward p0")
    if s2a["fixed_quorum_k3_alpha_0.05"]["128"]["error"]["mean"] < 0.55:
        failures.append("exp2a C24b fixed k=3 quorum failed to paralyze toward p0")
    if s2a["prop_quorum_honest_alpha_0.05"]["128"]["error"]["mean"] > 0.01:
        failures.append("exp2a C24c honest proportional quorum failed to converge")
    if s2a["sound_witness_join"]["128"]["error"]["mean"] > 0.005:
        failures.append("exp2a C21 sound witness join failed to converge")
    if s2a["sound_witness_unsound_incumbent"]["128"]["error"]["mean"] < 0.025:
        failures.append("exp2a C23 unsound incumbent floor unexpectedly vanished")

    # Part 2B: Route-Then-Verify C20, C26a (incl. exact B17 ordering), C26b
    n_2b_cells = 0
    max_c26a_pguess_excess = -1e9
    max_c26a_card_excess = -1e9
    max_b17_order_violation = -1e9
    for run in exp2["runs"]:
        seed = run["seed"]
        p2b = run["part_2b"]
        for arm in ("unrouted_sound", "top_r_neural_rtv"):
            if p2b[arm]["false_alarm_rate"] != 0.0:
                failures.append(f"exp2b live {arm} FA != 0: seed={seed}")
        unr = p2b["unrouted_sound"]
        if unr["detection_rate"] > unr["c26b_bound"] + 0.025:
            failures.append(
                f"exp2b C26b violation: seed={seed} det={unr['detection_rate']:.4f} > {unr['c26b_bound']:.4f}"
            )
        for b_str, cell in p2b["by_b"].items():
            n_2b_cells += 1
            if cell["false_alarm_rate"] != 0.0:
                failures.append(
                    f"exp2b C20 live RTV FA != 0: seed={seed} b={b_str} FA={cell['false_alarm_rate']}"
                )
            b17_diff = cell["c26a_pguess_bound"] - cell["c26a_card_bound"]
            max_b17_order_violation = max(max_b17_order_violation, b17_diff)
            if b17_diff > 1e-12:
                failures.append(
                    f"exp2b B17/C26a ordering violation: seed={seed} b={b_str} "
                    f"r*P_guess={cell['c26a_pguess_bound']:.6f} > r*2^b/K={cell['c26a_card_bound']:.6f}"
                )
            ex_pg = cell["detection_rate"] - cell["c26a_pguess_bound"]
            ex_cd = cell["detection_rate"] - cell["c26a_card_bound"]
            max_c26a_pguess_excess = max(max_c26a_pguess_excess, ex_pg)
            max_c26a_card_excess = max(max_c26a_card_excess, ex_cd)
            if ex_pg > 0.025:
                failures.append(
                    f"exp2b C26a pGuess bound violation: seed={seed} b={b_str} "
                    f"det={cell['detection_rate']:.4f} > {cell['c26a_pguess_bound']:.4f}"
                )
            if ex_cd > 0.025:
                failures.append(
                    f"exp2b C26a card bound violation: seed={seed} b={b_str} "
                    f"det={cell['detection_rate']:.4f} > {cell['c26a_card_bound']:.4f}"
                )

    s2b = exp2["summary_2b"]
    rtv_b5 = s2b["by_b"]["5"]["detection_rate"]["mean"]
    unr_det = s2b["unrouted_sound"]["detection_rate"]["mean"]
    bonf_det = s2b["direct_bonferroni"]["detection_rate"]["mean"]
    bonf_fa = s2b["direct_bonferroni"]["false_alarm_rate"]["mean"]
    uncorr_fa = s2b["direct_uncorrected"]["false_alarm_rate"]["mean"]
    if rtv_b5 < 15.0 * unr_det:
        failures.append(f"exp2b RTV b=5 lift too small: {rtv_b5:.3f} vs unrouted {unr_det:.3f}")

    print(
        f"[OK] exp2a: checked {n_2a_cells} live sound cells (max FA = {max_sound_fa:.4f}) | "
        f"max |emp - Lean| (C22/C24b/C23) = {max_c22_dev:.4f}/{max_c24b_dev:.4f}/{max_c23_dev:.4f} | "
        f"d=128 err: unilat05={s2a['unilateral_alpha_0.05']['128']['error']['mean']:.3f}, "
        f"k3={s2a['fixed_quorum_k3_alpha_0.05']['128']['error']['mean']:.3f}, "
        f"prop={s2a['prop_quorum_honest_alpha_0.05']['128']['error']['mean']:.4f}, "
        f"sound={s2a['sound_witness_join']['128']['error']['mean']:.4f}, "
        f"inc05={s2a['sound_witness_unsound_incumbent']['128']['error']['mean']:.3f}"
    )
    print(
        f"[OK] exp2b: checked {n_2b_cells} live routed cells (all FA=0, max B17 diff={max_b17_order_violation:+.4f}) | "
        f"max det - C26a (pGuess/card) = {max_c26a_pguess_excess:+.4f}/{max_c26a_card_excess:+.4f} | "
        f"unrouted={unr_det:.3f}, RTV(b=5)={rtv_b5:.3f}, "
        f"direct_bonf=(det={bonf_det:.3f}, FA={bonf_fa:.3f}), direct_uncorr_FA={uncorr_fa:.3f}"
    )


def audit_exp3(failures: list[str]) -> None:
    exp3 = load("exp3.json")
    cfg = exp3["config"]
    c9_ceil = float(cfg["c9_total_mi_ceiling_nats"])
    c9_floor = float(cfg["c9_residual_entropy_floor_nats"])

    n_3a_cells = 0
    max_c9_mi_excess = -1e9
    min_c9_ce_margin = 1e9
    n_3b_hub = 0
    max_c27_excess = -1e9
    max_c27_pinsker = -1e9

    for run in exp3["runs"]:
        seed = run["seed"]
        for n_str, cell in run["part_3a"]["proxy_rlvr"].items():
            n_3a_cells += 1
            ex_mi = cell["real_mi_nats"] - c9_ceil
            ce_margin = cell["real_ce_nats"] - c9_floor
            max_c9_mi_excess = max(max_c9_mi_excess, ex_mi)
            min_c9_ce_margin = min(min_c9_ce_margin, ce_margin)
            if ex_mi > 0.035:
                failures.append(
                    f"exp3a C9 MI violation: seed={seed} n={n_str} "
                    f"real_MI={cell['real_mi_nats']:.4f} > C9={c9_ceil:.4f}"
                )
            if ce_margin < -0.035:
                failures.append(
                    f"exp3a C9 CE floor violation: seed={seed} n={n_str} "
                    f"real_CE={cell['real_ce_nats']:.4f} < floor={c9_floor:.4f}"
                )

        for m_str, arms in run["part_3b"]["delegation_by_m"].items():
            n_3b_hub += 1
            m = int(m_str)
            bound = LN2 / float(m)
            a1 = arms["arm1_non_delegated_hub"]
            ex_avg = a1["mean_site_mi_nats"] - bound
            pinsker_ex = (a1["mean_site_accuracy"] - 0.5) - math.sqrt(bound / 2.0)
            max_c27_excess = max(max_c27_excess, ex_avg)
            max_c27_pinsker = max(max_c27_pinsker, pinsker_ex)
            if ex_avg > 0.025:
                failures.append(
                    f"exp3b C27/C28 Arm 1 violation: seed={seed} m={m} "
                    f"mean_MI={a1['mean_site_mi_nats']:.4f} > ln2/m={bound:.4f}"
                )
            if pinsker_ex > 0.025:
                failures.append(
                    f"exp3b C27 Pinsker violation: seed={seed} m={m} "
                    f"excess_acc={a1['mean_site_accuracy'] - 0.5:.4f} > sqrt(ln2/(2m))={math.sqrt(bound/2.0):.4f}"
                )
            for arm_name in ("arm2_delegated_protocol", "arm3_delegated_hub_ctrl"):
                if arms[arm_name]["min_site_mi_nats"] < 0.65:
                    failures.append(
                        f"exp3b C28 {arm_name} failed full recovery: seed={seed} m={m} "
                        f"min_MI={arms[arm_name]['min_site_mi_nats']:.4f}"
                    )

        c29 = run["part_3b"]["c29_coupled"]
        if c29["local_only"]["mi_nats"] > 0.02:
            failures.append(
                f"exp3b C29 local_only leaked MI: seed={seed} MI={c29['local_only']['mi_nats']:.4f}"
            )
        if c29["with_1bit_broadcast"]["mi_nats"] < 0.65:
            failures.append(
                f"exp3b C29 +1bit failed recovery: seed={seed} MI={c29['with_1bit_broadcast']['mi_nats']:.4f}"
            )

    s3a = exp3["summary_3a"]
    proxy_64 = s3a["proxy_rlvr"]["64"]["proxy_mi_nats"]["mean"]
    real_64 = s3a["proxy_rlvr"]["64"]["real_mi_nats"]["mean"]
    grd_64 = s3a["external_grounded"]["64"]["real_mi_nats"]["mean"]
    if proxy_64 < 2.2:
        failures.append(f"exp3a proxy_MI(n=64) did not saturate proxy: {proxy_64:.3f}")
    if grd_64 < c9_ceil + 0.55:
        failures.append(
            f"exp3a external_grounded(n=64) failed to break past C9: {grd_64:.3f} vs {c9_ceil:.3f}"
        )

    print(
        f"[OK] exp3a: checked {n_3a_cells} proxy cells | "
        f"max real_MI - C9 = {max_c9_mi_excess:+.4f} nats | "
        f"min real_CE - floor = {min_c9_ce_margin:+.4f} nats | "
        f"n=64: proxy_MI={proxy_64:.3f}, proxy->real={real_64:.3f} (<= {c9_ceil:.3f}), grounded={grd_64:.3f}"
    )
    print(
        f"[OK] exp3b: checked {n_3b_hub} hub cells | "
        f"max Arm1 mean_MI - (ln2)/m = {max_c27_excess:+.4f} nats | "
        f"max Pinsker excess = {max_c27_pinsker:+.4f} | "
        f"all Arm2/Arm3 delegated sites >= 0.65 nats; C29 local <= 0.02, +1bit >= 0.65"
    )


def main() -> int:
    failures: list[str] = []
    audit_exp1(failures)
    audit_exp2(failures)
    audit_exp3(failures)

    if failures:
        print("\nFAILURES:", file=sys.stderr)
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1
    print("All Paper 3 empirical bound audits passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
