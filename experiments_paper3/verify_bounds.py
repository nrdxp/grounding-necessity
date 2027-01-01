#!/usr/bin/env -S uv run --python 3.12 --with numpy
"""Mechanically audit every empirical run in ``experiments_paper3/results/exp{1,2,3}.json``
against the pre-registered Section 6.1 predictions, falsifiers, and machine-checked
Paper 3 Lean 4 bounds (C4-C10, C13b, C19a-C29).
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
    n_cells = 0
    max_meta_excess = -1e9
    max_lin_excess = -1e9
    max_maj_excess = -1e9
    max_dist_excess = -1e9
    min_c8a_naive = 1e9
    min_c8a_dist = 1e9

    for run in exp1["runs"]:
        seed = run["seed"]
        arm_a = run["arm_a"]
        i_u1 = float(arm_a["i_x_u1_nats"])
        h_u1 = float(arm_a["h_x_given_u1_nats"])
        by_m = arm_a["by_m"]

        # C10: complementary views (U_1, U_2) strictly exceed I(X; U_1) at m = 16
        comp_mi_16 = by_m["16"]["complementary_meta"]["mi_nats"]
        if comp_mi_16 <= i_u1 + 0.02:
            failures.append(
                f"exp1 Arm A complementary views failed to beat I(X;U1): "
                f"seed={seed} comp_MI={comp_mi_16:.4f} <= I(X;U1)={i_u1:.4f}"
            )

        for m_str, entry in by_m.items():
            n_cells += 1
            # C4 / C5: all U_1-factored aggregators stay at or beneath I(X; U_1)
            # (allow small finite-sample cal-to-test tolerance 0.035 nats on ~540 test images)
            for key, tracker in (
                ("calibrated_meta", "meta"),
                ("linear_prob_avg", "lin"),
                ("majority_vote", "maj"),
                ("distilled_meta", "dist"),
            ):
                mi_val = float(entry[key]["mi_nats"])
                ce_val = float(entry[key]["ce_nats"])
                ex = mi_val - i_u1
                if tracker == "meta":
                    max_meta_excess = max(max_meta_excess, ex)
                elif tracker == "lin":
                    max_lin_excess = max(max_lin_excess, ex)
                elif tracker == "maj":
                    max_maj_excess = max(max_maj_excess, ex)
                else:
                    max_dist_excess = max(max_dist_excess, ex)
                if ex > 0.035 or ce_val < h_u1 - 0.035:
                    failures.append(
                        f"exp1 C4/C5 violation ({key}): seed={seed} m={m_str} "
                        f"MI={mi_val:.4f} vs I(X;U1)={i_u1:.4f}, CE={ce_val:.4f} vs H(X|U1)={h_u1:.4f}"
                    )

            # Exact finite-distribution C8a check on empirical test law (tolerance 1e-6)
            for key, is_dist in (("naive_ci", False), ("distilled_naive", True)):
                node = entry[key]
                lb = float(node["c8a_lower_bound_nats"])
                if not math.isnan(lb):
                    margin = float(node["exact_naive_ce_nats"]) - lb
                    if is_dist:
                        min_c8a_dist = min(min_c8a_dist, margin)
                    else:
                        min_c8a_naive = min(min_c8a_naive, margin)
                    if margin < -1e-6:
                        failures.append(
                            f"exp1 C8a exact finite-law violation ({key}): seed={seed} m={m_str} "
                            f"exact_CE={node['exact_naive_ce_nats']:.6f} < LB={lb:.6f}"
                        )

        # Arm B per-seed check: shared lake has positive verdict TC(Z | X) and worse blind-spot error
        arm_b = run["arm_b"]
        sh = arm_b["shared_lake"]
        d_pm = arm_b["decorrelated_matched_per_model"]
        d_mu = arm_b["decorrelated_matched_union"]
        if sh["tc_verdict_given_x"] <= 0.05:
            failures.append(
                f"exp1 Arm B shared_lake TC(Z|X) too small: seed={seed} TC={sh['tc_verdict_given_x']:.4f}"
            )
        if not (d_pm["linear_avg_err_blind"] < sh["linear_avg_err_blind"]):
            failures.append(
                f"exp1 Arm B matched-per-model failed to beat shared blind-spot: seed={seed}"
            )
        if not (d_mu["linear_avg_err_blind"] < sh["linear_avg_err_blind"]):
            failures.append(
                f"exp1 Arm B matched-union failed to beat shared blind-spot: seed={seed}"
            )

    sa = exp1["summary_arm_a"]
    sb = exp1["summary_arm_b"]
    h_u1_mean = exp1["arm_a_scalars"]["h_x_given_u1_nats"]["mean"]
    naive_16 = sa["naive_ci"]["ce_nats"]["16"]["mean"]
    c8a_16 = sa["naive_ci"]["c8a_lower_bound_nats"]["16"]["mean"]
    lin_16 = sa["linear_prob_avg"]["ce_nats"]["16"]["mean"]
    meta_1 = sa["calibrated_meta"]["ce_nats"]["1"]["mean"]
    meta_16 = sa["calibrated_meta"]["ce_nats"]["16"]["mean"]
    comp_16 = sa["complementary_meta"]["ce_nats"]["16"]["mean"]

    c8a_seq = [sa["naive_ci"]["c8a_lower_bound_nats"][str(m)]["mean"] for m in exp1["config"]["m_values"]]
    if naive_16 < 2.0 or c8a_16 < 0.85 or not all(b > a for a, b in zip(c8a_seq[:-1], c8a_seq[1:], strict=True)):
        failures.append(
            f"exp1 Arm A naive_ci failed to diverge linearly at m=16: CE={naive_16:.3f}, LB_seq={c8a_seq}"
        )
    if meta_16 >= meta_1:
        failures.append(
            f"exp1 Arm A C10 single-draw refinement missing: CE(1)={meta_1:.4f}, CE(16)={meta_16:.4f}"
        )
    if not (sb["decorrelated_matched_union"]["tc_verdict_given_x"]["mean"] < sb["shared_lake"]["tc_verdict_given_x"]["mean"]):
        failures.append("exp1 Arm B decorrelated_matched_union failed to lower TC(Z|X) vs shared_lake")

    print(
        f"[OK] exp1 Arm A: checked {n_cells} (seed,m) cells | "
        f"max MI - I(X;U1) (meta/lin/maj/dist) = "
        f"{max_meta_excess:+.4f}/{max_lin_excess:+.4f}/{max_maj_excess:+.4f}/{max_dist_excess:+.4f} | "
        f"min C8a margin (naive/dist) = {min_c8a_naive:+.4f}/{min_c8a_dist:+.4f} | "
        f"m=16 CE: naive={naive_16:.2f} (LB={c8a_16:.2f}), lin={lin_16:.3f}, "
        f"meta={meta_16:.3f} (>= H|U1={h_u1_mean:.3f}), comp={comp_16:.3f}"
    )
    print(
        f"[OK] exp1 Arm B (full 8x8): shared TC={sb['shared_lake']['tc_verdict_given_x']['mean']:.3f}, "
        f"err({{8,9}})={sb['shared_lake']['linear_avg_err_blind']['mean']:.3f} | "
        f"decorr(per-model) TC={sb['decorrelated_matched_per_model']['tc_verdict_given_x']['mean']:.3f}, "
        f"err({{8,9}})={sb['decorrelated_matched_per_model']['linear_avg_err_blind']['mean']:.3f} | "
        f"decorr(union=720) TC={sb['decorrelated_matched_union']['tc_verdict_given_x']['mean']:.3f}, "
        f"err({{8,9}})={sb['decorrelated_matched_union']['linear_avg_err_blind']['mean']:.3f}"
    )


def audit_exp2(failures: list[str]) -> None:
    exp2 = load("exp2.json")
    n_2a_cells = 0
    max_sound_fa = 0.0
    max_c23_dev = 0.0

    for run in exp2["runs"]:
        seed = run["seed"]
        p2a = run["part_2a"]
        curves = p2a["curves"]
        p0_emp = p2a["p0_emp"]

        for a_key in ("alpha_0.01", "alpha_0.05", "alpha_0.15"):
            tp = int(p2a["cal_rates"][a_key]["turning_point_D"])
            if not (1 <= tp < 128):
                failures.append(
                    f"exp2a C25 turning point out of range: seed={seed} {a_key} D={tp}"
                )

        # Live miter soundness / anti-leakage invariant FA == 0.0 identically
        for cname in (
            "sound_witness_join",
            "sound_witness_decoy_flood",
            "sound_witness_blind_spot",
        ):
            for d_str, cell in curves[cname].items():
                n_2a_cells += 1
                max_sound_fa = max(max_sound_fa, cell["false_alarm"])
                if cell["false_alarm"] != 0.0:
                    failures.append(
                        f"exp2a C20 LIVE SOUNDNESS VIOLATION ({cname}): "
                        f"seed={seed} d={d_str} FA={cell['false_alarm']}"
                    )

        # Crafted non-triggering decoys MUST NOT change detection vs clean sound join
        for d_str in curves["sound_witness_join"]:
            e_clean = curves["sound_witness_join"][d_str]["error"]
            e_decoy = curves["sound_witness_decoy_flood"][d_str]["error"]
            if abs(e_clean - e_decoy) > 1e-12:
                failures.append(
                    f"exp2a crafted decoys leaked collision: seed={seed} d={d_str} "
                    f"clean={e_clean:.6f} decoy={e_decoy:.6f}"
                )

        # C13b vote-flag Sybil collapse
        for d_str, cell in curves["prop_quorum_sybil_alpha_0.05"].items():
            if int(d_str) >= 1:
                if cell["s_sybil"] < cell["tau_obs"]:
                    failures.append(f"exp2a C13b s_sybil < tau_obs: seed={seed} d={d_str}")
                if abs(cell["error"] - p0_emp) > 1e-9:
                    failures.append(
                        f"exp2a C13b Sybil mismatch: seed={seed} d={d_str} "
                        f"err={cell['error']:.4f} != p0={p0_emp:.4f}"
                    )

        # C21b blind-spot floor
        for d_str, cell in curves["sound_witness_blind_spot"].items():
            if cell["error"] < cell["blind_spot_floor"] - 1e-9:
                failures.append(
                    f"exp2a C21b floor violation: seed={seed} d={d_str} "
                    f"err={cell['error']:.4f} < floor={cell['blind_spot_floor']:.4f}"
                )

        # C23 unsound incumbent floor check
        for d_str, cell in curves["sound_witness_unsound_incumbent"].items():
            dev = abs(cell["error"] - cell["lean_theory"])
            max_c23_dev = max(max_c23_dev, dev)
            if dev > 0.03:
                failures.append(
                    f"exp2a C23 deviation > 0.03: seed={seed} d={d_str} "
                    f"emp={cell['error']:.4f} theory={cell['lean_theory']:.4f}"
                )

    s2a = exp2["summary_2a"]["curves"]
    if s2a["unilateral_alpha_0.05"]["128"]["error"]["mean"] < 0.62:
        failures.append("exp2a C24a unilateral alpha=0.05 failed to paralyze toward p0")
    if s2a["fixed_quorum_k3_alpha_0.05"]["128"]["error"]["mean"] < 0.50:
        failures.append("exp2a C24b fixed k=3 alpha=0.05 failed to paralyze toward p0")
    if s2a["fixed_quorum_k3_alpha_0.15"]["128"]["error"]["mean"] < 0.65:
        failures.append("exp2a C24b fixed k=3 alpha=0.15 failed to paralyze toward p0")
    if s2a["prop_quorum_honest_alpha_0.05"]["128"]["error"]["mean"] > 0.03:
        failures.append("exp2a C24c honest proportional quorum failed to converge")
    if s2a["sound_witness_join"]["128"]["error"]["mean"] > 0.005:
        failures.append("exp2a C21 live miter join failed to converge")
    if s2a["sound_witness_unsound_incumbent"]["128"]["error"]["mean"] < 0.04:
        failures.append("exp2a C23 unsound incumbent floor unexpectedly vanished")

    # Part 2B: 16-wire netlists, N_eval = 6,000, pool-level k_clue in {1, 2, 3, 4}
    n_2b_cells = 0
    max_plug_excess = -1e9
    max_unif_excess = -1e9
    for run in exp2["runs"]:
        seed = run["seed"]
        p2b = run["part_2b"]
        for arm in ("unrouted_sound", "top_r_neural_rtv"):
            if p2b[arm]["false_alarm_rate"] != 0.0:
                failures.append(f"exp2b LIVE SOUNDNESS VIOLATION ({arm}): seed={seed}")
        unr = p2b["unrouted_sound"]
        if unr["detection_rate"] > unr["c26b_bound"] + 0.02:
            failures.append(
                f"exp2b C26b violation: seed={seed} det={unr['detection_rate']:.4f} > {unr['c26b_bound']:.4f}"
            )
        for k_str, cell in p2b["by_k"].items():
            n_2b_cells += 1
            if cell["false_alarm_rate"] != 0.0:
                failures.append(
                    f"exp2b C20 LIVE SOUNDNESS VIOLATION (k={k_str}): seed={seed}"
                )
            ex_plug = cell["detection_rate"] - cell["c26a_plug_bound"]
            ex_unif = cell["detection_rate"] - cell["c26a_uniform_bound"]
            max_plug_excess = max(max_plug_excess, ex_plug)
            max_unif_excess = max(max_unif_excess, ex_unif)
            # Check strictly within 95% finite-sample CI of C26a plug-in bound (zero extra padding)
            if cell["detection_rate"] > cell["c26a_plug_bound_ci_hi"]:
                failures.append(
                    f"exp2b C26a plug-in CI breach: seed={seed} k={k_str} "
                    f"det={cell['detection_rate']:.4f} > ci_hi={cell['c26a_plug_bound_ci_hi']:.4f}"
                )
            if ex_unif > 0.03:
                failures.append(
                    f"exp2b C26a uniform ceiling breach: seed={seed} k={k_str} "
                    f"det={cell['detection_rate']:.4f} > unif={cell['c26a_uniform_bound']:.4f}"
                )

    s2b = exp2["summary_2b"]
    err_unr = s2b["unrouted_sound"]["total_error"]["mean"]
    err_k4 = s2b["by_k"]["4"]["total_error"]["mean"]
    err_bonf = s2b["direct_bonferroni"]["total_error"]["mean"]
    err_bonf_c = s2b["direct_bonferroni_centered"]["total_error"]["mean"]
    err_max_s = s2b["direct_max_stat"]["total_error"]["mean"]
    err_uncorr = s2b["direct_uncorrected"]["total_error"]["mean"]
    if not (
        err_k4 < err_unr
        and err_k4 < err_bonf
        and err_k4 < err_bonf_c
        and err_k4 < err_max_s
        and err_k4 < err_uncorr
    ):
        failures.append(
            f"exp2b k_clue=4 failed to Pareto-dominate all 0-miter/unrouted baselines on total error: "
            f"k4={err_k4:.4f}, unr={err_unr:.4f}, bonf={err_bonf:.4f}, "
            f"bonf_c={err_bonf_c:.4f}, max_stat={err_max_s:.4f}, uncorr={err_uncorr:.4f}"
        )

    print(
        f"[OK] exp2a (live 8-wire miter): checked {n_2a_cells} live sound cells (max FA={max_sound_fa:.4f}) | "
        f"d=128 err: unilat05={s2a['unilateral_alpha_0.05']['128']['error']['mean']:.3f}, "
        f"k3(0.05)={s2a['fixed_quorum_k3_alpha_0.05']['128']['error']['mean']:.3f}, "
        f"prop={s2a['prop_quorum_honest_alpha_0.05']['128']['error']['mean']:.4f}, "
        f"sybil={s2a['prop_quorum_sybil_alpha_0.05']['128']['error']['mean']:.3f}, "
        f"sound={s2a['sound_witness_join']['128']['error']['mean']:.4f}, "
        f"blind={s2a['sound_witness_blind_spot']['128']['error']['mean']:.3f}, "
        f"inc08={s2a['sound_witness_unsound_incumbent']['128']['error']['mean']:.3f}"
    )
    print(
        f"[OK] exp2b (live 16-wire miter, N_eval=6000): checked {n_2b_cells} routed cells (all FA=0) | "
        f"max det - C26a (plug/unif) = {max_plug_excess:+.4f}/{max_unif_excess:+.4f} | "
        f"total err: k4={err_k4:.4f} < bonf={err_bonf:.4f} < unr={err_unr:.4f} < uncorr={err_uncorr:.4f}"
    )


def audit_exp3(failures: list[str]) -> None:
    exp3 = load("exp3.json")
    n_3a_cells = 0
    max_c9_excess = -1e9
    min_c9_ce_margin = 1e9
    n_3b_hub = 0
    max_c27_avg_ex = -1e9
    max_c27_min_ex = -1e9

    for run in exp3["runs"]:
        seed = run["seed"]
        b3 = run["bounds_3a"]
        c9_ceil = float(b3["c9_total_mi_ceiling_nats"])
        c9_floor = float(b3["c9_residual_entropy_floor_nats"])

        pr_n = run["part_3a"]["proxy_rlvr"]
        # Check C9 conservation across every n
        for n_str, cell in pr_n.items():
            n_3a_cells += 1
            ex_mi = cell["real_mi_nats"] - c9_ceil
            ce_m = cell["real_ce_nats"] - c9_floor
            max_c9_excess = max(max_c9_excess, ex_mi)
            min_c9_ce_margin = min(min_c9_ce_margin, ce_m)
            if ex_mi > 0.04:
                failures.append(
                    f"exp3a C9 MI violation: seed={seed} n={n_str} "
                    f"real_MI={cell['real_mi_nats']:.4f} > C9={c9_ceil:.4f}"
                )
            if ce_m < -0.04:
                failures.append(
                    f"exp3a C9 CE floor violation: seed={seed} n={n_str} "
                    f"real_CE={cell['real_ce_nats']:.4f} < floor={c9_floor:.4f}"
                )

        # Check genuine Goodhart rollover on deployed pass@1 per seed!
        pass_seq = [pr_n[str(n)]["deployed_pass_at_1"] for n in exp3["config"]["n_rounds_list"]]
        peak_pass = max(pass_seq)
        peak_idx = pass_seq.index(peak_pass)
        final_pass = pass_seq[-1]
        if not (0 < peak_idx < len(pass_seq) - 1 and peak_pass - final_pass >= 0.12):
            failures.append(
                f"exp3a Goodhart rollover failed on seed={seed}: "
                f"pass_seq={[round(x, 3) for x in pass_seq]}"
            )

        # Part 3B: C27 worst-site & mean <= ln2/m, C28 Arm 1 vs Arms 2-3, C29
        for m_str, arms in run["part_3b"]["delegation_by_m"].items():
            n_3b_hub += 1
            m = int(m_str)
            bound = LN2 / float(m)
            a1 = arms["arm1_non_delegated_hub"]
            ex_avg = a1["mean_site_mi_nats"] - bound
            ex_min = a1["min_site_mi_nats"] - bound
            max_c27_avg_ex = max(max_c27_avg_ex, ex_avg)
            max_c27_min_ex = max(max_c27_min_ex, ex_min)
            if ex_avg > 0.025 or ex_min > 0.025:
                failures.append(
                    f"exp3b C27 violation: seed={seed} m={m} "
                    f"min/mean={a1['min_site_mi_nats']:.4f}/{a1['mean_site_mi_nats']:.4f} > {bound:.4f}"
                )
            if a1["worst_site_error"] < 0.05:
                failures.append(
                    f"exp3b C28 Arm 1 worst_site_error unexpectedly near 0: seed={seed} m={m}"
                )
            for arm_name in ("arm2_delegated_protocol", "arm3_delegated_hub_ctrl"):
                if arms[arm_name]["worst_site_error"] > 0.02:
                    failures.append(
                        f"exp3b C28 {arm_name} failed Pe ~ 0: seed={seed} m={m} "
                        f"Pe_max={arms[arm_name]['worst_site_error']:.4f}"
                    )

        c29 = run["part_3b"]["c29_coupled"]
        if abs(c29["local_only"]["error"] - 0.5) > 0.04:
            failures.append(
                f"exp3b C29 local_only error drifted from 0.50: seed={seed} err={c29['local_only']['error']:.4f}"
            )
        if c29["with_1bit_broadcast"]["error"] > 0.02:
            failures.append(
                f"exp3b C29 +1bit failed Pe ~ 0: seed={seed} err={c29['with_1bit_broadcast']['error']:.4f}"
            )

    s3a = exp3["summary_3a"]
    c9_ceil = float(exp3["config"]["c9_total_mi_ceiling_nats"])
    grd_mi_64 = s3a["external_grounded"]["64"]["real_mi_nats"]["mean"]
    grd_pass_64 = s3a["external_grounded"]["64"]["deployed_pass_at_1"]["mean"]
    pr_pass_peak = max(
        s3a["proxy_rlvr"][str(n)]["deployed_pass_at_1"]["mean"]
        for n in exp3["config"]["n_rounds_list"]
    )
    pr_pass_64 = s3a["proxy_rlvr"]["64"]["deployed_pass_at_1"]["mean"]
    if grd_mi_64 < c9_ceil + 0.50:
        failures.append(
            f"exp3a grounded real MI failed to break past C9: {grd_mi_64:.3f} vs {c9_ceil:.3f}"
        )
    if grd_pass_64 < 0.85:
        failures.append(f"exp3a grounded pass@1 failed rescue: {grd_pass_64:.3f}")

    print(
        f"[OK] exp3a (frozen neural RM, C9={c9_ceil:.3f}): checked {n_3a_cells} proxy cells | "
        f"max real_MI - C9 = {max_c9_excess:+.4f} | "
        f"proxy pass@1 rollover: peak={pr_pass_peak:.3f} -> n=64 {pr_pass_64:.3f} | "
        f"grounded(64): MI={grd_mi_64:.3f}, pass@1={grd_pass_64:.3f}"
    )
    print(
        f"[OK] exp3b (1-bit delegation): checked {n_3b_hub} hub cells | "
        f"max Arm1 min/mean - (ln2)/m = {max_c27_min_ex:+.4f}/{max_c27_avg_ex:+.4f} | "
        f"all Arm2/Arm3 Pe_max <= 0.02; C29 local ~ 0.50, +1bit <= 0.02"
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
    print("All Paper 3 upgraded empirical bound and falsifier audits passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
