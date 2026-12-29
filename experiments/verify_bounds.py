#!/usr/bin/env -S uv run --python 3.12 --with numpy
"""Mechanically audit every empirical run in ``experiments/results/exp{1,2,3}.json``
against the Lean 4 conservation bounds, exact Pinsker upper bounds, and
Prediction 1–3 falsifier checks.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

RESULTS_DIR = Path(__file__).resolve().parent / "results"
H4 = math.log(4.0)


def load(name: str) -> dict[str, Any]:
    path = RESULTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Missing required result artifact: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> int:
    failures: list[str] = []

    # 1. Audit Experiment 1: all 200 runs <= ln 4 + MC tol, plus Prediction 1 separations
    exp1 = load("exp1.json")
    n_exp1 = 0
    max_e1_excess = -1e9
    for run in exp1["runs"]:
        n_exp1 += 1
        excess = run["metrics"]["mi_nats"] - H4
        max_e1_excess = max(max_e1_excess, excess)
        if excess > 0.02:
            failures.append(
                f"exp1 entropy overflow: {run['architecture']} {run['template']} "
                f"k={run['k']} seed={run['seed']} MI={run['metrics']['mi_nats']:.4f}"
            )
    s1 = exp1["summary"]
    tr_ctr_64 = s1["2L-Transformer"]["CTR"]["64"]["mi_nats"]["mean"]
    ssm2_ctr_32 = s1["2L-DiagSSM"]["CTR"]["32"]["mi_nats"]["mean"]
    ssm2_rtc_32 = s1["2L-DiagSSM"]["RTC"]["32"]["mi_nats"]["mean"]
    ssm1_rtc_32 = s1["1L-DiagSSM"]["RTC"]["32"]["mi_nats"]["mean"]
    birnn_ctr_16 = s1["1L-BilinearRNN"]["CTR"]["16"]["mi_nats"]["mean"]
    birnn_rtc_16 = s1["1L-BilinearRNN"]["RTC"]["16"]["mi_nats"]["mean"]
    kv_ctr_64 = s1["2L-Tr-FixedKV5"]["CTR"]["64"]["mi_nats"]["mean"]
    if tr_ctr_64 < 1.35:
        failures.append(f"exp1 2L-Transformer CTR k=64 collapsed: {tr_ctr_64:.3f}")
    if ssm2_rtc_32 < 1.30 or ssm2_rtc_32 < 10.0 * max(ssm2_ctr_32, 1e-6):
        failures.append(
            f"exp1 2L-DiagSSM k=32 failed RTC split: CTR={ssm2_ctr_32:.3f}, RTC={ssm2_rtc_32:.3f}"
        )
    if ssm1_rtc_32 > 0.20:
        failures.append(f"exp1 1L-DiagSSM RTC k=32 unexpectedly high: {ssm1_rtc_32:.3f}")
    if birnn_rtc_16 < 1.30 or birnn_rtc_16 < 2.0 * max(birnn_ctr_16, 1e-6):
        failures.append(
            f"exp1 1L-BilinearRNN k=16 failed RTC split: CTR={birnn_ctr_16:.3f}, RTC={birnn_rtc_16:.3f}"
        )
    if kv_ctr_64 > 0.10:
        failures.append(f"exp1 2L-Tr-FixedKV5 CTR k=64 failed to re-collapse: {kv_ctr_64:.3f}")
    print(
        f"[OK] exp1: checked {n_exp1} runs (max MI - ln 4 = {max_e1_excess:+.4f} nats); "
        f"2L-Tr CTR(64)={tr_ctr_64:.3f}, 2L-SSM(32)={ssm2_ctr_32:.3f}->{ssm2_rtc_32:.3f}, "
        f"1L-SSM RTC(32)={ssm1_rtc_32:.3f}, 1L-BiRNN(16)={birnn_ctr_16:.3f}->{birnn_rtc_16:.3f}, "
        f"FixedKV5(64)={kv_ctr_64:.3f}"
    )

    # 2. Audit Experiment 2: exact Lean MI ceiling AND exact per-run Pinsker upper bound
    exp2 = load("exp2.json")
    n_exp2 = 0
    max_excess_e2 = -1e9
    max_pinsker_e2 = -1e9
    for run in exp2["runs"]:
        n_exp2 += 1
        mi = run["metrics"]["mi_nats"]
        exc_acc = run["metrics"]["excess_accuracy"]
        bound = run["lean_bound_nats"]
        excess = mi - bound
        pinsker_excess = exc_acc - math.sqrt(bound / 2.0)
        max_excess_e2 = max(max_excess_e2, excess)
        max_pinsker_e2 = max(max_pinsker_e2, pinsker_excess)
        if excess > 0.02:
            failures.append(
                f"exp2 MI bound violation: C={run['capacity_bits']}b b={run['b']} "
                f"seed={run['seed']} MI={mi:.4f} > bound={bound:.4f}"
            )
        if pinsker_excess > 0.02:
            failures.append(
                f"exp2 Pinsker violation: C={run['capacity_bits']}b b={run['b']} "
                f"seed={run['seed']} excess_acc={exc_acc:.4f} > sqrt(bound/2)={math.sqrt(bound / 2.0):.4f}"
            )
        if run["n_distinct_codes"] > (4 ** run["n_slots"]):
            failures.append(f"exp2 alphabet overflow: {run['n_distinct_codes']}")
    print(
        f"[OK] exp2: checked {n_exp2} discrete runs "
        f"(max MI - Lean bound = {max_excess_e2:+.4f} nats; "
        f"max excess_acc - sqrt(bound/2) = {max_pinsker_e2:+.4f})"
    )

    # 3. Audit Experiment 3: exact Lean C/k + exact Pinsker on discrete_8bit,
    #    and per-seed calibration consistency on frozen_weights
    exp3 = load("exp3.json")
    n_d8 = 0
    max_excess_d8 = -1e9
    max_pinsker_d8 = -1e9
    for run in exp3["runs"]["discrete_8bit"]:
        if run["tc_mode"] != "zero_tc":
            continue
        n_d8 += 1
        mi = run["metrics"]["mi_nats"]
        exc_acc = run["metrics"]["excess_accuracy"]
        bound = run["lean_zero_tc_bound"]
        excess = mi - bound
        pinsker_excess = exc_acc - math.sqrt(bound / 2.0)
        max_excess_d8 = max(max_excess_d8, excess)
        max_pinsker_d8 = max(max_pinsker_d8, pinsker_excess)
        if excess > 0.02:
            failures.append(
                f"exp3 discrete_8bit zero_tc violation: k={run['k']} "
                f"seed={run['seed']} MI={mi:.4f} > bound={bound:.4f}"
            )
        if pinsker_excess > 0.02:
            failures.append(
                f"exp3 discrete_8bit Pinsker violation: k={run['k']} "
                f"seed={run['seed']} excess_acc={exc_acc:.4f} > sqrt(bound/2)={math.sqrt(bound / 2.0):.4f}"
            )
    print(
        f"[OK] exp3 discrete_8bit zero_tc: checked {n_d8} runs "
        f"(max MI - Lean C/k = {max_excess_d8:+.4f} nats; "
        f"max excess_acc - sqrt(C/(2k)) = {max_pinsker_d8:+.4f})"
    )

    # Calibration-consistency diagnostic across every individual frozen_weights zero_tc run
    n_fw_zero = 0
    max_fw_cal_gap = -1e9
    for run in exp3["runs"]["frozen_weights"]:
        if run["tc_mode"] != "zero_tc":
            continue
        n_fw_zero += 1
        mi_hat = max(0.0, run["metrics"]["mi_nats"])
        exc_acc = run["metrics"]["excess_accuracy"]
        gap = exc_acc - math.sqrt(mi_hat / 2.0)
        max_fw_cal_gap = max(max_fw_cal_gap, gap)
        if gap > 0.03:
            failures.append(
                f"exp3 frozen_weights calibration inconsistency: k={run['k']} "
                f"seed={run['seed']} excess_acc={exc_acc:.4f} > sqrt(MI_hat/2)={math.sqrt(mi_hat / 2.0):.4f}"
            )
    print(
        f"[OK] exp3 frozen_weights zero_tc: checked {n_fw_zero} individual runs "
        f"(calibration consistency max excess_acc - sqrt(MI_hat/2) = {max_fw_cal_gap:+.4f})"
    )

    if failures:
        print("\nFAILURES:", file=sys.stderr)
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1
    print("All empirical bound audits passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
