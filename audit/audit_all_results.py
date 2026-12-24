#!/usr/bin/env python3
"""
Unified Single-Source-of-Truth Audit & Metrics Locking Script.
Reads raw per-subject JSON outputs from T004, T005, T006, T006b, T007, T008, T009b, and T009c,
recomputes ALL metrics under the unified strict 5-class confusion-matrix (CM) definition,
computes 3-seed Mean +/- SD, subject-averaged paired bootstrap 95% CIs & exact sign tests,
computes clinical sleep macro-architecture errors (TST, SE%, N3%, REM%),
and exports data_manifest/LOCKED_METRICS_SUMMARY.json for all tables, figures, and manuscript text.
"""

import json
import math
import os
import random
import statistics

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT_DIR, "raw_outputs")
OUT_PATH = os.path.join(ROOT_DIR, "data_manifest", "LOCKED_METRICS_SUMMARY.json")


def metrics_from_cm(cm):
    tot = sum(sum(r) for r in cm)
    if tot == 0:
        return None
    row_sums = [sum(cm[i]) for i in range(5)]
    col_sums = [sum(cm[i][j] for i in range(5)) for j in range(5)]
    f1s = []
    tp_sum = 0
    for i in range(5):
        tp = cm[i][i]
        tp_sum += tp
        denom = row_sums[i] + col_sums[i]
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    po = tp_sum / tot
    pe = sum(row_sums[i] * col_sums[i] for i in range(5)) / (tot * tot)
    kap = (po - pe) / (1.0 - pe) if (1.0 - pe) > 0 else 0.0
    n3_to_w = (cm[3][0] / row_sums[3]) if row_sums[3] > 0 else 0.0

    # Clinical macro-architecture (1 epoch = 30s = 0.5 min)
    t_tib = tot * 0.5
    t_tst = sum(row_sums[1:]) * 0.5
    p_tst = sum(col_sums[1:]) * 0.5
    t_se = (t_tst / t_tib * 100.0) if t_tib > 0 else 0.0
    p_se = (p_tst / t_tib * 100.0) if t_tib > 0 else 0.0
    t_n3p = (row_sums[3] * 0.5 / t_tst * 100.0) if t_tst > 0 else 0.0
    p_n3p = (col_sums[3] * 0.5 / p_tst * 100.0) if p_tst > 0 else 0.0
    t_remp = (row_sums[4] * 0.5 / t_tst * 100.0) if t_tst > 0 else 0.0
    p_remp = (col_sums[4] * 0.5 / p_tst * 100.0) if p_tst > 0 else 0.0
    return {
        "n_epochs": tot,
        "acc": po,
        "f1": sum(f1s) / 5.0,
        "f1_per_stage": f1s,
        "kap": kap,
        "n3_to_w": n3_to_w,
        "t_tst": t_tst, "p_tst": p_tst,
        "t_se": t_se, "p_se": p_se,
        "t_n3p": t_n3p, "p_n3p": p_n3p,
        "t_remp": t_remp, "p_remp": p_remp,
    }


def exact_sign_p(wins, n):
    if n == 0:
        return 1.0
    k = min(wins, n - wins)
    p_one = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * p_one)


def wilcoxon_p(diffs):
    """Two-sided Wilcoxon signed-rank p-value (normal approximation with tie & continuity correction)."""
    d = [float(x) for x in diffs if abs(float(x)) > 1e-12]
    n = len(d)
    if n == 0:
        return 1.0
    abs_d = [abs(x) for x in d]
    order = sorted(range(n), key=lambda i: abs_d[i])
    ranks = [0.0] * n
    tie_corr = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_d[order[j + 1]] - abs_d[order[i]]) < 1e-12:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        t = j - i + 1
        if t > 1:
            tie_corr += t * (t * t - 1)
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    w_pos = sum(ranks[idx] for idx in range(n) if d[idx] > 0)
    mean_w = n * (n + 1) / 4.0
    var_w = n * (n + 1) * (2 * n + 1) / 24.0 - tie_corr / 48.0
    if var_w <= 0:
        return 1.0
    z = max(0.0, (abs(w_pos - mean_w) - 0.5) / math.sqrt(var_w))
    return min(1.0, 2.0 * (1.0 - 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))))


def holm_bonferroni(pvals):
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[orig_i] = running_max
    return adj


def bh_fdr(pvals):
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1], reverse=True)
    adj = [0.0] * m
    running_min = 1.0
    for rev_rank, (orig_i, p) in enumerate(indexed):
        rank = m - rev_rank
        val = min(1.0, p * m / rank)
        running_min = min(running_min, val)
        adj[orig_i] = running_min
    return adj


def boot_ci(diffs, n_boot=10000, seed=42):
    rng = random.Random(seed)
    n = len(diffs)
    means = [sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    means.sort()
    return sum(diffs) / n, means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def pearson_r(xs, ys):
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den > 0 else 0.0


def summarize_macro(rows):
    ms = [metrics_from_cm(r["cm"]) for r in rows]
    return {
        "n_nights": len(ms),
        "tst_mae_min": round(statistics.mean(abs(m["p_tst"] - m["t_tst"]) for m in ms), 2),
        "tst_bias_min": round(statistics.mean(m["p_tst"] - m["t_tst"] for m in ms), 2),
        "se_mae_pct": round(statistics.mean(abs(m["p_se"] - m["t_se"]) for m in ms), 2),
        "se_r": round(pearson_r([m["t_se"] for m in ms], [m["p_se"] for m in ms]), 4),
        "n3_mae_pct": round(statistics.mean(abs(m["p_n3p"] - m["t_n3p"]) for m in ms), 2),
        "n3_bias_pct": round(statistics.mean(m["p_n3p"] - m["t_n3p"] for m in ms), 2),
        "rem_mae_pct": round(statistics.mean(abs(m["p_remp"] - m["t_remp"]) for m in ms), 2),
        "rem_bias_pct": round(statistics.mean(m["p_remp"] - m["t_remp"] for m in ms), 2),
    }


def summarize_arm_cm(rows):
    """Compute subject-averaged, pooled CM, ECE, and macro-architecture metrics from raw per-subject rows."""
    ms = [metrics_from_cm(r["cm"]) for r in rows]
    cm_tot = [[0] * 5 for _ in range(5)]
    for r in rows:
        for i in range(5):
            for j in range(5):
                cm_tot[i][j] += r["cm"][i][j]
    pool_m = metrics_from_cm(cm_tot)
    return {
        "n_nights": len(ms),
        "n_epochs_total": pool_m["n_epochs"],
        "sub_f1_mean": round(statistics.mean(m["f1"] for m in ms), 4),
        "sub_f1_std": round(statistics.stdev(m["f1"] for m in ms), 4) if len(ms) > 1 else 0.0,
        "sub_kap_mean": round(statistics.mean(m["kap"] for m in ms), 4),
        "sub_kap_std": round(statistics.stdev(m["kap"] for m in ms), 4) if len(ms) > 1 else 0.0,
        "sub_ece_mean": round(statistics.mean(r["ece"] for r in rows), 4),
        "pool_f1": round(pool_m["f1"], 4),
        "pool_kap": round(pool_m["kap"], 4),
        "pool_acc": round(pool_m["acc"], 4),
        "n3_to_w_pct": round(pool_m["n3_to_w"] * 100.0, 2),
        **summarize_macro(rows),
    }


def paired_contrast(by_arm, subs, arm_a, arm_b):
    """Compute paired subject-level delta F1/Kappa with 10,000-bootstrap 95% CI and exact sign test."""
    df1 = [by_arm[arm_a][s]["f1"] - by_arm[arm_b][s]["f1"] for s in subs]
    dk = [by_arm[arm_a][s]["kap"] - by_arm[arm_b][s]["kap"] for s in subs]
    mf1, lf1, hf1 = boot_ci(df1)
    mk, lk, hk = boot_ci(dk)
    wf1, nf1 = sum(1 for x in df1 if x > 0), sum(1 for x in df1 if x != 0)
    wk, nk = sum(1 for x in dk if x > 0), sum(1 for x in dk if x != 0)
    return {
        "n_nights": len(subs),
        "df1_pp": round(mf1 * 100, 2),
        "df1_ci95_pp": [round(lf1 * 100, 2), round(hf1 * 100, 2)],
        "df1_wins": f"{wf1}/{nf1}",
        "df1_p": exact_sign_p(wf1, nf1),
        "dkap_pp": round(mk * 100, 2),
        "dkap_ci95_pp": [round(lk * 100, 2), round(hk * 100, 2)],
        "dkap_wins": f"{wk}/{nk}",
        "dkap_p": exact_sign_p(wk, nk),
    }


def main():
    t004 = json.load(open(f"{BASE}/T004_source_distill_hmc_bench/t004_results.json"))
    t005 = json.load(open(f"{BASE}/T005_boas_wearable_transfer/t005_results.json"))
    t006 = json.load(open(f"{BASE}/T006_multicohort_zeroshot/t006_results.json"))
    t006b = json.load(open(f"{BASE}/T006b_cap_fixed_and_ucddb/t006b_results.json"))
    t007 = json.load(open(f"{BASE}/T007_m4_edge_benchmark/t007_results.json"))
    t008 = json.load(open(f"{BASE}/T008_multiseed_robustness/t008_results.json"))
    t009b = json.load(open(f"{BASE}/T009b_p18_scaling/t009b_results.json"))
    t009c = json.load(open(f"{BASE}/T009c_official_somnonet_nano/t009c_results.json"))
    t010 = json.load(open(f"{BASE}/T010_final_multiseed_and_cap108/t010_results.json"))
    t011 = json.load(open(f"{BASE}/T011_sleepfm_1ch_ablation/t011_results.json"))
    t012 = json.load(open(f"{BASE}/T012_local_12ch_teacher/t012_results.json"))

    arms = ["student_scratch", "student_kd_1ch_teacher", "student_kd30s", "student_hard5s"]
    locked = {
        "version": "v7_locked_final_with_t011_sameweight_and_boas_macro",
        "source_p18_val_3seed": {},
        "clinical_3seed": {},
        "clinical_paired_3seed": {},
        "macro_architecture": {},
        "edge_m4_t007": {
            "hardware": t007["hardware"],
            "models": t007["models"],
            "exports_kb": t007["exports"],
            "benchmarks": t007["benchmarks"],
            "numerical_equivalence": t007["numerical_equivalence"],
        },
        "hmc_cap_ucddb_baselines": {},
        "boas_wearable_t005": {},
        "p18_scaling_t009b": {},
        "somnonet_nano_t009c": {},
    }

    # 1. Source P18 Val across 3 seeds
    for arm in arms:
        vals = [
            t004["models_meta"][arm]["best_p18_val_f1"],
            t008["models_meta"][f"s123_{arm}"]["best_p18_val_f1"],
            t008["models_meta"][f"s2026_{arm}"]["best_p18_val_f1"],
        ]
        locked["source_p18_val_3seed"][arm] = {
            "seeds": [round(v, 4) for v in vals],
            "mean": round(statistics.mean(vals), 4),
            "sd": round(statistics.stdev(vals), 4),
        }

    # 2. Clinical PSG 3-seed unified strict 5-class CM
    def get_rows(cohort, sd, arm):
        if sd == 42:
            if cohort == "hmc":
                return t004["hmc_students_per_subject"][arm]
            return t006b[f"{cohort}_per_subject"][arm]
        return t008[f"{cohort}_per_subject"][f"s{sd}_{arm}"]

    for cohort in ["hmc", "cap", "ucddb"]:
        data = {sd: {} for sd in [42, 123, 2026]}
        for sd in [42, 123, 2026]:
            for arm in arms:
                data[sd][arm] = {r["sub"]: (metrics_from_cm(r["cm"]), r["ece"]) for r in get_rows(cohort, sd, arm)}
        subs = sorted(set.intersection(*(set(data[sd][arm].keys()) for sd in [42, 123, 2026] for arm in arms)))
        locked["clinical_3seed"][cohort] = {"n_nights": len(subs), "arms": {}}
        for arm in arms:
            f1s = [statistics.mean(data[sd][arm][s][0]["f1"] for s in subs) for sd in [42, 123, 2026]]
            kaps = [statistics.mean(data[sd][arm][s][0]["kap"] for s in subs) for sd in [42, 123, 2026]]
            eces = [statistics.mean(data[sd][arm][s][1] for s in subs) for sd in [42, 123, 2026]]
            locked["clinical_3seed"][cohort]["arms"][arm] = {
                "f1_seeds": [round(x, 4) for x in f1s],
                "f1_mean": round(statistics.mean(f1s), 4),
                "f1_sd": round(statistics.stdev(f1s), 4),
                "kap_seeds": [round(x, 4) for x in kaps],
                "kap_mean": round(statistics.mean(kaps), 4),
                "kap_sd": round(statistics.stdev(kaps), 4),
                "ece_mean": round(statistics.mean(eces), 4),
            }
        locked["clinical_paired_3seed"][cohort] = {}
        pairs = [
            ("student_hard5s", "student_kd_1ch_teacher"),
            ("student_kd30s", "student_kd_1ch_teacher"),
            ("student_hard5s", "student_scratch"),
            ("student_kd30s", "student_scratch"),
            ("student_hard5s", "student_kd30s"),
        ]
        for a, b in pairs:
            df1 = [statistics.mean(data[sd][a][s][0]["f1"] - data[sd][b][s][0]["f1"] for sd in [42, 123, 2026]) for s in subs]
            dk = [statistics.mean(data[sd][a][s][0]["kap"] - data[sd][b][s][0]["kap"] for sd in [42, 123, 2026]) for s in subs]
            mf1, lf1, hf1 = boot_ci(df1)
            mk, lk, hk = boot_ci(dk)
            wf1, nf1 = sum(1 for x in df1 if x > 0), sum(1 for x in df1 if x != 0)
            wk, nk = sum(1 for x in dk if x > 0), sum(1 for x in dk if x != 0)
            locked["clinical_paired_3seed"][cohort][f"{a}_vs_{b}"] = {
                "df1_pp": round(mf1 * 100, 2),
                "df1_ci95_pp": [round(lf1 * 100, 2), round(hf1 * 100, 2)],
                "df1_wins": f"{wf1}/{nf1}",
                "df1_p": exact_sign_p(wf1, nf1),
                "dkap_pp": round(mk * 100, 2),
                "dkap_ci95_pp": [round(lk * 100, 2), round(hk * 100, 2)],
                "dkap_wins": f"{wk}/{nk}",
                "dkap_p": exact_sign_p(wk, nk),
            }

    # 3. Clinical Sleep Macro-Architecture (412 nights, seed=42)
    macro_sources = {
        "hmc": {
            "sleepfm_full_bp": t004["hmc_baselines_per_subject"]["hmc_sleepfm_full_bp"],
            "yasa_1ch": t006["hmc_yasa_1ch"],
            "student_scratch": t004["hmc_students_per_subject"]["student_scratch"],
            "student_kd_1ch_teacher": t004["hmc_students_per_subject"]["student_kd_1ch_teacher"],
            "student_kd30s": t004["hmc_students_per_subject"]["student_kd30s"],
            "student_hard5s": t004["hmc_students_per_subject"]["student_hard5s"],
        },
        "cap": {
            "yasa_1ch": t006b["cap_per_subject"]["yasa_1ch"],
            "student_scratch": t006b["cap_per_subject"]["student_scratch"],
            "student_kd_1ch_teacher": t006b["cap_per_subject"]["student_kd_1ch_teacher"],
            "student_kd30s": t006b["cap_per_subject"]["student_kd30s"],
            "student_hard5s": t006b["cap_per_subject"]["student_hard5s"],
        },
        "ucddb": {
            "yasa_1ch": t006b["ucddb_per_subject"]["yasa_1ch"],
            "student_scratch": t006b["ucddb_per_subject"]["student_scratch"],
            "student_kd_1ch_teacher": t006b["ucddb_per_subject"]["student_kd_1ch_teacher"],
            "student_kd30s": t006b["ucddb_per_subject"]["student_kd30s"],
            "student_hard5s": t006b["ucddb_per_subject"]["student_hard5s"],
        },
        "boas_zs": {
            "yasa_headband": t005["zeroshot_per_night"]["yasa_headband"],
            "zs_student_scratch": t005["zeroshot_per_night"]["zs_student_scratch"],
            "zs_student_kd_1ch_teacher": t005["zeroshot_per_night"]["zs_student_kd_1ch_teacher"],
            "zs_student_kd30s": t005["zeroshot_per_night"]["zs_student_kd30s"],
            "zs_student_hard5s": t005["zeroshot_per_night"]["zs_student_hard5s"],
        },
    }
    for cname, amap in macro_sources.items():
        locked["macro_architecture"][cname] = {arm: summarize_macro(rows) for arm, rows in amap.items()}

    # 4. CAP 8-Subgroup 3-Seed Paired Analysis with Holm-Bonferroni & BH-FDR Correction
    sub_to_grp = {r["sub"]: r["subgroup"] for r in t006b["cap_per_subject"]["student_hard5s"]}
    cap_data = {sd: {} for sd in [42, 123, 2026]}
    for sd in [42, 123, 2026]:
        for arm in arms:
            cap_data[sd][arm] = {r["sub"]: metrics_from_cm(r["cm"]) for r in get_rows("cap", sd, arm)}
    cap_subs = sorted(set.intersection(*(set(cap_data[sd][arm].keys()) for sd in [42, 123, 2026] for arm in arms)))
    groups = sorted({sub_to_grp[s] for s in cap_subs})
    locked["cap_subgroups_3seed_fdr"] = {}
    for a, b in [("student_hard5s", "student_kd_1ch_teacher"), ("student_kd30s", "student_kd_1ch_teacher")]:
        rows_g = []
        raw_pf1, raw_pk = [], []
        for g in groups:
            gsubs = [s for s in cap_subs if sub_to_grp[s] == g]
            df1 = [statistics.mean(cap_data[sd][a][s]["f1"] - cap_data[sd][b][s]["f1"] for sd in [42, 123, 2026]) for s in gsubs]
            dk = [statistics.mean(cap_data[sd][a][s]["kap"] - cap_data[sd][b][s]["kap"] for sd in [42, 123, 2026]) for s in gsubs]
            mf1, lf1, hf1 = boot_ci(df1)
            mk, lk, hk = boot_ci(dk)
            wf1, nf1 = sum(1 for x in df1 if x > 0), sum(1 for x in df1 if x != 0)
            wk, nk = sum(1 for x in dk if x > 0), sum(1 for x in dk if x != 0)
            pf1 = exact_sign_p(wf1, nf1)
            pk = exact_sign_p(wk, nk)
            raw_pf1.append(pf1)
            raw_pk.append(pk)
            rows_g.append({
                "subgroup": g,
                "n": len(gsubs),
                "df1_pp": round(mf1 * 100, 2),
                "df1_ci95_pp": [round(lf1 * 100, 2), round(hf1 * 100, 2)],
                "df1_wins": f"{wf1}/{nf1}",
                "df1_p_raw": round(pf1, 6),
                "dkap_pp": round(mk * 100, 2),
                "dkap_ci95_pp": [round(lk * 100, 2), round(hk * 100, 2)],
                "dkap_wins": f"{wk}/{nk}",
                "dkap_p_raw": round(pk, 6),
            })
        h_f1, fdr_f1 = holm_bonferroni(raw_pf1), bh_fdr(raw_pf1)
        h_k, fdr_k = holm_bonferroni(raw_pk), bh_fdr(raw_pk)
        for i, row in enumerate(rows_g):
            row["df1_p_holm"] = round(h_f1[i], 6)
            row["df1_q_fdr"] = round(fdr_f1[i], 6)
            row["dkap_p_holm"] = round(h_k[i], 6)
            row["dkap_q_fdr"] = round(fdr_k[i], 6)
        locked["cap_subgroups_3seed_fdr"][f"{a}_vs_{b}"] = rows_g

    # 5. Baselines (SleepFM FullPSG/1ch, YASA 1ch, 680.5K Teacher at N=240) & BOAS Summary
    locked["hmc_cap_ucddb_baselines"] = {
        "hmc": {
            "sleepfm_full_bp": summarize_arm_cm(t004["hmc_baselines_per_subject"]["hmc_sleepfm_full_bp"]),
            "sleepfm_1ch_bp": summarize_arm_cm(t004["hmc_baselines_per_subject"]["hmc_sleepfm_1ch_bp"]),
            "yasa_1ch": summarize_arm_cm(t006["hmc_yasa_1ch"]),
            "teacher_1ch_big_n240": summarize_arm_cm(t004["hmc_baselines_per_subject"]["hmc_teacher_1ch_big"]),
        },
        "cap": {
            "yasa_1ch": summarize_arm_cm(t006b["cap_per_subject"]["yasa_1ch"]),
            "teacher_1ch_big_n240": summarize_arm_cm(t006b["cap_per_subject"]["teacher_1ch_big"]),
        },
        "ucddb": {
            "yasa_1ch": summarize_arm_cm(t006b["ucddb_per_subject"]["yasa_1ch"]),
            "teacher_1ch_big_n240": summarize_arm_cm(t006b["ucddb_per_subject"]["teacher_1ch_big"]),
        },
    }
    locked["boas_wearable_t005"] = t005["summary"]

    # Strict 5-class CM pid-grouped BOAS summary (consistent with HMC/CAP/UCDDB)
    def summarize_boas_strict5(rows):
        by_pid_f1, by_pid_kap = {}, {}
        for r in rows:
            m = metrics_from_cm(r["cm"])
            by_pid_f1.setdefault(r["pid"], []).append(m["f1"])
            by_pid_kap.setdefault(r["pid"], []).append(m["kap"])
        pf1 = [statistics.mean(v) for v in by_pid_f1.values()]
        pkap = [statistics.mean(v) for v in by_pid_kap.values()]
        return {
            "n_nights": len(rows),
            "n_unique_pids": len(pf1),
            "pid_macro_f1_mean": round(statistics.mean(pf1), 4),
            "pid_macro_f1_std": round(statistics.stdev(pf1), 4),
            "pid_kappa_mean": round(statistics.mean(pkap), 4),
            "pid_kappa_std": round(statistics.stdev(pkap), 4),
        }

    boas_s5 = {
        "zeroshot": {k: summarize_boas_strict5(v) for k, v in t005["zeroshot_per_night"].items()},
        "fewshot": {
            fk: {k: summarize_boas_strict5(v) for k, v in arms_d.items()}
            for fk, arms_d in t005["fewshot_per_night"].items()
        },
    }
    locked["boas_wearable_t005_strict5"] = boas_s5

    # BOAS post-recalibration pid-grouped N3% & TST MAE/Bias + paired vs ft_from_1ch_kd
    boas_fs_macro = {}
    for fk, arms_d in t005["fewshot_per_night"].items():
        by_arm_pid = {}
        arm_summary = {}
        for arm, rows in arms_d.items():
            by_pid = {}
            for r in rows:
                by_pid.setdefault(r["pid"], []).append(metrics_from_cm(r["cm"]))
            pids = sorted(by_pid)
            by_arm_pid[arm] = {
                p: {
                    "n3_ae": statistics.mean(abs(m["p_n3p"] - m["t_n3p"]) for m in by_pid[p]),
                    "n3_b": statistics.mean((m["p_n3p"] - m["t_n3p"]) for m in by_pid[p]),
                    "tst_ae": statistics.mean(abs(m["p_tst"] - m["t_tst"]) for m in by_pid[p]),
                    "tst_b": statistics.mean((m["p_tst"] - m["t_tst"]) for m in by_pid[p]),
                }
                for p in pids
            }
            n3_m, n3_lo, n3_hi = boot_ci([by_arm_pid[arm][p]["n3_ae"] for p in pids])
            nb_m, nb_lo, nb_hi = boot_ci([by_arm_pid[arm][p]["n3_b"] for p in pids])
            t_m, t_lo, t_hi = boot_ci([by_arm_pid[arm][p]["tst_ae"] for p in pids])
            tb_m, tb_lo, tb_hi = boot_ci([by_arm_pid[arm][p]["tst_b"] for p in pids])
            arm_summary[arm] = {
                "n_unique_pids": len(pids),
                "n3_mae_pct": {"mean": round(n3_m, 2), "ci95": [round(n3_lo, 2), round(n3_hi, 2)]},
                "n3_bias_pct": {"mean": round(nb_m, 2), "ci95": [round(nb_lo, 2), round(nb_hi, 2)]},
                "tst_mae_min": {"mean": round(t_m, 1), "ci95": [round(t_lo, 1), round(t_hi, 1)]},
                "tst_bias_min": {"mean": round(tb_m, 1), "ci95": [round(tb_lo, 1), round(tb_hi, 1)]},
            }
        paired_fs = {}
        pids = sorted(by_arm_pid["ft_from_1ch_kd"])
        for a in ["ft_from_priv_hard5s", "ft_from_priv_kd30s"]:
            dn3 = [by_arm_pid[a][p]["n3_ae"] - by_arm_pid["ft_from_1ch_kd"][p]["n3_ae"] for p in pids]
            dt = [by_arm_pid[a][p]["tst_ae"] - by_arm_pid["ft_from_1ch_kd"][p]["tst_ae"] for p in pids]
            m3, l3, h3 = boot_ci(dn3)
            w3, n3 = sum(1 for x in dn3 if x < 0), sum(1 for x in dn3 if x != 0)
            mt, lt, ht = boot_ci(dt)
            wt, nt = sum(1 for x in dt if x < 0), sum(1 for x in dt if x != 0)
            paired_fs[f"{a}_vs_ft_from_1ch_kd"] = {
                "delta_n3_mae_pp": {"mean": round(m3, 2), "ci95": [round(l3, 2), round(h3, 2)], "wins": f"{w3}/{n3}", "p": exact_sign_p(w3, n3)},
                "delta_tst_mae_min": {"mean": round(mt, 1), "ci95": [round(lt, 1), round(ht, 1)], "wins": f"{wt}/{nt}", "p": exact_sign_p(wt, nt)},
            }
        boas_fs_macro[fk] = {"arms": arm_summary, "paired": paired_fs}
    locked["boas_fewshot_macro"] = boas_fs_macro

    # 6. T009b: P18 Scaling Curve (N=240 -> 500 -> 933) + Matched-Step 1200 Control
    t9b_val = {
        "n240_seed42": {
            "teacher_1ch": round(t004["models_meta"]["teacher_1ch_big"]["best_p18_val_f1"], 4),
            **{k.replace("student_", "tiny_").replace("kd_1ch_teacher", "kd_1ch"): round(t004["models_meta"][k]["best_p18_val_f1"], 4) for k in arms},
        },
        "n500": {k.replace("scale500_", ""): round(v["best_p18_val_f1"], 4) for k, v in t009b["models_meta"].items() if k.startswith("scale500_")},
        "n933": {k.replace("scalefull_", ""): round(v["best_p18_val_f1"], 4) for k, v in t009b["models_meta"].items() if k.startswith("scalefull_")},
        "step1200_val": {k: round(v["step1200_val_f1"], 4) for k, v in t009b["models_meta"].items() if v.get("step1200_val_f1") is not None},
    }
    t9b_keys = list(t009b["hmc_per_subject"].keys())
    t9b_clin, t9b_paired = {}, {}
    for cohort in ["hmc", "cap", "ucddb"]:
        t9b_clin[cohort] = {k: summarize_arm_cm(t009b[f"{cohort}_per_subject"][k]) for k in t9b_keys}
        by_arm = {k: {r["sub"]: metrics_from_cm(r["cm"]) for r in t009b[f"{cohort}_per_subject"][k]} for k in t9b_keys}
        subs = sorted(set.intersection(*(set(by_arm[k].keys()) for k in t9b_keys)))
        pairs = []
        for sc in ["scale500", "scalefull"]:
            pairs.extend([
                (f"{sc}_tiny_hard5s", f"{sc}_tiny_kd_1ch"),
                (f"{sc}_tiny_kd30s", f"{sc}_tiny_kd_1ch"),
                (f"{sc}_tiny_hard5s", f"{sc}_tiny_scratch"),
                (f"{sc}_tiny_kd30s", f"{sc}_tiny_scratch"),
                (f"{sc}_tiny_hard5s", f"{sc}_teacher_1ch"),
                (f"{sc}_tiny_kd30s", f"{sc}_teacher_1ch"),
                (f"{sc}_tiny_hard5s_step1200", f"{sc}_tiny_kd_1ch_step1200"),
            ])
        t9b_paired[cohort] = {f"{a}_vs_{b}": paired_contrast(by_arm, subs, a, b) for a, b in pairs}
    locked["p18_scaling_t009b"] = {
        "config": t009b["config"],
        "source_val_60": t9b_val,
        "clinical": t9b_clin,
        "paired": t9b_paired,
    }

    # 7. T009c + T010 Stage 1: Official SomnoNet-Nano (commit 6b01cac, 49,237 params, N=933, seed=42, FULL 108/108 CAP)
    t9c_keys = [
        "official_somnonet_nano_scratch",
        "official_somnonet_nano_kd_1ch",
        "official_somnonet_nano_kd30s",
        "official_somnonet_nano_hard5s",
    ]
    # Merge T009c CAP (104) + T010 CAP4 recovery (ins5, rbd4, rbd6, rbd15) -> full 108/108 CAP parity
    def merge_cap108_s42(k):
        by_sub = {r["sub"]: r for r in t009c["cap_per_subject"][k]}
        for r in t010["somnonet_s42_cap4_recovery"][k]:
            by_sub[r["sub"]] = r
        rows = [by_sub[s] for s in sorted(by_sub)]
        assert len(rows) == 108, f"Expected 108 CAP nights for {k}, got {len(rows)}"
        return rows

    t9c_cap108_s42 = {k: merge_cap108_s42(k) for k in t9c_keys}

    def get_t9c_s42_rows(cohort, k):
        return t9c_cap108_s42[k] if cohort == "cap" else t009c[f"{cohort}_per_subject"][k]

    t9c_clin, t9c_paired, t9c_vs_tiny = {}, {}, {}
    for cohort in ["hmc", "cap", "ucddb"]:
        t9c_clin[cohort] = {k: summarize_arm_cm(get_t9c_s42_rows(cohort, k)) for k in t9c_keys}
        by_arm_c = {k: {r["sub"]: metrics_from_cm(r["cm"]) for r in get_t9c_s42_rows(cohort, k)} for k in t9c_keys}
        subs_c = sorted(set.intersection(*(set(by_arm_c[k].keys()) for k in t9c_keys)))
        pairs_c = [
            ("official_somnonet_nano_hard5s", "official_somnonet_nano_kd_1ch"),
            ("official_somnonet_nano_kd30s", "official_somnonet_nano_kd_1ch"),
            ("official_somnonet_nano_hard5s", "official_somnonet_nano_scratch"),
            ("official_somnonet_nano_kd30s", "official_somnonet_nano_scratch"),
            ("official_somnonet_nano_hard5s", "official_somnonet_nano_kd30s"),
        ]
        t9c_paired[cohort] = {f"{a}_vs_{b}": paired_contrast(by_arm_c, subs_c, a, b) for a, b in pairs_c}

        # Direct paired comparison against TinySleepEdgeNet (N=933, seed=42) on full common subjects (151/108/25)
        by_arm_b = {
            f"tiny_{sfx}": {r["sub"]: metrics_from_cm(r["cm"]) for r in t009b[f"{cohort}_per_subject"][f"scalefull_tiny_{sfx}"]}
            for sfx in ["scratch", "kd_1ch", "kd30s", "hard5s"]
        }
        merged = {**by_arm_c, **by_arm_b}
        common_subs = sorted(set(subs_c) & set.intersection(*(set(by_arm_b[k].keys()) for k in by_arm_b)))
        t9c_vs_tiny[cohort] = {
            f"nano_{sfx}_vs_tiny_{sfx}": paired_contrast(merged, common_subs, f"official_somnonet_nano_{sfx}", f"tiny_{sfx}")
            for sfx in ["scratch", "kd_1ch", "kd30s", "hard5s"]
        }

    locked["somnonet_nano_t009c"] = {
        "config": t009c["config"],
        "source_val_60": {k: round(v["best_p18_val_f1"], 4) for k, v in t009c["models_meta"].items()},
        "models_meta": t009c["models_meta"],
        "cap_recovery_note": "All 4 ultra-long (>14h) CAP recordings (ins5, rbd4, rbd6, rbd15) recovered via overlapping chunked inference (max_ep=1000, overlap=60 epochs = 30 min context margin) -> complete N=108/108 CAP clinical parity.",
        "clinical": t9c_clin,
        "paired": t9c_paired,
        "vs_tinynet_n933": t9c_vs_tiny,
    }

    # 7B. T010 Full 3-Seed (42, 123, 2026) Confirmatory Replication at N=933 for BOTH Backbones (TinySleepEdgeNet & Official SomnoNet-Nano)
    core_sfx = ["scratch", "kd_1ch", "hard5s"]
    seeds_3 = [42, 123, 2026]

    def build_n933_3seed_block(arch_label, get_val_fn, get_cohort_rows_fn):
        block = {
            "arch": arch_label,
            "seeds": seeds_3,
            "source_p18_val_3seed": {},
            "clinical": {},
            "paired": {},
            "cap_subgroups_3seed_fdr": {},
        }
        for sfx in core_sfx:
            vals = [get_val_fn(sd, sfx) for sd in seeds_3]
            block["source_p18_val_3seed"][sfx] = {
                "seeds": [round(v, 4) for v in vals],
                "mean": round(statistics.mean(vals), 4),
                "sd": round(statistics.stdev(vals), 4),
            }
        per_cohort_data = {}
        for cohort in ["hmc", "cap", "ucddb"]:
            data = {sd: {} for sd in seeds_3}
            for sd in seeds_3:
                for sfx in core_sfx:
                    rows = get_cohort_rows_fn(cohort, sd, sfx)
                    data[sd][sfx] = {r["sub"]: (metrics_from_cm(r["cm"]), r["ece"]) for r in rows}
            subs = sorted(set.intersection(*(set(data[sd][sfx].keys()) for sd in seeds_3 for sfx in core_sfx)))
            per_cohort_data[cohort] = (subs, data)
            block["clinical"][cohort] = {"n_nights": len(subs), "arms": {}}
            for sfx in core_sfx:
                f1s = [statistics.mean(data[sd][sfx][s][0]["f1"] for s in subs) for sd in seeds_3]
                kaps = [statistics.mean(data[sd][sfx][s][0]["kap"] for s in subs) for sd in seeds_3]
                eces = [statistics.mean(data[sd][sfx][s][1] for s in subs) for sd in seeds_3]
                n3_maes = [statistics.mean(abs(data[sd][sfx][s][0]["p_n3p"] - data[sd][sfx][s][0]["t_n3p"]) for s in subs) for sd in seeds_3]
                n3_biases = [statistics.mean((data[sd][sfx][s][0]["p_n3p"] - data[sd][sfx][s][0]["t_n3p"]) for s in subs) for sd in seeds_3]
                tst_maes = [statistics.mean(abs(data[sd][sfx][s][0]["p_tst"] - data[sd][sfx][s][0]["t_tst"]) for s in subs) for sd in seeds_3]
                tst_biases = [statistics.mean((data[sd][sfx][s][0]["p_tst"] - data[sd][sfx][s][0]["t_tst"]) for s in subs) for sd in seeds_3]
                block["clinical"][cohort]["arms"][sfx] = {
                    "f1_seeds": [round(x, 4) for x in f1s],
                    "f1_mean": round(statistics.mean(f1s), 4),
                    "f1_sd": round(statistics.stdev(f1s), 4),
                    "kap_seeds": [round(x, 4) for x in kaps],
                    "kap_mean": round(statistics.mean(kaps), 4),
                    "kap_sd": round(statistics.stdev(kaps), 4),
                    "ece_mean": round(statistics.mean(eces), 4),
                    "n3_mae_seeds": [round(x, 2) for x in n3_maes],
                    "n3_mae_mean": round(statistics.mean(n3_maes), 2),
                    "n3_mae_sd": round(statistics.stdev(n3_maes), 2),
                    "n3_bias_mean": round(statistics.mean(n3_biases), 2),
                    "tst_mae_mean": round(statistics.mean(tst_maes), 2),
                    "tst_bias_mean": round(statistics.mean(tst_biases), 2),
                }
            block["paired"][cohort] = {}
            for a, b in [("hard5s", "kd_1ch"), ("hard5s", "scratch"), ("kd_1ch", "scratch")]:
                df1 = [statistics.mean(data[sd][a][s][0]["f1"] - data[sd][b][s][0]["f1"] for sd in seeds_3) for s in subs]
                dk = [statistics.mean(data[sd][a][s][0]["kap"] - data[sd][b][s][0]["kap"] for sd in seeds_3) for s in subs]
                mf1, lf1, hf1 = boot_ci(df1)
                mk, lk, hk = boot_ci(dk)
                wf1, nf1 = sum(1 for x in df1 if x > 0), sum(1 for x in df1 if x != 0)
                wk, nk = sum(1 for x in dk if x > 0), sum(1 for x in dk if x != 0)
                block["paired"][cohort][f"{a}_vs_{b}"] = {
                    "n_nights": len(subs),
                    "df1_pp": round(mf1 * 100, 2),
                    "df1_ci95_pp": [round(lf1 * 100, 2), round(hf1 * 100, 2)],
                    "df1_wins": f"{wf1}/{nf1}",
                    "df1_p": exact_sign_p(wf1, nf1),
                    "dkap_pp": round(mk * 100, 2),
                    "dkap_ci95_pp": [round(lk * 100, 2), round(hk * 100, 2)],
                    "dkap_wins": f"{wk}/{nk}",
                    "dkap_p": exact_sign_p(wk, nk),
                }

        # CAP 8-subgroup 3-seed paired (hard5s vs kd_1ch) with Holm-Bonferroni & BH-FDR
        cap_subs_3, cap_d3 = per_cohort_data["cap"]
        rows_g, raw_pf1, raw_pk = [], [], []
        for g in groups:
            gsubs = [s for s in cap_subs_3 if sub_to_grp[s] == g]
            df1 = [statistics.mean(cap_d3[sd]["hard5s"][s][0]["f1"] - cap_d3[sd]["kd_1ch"][s][0]["f1"] for sd in seeds_3) for s in gsubs]
            dk = [statistics.mean(cap_d3[sd]["hard5s"][s][0]["kap"] - cap_d3[sd]["kd_1ch"][s][0]["kap"] for sd in seeds_3) for s in gsubs]
            mf1, lf1, hf1 = boot_ci(df1)
            mk, lk, hk = boot_ci(dk)
            wf1, nf1 = sum(1 for x in df1 if x > 0), sum(1 for x in df1 if x != 0)
            wk, nk = sum(1 for x in dk if x > 0), sum(1 for x in dk if x != 0)
            pf1, pk = exact_sign_p(wf1, nf1), exact_sign_p(wk, nk)
            raw_pf1.append(pf1)
            raw_pk.append(pk)
            rows_g.append({
                "subgroup": g, "n": len(gsubs),
                "df1_pp": round(mf1 * 100, 2), "df1_ci95_pp": [round(lf1 * 100, 2), round(hf1 * 100, 2)],
                "df1_wins": f"{wf1}/{nf1}", "df1_p_raw": round(pf1, 6),
                "dkap_pp": round(mk * 100, 2), "dkap_ci95_pp": [round(lk * 100, 2), round(hk * 100, 2)],
                "dkap_wins": f"{wk}/{nk}", "dkap_p_raw": round(pk, 6),
            })
        h_f1, fdr_f1 = holm_bonferroni(raw_pf1), bh_fdr(raw_pf1)
        h_k, fdr_k = holm_bonferroni(raw_pk), bh_fdr(raw_pk)
        for i, row in enumerate(rows_g):
            row["df1_p_holm"] = round(h_f1[i], 6)
            row["df1_q_fdr"] = round(fdr_f1[i], 6)
            row["dkap_p_holm"] = round(h_k[i], 6)
            row["dkap_q_fdr"] = round(fdr_k[i], 6)
        block["cap_subgroups_3seed_fdr"]["hard5s_vs_kd_1ch"] = rows_g
        return block, per_cohort_data

    def get_tiny_n933_val(sd, sfx):
        return t009b["models_meta"][f"scalefull_tiny_{sfx}"]["best_p18_val_f1"] if sd == 42 else t010["models_meta"][f"s{sd}_scalefull_tiny_{sfx}"]["best_p18_val_f1"]

    def get_tiny_n933_rows(cohort, sd, sfx):
        return t009b[f"{cohort}_per_subject"][f"scalefull_tiny_{sfx}"] if sd == 42 else t010[f"{cohort}_per_subject"][f"s{sd}_scalefull_tiny_{sfx}"]

    def get_nano_n933_val(sd, sfx):
        return t009c["models_meta"][f"official_somnonet_nano_{sfx}"]["best_p18_val_f1"] if sd == 42 else t010["models_meta"][f"s{sd}_official_somnonet_nano_{sfx}"]["best_p18_val_f1"]

    def get_nano_n933_rows(cohort, sd, sfx):
        return get_t9c_s42_rows(cohort, f"official_somnonet_nano_{sfx}") if sd == 42 else t010[f"{cohort}_per_subject"][f"s{sd}_official_somnonet_nano_{sfx}"]

    tiny_n933_3s, tiny_n933_data = build_n933_3seed_block("TinySleepEdgeNet (61.8K)", get_tiny_n933_val, get_tiny_n933_rows)
    nano_n933_3s, nano_n933_data = build_n933_3seed_block("Official SomnoNet-Nano (49.2K)", get_nano_n933_val, get_nano_n933_rows)

    # Direct 3-seed cross-backbone paired comparison (Official SomnoNet-Nano vs TinySleepEdgeNet at N=933, full 151/108/25)
    nano_vs_tiny_3s = {}
    for cohort in ["hmc", "cap", "ucddb"]:
        subs_t, dt = tiny_n933_data[cohort]
        subs_n, dn = nano_n933_data[cohort]
        c_subs = sorted(set(subs_t) & set(subs_n))
        nano_vs_tiny_3s[cohort] = {}
        for sfx in core_sfx:
            df1 = [statistics.mean(dn[sd][sfx][s][0]["f1"] - dt[sd][sfx][s][0]["f1"] for sd in seeds_3) for s in c_subs]
            dk = [statistics.mean(dn[sd][sfx][s][0]["kap"] - dt[sd][sfx][s][0]["kap"] for sd in seeds_3) for s in c_subs]
            mf1, lf1, hf1 = boot_ci(df1)
            mk, lk, hk = boot_ci(dk)
            wf1, nf1 = sum(1 for x in df1 if x > 0), sum(1 for x in df1 if x != 0)
            wk, nk = sum(1 for x in dk if x > 0), sum(1 for x in dk if x != 0)
            nano_vs_tiny_3s[cohort][f"nano_{sfx}_vs_tiny_{sfx}"] = {
                "n_nights": len(c_subs),
                "df1_pp": round(mf1 * 100, 2), "df1_ci95_pp": [round(lf1 * 100, 2), round(hf1 * 100, 2)],
                "df1_wins": f"{wf1}/{nf1}", "df1_p": exact_sign_p(wf1, nf1),
                "dkap_pp": round(mk * 100, 2), "dkap_ci95_pp": [round(lk * 100, 2), round(hk * 100, 2)],
                "dkap_wins": f"{wk}/{nk}", "dkap_p": exact_sign_p(wk, nk),
            }
    nano_n933_3s["vs_tinynet_n933_3seed"] = nano_vs_tiny_3s

    locked["n933_tinynet_3seed"] = tiny_n933_3s
    locked["n933_somnonet_nano_3seed"] = nano_n933_3s

    # 8. PhysioNet 2018 993/994 deterministic QC provenance
    locked["p18_qc_provenance"] = {
        "official_training_listed": 994,
        "cached_included": 993,
        "train_scalefull": 933,
        "val_locked": 60,
        "train_val_overlap": 0,
        "excluded_ids": ["tr07-0023"],
        "excluded_reason": "tr07-0023 failed deterministic QC (<30% valid-label threshold): 761/1079 epochs (70.5%) unscored and remaining 318/1079 (29.5%) exclusively REM.",
    }

    # 9. Subject-level Clinical Macro-Architecture 95% CIs & Paired Bootstrap + Holm/BH-FDR (ALL 3-SEED!)
    def macro_paired_family(cohort_pairs):
        raw_ps, tmp = [], []
        for cname, rows_kd, rows_h5 in cohort_pairs:
            if isinstance(rows_kd[0], list):
                subs = sorted(set.intersection(*(set(r["sub"] for r in rl) for rl in rows_kd + rows_h5)))
                mkd = [{r["sub"]: metrics_from_cm(r["cm"]) for r in rl} for rl in rows_kd]
                mh5 = [{r["sub"]: metrics_from_cm(r["cm"]) for r in rl} for rl in rows_h5]
                kd_n3_ae = [statistics.mean(abs(d[s]["p_n3p"] - d[s]["t_n3p"]) for d in mkd) for s in subs]
                kd_n3_b  = [statistics.mean((d[s]["p_n3p"] - d[s]["t_n3p"]) for d in mkd) for s in subs]
                h5_n3_ae = [statistics.mean(abs(d[s]["p_n3p"] - d[s]["t_n3p"]) for d in mh5) for s in subs]
                h5_n3_b  = [statistics.mean((d[s]["p_n3p"] - d[s]["t_n3p"]) for d in mh5) for s in subs]
                kd_t_ae  = [statistics.mean(abs(d[s]["p_tst"] - d[s]["t_tst"]) for d in mkd) for s in subs]
                kd_t_b   = [statistics.mean((d[s]["p_tst"] - d[s]["t_tst"]) for d in mkd) for s in subs]
                h5_t_ae  = [statistics.mean(abs(d[s]["p_tst"] - d[s]["t_tst"]) for d in mh5) for s in subs]
                h5_t_b   = [statistics.mean((d[s]["p_tst"] - d[s]["t_tst"]) for d in mh5) for s in subs]
            else:
                mkd = {r["sub"]: metrics_from_cm(r["cm"]) for r in rows_kd}
                mh5 = {r["sub"]: metrics_from_cm(r["cm"]) for r in rows_h5}
                subs = sorted(set(mkd) & set(mh5))
                kd_n3_ae = [abs(mkd[s]["p_n3p"] - mkd[s]["t_n3p"]) for s in subs]
                kd_n3_b  = [mkd[s]["p_n3p"] - mkd[s]["t_n3p"] for s in subs]
                h5_n3_ae = [abs(mh5[s]["p_n3p"] - mh5[s]["t_n3p"]) for s in subs]
                h5_n3_b  = [mh5[s]["p_n3p"] - mh5[s]["t_n3p"] for s in subs]
                kd_t_ae  = [abs(mkd[s]["p_tst"] - mkd[s]["t_tst"]) for s in subs]
                kd_t_b   = [mkd[s]["p_tst"] - mkd[s]["t_tst"] for s in subs]
                h5_t_ae  = [abs(mh5[s]["p_tst"] - mh5[s]["t_tst"]) for s in subs]
                h5_t_b   = [mh5[s]["p_tst"] - mh5[s]["t_tst"] for s in subs]

            dn3 = [a - b for a, b in zip(h5_n3_ae, kd_n3_ae)]
            dt  = [a - b for a, b in zip(h5_t_ae, kd_t_ae)]
            wn3, nn3 = sum(1 for x in dn3 if x < 0), sum(1 for x in dn3 if x != 0)
            wt, nt   = sum(1 for x in dt if x < 0), sum(1 for x in dt if x != 0)
            pn3, pt = exact_sign_p(wn3, nn3), exact_sign_p(wt, nt)
            raw_ps.extend([pn3, pt])
            def fmt_ci(vals):
                m, lo, hi = boot_ci(vals)
                return {"mean": round(m, 2), "ci95": [round(lo, 2), round(hi, 2)]}
            tmp.append((cname, {
                "n_subjects": len(subs),
                "kd1ch_n3_mae": fmt_ci(kd_n3_ae),
                "kd1ch_n3_bias": fmt_ci(kd_n3_b),
                "hard5s_n3_mae": fmt_ci(h5_n3_ae),
                "hard5s_n3_bias": fmt_ci(h5_n3_b),
                "delta_n3_mae": {**fmt_ci(dn3), "wins": f"{wn3}/{nn3}", "p_raw": pn3},
                "kd1ch_tst_mae": fmt_ci(kd_t_ae),
                "kd1ch_tst_bias": fmt_ci(kd_t_b),
                "hard5s_tst_mae": fmt_ci(h5_t_ae),
                "hard5s_tst_bias": fmt_ci(h5_t_b),
                "delta_tst_mae": {**fmt_ci(dt), "wins": f"{wt}/{nt}", "p_raw": pt},
            }))
        hps = holm_bonferroni(raw_ps)
        qfs = bh_fdr(raw_ps)
        out = {}
        for idx, (cname, rec) in enumerate(tmp):
            rec["delta_n3_mae"]["p_holm"] = hps[2 * idx]
            rec["delta_n3_mae"]["q_fdr"] = qfs[2 * idx]
            rec["delta_tst_mae"]["p_holm"] = hps[2 * idx + 1]
            rec["delta_tst_mae"]["q_fdr"] = qfs[2 * idx + 1]
            out[cname] = rec
        return out

    locked["macro_ci_and_paired"] = {
        "tinynet_n240_3seed": macro_paired_family([
            ("hmc",
             [t004["hmc_students_per_subject"]["student_kd_1ch_teacher"], t008["hmc_per_subject"]["s123_student_kd_1ch_teacher"], t008["hmc_per_subject"]["s2026_student_kd_1ch_teacher"]],
             [t004["hmc_students_per_subject"]["student_hard5s"], t008["hmc_per_subject"]["s123_student_hard5s"], t008["hmc_per_subject"]["s2026_student_hard5s"]]),
            ("cap",
             [t006b["cap_per_subject"]["student_kd_1ch_teacher"], t008["cap_per_subject"]["s123_student_kd_1ch_teacher"], t008["cap_per_subject"]["s2026_student_kd_1ch_teacher"]],
             [t006b["cap_per_subject"]["student_hard5s"], t008["cap_per_subject"]["s123_student_hard5s"], t008["cap_per_subject"]["s2026_student_hard5s"]]),
            ("ucddb",
             [t006b["ucddb_per_subject"]["student_kd_1ch_teacher"], t008["ucddb_per_subject"]["s123_student_kd_1ch_teacher"], t008["ucddb_per_subject"]["s2026_student_kd_1ch_teacher"]],
             [t006b["ucddb_per_subject"]["student_hard5s"], t008["ucddb_per_subject"]["s123_student_hard5s"], t008["ucddb_per_subject"]["s2026_student_hard5s"]]),
        ]),
        "tinynet_n933_3seed": macro_paired_family([
            (c, [get_tiny_n933_rows(c, sd, "kd_1ch") for sd in seeds_3], [get_tiny_n933_rows(c, sd, "hard5s") for sd in seeds_3])
            for c in ["hmc", "cap", "ucddb"]
        ]),
        "somnonet_nano_n933_3seed": macro_paired_family([
            (c, [get_nano_n933_rows(c, sd, "kd_1ch") for sd in seeds_3], [get_nano_n933_rows(c, sd, "hard5s") for sd in seeds_3])
            for c in ["hmc", "cap", "ucddb"]
        ]),
    }

    # 10. Pooled 5-Stage Per-Class F1 & N3->N2 / N2->N3 Mechanistic De-biasing Audit (3-seed pooled)
    def stage_mech(rows_or_list):
        rows = [r for rl in rows_or_list for r in rl] if (rows_or_list and isinstance(rows_or_list[0], list)) else rows_or_list
        cm = [[0] * 5 for _ in range(5)]
        for r in rows:
            for i in range(5):
                for j in range(5):
                    cm[i][j] += r["cm"][i][j]
        rs = [sum(cm[i]) for i in range(5)]
        cs = [sum(cm[i][j] for i in range(5)) for j in range(5)]
        names = ["W", "N1", "N2", "N3", "REM"]
        return {
            "f1_pct": {names[i]: round(200.0 * cm[i][i] / (rs[i] + cs[i]), 1) if (rs[i] + cs[i]) > 0 else 0.0 for i in range(5)},
            "n3_to_n2_pct": round(100.0 * cm[3][2] / rs[3], 1) if rs[3] > 0 else 0.0,
            "n2_to_n3_pct": round(100.0 * cm[2][3] / rs[2], 1) if rs[2] > 0 else 0.0,
            "n3_recall_pct": round(100.0 * cm[3][3] / rs[3], 1) if rs[3] > 0 else 0.0,
        }

    locked["per_stage_mechanistic"] = {
        "n240_tinynet_3seed": {
            "hmc": {
                "kd_1ch": stage_mech([get_rows("hmc", sd, "student_kd_1ch_teacher") for sd in seeds_3]),
                "hard5s": stage_mech([get_rows("hmc", sd, "student_hard5s") for sd in seeds_3]),
            },
            "cap": {
                "kd_1ch": stage_mech([get_rows("cap", sd, "student_kd_1ch_teacher") for sd in seeds_3]),
                "hard5s": stage_mech([get_rows("cap", sd, "student_hard5s") for sd in seeds_3]),
            },
            "ucddb": {
                "kd_1ch": stage_mech([get_rows("ucddb", sd, "student_kd_1ch_teacher") for sd in seeds_3]),
                "hard5s": stage_mech([get_rows("ucddb", sd, "student_hard5s") for sd in seeds_3]),
            },
            "boas_zs": {
                "kd_1ch": stage_mech(t005["zeroshot_per_night"]["zs_student_kd_1ch_teacher"]),
                "hard5s": stage_mech(t005["zeroshot_per_night"]["zs_student_hard5s"]),
            },
        },
        "n933_tinynet_3seed": {
            c: {
                "kd_1ch": stage_mech([get_tiny_n933_rows(c, sd, "kd_1ch") for sd in seeds_3]),
                "hard5s": stage_mech([get_tiny_n933_rows(c, sd, "hard5s") for sd in seeds_3]),
            }
            for c in ["hmc", "cap", "ucddb"]
        },
        "n933_somnonet_nano_3seed": {
            c: {
                "kd_1ch": stage_mech([get_nano_n933_rows(c, sd, "kd_1ch") for sd in seeds_3]),
                "hard5s": stage_mech([get_nano_n933_rows(c, sd, "hard5s") for sd in seeds_3]),
            }
            for c in ["hmc", "cap", "ucddb"]
        },
    }

    # 11. T011 Same-Weight SleepFMStager (1-ch EEG vs. 12-ch Full-PSG) Causal Control at N=240 (3-Seed)
    t11_arms = ["sfm1ch_kd30s", "sfm1ch_hard5s"]
    t11_block = {
        "config": t011["config"],
        "p18_teacher_summary": {
            tk: summarize_arm_cm(t011["p18_teacher_1ch_vs_12ch"][tk])
            for tk in ["train_240_1ch", "train_240_12ch", "val_60_1ch", "val_60_12ch"]
        },
        "source_p18_val_3seed": {},
        "clinical_3seed": {},
        "paired_vs_12ch_sameweight_3seed": {},
    }
    for sfx in t11_arms:
        vals = [t011["models_meta"][f"s{sd}_tiny_{sfx}"]["best_p18_val_f1"] for sd in seeds_3]
        t11_block["source_p18_val_3seed"][sfx] = {
            "seeds": [round(v, 4) for v in vals],
            "mean": round(statistics.mean(vals), 4),
            "sd": round(statistics.stdev(vals), 4),
        }
    for cohort in ["hmc", "cap", "ucddb"]:
        d11 = {sd: {} for sd in seeds_3}
        for sd in seeds_3:
            for sfx in t11_arms:
                d11[sd][sfx] = {r["sub"]: (metrics_from_cm(r["cm"]), r["ece"]) for r in t011[f"{cohort}_per_subject"][f"s{sd}_tiny_{sfx}"]}
            for ref_arm in ["student_scratch", "student_kd_1ch_teacher", "student_kd30s", "student_hard5s"]:
                d11[sd][ref_arm] = {r["sub"]: (metrics_from_cm(r["cm"]), r["ece"]) for r in get_rows(cohort, sd, ref_arm)}
        subs = sorted(set.intersection(*(set(d11[sd][k].keys()) for sd in seeds_3 for k in (t11_arms + ["student_scratch", "student_kd30s", "student_hard5s"]))))
        t11_block["clinical_3seed"][cohort] = {"n_nights": len(subs), "arms": {}}
        for sfx in t11_arms:
            f1s = [statistics.mean(d11[sd][sfx][s][0]["f1"] for s in subs) for sd in seeds_3]
            kaps = [statistics.mean(d11[sd][sfx][s][0]["kap"] for s in subs) for sd in seeds_3]
            eces = [statistics.mean(d11[sd][sfx][s][1] for s in subs) for sd in seeds_3]
            n3_maes = [statistics.mean(abs(d11[sd][sfx][s][0]["p_n3p"] - d11[sd][sfx][s][0]["t_n3p"]) for s in subs) for sd in seeds_3]
            n3_biases = [statistics.mean((d11[sd][sfx][s][0]["p_n3p"] - d11[sd][sfx][s][0]["t_n3p"]) for s in subs) for sd in seeds_3]
            tst_maes = [statistics.mean(abs(d11[sd][sfx][s][0]["p_tst"] - d11[sd][sfx][s][0]["t_tst"]) for s in subs) for sd in seeds_3]
            t11_block["clinical_3seed"][cohort]["arms"][sfx] = {
                "f1_seeds": [round(x, 4) for x in f1s],
                "f1_mean": round(statistics.mean(f1s), 4),
                "f1_sd": round(statistics.stdev(f1s), 4),
                "kap_seeds": [round(x, 4) for x in kaps],
                "kap_mean": round(statistics.mean(kaps), 4),
                "kap_sd": round(statistics.stdev(kaps), 4),
                "ece_mean": round(statistics.mean(eces), 4),
                "n3_mae_mean": round(statistics.mean(n3_maes), 2),
                "n3_bias_mean": round(statistics.mean(n3_biases), 2),
                "tst_mae_mean": round(statistics.mean(tst_maes), 2),
            }
        t11_block["paired_vs_12ch_sameweight_3seed"][cohort] = {}
        for a, b in [
            ("student_hard5s", "sfm1ch_hard5s"),
            ("student_kd30s", "sfm1ch_kd30s"),
            ("sfm1ch_hard5s", "student_scratch"),
            ("sfm1ch_kd30s", "student_scratch"),
        ]:
            df1 = [statistics.mean(d11[sd][a][s][0]["f1"] - d11[sd][b][s][0]["f1"] for sd in seeds_3) for s in subs]
            dk = [statistics.mean(d11[sd][a][s][0]["kap"] - d11[sd][b][s][0]["kap"] for sd in seeds_3) for s in subs]
            mf1, lf1, hf1 = boot_ci(df1)
            mk, lk, hk = boot_ci(dk)
            wf1, nf1 = sum(1 for x in df1 if x > 0), sum(1 for x in df1 if x != 0)
            wk, nk = sum(1 for x in dk if x > 0), sum(1 for x in dk if x != 0)
            t11_block["paired_vs_12ch_sameweight_3seed"][cohort][f"{a}_vs_{b}"] = {
                "n_nights": len(subs),
                "df1_pp": round(mf1 * 100, 2), "df1_ci95_pp": [round(lf1 * 100, 2), round(hf1 * 100, 2)],
                "df1_wins": f"{wf1}/{nf1}", "df1_p": exact_sign_p(wf1, nf1),
                "dkap_pp": round(mk * 100, 2), "dkap_ci95_pp": [round(lk * 100, 2), round(hk * 100, 2)],
                "dkap_wins": f"{wk}/{nk}", "dkap_p": exact_sign_p(wk, nk),
            }
    locked["sleepfm_1ch_sameweight_ablation_t011"] = t11_block

    # 12. T012 Non-Foundation Local 12-ch PhysioNet 2018 Teacher Control at N=240 (3-Seed, HMC 151 + CAP 108 + UCDDB 25)
    t12_block = {
        "teacher_params": t012["p18_local12ch_teacher"]["params"],
        "p18_teacher": {
            sp: summarize_arm_cm(t012["p18_local12ch_teacher"][sp])
            for sp in ["train_240", "val_60"]
        },
        "source_p18_val_3seed": {},
        "clinical_3seed": {},
        "paired_vs_controls_3seed": {},
        "hmc_3seed": {},
        "paired_on_hmc_151": {},
    }
    t12_arms = ["local12ch_kd30s", "local12ch_hard5s"]
    for sfx in t12_arms:
        vals = [t012["models_meta"][f"s{sd}_tiny_{sfx}"]["best_val_f1"] for sd in seeds_3]
        t12_block["source_p18_val_3seed"][sfx] = {
            "mean": round(statistics.mean(vals), 4),
            "sd": round(statistics.stdev(vals), 4),
            "per_seed": {str(sd): round(v, 4) for sd, v in zip(seeds_3, vals)},
        }
    for cohort in ["hmc", "cap", "ucddb"]:
        d12c = {sd: {} for sd in seeds_3}
        for sd in seeds_3:
            for sfx in t12_arms:
                d12c[sd][sfx] = {r["sub"]: (metrics_from_cm(r["cm"]), r["ece"]) for r in t012[f"{cohort}_per_subject"][f"s{sd}_tiny_{sfx}"]}
            for arm in ["student_hard5s", "student_kd30s", "student_kd_1ch_teacher", "student_scratch"]:
                d12c[sd][arm] = {r["sub"]: (metrics_from_cm(r["cm"]), r["ece"]) for r in get_rows(cohort, sd, arm)}
        subs_c = sorted(set.intersection(*(set(d12c[sd][k].keys()) for sd in seeds_3 for k in (t12_arms + ["student_hard5s", "student_kd30s", "student_kd_1ch_teacher", "student_scratch"]))))
        t12_block["clinical_3seed"][cohort] = {"n_nights": len(subs_c), "arms": {}}
        for sfx in t12_arms:
            f1s = [statistics.mean(d12c[sd][sfx][s][0]["f1"] for s in subs_c) for sd in seeds_3]
            kaps = [statistics.mean(d12c[sd][sfx][s][0]["kap"] for s in subs_c) for sd in seeds_3]
            eces = [statistics.mean(d12c[sd][sfx][s][1] for s in subs_c) for sd in seeds_3]
            n3_maes = [statistics.mean(abs(d12c[sd][sfx][s][0]["p_n3p"] - d12c[sd][sfx][s][0]["t_n3p"]) for s in subs_c) for sd in seeds_3]
            n3_biases = [statistics.mean((d12c[sd][sfx][s][0]["p_n3p"] - d12c[sd][sfx][s][0]["t_n3p"]) for s in subs_c) for sd in seeds_3]
            tst_maes = [statistics.mean(abs(d12c[sd][sfx][s][0]["p_tst"] - d12c[sd][sfx][s][0]["t_tst"]) for s in subs_c) for sd in seeds_3]
            t12_block["clinical_3seed"][cohort]["arms"][sfx] = {
                "f1_seeds": [round(x, 4) for x in f1s],
                "f1_mean": round(statistics.mean(f1s), 4), "f1_sd": round(statistics.stdev(f1s), 4),
                "kap_seeds": [round(x, 4) for x in kaps],
                "kap_mean": round(statistics.mean(kaps), 4), "kap_sd": round(statistics.stdev(kaps), 4),
                "ece_mean": round(statistics.mean(eces), 4), "ece_sd": round(statistics.stdev(eces), 4),
                "n3_mae_mean": round(statistics.mean(n3_maes), 2),
                "n3_bias_mean": round(statistics.mean(n3_biases), 2),
                "tst_mae_mean": round(statistics.mean(tst_maes), 2),
            }
        t12_block["paired_vs_controls_3seed"][cohort] = {}
        for a, b in [
            ("student_hard5s", "local12ch_hard5s"),
            ("student_kd30s", "local12ch_kd30s"),
            ("local12ch_hard5s", "student_kd_1ch_teacher"),
            ("local12ch_hard5s", "student_scratch"),
            ("local12ch_kd30s", "student_kd_1ch_teacher"),
            ("local12ch_kd30s", "student_scratch"),
        ]:
            df1 = [statistics.mean(d12c[sd][a][s][0]["f1"] - d12c[sd][b][s][0]["f1"] for sd in seeds_3) for s in subs_c]
            dk = [statistics.mean(d12c[sd][a][s][0]["kap"] - d12c[sd][b][s][0]["kap"] for sd in seeds_3) for s in subs_c]
            mf1, lf1, hf1 = boot_ci(df1)
            mk, lk, hk = boot_ci(dk)
            wf1, nf1 = sum(1 for x in df1 if x > 0), sum(1 for x in df1 if x != 0)
            wk, nk = sum(1 for x in dk if x > 0), sum(1 for x in dk if x != 0)
            t12_block["paired_vs_controls_3seed"][cohort][f"{a}_vs_{b}"] = {
                "n_nights": len(subs_c),
                "df1_pp": round(mf1 * 100, 2), "df1_ci95_pp": [round(lf1 * 100, 2), round(hf1 * 100, 2)],
                "df1_wins": f"{wf1}/{nf1}", "df1_p": exact_sign_p(wf1, nf1),
                "dkap_pp": round(mk * 100, 2), "dkap_ci95_pp": [round(lk * 100, 2), round(hk * 100, 2)],
                "dkap_wins": f"{wk}/{nk}", "dkap_p": exact_sign_p(wk, nk),
            }
    # Backward-compatible HMC alias keys
    for sfx in t12_arms:
        h = t12_block["clinical_3seed"]["hmc"]["arms"][sfx]
        t12_block["hmc_3seed"][sfx] = {
            "n_nights": t12_block["clinical_3seed"]["hmc"]["n_nights"],
            "f1_mean": h["f1_mean"], "f1_sd": h["f1_sd"],
            "kap_mean": h["kap_mean"], "kap_sd": h["kap_sd"],
            "ece_mean": h["ece_mean"], "ece_sd": h["ece_sd"],
        }
    t12_block["paired_on_hmc_151"] = {
        k: t12_block["paired_vs_controls_3seed"]["hmc"][k]
        for k in [
            "student_hard5s_vs_local12ch_hard5s",
            "student_kd30s_vs_local12ch_kd30s",
            "local12ch_hard5s_vs_student_kd_1ch_teacher",
            "local12ch_hard5s_vs_student_scratch",
        ]
    }
    locked["local_12ch_teacher_ablation_t012"] = t12_block

    # 13. HMC N=933 3-Seed hard5s vs Frozen 12-ch SleepFM FullPSG Paired Test (n=151)
    sfm_hmc = {r["sub"]: metrics_from_cm(r["cm"]) for r in t004["hmc_baselines_per_subject"]["hmc_sleepfm_full_bp"]}
    hmc_vs_sfm = {}
    for arch_label, getter in [("tinynet_n933_hard5s", get_tiny_n933_rows), ("somnonet_nano_n933_hard5s", get_nano_n933_rows)]:
        per_sd = [{r["sub"]: metrics_from_cm(r["cm"]) for r in getter("hmc", sd, "hard5s")} for sd in seeds_3]
        subs_s = sorted(set(sfm_hmc) & set.intersection(*(set(d) for d in per_sd)))
        df1 = [statistics.mean(d[s]["f1"] for d in per_sd) - sfm_hmc[s]["f1"] for s in subs_s]
        dk = [statistics.mean(d[s]["kap"] for d in per_sd) - sfm_hmc[s]["kap"] for s in subs_s]
        mf1, lf1, hf1 = boot_ci(df1)
        mk, lk, hk = boot_ci(dk)
        wf1, nf1 = sum(1 for x in df1 if x > 0), sum(1 for x in df1 if x != 0)
        wk, nk = sum(1 for x in dk if x > 0), sum(1 for x in dk if x != 0)
        hmc_vs_sfm[arch_label] = {
            "n_nights": len(subs_s),
            "df1_pp": round(mf1 * 100, 2), "df1_ci95_pp": [round(lf1 * 100, 2), round(hf1 * 100, 2)],
            "df1_wins": f"{wf1}/{nf1}", "df1_p_sign": exact_sign_p(wf1, nf1), "df1_p_wilcoxon": wilcoxon_p(df1),
            "dkap_pp": round(mk * 100, 2), "dkap_ci95_pp": [round(lk * 100, 2), round(hk * 100, 2)],
            "dkap_wins": f"{wk}/{nk}", "dkap_p_sign": exact_sign_p(wk, nk), "dkap_p_wilcoxon": wilcoxon_p(dk),
        }
    locked["hmc_n933_vs_sleepfm_fullpsg"] = hmc_vs_sfm

    # 14. Full N=933 3-Seed 4-Endpoint Clinical Macro-Architecture + Bland-Altman 95% LoA + Wilcoxon
    def build_full_4ep(getter):
        ep_keys = [("n3", "p_n3p", "t_n3p"), ("tst", "p_tst", "t_tst"), ("se", "p_se", "t_se"), ("rem", "p_remp", "t_remp")]
        raw_p_sign, raw_p_wilc, entries = [], [], []
        out = {}
        for cname in ["hmc", "cap", "ucddb"]:
            r_kd = [getter(cname, sd, "kd_1ch") for sd in seeds_3]
            r_h5 = [getter(cname, sd, "hard5s") for sd in seeds_3]
            subs = sorted(set.intersection(*(set(r["sub"] for r in rl) for rl in r_kd + r_h5)))
            mkd = [{r["sub"]: metrics_from_cm(r["cm"]) for r in rl} for rl in r_kd]
            mh5 = [{r["sub"]: metrics_from_cm(r["cm"]) for r in rl} for rl in r_h5]
            out[cname] = {"n_subjects": len(subs)}
            for ep, pk, tk in ep_keys:
                kd_ae = [statistics.mean(abs(d[s][pk] - d[s][tk]) for d in mkd) for s in subs]
                kd_b  = [statistics.mean((d[s][pk] - d[s][tk]) for d in mkd) for s in subs]
                h5_ae = [statistics.mean(abs(d[s][pk] - d[s][tk]) for d in mh5) for s in subs]
                h5_b  = [statistics.mean((d[s][pk] - d[s][tk]) for d in mh5) for s in subs]
                da = [a - b for a, b in zip(h5_ae, kd_ae)]
                w_neg, n_nt = sum(1 for x in da if x < 0), sum(1 for x in da if x != 0)
                ps, pw = exact_sign_p(w_neg, n_nt), wilcoxon_p(da)
                def ci_b(v):
                    m, lo, hi = boot_ci(v)
                    return {"mean": round(m, 2), "ci95": [round(lo, 2), round(hi, 2)]}
                def loa_b(v):
                    m = statistics.mean(v)
                    sd = statistics.stdev(v) if len(v) > 1 else 0.0
                    return [round(m - 1.96 * sd, 1), round(m + 1.96 * sd, 1)]
                rec = {
                    "kd1ch_mae": ci_b(kd_ae), "kd1ch_bias": ci_b(kd_b), "kd1ch_loa95": loa_b(kd_b),
                    "hard5s_mae": ci_b(h5_ae), "hard5s_bias": ci_b(h5_b), "hard5s_loa95": loa_b(h5_b),
                    "delta_mae": {**ci_b(da), "wins": f"{w_neg}/{n_nt}", "p_sign": ps, "p_wilcoxon": pw},
                }
                out[cname][ep] = rec
                entries.append(rec["delta_mae"])
                raw_p_sign.append(ps)
                raw_p_wilc.append(pw)
        hs, hw = holm_bonferroni(raw_p_sign), holm_bonferroni(raw_p_wilc)
        for idx, rec in enumerate(entries):
            rec["p_holm_12_sign"] = hs[idx]
            rec["p_holm_12_wilcoxon"] = hw[idx]
        return out

    locked["n933_full_macro_4endpoints"] = {
        "tinynet_n933_3seed": build_full_4ep(get_tiny_n933_rows),
        "somnonet_nano_n933_3seed": build_full_4ep(get_nano_n933_rows),
    }

    # 15. N=240 3-Seed Mean Macro-Architecture (resolves single-seed vs 3-seed discrepancy in Table S2)
    n240_m3 = {}
    for cohort in ["hmc", "cap", "ucddb"]:
        n240_m3[cohort] = {}
        for arm in arms:
            per_sd = [{r["sub"]: metrics_from_cm(r["cm"]) for r in get_rows(cohort, sd, arm)} for sd in seeds_3]
            subs = sorted(set.intersection(*(set(d) for d in per_sd)))
            n240_m3[cohort][arm] = {
                "n_nights": len(subs),
                "tst_mae_min": round(statistics.mean(statistics.mean(abs(d[s]["p_tst"] - d[s]["t_tst"]) for d in per_sd) for s in subs), 2),
                "se_mae_pct": round(statistics.mean(statistics.mean(abs(d[s]["p_se"] - d[s]["t_se"]) for d in per_sd) for s in subs), 2),
                "se_r": round(statistics.mean(pearson_r([d[s]["t_se"] for s in subs], [d[s]["p_se"] for s in subs]) for d in per_sd), 4),
                "n3_mae_pct": round(statistics.mean(statistics.mean(abs(d[s]["p_n3p"] - d[s]["t_n3p"]) for d in per_sd) for s in subs), 2),
                "n3_bias_pct": round(statistics.mean(statistics.mean((d[s]["p_n3p"] - d[s]["t_n3p"]) for d in per_sd) for s in subs), 2),
                "rem_mae_pct": round(statistics.mean(statistics.mean(abs(d[s]["p_remp"] - d[s]["t_remp"]) for d in per_sd) for s in subs), 2),
            }
    locked["n240_macro_3seed"] = n240_m3
    locked["boas_t005_config"] = t005.get("config", {})

    # 16. T013 Raspberry Pi 3 Model B Embedded Edge Benchmark (Dual-Backbone, Isolated Subprocess VmHWM)
    t013_rpi_path = f"{BASE}/T013_mobile_edge_benchmark/rpi3b_results.json"
    if os.path.exists(t013_rpi_path):
        t013_rpi = json.load(open(t013_rpi_path))
        rb = t013_rpi["benchmarks"]
        rpi_summary = {
            "hardware": t013_rpi["hardware"],
            "protocol": t013_rpi["protocol"],
            "isolation_mode": t013_rpi["isolation_mode"],
            "night_8h_960ep_symmetric_chunked": {},
            "night_8h_960ep_tiny_monolithic": {},
            "epoch_30s": {},
            "ratios_vs_somnonet_nano": {},
        }
        for th in ["cpu_1t", "cpu_2t", "cpu_4t"]:
            t_ch = rb["tinysleepedgenet_night_8h_960ep_chunked"][th]
            s_ch = rb["somnonet_nano_night_8h_960ep_chunked"][th]
            t_mo = rb["tinysleepedgenet_night_8h_960ep_monolithic"][th]
            t_ep = rb["tinysleepedgenet_epoch_30s"][th]
            s_ep = rb["somnonet_nano_epoch_30s"][th]
            rpi_summary["night_8h_960ep_symmetric_chunked"][th] = {
                "tinynet": {
                    "median_s": round(t_ch["median_ms"] / 1000.0, 2),
                    "mean_s": round(t_ch["mean_ms"] / 1000.0, 2),
                    "sd_s": round(t_ch["sd_ms"] / 1000.0, 3),
                    "p95_s": round(t_ch["p95_ms"] / 1000.0, 2),
                    "peak_rss_mb": round(t_ch["peak_rss_mb"], 1),
                    "rtf": round(28800000.0 / t_ch["median_ms"]),
                    "ref_first5_max_abs_diff": t_ch["ref_first5_max_abs_diff"],
                    "ref_out_sum_abs_diff": t_ch["ref_out_sum_abs_diff"],
                },
                "somnonet_nano": {
                    "median_s": round(s_ch["median_ms"] / 1000.0, 2),
                    "mean_s": round(s_ch["mean_ms"] / 1000.0, 2),
                    "sd_s": round(s_ch["sd_ms"] / 1000.0, 2),
                    "p95_s": round(s_ch["p95_ms"] / 1000.0, 2),
                    "peak_rss_mb": round(s_ch["peak_rss_mb"], 1),
                    "rtf": round(28800000.0 / s_ch["median_ms"]),
                    "ref_first5_max_abs_diff": s_ch["ref_first5_max_abs_diff"],
                    "ref_out_sum_abs_diff": s_ch["ref_out_sum_abs_diff"],
                },
            }
            rpi_summary["night_8h_960ep_tiny_monolithic"][th] = {
                "median_s": round(t_mo["median_ms"] / 1000.0, 2),
                "mean_s": round(t_mo["mean_ms"] / 1000.0, 2),
                "sd_s": round(t_mo["sd_ms"] / 1000.0, 3),
                "p95_s": round(t_mo["p95_ms"] / 1000.0, 2),
                "peak_rss_mb": round(t_mo["peak_rss_mb"], 1),
                "rtf": round(28800000.0 / t_mo["median_ms"]),
            }
            rpi_summary["epoch_30s"][th] = {
                "tinynet_median_ms": round(t_ep["median_ms"], 2),
                "tinynet_p95_ms": round(t_ep["p95_ms"], 2),
                "tinynet_rss_mb": round(t_ep["peak_rss_mb"], 1),
                "somnonet_nano_median_ms": round(s_ep["median_ms"], 2),
                "somnonet_nano_p95_ms": round(s_ep["p95_ms"], 2),
                "somnonet_nano_rss_mb": round(s_ep["peak_rss_mb"], 1),
                "speedup_epoch": round(s_ep["median_ms"] / t_ep["median_ms"], 2),
            }
            rpi_summary["ratios_vs_somnonet_nano"][th] = {
                "chunked_speedup": round(s_ch["median_ms"] / t_ch["median_ms"], 2),
                "chunked_rss_reduction": round(s_ch["peak_rss_mb"] / t_ch["peak_rss_mb"], 2),
                "monolithic_speedup": round(s_ch["median_ms"] / t_mo["median_ms"], 2),
            }
        locked["rpi3b_embedded_edge_t013"] = rpi_summary

    t013_and_path = f"{BASE}/T013_mobile_edge_benchmark/android_results.json"
    if os.path.exists(t013_and_path):
        t013_and = json.load(open(t013_and_path))
        ab = t013_and["benchmarks"]
        and_summary = {
            "hardware": t013_and["hardware"],
            "night_8h_960ep_symmetric_chunked": {},
            "night_8h_960ep_tiny_monolithic": {},
            "epoch_30s": {},
            "ratios_vs_somnonet_nano": {},
            "nnapi_4t_tiny_monolithic": None,
            "numerical_parity_vs_pytorch": t013_and.get("numerical_parity_vs_pytorch", {}),
        }
        for th in ["cpu_1t", "cpu_2t", "cpu_4t"]:
            t_ch = ab["tinysleepedgenet_night_8h_960ep_chunked"][th]
            s_ch = ab["somnonet_nano_night_8h_960ep"][th]
            t_mo = ab["tinysleepedgenet_night_8h_960ep"][th]
            t_ep = ab["tinysleepedgenet_epoch_30s"][th]
            s_ep = ab["somnonet_nano_epoch_30s"][th]
            and_summary["night_8h_960ep_symmetric_chunked"][th] = {
                "tinynet": {
                    "median_ms": round(t_ch["median_ms"], 2),
                    "mean_ms": round(t_ch["mean_ms"], 2),
                    "sd_ms": round(t_ch["sd_ms"], 2),
                    "p95_ms": round(t_ch["p95_ms"], 2),
                    "peak_rss_mb": round(t_ch["peak_rss_mb"], 1),
                    "rtf": round(28800000.0 / t_ch["median_ms"]),
                },
                "somnonet_nano": {
                    "median_ms": round(s_ch["median_ms"], 2),
                    "mean_ms": round(s_ch["mean_ms"], 2),
                    "sd_ms": round(s_ch["sd_ms"], 2),
                    "p95_ms": round(s_ch["p95_ms"], 2),
                    "peak_rss_mb": round(s_ch["peak_rss_mb"], 1),
                    "rtf": round(28800000.0 / s_ch["median_ms"]),
                },
            }
            and_summary["night_8h_960ep_tiny_monolithic"][th] = {
                "median_ms": round(t_mo["median_ms"], 2),
                "mean_ms": round(t_mo["mean_ms"], 2),
                "sd_ms": round(t_mo["sd_ms"], 2),
                "p95_ms": round(t_mo["p95_ms"], 2),
                "peak_rss_mb": round(t_mo["peak_rss_mb"], 1),
                "rtf": round(28800000.0 / t_mo["median_ms"]),
            }
            and_summary["epoch_30s"][th] = {
                "tinynet_median_ms": round(t_ep["median_ms"], 2),
                "tinynet_p95_ms": round(t_ep["p95_ms"], 2),
                "tinynet_rss_mb": round(t_ep["peak_rss_mb"], 1),
                "somnonet_nano_median_ms": round(s_ep["median_ms"], 2),
                "somnonet_nano_p95_ms": round(s_ep["p95_ms"], 2),
                "somnonet_nano_rss_mb": round(s_ep["peak_rss_mb"], 1),
                "speedup_epoch": round(s_ep["median_ms"] / t_ep["median_ms"], 2),
            }
            and_summary["ratios_vs_somnonet_nano"][th] = {
                "chunked_speedup": round(s_ch["median_ms"] / t_ch["median_ms"], 2),
                "chunked_rss_reduction": round(s_ch["peak_rss_mb"] / t_ch["peak_rss_mb"], 2),
                "monolithic_speedup": round(s_ch["median_ms"] / t_mo["median_ms"], 2),
            }
        nn = ab["tinysleepedgenet_night_8h_960ep"].get("nnapi_4t")
        if isinstance(nn, dict):
            t4m = ab["tinysleepedgenet_night_8h_960ep"]["cpu_4t"]
            and_summary["nnapi_4t_tiny_monolithic"] = {
                "median_ms": round(nn["median_ms"], 2),
                "p95_ms": round(nn["p95_ms"], 2),
                "peak_rss_mb": round(nn["peak_rss_mb"], 1),
                "slowdown_vs_cpu_4t": round(nn["median_ms"] / t4m["median_ms"], 2),
                "rss_overhead_vs_cpu_4t": round(nn["peak_rss_mb"] / t4m["peak_rss_mb"], 2),
            }
        locked["android_smartphone_edge_t013"] = and_summary

    # ==================== T014: N3 Logit-Bias Counterfactual & SleepFM 1-ch CAP/UCDDB ====================
    t014_path = os.path.join(BASE, "T014_n3_logit_bias_counterfactual", "t014_results.json")
    if os.path.exists(t014_path):
        with open(t014_path) as f:
            t014 = json.load(f)
        locked["n3_logit_bias_counterfactual_t014"] = {
            "counterfactual_n3_logit_bias": t014["counterfactual_n3_logit_bias"],
            "sleepfm_1ch_external": {
                k: {kk: vv for kk, vv in v.items() if kk != "per_subject"}
                for k, v in t014["sleepfm_1ch_external"].items()
            },
        }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(locked, f, indent=2)
    print(f"Saved locked single-source-of-truth metrics to {OUT_PATH}")
    print("\n=== CAP 8-Subgroup 3-Seed Paired (hard5s vs matched 1ch_kd) + Holm/BH-FDR ===")
    for r in locked["cap_subgroups_3seed_fdr"]["student_hard5s_vs_student_kd_1ch_teacher"]:
        print(
            f"  {r['subgroup']:6s} (n={r['n']:2d}) | dF1={r['df1_pp']:+5.2f}pp {r['df1_wins']:>5s} "
            f"(p={r['df1_p_raw']:.4g}, Holm={r['df1_p_holm']:.4g}, FDR={r['df1_q_fdr']:.4g}) | "
            f"dKap={r['dkap_pp']:+5.2f}pp {r['dkap_wins']:>5s} "
            f"(p={r['dkap_p_raw']:.4g}, Holm={r['dkap_p_holm']:.4g}, FDR={r['dkap_q_fdr']:.4g})"
        )


if __name__ == "__main__":
    main()
