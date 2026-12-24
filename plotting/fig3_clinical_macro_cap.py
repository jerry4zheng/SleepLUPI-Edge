#!/usr/bin/env python3
"""
Fig. 3 (Double-Column, 7.16"):
Clinical Sleep Macro-Architecture Correction & CAP 8/8 Neurological Pathology Breakdown.
  Panel (a): Clinical N3% MAE & Bias across HMC (151), CAP (108), UCDDB (25) — showing ~50% error reduction.
  Panel (b): CAP 8/8 pathology subgroup Cohen's Kappa (Privileged 5s vs. 1-ch KD DistillSleep vs. YASA 1-ch).
"""

import json
import os
import statistics
import numpy as np
import matplotlib.pyplot as plt
from jbhi_style import (
    apply_jbhi_style, load_locked, save_jbhi_figure, set_panel_header,
    COL_DOUBLE, COLORS, RAW_OUT_ROOT
)


def kappa_from_cm(cm):
    tot = sum(sum(r) for r in cm)
    row_s = [sum(cm[i]) for i in range(5)]
    col_s = [sum(cm[i][j] for i in range(5)) for j in range(5)]
    po = sum(cm[i][i] for i in range(5)) / tot
    pe = sum(row_s[i] * col_s[i] for i in range(5)) / (tot * tot)
    return (po - pe) / (1.0 - pe) if (1.0 - pe) > 0 else 0.0


def main():
    apply_jbhi_style()
    locked = load_locked()
    t006b = json.load(open(os.path.join(RAW_OUT_ROOT, "T006b_cap_fixed_and_ucddb/t006b_results.json")))
    t008 = json.load(open(os.path.join(RAW_OUT_ROOT, "T008_multiseed_robustness/t008_results.json")))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(COL_DOUBLE, 1.80), gridspec_kw={"width_ratios": [0.94, 1.46]})
    plt.subplots_adjust(wspace=0.60, left=0.075, right=0.99, top=0.87, bottom=0.19)

    # ==================== Panel (a): Clinical N3% MAE across 3 Clinical PSG Cohorts ====================
    cohorts = [("hmc", "HMC\n(n=151)"), ("cap", "CAP\n(n=108)"), ("ucddb", "UCDDB\n(n=25)")]
    models = [
        ("student_scratch",        "1-ch Scratch",      COLORS["scratch"], ""),
        ("student_kd_1ch_teacher", "Matched 1-ch KD",   COLORS["1ch_kd"],  "///"),
        ("student_kd30s",          "Priv-30s (Ours)",   COLORS["kd30s"],   ""),
        ("student_hard5s",         "Priv-5s (Ours)",    COLORS["hard5s"],  ""),
    ]
    x = np.arange(len(cohorts))
    w = 0.19

    for idx, (arm, lbl, col, ht) in enumerate(models):
        maes = [locked["n240_macro_3seed"][c][arm]["n3_mae_pct"] for c, _ in cohorts]
        biases = [locked["n240_macro_3seed"][c][arm]["n3_bias_pct"] for c, _ in cohorts]
        off = (idx - 1.5) * w
        ax1.bar(x + off, maes, w * 0.90, color=col, edgecolor="white", linewidth=0.5, hatch=ht, label=lbl, zorder=3)
        if arm in ("student_kd_1ch_teacher", "student_hard5s"):
            x_shift = 0.05 if arm == "student_hard5s" else 0.0
            for xi, (m_val, b_val) in enumerate(zip(maes, biases)):
                ax1.text(xi + off + x_shift, m_val + 0.40, f"{m_val:.2f}%", ha="center", va="bottom",
                         fontsize=6.3, fontweight="bold" if arm == "student_hard5s" else "normal",
                         color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in cohorts], fontsize=7.2)
    ax1.set_ylabel("Clinical N3% MAE (% of TST)", fontsize=7.4)
    ax1.set_ylim(0, 20.6)
    ax1.set_yticks([0, 5, 10, 15, 20])
    ax1.yaxis.grid(True, linestyle="--", alpha=0.45, color=COLORS["grid"], zorder=0)
    set_panel_header(ax1, "(a)", "Clinical N3% MAE (N=240)", tag_size=8.2, sub_size=7.6, y=1.04, dx=0.115)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.51, 1.02), fontsize=5.8, ncol=2,
               columnspacing=0.65, handletextpad=0.35, labelspacing=0.22, borderaxespad=0.2)

    # ==================== Panel (b): CAP 8/8 Pathology Subgroups (Kappa) ====================
    subgroups_order = [
        ("Healthy", "Healthy (n=16)"),
        ("Insomnia", "Insomnia (n=9)"),
        ("PLM", "PLM (n=10)"),
        ("NFLE", "NFLE (n=40)"),
        ("Narcolepsy", "Narcolepsy (n=5)"),
        ("RBD", "RBD (n=22)"),
        ("SDB", "SDB (n=4)"),
        ("Bruxism", "Bruxism (n=2)"),
    ]
    # Use 3-seed subject averages (seeds 42, 123, 2026) so plotted gaps match exact 3-seed ΔKappa labels
    sub_to_grp = {r["sub"]: r["subgroup"] for r in t006b["cap_per_subject"]["student_hard5s"]}
    cap_by_grp = {arm: {} for arm in ["student_hard5s", "student_kd_1ch_teacher", "yasa_1ch"]}
    for r in t006b["cap_per_subject"]["yasa_1ch"]:
        cap_by_grp["yasa_1ch"].setdefault(r["subgroup"], []).append(kappa_from_cm(r["cm"]))
    for arm in ["student_hard5s", "student_kd_1ch_teacher"]:
        seed_maps = [
            {r["sub"]: kappa_from_cm(r["cm"]) for r in t006b["cap_per_subject"][arm]},
            {r["sub"]: kappa_from_cm(r["cm"]) for r in t008["cap_per_subject"][f"s123_{arm}"]},
            {r["sub"]: kappa_from_cm(r["cm"]) for r in t008["cap_per_subject"][f"s2026_{arm}"]},
        ]
        for sub, g in sub_to_grp.items():
            cap_by_grp[arm].setdefault(g, []).append(statistics.mean(sm[sub] for sm in seed_maps))

    y = np.arange(len(subgroups_order))[::-1]
    h5_vals = [statistics.mean(cap_by_grp["student_hard5s"][g]) for g, _ in subgroups_order]
    c1_vals = [statistics.mean(cap_by_grp["student_kd_1ch_teacher"][g]) for g, _ in subgroups_order]
    ya_vals = [statistics.mean(cap_by_grp["yasa_1ch"][g]) for g, _ in subgroups_order]

    # Dumbbell connectors highlighting gains of Priv-5s over Matched 1-ch KD
    for yi, v_h5, v_c1 in zip(y, h5_vals, c1_vals):
        ax2.plot([v_c1, v_h5], [yi, yi], color=COLORS["hard5s"], linewidth=1.7, alpha=0.65, zorder=2)

    ax2.scatter(ya_vals, y, s=24, color=COLORS["yasa"], edgecolors="white", linewidths=0.4, marker="s", label="YASA (1-ch)", zorder=3)
    ax2.scatter(c1_vals, y, s=32, color=COLORS["1ch_kd"], edgecolors="white", linewidths=0.4, marker="^", label="Matched 1-ch KD", zorder=4)
    ax2.scatter(h5_vals, y, s=38, color=COLORS["hard5s"], edgecolors="white", linewidths=0.4, marker="D", label="Priv-5s (Ours)", zorder=5)

    # Strictly use Cohen's Kappa Holm / BH-FDR significance on the Kappa axis
    fdr_map = {r["subgroup"]: r for r in locked["cap_subgroups_3seed_fdr"]["student_hard5s_vs_student_kd_1ch_teacher"]}
    for yi, (g, _) in zip(y, subgroups_order):
        r = fdr_map[g]
        dk = r["dkap_pp"]
        if r["dkap_p_holm"] < 0.001:
            star = "***"
        elif r["dkap_p_holm"] < 0.01:
            star = "**"
        elif r["dkap_p_holm"] < 0.05:
            star = "*"
        elif r["dkap_q_fdr"] < 0.05:
            star = "FDR*"
        else:
            star = "n.s."
        idx_g = subgroups_order.index((g, _))
        v_right = max(h5_vals[idx_g], c1_vals[idx_g], ya_vals[idx_g])
        ax2.text(v_right + 0.020, yi, f"+{dk:.2f} pp ({star})" if star != "n.s." else f"+{dk:.2f} pp (underpow.)",
                 va="center", ha="left", fontsize=6.4, fontweight="bold" if star != "n.s." else "normal",
                 color=COLORS["hard5s"] if star != "n.s." else "#666666")

    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl for _, lbl in subgroups_order], fontsize=7.0)
    ax2.set_xlabel("Subgroup Mean Cohen's Kappa (3-Seed, CAP, N=108)", fontsize=7.4)
    set_panel_header(ax2, "(b)", "CAP 8/8 Subgroups (N=240, Holm / FDR)", tag_size=8.2, sub_size=7.6, y=1.04, dx=0.075)
    ax2.set_xlim(0.34, 1.13)
    ax2.xaxis.grid(True, linestyle="--", alpha=0.45, color=COLORS["grid"], zorder=0)
    ax2.legend(loc="upper left", fontsize=6.1, handletextpad=0.25, borderaxespad=0.25, labelspacing=0.24)

    save_jbhi_figure(fig, "Fig3_clinical_macro_and_cap_subgroups")


if __name__ == "__main__":
    main()
