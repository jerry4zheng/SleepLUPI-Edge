#!/usr/bin/env python3
"""
Fig. 4 (Single-Column, 3.50"):
BOAS Dry-Electrode Headband (128 nights / 100 unique participants) Domain Shift & Few-Shot Recalibration.
Strict 5-class participant-averaged Macro-F1 across 0% (Zero-Shot) and 10%/25%/100% nested
participant-grouped recalibration budgets (8, 20, 80 labeled participants; 80/20 inner train/val).
"""

import numpy as np
import matplotlib.pyplot as plt
from jbhi_style import apply_jbhi_style, load_locked, save_jbhi_figure, COL_SINGLE, COLORS


def main():
    apply_jbhi_style()
    locked = load_locked()
    zs = locked["boas_wearable_t005_strict5"]["zeroshot"]
    fs = locked["boas_wearable_t005_strict5"]["fewshot"]

    x_pos = np.array([0, 1, 2, 3])
    x_labels = ["Zero-Shot\n(0 subj.)", "10%\n(8 subj.)", "25%\n(20 subj.)", "100%\n(80 subj.)"]

    # Primary comparison arms (prominent) + light reference arms
    series = [
        ("Priv-5s (Ours)",       COLORS["hard5s"],  "D", "-",  1.85, 4.6, 1.0, [
            zs["zs_student_hard5s"]["pid_macro_f1_mean"],
            fs["frac_10"]["ft_from_priv_hard5s"]["pid_macro_f1_mean"],
            fs["frac_25"]["ft_from_priv_hard5s"]["pid_macro_f1_mean"],
            fs["frac_100"]["ft_from_priv_hard5s"]["pid_macro_f1_mean"],
        ]),
        ("Priv-30s (Ours)",      COLORS["kd30s"],   "o", "-.", 1.25, 3.8, 0.95, [
            zs["zs_student_kd30s"]["pid_macro_f1_mean"],
            fs["frac_10"]["ft_from_priv_kd30s"]["pid_macro_f1_mean"],
            fs["frac_25"]["ft_from_priv_kd30s"]["pid_macro_f1_mean"],
            fs["frac_100"]["ft_from_priv_kd30s"]["pid_macro_f1_mean"],
        ]),
        ("Matched 1-ch KD",      COLORS["1ch_kd"],  "^", "-",  1.25, 3.8, 0.95, [
            zs["zs_student_kd_1ch_teacher"]["pid_macro_f1_mean"],
            fs["frac_10"]["ft_from_1ch_kd"]["pid_macro_f1_mean"],
            fs["frac_25"]["ft_from_1ch_kd"]["pid_macro_f1_mean"],
            fs["frac_100"]["ft_from_1ch_kd"]["pid_macro_f1_mean"],
        ]),
        ("1-ch Scratch (P18)",   "#A8B0B9",         "s", ":",  0.95, 3.3, 0.85, [
            zs["zs_student_scratch"]["pid_macro_f1_mean"],
            fs["frac_10"]["ft_from_p18_scratch"]["pid_macro_f1_mean"],
            fs["frac_25"]["ft_from_p18_scratch"]["pid_macro_f1_mean"],
            fs["frac_100"]["ft_from_p18_scratch"]["pid_macro_f1_mean"],
        ]),
    ]
    from_scratch_vals = [
        np.nan,
        fs["frac_10"]["boas_from_scratch"]["pid_macro_f1_mean"],
        fs["frac_25"]["boas_from_scratch"]["pid_macro_f1_mean"],
        fs["frac_100"]["boas_from_scratch"]["pid_macro_f1_mean"],
    ]

    fig, ax = plt.subplots(figsize=(COL_SINGLE, 1.65))

    # Separate strict zero-shot from participant-grouped recalibration
    ax.axvline(0.5, color="#888888", linestyle="--", linewidth=0.85, zorder=1)
    ax.text(0.02, 74.5, "Zero-Shot", ha="center", va="top", fontsize=6.0, color="#555555", style="italic")
    ax.text(1.95, 74.5, "Participant-Grouped Recalibration", ha="center", va="top",
            fontsize=6.1, color=COLORS["hard5s"], fontweight="bold")

    for lbl, col, mk, ls, lw, ms, alp, vals in series:
        ax.plot(x_pos, [v * 100.0 for v in vals], label=lbl, color=col, marker=mk,
                linestyle=ls, linewidth=lw, markersize=ms, alpha=alp, zorder=4 if "5s" in lbl else 3)

    ax.plot(x_pos[1:], [v * 100.0 for v in from_scratch_vals[1:]], label="BOAS From-Scratch",
            color="#666666", marker="x", linestyle="--", linewidth=1.0, markersize=4.3, zorder=2)

    # Unambiguous budget-specific annotation at 10% (8 labeled subjects)
    f10_h5 = fs["frac_10"]["ft_from_priv_hard5s"]["pid_macro_f1_mean"] * 100.0
    f10_sc = fs["frac_10"]["boas_from_scratch"]["pid_macro_f1_mean"] * 100.0
    jump_pp = f10_h5 - f10_sc
    ax.annotate(f"At 10% (8 subj.):\nPriv-5s +{jump_pp:.1f} pp\nvs. BOAS Scratch",
                xy=(1.0, f10_h5), xytext=(1.18, 34.5),
                arrowprops=dict(arrowstyle="->", color=COLORS["hard5s"], lw=0.9),
                fontsize=5.8, fontweight="bold", color=COLORS["hard5s"], linespacing=1.12)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels, fontsize=6.6)
    ax.set_ylabel("Participant Macro-F1 (%)", fontsize=7.0)
    ax.set_xlim(-0.32, 3.25)
    ax.set_ylim(10, 77)
    ax.yaxis.grid(True, linestyle="--", alpha=0.3, color=COLORS["grid"], zorder=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.02), fontsize=5.5, handlelength=1.4, labelspacing=0.22)

    save_jbhi_figure(fig, "Fig4_boas_wearable_recalibration")


if __name__ == "__main__":
    main()
