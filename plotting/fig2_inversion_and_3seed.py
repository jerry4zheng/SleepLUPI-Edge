#!/usr/bin/env python3
"""
Fig. 2 (Double-Column, 7.16"):
Cross-Center Generalization Inversion, Source Scaling (240->500->933), & Backbone-Agnostic Transfer.
  Panel (a): Source P18 Val (n=60) vs. External HMC (151), CAP (108), UCDDB (25) — 3-seed Mean ± SD SubF1 at N=240.
  Panel (b): Paired 3-seed subject-averaged ΔKappa (Privileged 5s vs. 1-ch KD) at N=240 with 95% bootstrap CIs.
  Panel (c): P18 Source-Training Scaling Curve (N = 240 -> 500 -> 933 nights) on HMC (151) & CAP (108).
  Panel (d): Backbone-Agnostic LUPI at N=933 — TinySleepEdgeNet (61.8K) vs. Official SomnoNet-Nano (49.2K, JBHI 2026).
"""

import json
import os
import random
import statistics
import numpy as np
import matplotlib.pyplot as plt
from jbhi_style import (
    apply_jbhi_style, load_locked, save_jbhi_figure, add_panel_label,
    COL_DOUBLE, COLORS, RAW_OUT_ROOT
)


def kappa_from_cm(cm):
    tot = sum(sum(r) for r in cm)
    row_s = [sum(cm[i]) for i in range(5)]
    col_s = [sum(cm[i][j] for i in range(5)) for j in range(5)]
    po = sum(cm[i][i] for i in range(5)) / tot
    pe = sum(row_s[i] * col_s[i] for i in range(5)) / (tot * tot)
    return (po - pe) / (1.0 - pe) if (1.0 - pe) > 0 else 0.0


def get_paired_dkappa_3seed(cohort, arm_a="student_hard5s", arm_b="student_kd_1ch_teacher"):
    t004 = json.load(open(os.path.join(RAW_OUT_ROOT, "T004_source_distill_hmc_bench/t004_results.json")))
    t006b = json.load(open(os.path.join(RAW_OUT_ROOT, "T006b_cap_fixed_and_ucddb/t006b_results.json")))
    t008 = json.load(open(os.path.join(RAW_OUT_ROOT, "T008_multiseed_robustness/t008_results.json")))

    def _rows(sd, arm):
        if sd == 42:
            return t004["hmc_students_per_subject"][arm] if cohort == "hmc" else t006b[f"{cohort}_per_subject"][arm]
        return t008[f"{cohort}_per_subject"][f"s{sd}_{arm}"]

    d = {sd: {} for sd in [42, 123, 2026]}
    for sd in [42, 123, 2026]:
        for arm in [arm_a, arm_b]:
            d[sd][arm] = {r["sub"]: kappa_from_cm(r["cm"]) for r in _rows(sd, arm)}
    subs = sorted(set.intersection(*(set(d[sd][arm].keys()) for sd in [42, 123, 2026] for arm in [arm_a, arm_b])))
    return [statistics.mean(d[sd][arm_a][s] - d[sd][arm_b][s] for sd in [42, 123, 2026]) * 100.0 for s in subs]


def main():
    apply_jbhi_style()
    locked = load_locked()

    fig, axes = plt.subplots(
        2, 2, figsize=(COL_DOUBLE, 3.05),
        gridspec_kw={"width_ratios": [1.18, 1.0], "height_ratios": [1.0, 1.0]}
    )
    plt.subplots_adjust(wspace=0.38, hspace=0.55, bottom=0.18, top=0.94)
    ax1, ax2 = axes[0, 0], axes[0, 1]
    ax3, ax4 = axes[1, 0], axes[1, 1]

    # ==================== Panel (a): Source-Val vs Cross-Center Inversion (N=240, 3-Seed) ====================
    domains = ["P18 Val\n(Src, n=60)", "HMC\n(NL, n=151)", "CAP\n(IT, n=108)", "UCDDB\n(IE, n=25)"]
    arm_specs = [
        ("student_scratch",        "1-ch Scratch",           COLORS["scratch"], "s", ""),
        ("student_kd_1ch_teacher", "Matched 1-ch KD",        COLORS["1ch_kd"],  "^", "///"),
        ("student_kd30s",          "Priv-30s (Ours)",        COLORS["kd30s"],   "o", ""),
        ("student_hard5s",         "Priv-5s (Ours)",         COLORS["hard5s"],  "D", ""),
    ]
    x = np.arange(len(domains))
    width = 0.19

    for idx, (arm, lbl, col, _, ht) in enumerate(arm_specs):
        means = [
            locked["source_p18_val_3seed"][arm]["mean"] * 100.0,
            locked["clinical_3seed"]["hmc"]["arms"][arm]["f1_mean"] * 100.0,
            locked["clinical_3seed"]["cap"]["arms"][arm]["f1_mean"] * 100.0,
            locked["clinical_3seed"]["ucddb"]["arms"][arm]["f1_mean"] * 100.0,
        ]
        sds = [
            locked["source_p18_val_3seed"][arm]["sd"] * 100.0,
            locked["clinical_3seed"]["hmc"]["arms"][arm]["f1_sd"] * 100.0,
            locked["clinical_3seed"]["cap"]["arms"][arm]["f1_sd"] * 100.0,
            locked["clinical_3seed"]["ucddb"]["arms"][arm]["f1_sd"] * 100.0,
        ]
        offset = (idx - 1.5) * width
        ax1.bar(
            x + offset, means, width * 0.92, yerr=sds, capsize=2.0,
            color=col, edgecolor="white", linewidth=0.5, hatch=ht, label=lbl,
            error_kw={"elinewidth": 0.85, "ecolor": "#333333"}, zorder=3
        )

    ax1.axvline(0.5, color="#888888", linestyle="--", linewidth=0.9, zorder=2)
    ax1.text(-0.02, 75.2, "In-Domain\n(Overfits)", ha="center", va="top", fontsize=6.5, color="#555555", style="italic")
    ax1.text(2.05, 75.2, "External Centers (Ranking Inverts)", ha="center", va="top", fontsize=6.8,
             color=COLORS["hard5s"], fontweight="bold")
    hmc_df1 = locked["clinical_paired_3seed"]["hmc"]["student_hard5s_vs_student_kd_1ch_teacher"]["df1_pp"]
    cap_df1 = locked["clinical_paired_3seed"]["cap"]["student_hard5s_vs_student_kd_1ch_teacher"]["df1_pp"]

    def draw_bracket(ax, x_left, x_right, y_top, label, color, tick_h=0.32):
        ax.plot([x_left, x_left, x_right, x_right],
                [y_top - tick_h, y_top, y_top, y_top - tick_h],
                color=color, linewidth=0.75, zorder=4)
        ax.text(0.5 * (x_left + x_right), y_top + 0.16, label,
                ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=color)

    draw_bracket(ax1, 1 - 0.5 * width, 1 + 1.5 * width, 69.75, f"+{hmc_df1:.2f} pp***", COLORS["hard5s"])
    draw_bracket(ax1, 2 - 0.5 * width, 2 + 1.5 * width, 71.50, f"+{cap_df1:.2f} pp***", COLORS["hard5s"])
    ax1.text(3 + 0.5 * width, 69.0, "n.s.", ha="center", fontsize=6.5, color="#666666", style="italic")

    ax1.set_xticks(x)
    ax1.set_xticklabels(domains, fontsize=7.0)
    ax1.set_ylabel("SubF1 (%, 3-Seed)", fontsize=7.5)
    ax1.set_ylim(62.0, 76.0)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.3, color=COLORS["grid"], zorder=0)
    add_panel_label(ax1, "(a)", x=-0.15, y=1.06)

    # ==================== Panel (b): Subject-Level Paired ΔKappa Distribution (N=240) ====================
    dk_hmc = get_paired_dkappa_3seed("hmc")
    dk_cap = get_paired_dkappa_3seed("cap")
    dk_ucd = get_paired_dkappa_3seed("ucddb")

    datasets = [dk_cap, dk_hmc, dk_ucd]
    ylabels = ["CAP (n=108)\n97/108 wins (***)", "HMC (n=151)\n128/151 wins (***)", "UCDDB (n=25)\n16/25 (n.s.)"]
    y_pos = np.arange(len(datasets))

    ax2.axvline(0.0, color="#333333", linestyle="--", linewidth=0.9, zorder=2)
    rng = np.random.default_rng(42)
    boot_rng = random.Random(42)
    n_boot = 10000
    for i, (vals, col) in enumerate(zip(datasets, [COLORS["hard5s"], COLORS["hard5s"], "#7A8694"])):
        arr = np.array(vals)
        jitter = rng.uniform(-0.16, 0.16, size=len(arr))
        ax2.scatter(arr, np.full_like(arr, y_pos[i]) + jitter, s=7, alpha=0.30, color=col, edgecolors="none", zorder=3)
        n_v = len(vals)
        mean_v = sum(vals) / n_v
        boots = sorted(sum(vals[boot_rng.randrange(n_v)] for _ in range(n_v)) / n_v for _ in range(n_boot))
        lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]
        ax2.errorbar(
            mean_v, y_pos[i], xerr=[[mean_v - lo], [hi - mean_v]],
            fmt="D", color="#111111", markerfacecolor=col, markersize=5.0,
            elinewidth=1.5, capsize=3.2, zorder=5
        )
        ax2.text(mean_v, y_pos[i] + 0.25, f"{mean_v:+.2f} pp", ha="center", va="bottom",
                 fontsize=7.0, fontweight="bold", color=col if i < 2 else "#5A6572",
                 bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.88), zorder=6)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(ylabels, fontsize=6.7)
    ax2.set_xlabel(r"Paired $\Delta\kappa$ (pp): Priv-5s $-$ 1-ch KD", fontsize=7.5)
    ax2.set_xlim(-12, 22)
    ax2.set_ylim(-0.55, 2.75)
    ax2.xaxis.grid(True, linestyle="--", alpha=0.3, color=COLORS["grid"], zorder=0)
    add_panel_label(ax2, "(b)", x=-0.28, y=1.06)

    # ==================== Panel (c): P18 Source Scaling Curve (N = 240 -> 500 -> 933) ====================
    scales_x = np.array([0, 1, 2])
    scale_labels = ["240\n(Baseline)", "500\n(2.1×)", "933\n(Full P18)"]
    t9b = locked["p18_scaling_t009b"]["clinical"]
    tiny_933_3s = locked["n933_tinynet_3seed"]["clinical"]
    nano_933_3s = locked["n933_somnonet_nano_3seed"]["clinical"]

    def get_curve(cohort, suffix):
        # 240 uses locked 3-seed mean; 500 uses T009b (s42); 933 uses locked 3-seed mean for core arms (s42 for kd30s)
        arm_240_map = {
            "scratch": "student_scratch",
            "kd_1ch": "student_kd_1ch_teacher",
            "kd30s": "student_kd30s",
            "hard5s": "student_hard5s",
        }
        v240 = locked["clinical_3seed"][cohort]["arms"][arm_240_map[suffix]]["f1_mean"] * 100.0
        v500 = t9b[cohort][f"scale500_tiny_{suffix}"]["sub_f1_mean"] * 100.0
        if suffix in tiny_933_3s[cohort]["arms"]:
            v933 = tiny_933_3s[cohort]["arms"][suffix]["f1_mean"] * 100.0
        else:
            v933 = t9b[cohort][f"scalefull_tiny_{suffix}"]["sub_f1_mean"] * 100.0
        return [v240, v500, v933]

    # (suffix, label, color, marker, linestyle, lw, is_3seed_flags, zorder)
    curve_specs = [
        ("scratch", "1-ch Scratch (61.8K)",  COLORS["scratch"], "s", ":",  1.4, [True, False, True],  3),
        ("kd_1ch",  "1-ch KD (61.8K)",       COLORS["1ch_kd"],  "^", "-.", 1.5, [True, False, True],  4),
        ("kd30s",   "Privileged 30s (61.8K)",COLORS["kd30s"],   "o", "--", 1.5, [True, False, False], 5),
        ("hard5s",  "Privileged 5s (61.8K)", COLORS["hard5s"],  "D", "-",  1.9, [True, False, True],  6),
    ]
    for sfx, lbl, col, mk, ls, lw, is_3s, zo in curve_specs:
        ys = get_curve("hmc", sfx)
        ax3.plot(scales_x, ys, color=col, linestyle=ls, linewidth=lw, zorder=zo)
        for xi, yi, three_seed in zip(scales_x, ys, is_3s):
            ax3.plot(
                xi, yi, color=col, marker=mk, markersize=4.8,
                markerfacecolor=col if three_seed else "white",
                markeredgecolor=col, markeredgewidth=1.2, zorder=zo + 0.2
            )

    # 680.5K 1-ch Teacher scaling curve (charcoal dashed + hollow markers to avoid Panel d sky-blue collision)
    t_vals = [
        locked["hmc_cap_ucddb_baselines"]["hmc"]["teacher_1ch_big_n240"]["sub_f1_mean"] * 100.0,
        t9b["hmc"]["scale500_teacher_1ch"]["sub_f1_mean"] * 100.0,
        t9b["hmc"]["scalefull_teacher_1ch"]["sub_f1_mean"] * 100.0,
    ]
    teacher_col = "#4A4E57"
    ax3.plot(scales_x, t_vals, color=teacher_col, marker="P", linestyle="--",
             linewidth=1.25, markersize=5.2, markerfacecolor="white",
             markeredgecolor=teacher_col, markeredgewidth=1.1,
             label="1-ch Teacher (680.5K, s42)", zorder=4.5)

    # SleepFM 12-ch FullPSG reference line on HMC (71.51%)
    sfm_hmc = locked["hmc_cap_ucddb_baselines"]["hmc"]["sleepfm_full_bp"]["sub_f1_mean"] * 100.0
    ax3.axhline(sfm_hmc, color=COLORS["sleepfm"], linestyle=":", linewidth=1.3, zorder=2)
    ax3.text(0.03, sfm_hmc + 0.22, f"12-ch SleepFM ({sfm_hmc:.2f}%)",
             fontsize=6.5, color="#9C6500", fontweight="bold")

    h5_933 = tiny_933_3s["hmc"]["arms"]["hard5s"]["f1_mean"] * 100.0
    h5_933_sd = tiny_933_3s["hmc"]["arms"]["hard5s"]["f1_sd"] * 100.0
    h5_933_df1 = locked["n933_tinynet_3seed"]["paired"]["hmc"]["hard5s_vs_kd_1ch"]["df1_pp"]
    ax3.annotate(f"{h5_933:.2f}%±{h5_933_sd:.2f}% (+{h5_933_df1:.2f} pp***\nvs. 1-ch KD)",
                 xy=(2.0, h5_933), xytext=(0.50, 73.1),
                 arrowprops=dict(arrowstyle="->", color=COLORS["hard5s"], lw=0.8),
                 fontsize=6.3, fontweight="bold", color=COLORS["hard5s"])

    ax3.set_xticks(scales_x)
    ax3.set_xticklabels(scale_labels, fontsize=7.0)
    ax3.set_ylabel("HMC SubF1 (%)", fontsize=7.5)
    ax3.set_ylim(64.8, 75.8)
    ax3.yaxis.grid(True, linestyle="--", alpha=0.3, color=COLORS["grid"], zorder=0)
    ax3.legend(loc="lower right", fontsize=6.2, handlelength=2.0)
    add_panel_label(ax3, "(c)", x=-0.15, y=1.06)

    # ==================== Panel (d): Backbone-Agnostic Transfer at N=933 (3-Seed, FULL 108/108 CAP) ====================
    groups = ["HMC\n(n=151)", "CAP\n(n=108)", "UCDDB\n(n=25)"]
    xg = np.arange(len(groups))
    bw = 0.19

    bar_defs = [
        ("Tiny 61.8K · 1-ch KD",   COLORS["1ch_kd"],      "//",
         [tiny_933_3s[c]["arms"]["kd_1ch"]["f1_mean"] * 100.0 for c in ["hmc", "cap", "ucddb"]],
         [tiny_933_3s[c]["arms"]["kd_1ch"]["f1_sd"] * 100.0 for c in ["hmc", "cap", "ucddb"]]),
        ("Tiny 61.8K · Priv-5s",   COLORS["hard5s"],      "",
         [tiny_933_3s[c]["arms"]["hard5s"]["f1_mean"] * 100.0 for c in ["hmc", "cap", "ucddb"]],
         [tiny_933_3s[c]["arms"]["hard5s"]["f1_sd"] * 100.0 for c in ["hmc", "cap", "ucddb"]]),
        ("Nano 49.2K · 1-ch KD",   "#E8A87C",             "//",
         [nano_933_3s[c]["arms"]["kd_1ch"]["f1_mean"] * 100.0 for c in ["hmc", "cap", "ucddb"]],
         [nano_933_3s[c]["arms"]["kd_1ch"]["f1_sd"] * 100.0 for c in ["hmc", "cap", "ucddb"]]),
        ("Nano 49.2K · Priv-5s",   COLORS["teacher_big"], "",
         [nano_933_3s[c]["arms"]["hard5s"]["f1_mean"] * 100.0 for c in ["hmc", "cap", "ucddb"]],
         [nano_933_3s[c]["arms"]["hard5s"]["f1_sd"] * 100.0 for c in ["hmc", "cap", "ucddb"]]),
    ]

    for idx, (lbl, col, hatch, vals, sds) in enumerate(bar_defs):
        off = (idx - 1.5) * bw
        ax4.bar(xg + off, vals, bw * 0.92, yerr=sds, capsize=1.8, color=col, edgecolor="white",
                linewidth=0.5, hatch=hatch, label=lbl,
                error_kw={"elinewidth": 0.85, "ecolor": "#333333"}, zorder=3)
        if "Priv-5s" in lbl:
            txt_col = col if "Tiny" in lbl else "#2E6D9A"
            for xi, (v, sd) in enumerate(zip(vals, sds)):
                if xi == 2 and "Tiny" in lbl:
                    y_pos_txt = max(v + sd, bar_defs[0][3][2] + bar_defs[0][4][2]) + 0.35
                else:
                    y_pad = 0.25 if "Tiny" in lbl else (0.45 if xi == 1 else 0.25)
                    y_pos_txt = v + sd + y_pad
                ax4.text(xi + off, y_pos_txt, f"{v:.1f}", ha="center", va="bottom",
                         fontsize=6.2, fontweight="bold", color=txt_col)

    ax4.set_xticks(xg)
    ax4.set_xticklabels(groups, fontsize=7.0)
    ax4.set_ylabel("SubF1 (%, N=933)", fontsize=7.5)
    ax4.set_ylim(64.0, 79.2)
    ax4.yaxis.grid(True, linestyle="--", alpha=0.3, color=COLORS["grid"], zorder=0)
    ax4.legend(loc="upper center", fontsize=5.95, ncol=2, columnspacing=0.55, handletextpad=0.32, borderaxespad=0.2)
    add_panel_label(ax4, "(d)", x=-0.22, y=1.07)

    # Shared bottom legend explicitly scoped to panels (a) and (c)
    from matplotlib.patches import Patch
    handles_a, labels_a = ax1.get_legend_handles_labels()
    scope_handle = Patch(facecolor="none", edgecolor="none")
    fig.legend(
        [scope_handle] + handles_a,
        ["Panels (a, c):"] + labels_a,
        loc="lower center", bbox_to_anchor=(0.5, 0.005),
        ncol=5, fontsize=7.0, columnspacing=1.0, handletextpad=0.35, handlelength=1.4,
    )

    save_jbhi_figure(fig, "Fig2_source_inversion_and_3seed")


if __name__ == "__main__":
    main()
