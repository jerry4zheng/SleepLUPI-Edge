#!/usr/bin/env python3
"""
Fig. 1 (Double-Column, 7.16" x 2.30"):
Privileged Multimodal Foundation-to-Edge Distillation Framework & 5-Center Evaluation Design.
Full-bleed true-inch vector schematic (editable TrueType text in PDF).
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from jbhi_style import apply_jbhi_style, save_jbhi_figure, COL_DOUBLE, COLORS


def draw_box(
    ax, x, y, w, h, title, subtitle="",
    fc="#FFFFFF", ec="#333333", lw=1.0,
    title_color="#111111", title_size=6.8, sub_size=5.4,
    title_y_frac=0.75, sub_y_frac=0.33, sub_linespacing=1.22,
    rounding=0.055,
):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(
            x + w / 2, y + h * title_y_frac, title,
            ha="center", va="center", fontsize=title_size,
            fontweight="bold", color=title_color, zorder=4,
        )
        ax.text(
            x + w / 2, y + h * sub_y_frac, subtitle,
            ha="center", va="center", fontsize=sub_size,
            color="#3D4852", zorder=4, linespacing=sub_linespacing,
        )
    else:
        ax.text(
            x + w / 2, y + h / 2, title,
            ha="center", va="center", fontsize=title_size,
            fontweight="bold", color=title_color, zorder=4,
        )


def draw_arrow(
    ax, x1, y1, x2, y2, color="#444444", lw=1.15, ls="-",
    head_length=4.6, head_width=2.7,
):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=f"-|>,head_length={head_length},head_width={head_width}",
        color=color, linewidth=lw, linestyle=ls,
        shrinkA=0, shrinkB=0, zorder=5,
    )
    ax.add_patch(arr)


def main():
    apply_jbhi_style()
    W, H = COL_DOUBLE, 2.30  # 7.16" x 2.30" full-bleed double-column canvas
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.002, 0.004, 0.996, 0.992])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    # ==================== Stage Containers ====================
    # Panel (a): x in [0.03, 4.05] (w=4.02"), Panel (b): x in [4.53, 7.13] (w=2.60")
    stage1 = FancyBboxPatch(
        (0.03, 0.04), 4.02, 2.22,
        boxstyle="round,pad=0.0,rounding_size=0.08",
        fc="#F7FAFC", ec="#B3CBE2", lw=0.95, ls="--", zorder=1,
    )
    stage2 = FancyBboxPatch(
        (4.53, 0.04), 2.60, 2.22,
        boxstyle="round,pad=0.0,rounding_size=0.08",
        fc="#F7FBF8", ec="#B0D4BE", lw=0.95, ls="--", zorder=1,
    )
    ax.add_patch(stage1)
    ax.add_patch(stage2)

    ax.text(
        0.13, 2.15, "(a) Training Only — Source (MGH PhysioNet 2018, N=240→933)",
        fontsize=7.05, fontweight="bold", color="#1A365D", va="top", ha="left", zorder=4,
    )
    ax.text(
        4.63, 2.15, "(b) Deployment — 1-ch External Eval",
        fontsize=7.05, fontweight="bold", color="#1C4E35", va="top", ha="left", zorder=4,
    )

    # ==================== Stage 1: Privileged Teacher Path (Top) ====================
    top_y, top_h = 1.26, 0.70
    top_cy = top_y + top_h / 2  # 1.61

    # Box 1: Full 12-ch PSG
    draw_box(
        ax, 0.13, top_y, 1.16, top_h,
        "Full 12-ch PSG",
        "EEG(6)+EOG(1)+EMG(1)\nResp(3)+ECG(1)\n(Privileged Info)",
        fc="#FFFBF0", ec=COLORS["sleepfm"], lw=1.05,
        title_color="#1A202C", title_size=6.7, sub_size=5.25,
        title_y_frac=0.78, sub_y_frac=0.35, sub_linespacing=1.22,
    )

    # Box 2: Frozen SleepFMStager
    draw_box(
        ax, 1.52, top_y, 1.32, top_h,
        "Frozen SleepFMStager",
        "US Multi-Cohort Teacher\nFull-Night Inference\nNative 5s & 30s Targets",
        fc="#FFF4DC", ec=COLORS["sleepfm"], lw=1.15,
        title_color="#9C6500", title_size=6.55, sub_size=5.25,
        title_y_frac=0.78, sub_y_frac=0.35, sub_linespacing=1.22,
    )

    # Box 3: Privileged KD
    draw_box(
        ax, 3.07, top_y, 0.88, top_h,
        "Privileged KD",
        "30s Soft KL or\n5s Hard CE\n+ 30s GT CE",
        fc="#EBF5FB", ec=COLORS["hard5s"], lw=1.05,
        title_color=COLORS["hard5s"], title_size=6.65, sub_size=5.25,
        title_y_frac=0.78, sub_y_frac=0.35, sub_linespacing=1.22,
    )

    # Airy 0.19" horizontal arrows in top row
    draw_arrow(ax, 1.31, top_cy, 1.50, top_cy, color=COLORS["sleepfm"], lw=1.2)
    draw_arrow(ax, 2.86, top_cy, 3.05, top_cy, color=COLORS["sleepfm"], lw=1.2)

    # ==================== Stage 1: Student Path (Bottom) ====================
    bot_y, bot_h = 0.42, 0.62
    bot_cy = bot_y + bot_h / 2  # 0.73

    # Box 4: Single-ch EEG
    draw_box(
        ax, 0.13, bot_y, 1.16, bot_h,
        "Single-ch EEG",
        "F4-M1 / C4-M1\nF3-M2 / C3-M2\n0.3–35 Hz · Z-Norm",
        fc="#FFFFFF", ec=COLORS["hard5s"], lw=1.05,
        title_color="#1A202C", title_size=6.7, sub_size=5.25,
        title_y_frac=0.78, sub_y_frac=0.35, sub_linespacing=1.18,
    )

    # Box 5: 1-ch Edge Backbones
    draw_box(
        ax, 1.52, bot_y, 2.43, bot_h,
        "1-ch Edge Backbones (49K–62K)",
        "TinySleepEdgeNet (61.8K · 262 KB ONNX)\n"
        "SomnoNet-Nano Arch. (49.2K, Reinitialized)\n"
        "Shared 5s/30s Heads · 1-ch Deployment",
        fc="#EBF5FB", ec=COLORS["hard5s"], lw=1.2,
        title_color=COLORS["hard5s"], title_size=6.7, sub_size=5.25,
        title_y_frac=0.79, sub_y_frac=0.35, sub_linespacing=1.18,
    )

    # Horizontal arrow Box 4 -> Box 5 (vertically aligned with Arrow 1->2)
    draw_arrow(ax, 1.31, bot_cy, 1.50, bot_cy, color=COLORS["hard5s"], lw=1.2)

    # Downward Distill arrow Box 3 -> Box 5 (centered under Privileged KD at x=3.51)
    draw_arrow(ax, 3.51, top_y - 0.02, 3.51, bot_y + bot_h + 0.02, color=COLORS["hard5s"], lw=1.35)
    ax.text(
        3.58, (top_y + bot_y + bot_h) / 2, "Distill",
        ha="left", va="center", fontsize=6.0, fontweight="bold",
        color=COLORS["hard5s"], zorder=6,
    )

    # Bottom Controls & 2x2 Attribution Footer (centered inside Stage 1)
    ax.text(
        2.04, 0.225,
        "Matched Controls: 1-ch Scratch  ·  Matched 1-ch KD (680.5K Teacher)\n"
        "2×2 Attribution: Same-Weight 1-ch SleepFMStager  ·  Local 12-ch Teacher (690.5K)",
        fontsize=5.2, color="#4A5568", style="italic",
        ha="center", va="center", linespacing=1.30, zorder=4,
    )

    # ==================== Bridge: Trained Student Weights ====================
    draw_arrow(ax, 3.97, bot_cy, 4.61, bot_cy, color="#2D3748", lw=1.45, head_length=5.0, head_width=2.9)
    ax.text(
        4.29, bot_cy + 0.22, "Trained\nStudent",
        ha="center", va="center", fontsize=5.85, fontweight="bold", color="#2D3748",
        bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="#CBD5E0", lw=0.7), zorder=6,
    )

    # ==================== Stage 2: Deployment & External Cohorts ====================
    # Overlap Badge (above Post-Sleep CPU, clear of orthogonal bus)
    badge = FancyBboxPatch(
        (4.63, 1.36), 0.98, 0.58,
        boxstyle="round,pad=0.0,rounding_size=0.055",
        fc="#E8F6EF", ec=COLORS["kd30s"], lw=0.9, zorder=3,
    )
    ax.add_patch(badge)
    ax.text(
        5.12, 1.65,
        "No Reported Overlap\nEU Test vs. SleepFM\n& Source (MGH P18)",
        fontsize=5.2, fontweight="bold", color="#1C4E35",
        ha="center", va="center", linespacing=1.24, zorder=4,
    )

    # Post-Sleep CPU Box (centered vertically around bot_cy = 0.73)
    cpu_y, cpu_h = 0.24, 0.98
    draw_box(
        ax, 4.63, cpu_y, 0.98, cpu_h,
        "Post-Sleep CPU",
        "ONNX FP32 (262 KB)\nM4: 53.6 ms / 8-h\nAndroid: 0.25 s\nPi 3B: 1.78 s",
        fc="#E8F6EF", ec=COLORS["kd30s"], lw=0.95,
        title_color="#00664B", title_size=6.3, sub_size=5.15,
        title_y_frac=0.80, sub_y_frac=0.38, sub_linespacing=1.28,
    )

    # 4 External Cohort Cards (right column, wider for generous BOAS padding)
    cohorts = [
        ("HMC (NL, N=151)",            "Clinical PSG · Zero-Shot",      "#FFFFFF", COLORS["hard5s"]),
        ("CAP (IT, N=108)",            "8 Subgroups · Zero-Shot",       "#FFFFFF", COLORS["hard5s"]),
        ("UCDDB (IE, N=25)",           "Clinical OSA · Zero-Shot",      "#FFFFFF", COLORS["kd30s"]),
        ("BOAS (ES, 128n / 100 subj.)", "Dry Headband · ZS + 5-Fold FT", "#FFF5F0", COLORS["1ch_kd"]),
    ]
    card_x, card_w, card_h = 5.85, 1.21, 0.375
    y_bottoms = [1.585, 1.120, 0.655, 0.190]
    y_centers = [y0 + card_h / 2 for y0 in y_bottoms]

    for (ctitle, csub, cfc, cec), y0 in zip(cohorts, y_bottoms):
        draw_box(
            ax, card_x, y0, card_w, card_h,
            ctitle, csub, fc=cfc, ec=cec, lw=0.95,
            title_color="#1A202C", title_size=5.45, sub_size=4.95,
            title_y_frac=0.69, sub_y_frac=0.29, rounding=0.045,
        )

    # Clean Orthogonal Bus Routing (zero badge collision!)
    x_bus = 5.73
    bus_color = "#4A5568"
    ax.plot([5.62, x_bus], [bot_cy, bot_cy], color=bus_color, lw=1.1, solid_capstyle="round", zorder=4)
    ax.plot([x_bus, x_bus], [y_centers[-1], y_centers[0]], color=bus_color, lw=1.1, solid_capstyle="round", zorder=4)
    for yc in y_centers:
        draw_arrow(ax, x_bus, yc, card_x - 0.02, yc, color=bus_color, lw=1.1, head_length=4.0, head_width=2.3)

    save_jbhi_figure(fig, "Fig1_framework_overview")


if __name__ == "__main__":
    main()
