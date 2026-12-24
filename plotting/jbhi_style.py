"""
Unified IEEE JBHI / Top-Tier Biomedical Publication Style & Palette Module.
All figures in plotting/ import this module so typography
(Liberation Sans / Helvetica-metric), desaturated Okabe-Ito colorblind-safe palette,
delicate 0.65 pt charcoal spines, IEEE column widths, and 600 DPI export stay 100% consistent.
"""

import json
import os
import matplotlib as mpl
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCKED_JSON = os.path.join(PROJECT_ROOT, "data_manifest", "LOCKED_METRICS_SUMMARY.json")
RAW_OUT_ROOT = os.path.join(PROJECT_ROOT, "raw_outputs")
FIG_OUT_DIR = os.path.join(PROJECT_ROOT, "figures")

# IEEE JBHI two-column physical widths (inches)
COL_SINGLE = 3.50
COL_DOUBLE = 7.16

# 2025/2026 Nature & IEEE JBHI editorial palette: desaturated Okabe-Ito, colorblind-safe
COLORS = {
    "hard5s":      "#1B5E8A",  # Hero: Privileged Multimodal 5s (Deep Editorial Navy)
    "kd30s":       "#2A9D8F",  # Secondary: Privileged 30s (Refined Clinical Teal)
    "1ch_kd":      "#D96B27",  # Key Baseline: Matched 1-ch KD (Editorial Burnt Terracotta)
    "scratch":     "#B2BAC4",  # Reference: Source Scratch (Soft Cool Slate)
    "yasa":        "#9B6B9E",  # External Classical Baseline: YASA 1-ch (Muted Plum)
    "sleepfm":     "#C98A1B",  # Upper-Bound Anchor: SleepFM FullPSG 12-ch (Ochre Gold)
    "teacher_big": "#6BA3CE",  # Secondary Comparison: SomnoNet-Nano / 1-ch Teacher (Steel Blue)
    "dark":        "#222222",
    "spine":       "#3A3F45",
    "grid":        "#DCE1E7",
    "bg_light":    "#F7F9FB",
}

LABELS = {
    "student_hard5s":         "Priv-5s (Ours)",
    "student_kd30s":          "Priv-30s (Ours)",
    "student_kd_1ch_teacher": "Matched 1-ch KD",
    "student_scratch":        "1-ch Scratch",
    "yasa_1ch":               "YASA (1-ch)",
    "sleepfm_full_bp":        "SleepFM FullPSG (12-ch)",
    "teacher_1ch_big":        "1-ch Teacher (680.5K)",
}


def apply_jbhi_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Nimbus Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.8,
        "text.color": COLORS["dark"],
        "axes.labelcolor": COLORS["dark"],
        "axes.edgecolor": COLORS["spine"],
        "axes.titlesize": 8.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.6,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "xtick.color": COLORS["spine"],
        "ytick.color": COLORS["spine"],
        "legend.fontsize": 6.8,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.minor.width": 0.40,
        "ytick.minor.width": 0.40,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.minor.size": 1.6,
        "ytick.minor.size": 1.6,
        "grid.linewidth": 0.50,
        "pdf.fonttype": 42,      # Editable TrueType text in PDF
        "svg.fonttype": "none",  # Editable text in SVG
        "hatch.linewidth": 0.50,
        "hatch.color": "#FFFFFF",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def load_locked():
    with open(LOCKED_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def save_jbhi_figure(fig, stem, dpi=600):
    os.makedirs(FIG_OUT_DIR, exist_ok=True)
    pdf_path = os.path.join(FIG_OUT_DIR, f"{stem}.pdf")
    png_path = os.path.join(FIG_OUT_DIR, f"{stem}.png")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {stem}.pdf & {stem}.png ({dpi} DPI)")


def add_panel_label(ax, label, x=-0.12, y=1.06):
    ax.text(
        x, y, label, transform=ax.transAxes,
        fontsize=8.6, fontweight="bold", va="bottom", ha="left", color=COLORS["dark"]
    )


def set_panel_header(ax, tag, subtitle, tag_size=8.0, sub_size=7.4, y=1.04, dx=0.095):
    """Nature / SleepFM-2 2026 style: bold panel tag + crisp regular-weight left-aligned subtitle."""
    ax.text(0.0, y, tag, transform=ax.transAxes,
            fontsize=tag_size, fontweight="bold", va="bottom", ha="left", color=COLORS["dark"])
    ax.text(dx, y, subtitle, transform=ax.transAxes,
            fontsize=sub_size, fontweight="normal", va="bottom", ha="left", color="#333333")
