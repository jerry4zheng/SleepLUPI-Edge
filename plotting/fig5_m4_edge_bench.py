#!/usr/bin/env python3
"""
Fig. 5 (Single-Column, 3.50"):
Three-Tier Real-Hardware On-Device Deployment Benchmark (Apple M4, Android Snapdragon 8 Gen 2, 1 GB Pi 3B).
Direct-labeled horizontal bar panels (no legend ping-pong):
  Panel (a): Full 8-h night (960 epochs) inference latency (seconds, log scale) across 3 hardware tiers,
             directly naming each runtime path and highlighting accelerator traps (CoreML FP16, NNAPI).
  Panel (b): Isolated peak memory (VmHWM RSS, MB) on Android and 1 GB Raspberry Pi 3B vs. 905 MB Pi ceiling.
"""

import numpy as np
import matplotlib.pyplot as plt
from jbhi_style import apply_jbhi_style, load_locked, save_jbhi_figure, set_panel_header, COL_SINGLE, COLORS


def main():
    apply_jbhi_style()
    locked = load_locked()

    m4 = locked["edge_m4_t007"]["benchmarks"]["night_8h_960ep"]
    and_c = locked["android_smartphone_edge_t013"]["night_8h_960ep_symmetric_chunked"]["cpu_4t"]
    and_nn = locked["android_smartphone_edge_t013"]["nnapi_4t_tiny_monolithic"]
    pi_c = locked["rpi3b_embedded_edge_t013"]["night_8h_960ep_symmetric_chunked"]["cpu_4t"]
    pi_m = locked["rpi3b_embedded_edge_t013"]["night_8h_960ep_tiny_monolithic"]["cpu_4t"]
    pi_ram_mb = locked["rpi3b_embedded_edge_t013"]["hardware"]["mem_total_mb"]

    # Locked metrics (seconds & MB)
    m4_tiny_s = m4["student_onnx_cpu"]["median_ms"] / 1000.0
    m4_fp16_s = m4["student_coreml_fp16_all_ane_gpu_cpu"]["median_ms"] / 1000.0

    and_tiny_s = and_c["tinynet"]["median_ms"] / 1000.0
    and_nn_s = and_nn["median_ms"] / 1000.0
    and_nano_s = and_c["somnonet_nano"]["median_ms"] / 1000.0

    pi_tiny_s = pi_c["tinynet"]["median_s"]
    pi_nano_s = pi_c["somnonet_nano"]["median_s"]

    and_tiny_mb = and_c["tinynet"]["peak_rss_mb"]
    and_nano_mb = and_c["somnonet_nano"]["peak_rss_mb"]
    and_nn_mb = and_nn["peak_rss_mb"]

    pi_tiny_mb = pi_c["tinynet"]["peak_rss_mb"]
    pi_nano_mb = pi_c["somnonet_nano"]["peak_rss_mb"]
    pi_mono_mb = pi_m["peak_rss_mb"]

    c_tiny = COLORS["hard5s"]
    c_nano = COLORS["teacher_big"]
    c_trap = COLORS["1ch_kd"]
    c_mono = COLORS["scratch"]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(COL_SINGLE, 2.16),
        gridspec_kw={"height_ratios": [1.16, 1.0]}
    )
    plt.subplots_adjust(hspace=0.74, top=0.93, bottom=0.11, left=0.39, right=0.98)

    # ==================== Panel (a): Full 8-h Latency (s, log scale) ====================
    # Custom y coordinates create crisp visual grouping per device
    rows_a = [
        (6.4, "M4 · TinyNet CPU",         m4_tiny_s,  c_tiny, "",    f"{m4_tiny_s*1000:.1f} ms", True),
        (5.5, "M4 · CoreML FP16*",        m4_fp16_s,  c_trap, "///", f"{m4_fp16_s:.2f} s ({m4_fp16_s/m4_tiny_s:.0f}×)", False),
        (4.1, "Android · TinyNet 4T",     and_tiny_s, c_tiny, "",    f"{and_tiny_s:.2f} s", True),
        (3.2, "Android · NNAPI*",         and_nn_s,   c_trap, "///", f"{and_nn_s:.2f} s (4.2× vs. mono.)", False),
        (2.3, "Android · Nano 4T",        and_nano_s, c_nano, "",    f"{and_nano_s:.2f} s ({and_nano_s/and_tiny_s:.1f}×)", False),
        (0.9, "Pi 3B · TinyNet 4T",       pi_tiny_s,  c_tiny, "",    f"{pi_tiny_s:.2f} s", True),
        (0.0, "Pi 3B · Nano 4T",          pi_nano_s,  c_nano, "",    f"{pi_nano_s:.1f} s ({pi_nano_s/pi_tiny_s:.1f}×)", False),
    ]
    for yi, lbl, val, col, ht, tag, bold in rows_a:
        ax1.barh(yi, val, height=0.68, color=col, edgecolor="white", linewidth=0.45, hatch=ht, zorder=3)
        ax1.text(val * 1.15, yi, tag, va="center", ha="left",
                 fontsize=5.6, fontweight="bold" if bold else "normal",
                 color=col if bold else "#333333")

    ax1.axhline(4.8, color="#CCCCCC", linestyle="--", linewidth=0.6, zorder=1)
    ax1.axhline(1.6, color="#CCCCCC", linestyle="--", linewidth=0.6, zorder=1)

    ax1.set_xscale("log")
    ax1.set_xlim(0.025, 320)
    ax1.set_xticks([0.1, 1, 10, 100])
    ax1.set_xticklabels(["0.1", "1", "10", "100"], fontsize=6.0)
    ax1.set_yticks([r[0] for r in rows_a])
    ax1.set_yticklabels([r[1] for r in rows_a], fontsize=5.8)
    for tick, r in zip(ax1.get_yticklabels(), rows_a):
        if r[6]:
            tick.set_fontweight("bold")
            tick.set_color(c_tiny)
    ax1.set_ylim(-0.55, 7.0)
    ax1.set_xlabel("8-h Night Latency (s, log scale; *accel. trap)", fontsize=6.1, labelpad=1.5)
    ax1.xaxis.grid(True, which="major", linestyle="--", alpha=0.35, color=COLORS["grid"], zorder=0)
    set_panel_header(ax1, "(a)", "Full-Night Inference Latency (960 Epochs)", tag_size=7.4, sub_size=6.7, y=1.04, dx=0.105)

    # ==================== Panel (b): Peak Memory (VmHWM RSS, MB) ====================
    rows_b = [
        (5.4, "Android · TinyNet 40-ep",  and_tiny_mb, c_tiny, "",    f"{and_tiny_mb:.1f} MB", True),
        (4.5, "Android · Nano 40-ep",     and_nano_mb, c_nano, "",    f"{and_nano_mb:.1f} MB ({and_nano_mb/and_tiny_mb:.1f}×)", False),
        (3.6, "Android · NNAPI*",         and_nn_mb,   c_trap, "///", f"{and_nn_mb:.1f} MB", False),
        (2.0, "Pi 3B · TinyNet 40-ep",    pi_tiny_mb,  c_tiny, "",    f"{pi_tiny_mb:.1f} MB", True),
        (1.1, "Pi 3B · Nano 40-ep",       pi_nano_mb,  c_nano, "",    f"{pi_nano_mb:.1f} MB ({pi_nano_mb/pi_tiny_mb:.1f}×)", False),
        (0.2, "Pi 3B · TinyNet Mono.",    pi_mono_mb,  c_mono, "",    f"{pi_mono_mb:.1f} MB", False),
    ]
    for yi, lbl, val, col, ht, tag, bold in rows_b:
        ax2.barh(yi, val, height=0.68, color=col, edgecolor="white", linewidth=0.45, hatch=ht, zorder=3)
        ax2.text(val + 14, yi, tag, va="center", ha="left",
                 fontsize=5.6, fontweight="bold" if bold else "normal",
                 color=col if bold else "#333333",
                 bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.85), zorder=4)

    ax2.axhline(2.8, color="#CCCCCC", linestyle="--", linewidth=0.6, zorder=1)
    ax2.axvline(pi_ram_mb, color="#C62828", linestyle=":", linewidth=1.0, zorder=2)
    ax2.text(pi_ram_mb + 20, 0.30, "Pi 3B RAM\n(905 MB)", ha="left", va="bottom",
             fontsize=5.3, color="#C62828", style="italic", linespacing=1.05)

    ax2.set_xlim(0, 1260)
    ax2.set_xticks([0, 300, 600, 900])
    ax2.set_xticklabels(["0", "300", "600", "900"], fontsize=6.0)
    ax2.set_yticks([r[0] for r in rows_b])
    ax2.set_yticklabels([r[1] for r in rows_b], fontsize=5.8)
    for tick, r in zip(ax2.get_yticklabels(), rows_b):
        if r[6]:
            tick.set_fontweight("bold")
            tick.set_color(c_tiny)
    ax2.set_ylim(-0.35, 6.0)
    ax2.set_xlabel("Isolated Peak Memory, VmHWM RSS (MB; lower is better)", fontsize=6.1, labelpad=1.5)
    ax2.xaxis.grid(True, linestyle="--", alpha=0.35, color=COLORS["grid"], zorder=0)
    set_panel_header(ax2, "(b)", "Peak Memory Footprint (Android & 1 GB Pi 3B)", tag_size=7.4, sub_size=6.7, y=1.04, dx=0.105)

    save_jbhi_figure(fig, "Fig5_m4_edge_benchmark")


if __name__ == "__main__":
    main()
