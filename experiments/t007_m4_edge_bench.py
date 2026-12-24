#!/usr/bin/env python3
"""
T007: Local Apple M4 On-Device Edge Deployment Benchmark (0 CU).
  - Loads trained T004 checkpoints:
      * TinySleepEdgeNet (61,797 params): student_hard5s.pt (primary) & student_kd30s.pt
      * SingleChTeacherNet (680,517 params): teacher_1ch_big.pt (11x larger single-ch baseline)
  - Exports TinySleepEdgeNet (student_hard5s) to:
      * ONNX (FP32) for single 30s epoch (1, 1, 3840) and full 8h night (1, 1, 960*3840)
      * CoreML .mlpackage (FP32 & FP16) for single 30s epoch and full 8h night
  - Benchmarks real Apple M4 hardware latency (mean/median/p95 ms), peak RSS (MB),
    disk footprint (KB), and numerical equivalence (max abs diff & argmax agreement)
    across PyTorch CPU, PyTorch MPS, ONNX Runtime CPU, CoreML CPU_ONLY, and CoreML ALL (CPU+GPU+ANE).
"""

import json
import os
import platform
import subprocess
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import psutil
import torch
import torch.nn as nn


# ==================== Exact T004 Model Definitions ====================
class DSConvBlock(nn.Module):
    def __init__(self, in_c, out_c, k, s=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_c, in_c, kernel_size=k, stride=s, padding=k // 2, groups=in_c, bias=False),
            nn.BatchNorm1d(in_c),
            nn.GELU(),
            nn.Conv1d(in_c, out_c, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_c),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class TinySleepEdgeNet(nn.Module):
    def __init__(self, d_model=48, gru_hidden=40, n_classes=5):
        super().__init__()
        self.fine = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=15, stride=4, padding=7, bias=False),
            nn.BatchNorm1d(16),
            nn.GELU(),
            DSConvBlock(16, 24, k=9, s=4),
            DSConvBlock(24, 24, k=7, s=2),
            nn.AdaptiveAvgPool1d(1),
        )
        self.coarse = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=65, stride=8, padding=32, bias=False),
            nn.BatchNorm1d(16),
            nn.GELU(),
            DSConvBlock(16, 24, k=15, s=4),
            DSConvBlock(24, 24, k=7, s=2),
            nn.AdaptiveAvgPool1d(1),
        )
        self.patch_proj = nn.Sequential(
            nn.Linear(48, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.seq = nn.GRU(
            input_size=d_model,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.15,
        )
        self.head_5s = nn.Sequential(
            nn.Linear(gru_hidden * 2, d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, x):
        B, _, T = x.shape
        n_patches = T // 640
        xp = x[:, :, : n_patches * 640].reshape(B * n_patches, 1, 640)
        f1 = self.fine(xp).squeeze(-1)
        f2 = self.coarse(xp).squeeze(-1)
        h = self.patch_proj(torch.cat([f1, f2], dim=-1)).reshape(B, n_patches, -1)
        h_seq, _ = self.seq(h)
        logits_5s = self.head_5s(h_seq)
        n_ep = n_patches // 6
        logits_30s = logits_5s[:, : n_ep * 6, :].reshape(B, n_ep, 6, 5).mean(dim=2)
        return logits_5s.transpose(1, 2), logits_30s.transpose(1, 2)


class SingleChTeacherNet(nn.Module):
    def __init__(self, d_model=128, gru_hidden=128, n_classes=5):
        super().__init__()
        self.fine = nn.Sequential(
            nn.Conv1d(1, 48, kernel_size=15, stride=4, padding=7, bias=False),
            nn.BatchNorm1d(48),
            nn.GELU(),
            nn.Conv1d(48, 64, kernel_size=9, stride=4, padding=4, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.coarse = nn.Sequential(
            nn.Conv1d(1, 48, kernel_size=65, stride=8, padding=32, bias=False),
            nn.BatchNorm1d(48),
            nn.GELU(),
            nn.Conv1d(48, 64, kernel_size=15, stride=4, padding=7, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.patch_proj = nn.Sequential(
            nn.Linear(128, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.seq = nn.GRU(
            input_size=d_model,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )
        self.head_5s = nn.Sequential(
            nn.Linear(gru_hidden * 2, d_model),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, x):
        B, _, T = x.shape
        n_patches = T // 640
        xp = x[:, :, : n_patches * 640].reshape(B * n_patches, 1, 640)
        f1 = self.fine(xp).squeeze(-1)
        f2 = self.coarse(xp).squeeze(-1)
        h = self.patch_proj(torch.cat([f1, f2], dim=-1)).reshape(B, n_patches, -1)
        h_seq, _ = self.seq(h)
        logits_5s = self.head_5s(h_seq)
        n_ep = n_patches // 6
        logits_30s = logits_5s[:, : n_ep * 6, :].reshape(B, n_ep, 6, 5).mean(dim=2)
        return logits_5s.transpose(1, 2), logits_30s.transpose(1, 2)


class FixedShapeExportWrapper(nn.Module):
    """Wraps model to return only logits_30s (B, 5, n_ep) with static reshape for clean ONNX/CoreML trace."""

    def __init__(self, base_model, n_ep):
        super().__init__()
        self.base = base_model
        self.n_ep = int(n_ep)
        self.n_patches = int(n_ep) * 6

    def forward(self, x):
        # x: (1, 1, n_ep * 3840)
        xp = x.reshape(self.n_patches, 1, 640)
        f1 = self.base.fine(xp).squeeze(-1)
        f2 = self.base.coarse(xp).squeeze(-1)
        h = self.base.patch_proj(torch.cat([f1, f2], dim=-1)).reshape(1, self.n_patches, -1)
        h_seq, _ = self.base.seq(h)
        logits_5s = self.base.head_5s(h_seq)
        logits_30s = logits_5s.reshape(1, self.n_ep, 6, 5).mean(dim=2)
        return logits_30s.transpose(1, 2)


def dir_size_bytes(path):
    if os.path.isfile(path):
        return os.path.getsize(path)
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            total += os.path.getsize(os.path.join(root, fn))
    return total


def bench_fn(fn, warmup=10, runs=50, sync_fn=None):
    proc = psutil.Process(os.getpid())
    for _ in range(warmup):
        out = fn()
        if sync_fn:
            sync_fn()
    rss_before = proc.memory_info().rss / (1024 * 1024)
    times_ms = []
    peak_rss = rss_before
    for _ in range(runs):
        t0 = time.perf_counter()
        out = fn()
        if sync_fn:
            sync_fn()
        dt = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt)
        cur_rss = proc.memory_info().rss / (1024 * 1024)
        if cur_rss > peak_rss:
            peak_rss = cur_rss
    arr = np.array(times_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "min_ms": round(float(arr.min()), 3),
        "runs": int(runs),
        "peak_rss_mb": round(float(peak_rss), 1),
    }, out


def compare_outputs(ref_np, cand_np):
    ref_np = np.asarray(ref_np, dtype=np.float32)
    cand_np = np.asarray(cand_np, dtype=np.float32)
    diff = np.abs(ref_np - cand_np)
    ref_pred = ref_np.argmax(axis=1)
    cand_pred = cand_np.argmax(axis=1)
    return {
        "max_abs_diff": round(float(diff.max()), 6),
        "mean_abs_diff": round(float(diff.mean()), 6),
        "argmax_agreement": round(float((ref_pred == cand_pred).mean()), 6),
    }


def get_mac_info():
    def _sysctl(k):
        try:
            return subprocess.check_output(["sysctl", "-n", k], text=True).strip()
        except Exception:
            return "unknown"

    mem_bytes = _sysctl("hw.memsize")
    mem_gb = round(int(mem_bytes) / (1024 ** 3), 1) if mem_bytes.isdigit() else None
    return {
        "cpu_brand": _sysctl("machdep.cpu.brand_string"),
        "mem_gb": mem_gb,
        "physical_cores": _sysctl("hw.physicalcpu"),
        "logical_cores": _sysctl("hw.logicalcpu"),
        "macos_version": platform.mac_ver()[0],
        "arch": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
    }


def main():
    import argparse

    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    parser = argparse.ArgumentParser(description="Apple Silicon / CPU ONNX & CoreML deployment benchmark for TinySleepEdgeNet.")
    parser.add_argument("--ckpt-dir", default=os.environ.get("CKPT_DIR", os.path.join(repo_root, "paper_project/raw_outputs/T004_source_distill_hmc_bench/ckpts")))
    parser.add_argument("--out-dir", default=os.environ.get("OUT_DIR", os.path.join(repo_root, "paper_project/raw_outputs/T007_m4_edge_benchmark")))
    args = parser.parse_args()

    t0_all = time.time()
    ckpt_dir = args.ckpt_dir
    out_dir = args.out_dir
    export_dir = os.path.join(out_dir, "exports")
    os.makedirs(export_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "t007_results.json")

    hw = get_mac_info()
    print(f"Hardware: {hw['cpu_brand']} ({hw['mem_gb']} GB RAM, macOS {hw['macos_version']}, MPS={hw['mps_available']})", flush=True)

    # Check optional runtimes
    ort = None
    try:
        import onnxruntime as _ort
        ort = _ort
        hw["onnxruntime"] = ort.__version__
    except Exception as exc:
        print(f"[WARN] onnxruntime unavailable: {exc}", flush=True)

    ct = None
    try:
        import coremltools as _ct
        ct = _ct
        hw["coremltools"] = ct.__version__
    except Exception as exc:
        print(f"[WARN] coremltools unavailable: {exc}", flush=True)

    # Load models
    stu_ckpt = os.path.join(ckpt_dir, "student_hard5s.pt")
    tea_ckpt = os.path.join(ckpt_dir, "teacher_1ch_big.pt")

    stu_model = TinySleepEdgeNet().cpu().eval()
    stu_model.load_state_dict(torch.load(stu_ckpt, map_location="cpu"))
    tea_model = SingleChTeacherNet().cpu().eval()
    tea_model.load_state_dict(torch.load(tea_ckpt, map_location="cpu"))

    stu_params = sum(p.numel() for p in stu_model.parameters())
    tea_params = sum(p.numel() for p in tea_model.parameters())
    print(f"Loaded TinySleepEdgeNet ({stu_params:,} params) & SingleChTeacherNet ({tea_params:,} params)", flush=True)

    results = {
        "hardware": hw,
        "models": {
            "TinySleepEdgeNet": {
                "ckpt": "student_hard5s.pt",
                "n_params": stu_params,
                "pt_size_kb": round(os.path.getsize(stu_ckpt) / 1024.0, 2),
                "fp32_weights_kb": round(stu_params * 4 / 1024.0, 2),
                "fp16_weights_kb": round(stu_params * 2 / 1024.0, 2),
            },
            "SingleChTeacherNet": {
                "ckpt": "teacher_1ch_big.pt",
                "n_params": tea_params,
                "pt_size_kb": round(os.path.getsize(tea_ckpt) / 1024.0, 2),
                "fp32_weights_kb": round(tea_params * 4 / 1024.0, 2),
            },
        },
        "benchmarks": {},
        "exports": {},
        "numerical_equivalence": {},
    }

    # Fixed realistic standardized EEG inputs (seed=42)
    rng = np.random.default_rng(42)
    scenarios = [
        ("epoch_30s", 1, 15, 100),       # 1 epoch = 30s = 3,840 samples
        ("night_8h_960ep", 960, 3, 15),  # 960 epochs = 8h = 3,686,400 samples
    ]

    for sc_name, n_ep, warmup, runs in scenarios:
        print(f"\n=== Scenario: {sc_name} (n_ep={n_ep}, T={n_ep*3840:,}) ===", flush=True)
        x_np = rng.standard_normal((1, 1, n_ep * 3840)).astype(np.float32)
        x_np = np.clip(x_np, -5.0, 5.0)
        x_t = torch.from_numpy(x_np)

        results["benchmarks"][sc_name] = {}
        results["numerical_equivalence"][sc_name] = {}

        # 1) PyTorch CPU — TinySleepEdgeNet
        stu_wrap = FixedShapeExportWrapper(stu_model, n_ep).cpu().eval()
        with torch.no_grad():
            stats_pt_cpu, ref_out_t = bench_fn(lambda: stu_wrap(x_t), warmup=warmup, runs=runs)
        ref_np = ref_out_t.numpy()
        results["benchmarks"][sc_name]["student_pytorch_cpu"] = stats_pt_cpu
        print(f"  [PyTorch CPU] TinySleepEdgeNet: median={stats_pt_cpu['median_ms']:.2f} ms (p95={stats_pt_cpu['p95_ms']:.2f} ms)", flush=True)

        # 2) PyTorch CPU — SingleChTeacherNet (11x larger baseline)
        tea_wrap = FixedShapeExportWrapper(tea_model, n_ep).cpu().eval()
        with torch.no_grad():
            stats_tea_cpu, _ = bench_fn(lambda: tea_wrap(x_t), warmup=max(2, warmup // 2), runs=max(5, runs // 2))
        results["benchmarks"][sc_name]["teacher_1ch_pytorch_cpu"] = stats_tea_cpu
        print(f"  [PyTorch CPU] SingleChTeacherNet: median={stats_tea_cpu['median_ms']:.2f} ms", flush=True)

        # 3) PyTorch MPS (Apple M4 GPU) — TinySleepEdgeNet
        if torch.backends.mps.is_available():
            try:
                stu_mps = FixedShapeExportWrapper(stu_model, n_ep).to("mps").eval()
                x_mps = x_t.to("mps")
                with torch.no_grad():
                    stats_mps, out_mps = bench_fn(
                        lambda: stu_mps(x_mps), warmup=warmup, runs=runs, sync_fn=torch.mps.synchronize
                    )
                results["benchmarks"][sc_name]["student_pytorch_mps"] = stats_mps
                results["numerical_equivalence"][sc_name]["pytorch_mps"] = compare_outputs(ref_np, out_mps.cpu().numpy())
                print(f"  [PyTorch MPS] TinySleepEdgeNet: median={stats_mps['median_ms']:.2f} ms", flush=True)
                stu_model.cpu()  # restore to CPU for export
            except Exception as exc:
                print(f"  [PyTorch MPS] skipped: {exc}", flush=True)
                stu_model.cpu()

        # 4) ONNX Export & ONNX Runtime CPU
        onnx_path = os.path.join(export_dir, f"tinysleepedgenet_{sc_name}.onnx")
        try:
            stu_wrap = FixedShapeExportWrapper(stu_model, n_ep).cpu().eval()
            torch.onnx.export(
                stu_wrap,
                x_t,
                onnx_path,
                input_names=["eeg_1ch"],
                output_names=["logits_30s"],
                opset_version=17,
                do_constant_folding=True,
                # Use single-file TorchScript ONNX exporter (self-contained 262.2 KB graph for 61.8K params).
                dynamo=False,
            )
            results["exports"][f"onnx_{sc_name}_kb"] = round(dir_size_bytes(onnx_path) / 1024.0, 2)
            if ort is not None:
                sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
                stats_ort, ort_out = bench_fn(lambda: sess.run(None, {"eeg_1ch": x_np})[0], warmup=warmup, runs=runs)
                results["benchmarks"][sc_name]["student_onnx_cpu"] = stats_ort
                results["numerical_equivalence"][sc_name]["onnx_cpu"] = compare_outputs(ref_np, ort_out)
                print(
                    f"  [ONNX CPU]    TinySleepEdgeNet: median={stats_ort['median_ms']:.2f} ms | "
                    f"size={results['exports'][f'onnx_{sc_name}_kb']:.1f} KB | "
                    f"max_diff={results['numerical_equivalence'][sc_name]['onnx_cpu']['max_abs_diff']}",
                    flush=True,
                )
        except Exception as exc:
            print(f"  [ONNX Err {sc_name}] {exc}", flush=True)
            results["benchmarks"][sc_name]["student_onnx_error"] = str(exc)

        # 5) CoreML Export (.mlpackage FP32 & FP16) & M4 Compute Units (CPU_ONLY & ALL)
        if ct is not None:
            for prec_name, prec_enum in [("fp32", ct.precision.FLOAT32), ("fp16", ct.precision.FLOAT16)]:
                ml_path = os.path.join(export_dir, f"tinysleepedgenet_{sc_name}_{prec_name}.mlpackage")
                try:
                    stu_wrap = FixedShapeExportWrapper(stu_model, n_ep).cpu().eval()
                    traced = torch.jit.trace(stu_wrap, x_t)
                    ml_model = ct.convert(
                        traced,
                        inputs=[ct.TensorType(name="eeg_1ch", shape=x_np.shape)],
                        outputs=[ct.TensorType(name="logits_30s")],
                        convert_to="mlprogram",
                        compute_precision=prec_enum,
                        minimum_deployment_target=ct.target.macOS14,
                    )
                    ml_model.save(ml_path)
                    results["exports"][f"coreml_{sc_name}_{prec_name}_kb"] = round(dir_size_bytes(ml_path) / 1024.0, 2)

                    for cu_name, cu_enum in [
                        ("cpu_only", ct.ComputeUnit.CPU_ONLY),
                        ("all_ane_gpu_cpu", ct.ComputeUnit.ALL),
                    ]:
                        loaded_ml = ct.models.MLModel(ml_path, compute_units=cu_enum)
                        stats_ml, out_ml_dict = bench_fn(
                            lambda: loaded_ml.predict({"eeg_1ch": x_np}), warmup=warmup, runs=runs
                        )
                        out_ml = next(iter(out_ml_dict.values()))
                        key = f"student_coreml_{prec_name}_{cu_name}"
                        results["benchmarks"][sc_name][key] = stats_ml
                        results["numerical_equivalence"][sc_name][f"coreml_{prec_name}_{cu_name}"] = compare_outputs(
                            ref_np, out_ml
                        )
                        print(
                            f"  [CoreML {prec_name.upper():4s} {cu_name:15s}] median={stats_ml['median_ms']:.2f} ms | "
                            f"size={results['exports'][f'coreml_{sc_name}_{prec_name}_kb']:.1f} KB | "
                            f"agree={results['numerical_equivalence'][sc_name][f'coreml_{prec_name}_{cu_name}']['argmax_agreement']:.4f}",
                            flush=True,
                        )
                except Exception as exc:
                    print(f"  [CoreML {prec_name} Err {sc_name}] {exc}", flush=True)
                    results["benchmarks"][sc_name][f"student_coreml_{prec_name}_error"] = str(exc)

    results["elapsed_sec"] = round(time.time() - t0_all, 1)
    results["stage"] = "completed"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDone! Saved T007 M4 edge benchmark to {out_json} in {results['elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
