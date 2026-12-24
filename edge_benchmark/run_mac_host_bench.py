#!/usr/bin/env python3
"""Host CPU ONNX Runtime benchmark (macOS Apple Silicon or Linux) for BOTH
TinySleepEdgeNet (61.8K) and the SomnoNet-Nano architecture (49.2K) on 8h (960 epochs) & 30s.

Usage:
    python3 edge_benchmark/run_mac_host_bench.py [onnx_dir]
"""

import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "raw_outputs" / "T013_mobile_edge_benchmark" / "host_cpu_results.json"


def make_det_input(n_samples: int) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float64) / 128.0
    x = 0.7 * np.sin(2.0 * math.pi * 1.5 * t) + 0.3 * np.cos(2.0 * math.pi * 10.0 * t)
    return x.astype(np.float32).reshape(1, 1, n_samples)


def peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports kilobytes
    return round(r / (1024.0 * 1024.0), 2) if sys.platform == "darwin" else round(r / 1024.0, 2)


def summarize(label, n_samples, threads, warmup, runs, times_ms, y):
    arr = np.sort(np.array(times_ms, dtype=np.float64))
    p95_idx = min(len(arr) - 1, max(0, int(math.ceil(0.95 * len(arr))) - 1))
    return {
        "model": label,
        "n_samples": n_samples,
        "threads": threads,
        "warmup": warmup,
        "runs": runs,
        "mean_ms": round(float(np.mean(arr)), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(arr[p95_idx]), 3),
        "min_ms": round(float(arr[0]), 3),
        "max_ms": round(float(arr[-1]), 3),
        "sd_ms": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 3),
        "peak_rss_mb": peak_rss_mb(),
        "out_sum": round(float(np.sum(y, dtype=np.float64)), 6),
        "first5": [round(float(v), 6) for v in y.reshape(-1)[:5]],
        "out_shape": list(y.shape),
    }


def bench_single(onnx_path: Path, n_samples: int, threads: int, warmup: int, runs: int):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    x = make_det_input(n_samples)
    for _ in range(warmup):
        sess.run(None, {"eeg": x})
    times = []
    y = None
    for _ in range(runs):
        t0 = time.perf_counter()
        y = sess.run(None, {"eeg": x})[0]
        times.append((time.perf_counter() - t0) * 1000.0)
    return summarize(onnx_path.stem, n_samples, threads, warmup, runs, times, y)


def bench_somnonet_night(enc_path: Path, dec_path: Path, threads: int, warmup: int, runs: int):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s_enc = ort.InferenceSession(str(enc_path), sess_options=so, providers=["CPUExecutionProvider"])
    s_dec = ort.InferenceSession(str(dec_path), sess_options=so, providers=["CPUExecutionProvider"])
    x = make_det_input(960 * 3840)

    def run_once():
        chunks = [s_enc.run(None, {"eeg": x[:, :, i * 40 * 3840 : (i + 1) * 40 * 3840]})[0] for i in range(24)]
        h = np.concatenate(chunks, axis=1)
        return s_dec.run(None, {"feat": h})[0]

    for _ in range(warmup):
        run_once()
    times = []
    y = None
    for _ in range(runs):
        t0 = time.perf_counter()
        y = run_once()
        times.append((time.perf_counter() - t0) * 1000.0)
    return summarize("somnonet_nano_night_8h_960ep", 960 * 3840, threads, warmup, runs, times, y)


def main():
    onnx_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/sleep_mobile_bench/onnx_models")
    if not (onnx_dir / "export_manifest.json").exists():
        subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "export_mobile_onnx.py"), str(onnx_dir)], check=True)

    cpu_brand = platform.processor()
    if sys.platform == "darwin":
        try:
            cpu_brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except Exception:
            pass

    hw = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_brand": cpu_brand,
        "cpu_count": os.cpu_count(),
        "onnxruntime": ort.__version__,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    res = {
        "tinysleepedgenet_night_8h_960ep": {},
        "tinysleepedgenet_epoch_30s": {},
        "somnonet_nano_night_8h_960ep": {},
        "somnonet_nano_epoch_30s": {},
    }
    for th in [1, 2, 4]:
        res["tinysleepedgenet_night_8h_960ep"][f"cpu_{th}t"] = bench_single(onnx_dir / "tinysleepedgenet_night_8h_960ep.onnx", 960 * 3840, th, 3, 15)
        res["tinysleepedgenet_epoch_30s"][f"cpu_{th}t"] = bench_single(onnx_dir / "tinysleepedgenet_epoch_30s.onnx", 3840, th, 10, 50)
        res["somnonet_nano_night_8h_960ep"][f"cpu_{th}t"] = bench_somnonet_night(onnx_dir / "somnonet_nano_enc_40ep.onnx", onnx_dir / "somnonet_nano_dec_960ep.onnx", th, 2, 10)
        res["somnonet_nano_epoch_30s"][f"cpu_{th}t"] = bench_single(onnx_dir / "somnonet_nano_epoch_30s.onnx", 3840, th, 10, 50)
        print(
            f"[Host CPU {th}T] TinyNet 8h={res['tinysleepedgenet_night_8h_960ep'][f'cpu_{th}t']['median_ms']:.2f}ms | "
            f"SomnoNet-Nano 8h={res['somnonet_nano_night_8h_960ep'][f'cpu_{th}t']['median_ms']:.2f}ms"
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump({"task": "T013_host_cpu_dual_backbone_onnx_benchmark", "hardware": hw, "benchmarks": res}, f, indent=2)
    print(f"Saved host benchmark JSON to {OUT_JSON}")


if __name__ == "__main__":
    main()
