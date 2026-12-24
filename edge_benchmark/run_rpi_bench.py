#!/usr/bin/env python3
"""Raspberry Pi / Linux ARM64 symmetric dual-backbone ONNX Runtime benchmark (T013).

Benchmarks BOTH TinySleepEdgeNet (61,797 params) and official SomnoNet-Nano (49,237 params)
under an identical, mathematically equivalent 40-epoch chunked CNN encoding + full-night
BiGRU decoding protocol (8 h = 960 epochs, FP32, ORT_ENABLE_ALL, 1T / 2T / 4T), plus:
  - Single 30 s online epoch inference for both backbones
  - Monolithic 960-epoch TinySleepEdgeNet reference (supplementary footnote ablation)

Each configuration executes in a fresh isolated subprocess so Peak RSS (Linux VmHWM)
reflects that exact model/thread config without cross-model high-water contamination.

Usage:
    # 1) Export ONNX models on any host with PyTorch (or directly on Pi if PyTorch is installed):
    python3 paper_project/code/mobile_edge_bench/export_mobile_onnx.py /tmp/sleep_onnx
    # 2) Run on 64-bit Raspberry Pi / Linux ARM64 (only needs onnxruntime + numpy):
    python3 paper_project/code/mobile_edge_bench/run_rpi_bench.py /tmp/sleep_onnx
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

_PARENTS = Path(__file__).resolve().parents
REPO_ROOT = _PARENTS[3] if len(_PARENTS) > 3 else _PARENTS[0]
DEFAULT_OUT_JSON = (
    REPO_ROOT / "paper_project" / "raw_outputs" / "T013_mobile_edge_benchmark" / "rpi3b_results.json"
    if len(_PARENTS) > 3
    else Path.cwd() / "rpi3b_results.json"
)


def make_det_input(n_samples: int) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float64) / 128.0
    x = 0.7 * np.sin(2.0 * math.pi * 1.5 * t) + 0.3 * np.cos(2.0 * math.pi * 10.0 * t)
    return x.astype(np.float32).reshape(1, 1, n_samples)


def peak_rss_mb() -> float:
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return round(float(line.split()[1]) / 1024.0, 2)
    except Exception:
        pass
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1024.0 * 1024.0), 2) if sys.platform == "darwin" else round(r / 1024.0, 2)


def read_soc_temp_c():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp", "r") as f:
            return round(int(f.read().strip()) / 1000.0, 2)
    except Exception:
        return None


def read_arm_freq_mhz():
    try:
        out = subprocess.check_output(["vcgencmd", "measure_clock", "arm"], text=True).strip()
        return round(int(out.split("=")[1]) / 1e6, 1)
    except Exception:
        try:
            with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", "r") as f:
                return round(int(f.read().strip()) / 1000.0, 1)
        except Exception:
            return None


def read_throttled():
    try:
        return subprocess.check_output(["vcgencmd", "get_throttled"], text=True).strip()
    except Exception:
        return None


def active_throttle_flags(throttled_str):
    if not throttled_str or "=" not in throttled_str:
        return None
    try:
        val = int(throttled_str.split("=")[1], 16)
        return hex(val & 0xF)
    except Exception:
        return None


def summarize(label, n_samples, threads, warmup, runs, times_ms, y, ref_meta=None, freq_mhz=None, throttled=None):
    arr = np.sort(np.array(times_ms, dtype=np.float64))
    p95_idx = min(len(arr) - 1, max(0, int(math.ceil(0.95 * len(arr))) - 1))
    out_sum = round(float(np.sum(y, dtype=np.float64)), 6)
    first5 = [round(float(v), 6) for v in y.reshape(-1)[:5]]
    res = {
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
        "soc_temp_c": read_soc_temp_c(),
        "arm_freq_mhz": freq_mhz if freq_mhz is not None else read_arm_freq_mhz(),
        "throttled": throttled if throttled is not None else read_throttled(),
        "active_throttle_mask": active_throttle_flags(throttled if throttled is not None else read_throttled()),
        "out_sum": out_sum,
        "first5": first5,
        "out_shape": list(y.shape),
    }
    if ref_meta is not None:
        res["ref_out_sum_abs_diff"] = round(abs(out_sum - float(ref_meta["pt_out_sum"])), 6)
        res["ref_first5_max_abs_diff"] = round(
            max(abs(a - b) for a, b in zip(first5, ref_meta["pt_first5"])), 6
        )
    return res


def make_session(onnx_path: Path, threads: int):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])


def bench_single(onnx_path: Path, label: str, n_samples: int, threads: int, warmup: int, runs: int, ref_meta=None):
    sess = make_session(onnx_path, threads)
    x = make_det_input(n_samples)
    for _ in range(warmup):
        sess.run(None, {"eeg": x})
    times = []
    y = None
    freq_mhz = None
    throttled = None
    for i in range(runs):
        t0 = time.perf_counter()
        y = sess.run(None, {"eeg": x})[0]
        times.append((time.perf_counter() - t0) * 1000.0)
        if i == runs // 2:
            freq_mhz = read_arm_freq_mhz()
            throttled = read_throttled()
    return summarize(label, n_samples, threads, warmup, runs, times, y, ref_meta, freq_mhz, throttled)


def bench_chunked_night(enc_path: Path, dec_path: Path, label: str, threads: int, warmup: int, runs: int, ref_meta=None):
    s_enc = make_session(enc_path, threads)
    s_dec = make_session(dec_path, threads)
    x = make_det_input(960 * 3840)

    def run_once():
        chunks = [s_enc.run(None, {"eeg": x[:, :, i * 40 * 3840 : (i + 1) * 40 * 3840]})[0] for i in range(24)]
        h = np.concatenate(chunks, axis=1)
        return s_dec.run(None, {"feat": h})[0]

    for _ in range(warmup):
        run_once()
    times = []
    y = None
    freq_mhz = None
    throttled = None
    for i in range(runs):
        t0 = time.perf_counter()
        y = run_once()
        times.append((time.perf_counter() - t0) * 1000.0)
        if i == runs // 2:
            freq_mhz = read_arm_freq_mhz()
            throttled = read_throttled()
    return summarize(label, 960 * 3840, threads, warmup, runs, times, y, ref_meta, freq_mhz, throttled)


def get_hw_info():
    device_model = ""
    try:
        with open("/proc/device-tree/model", "rb") as f:
            device_model = f.read().replace(b"\x00", b"").decode("utf-8", errors="ignore").strip()
    except Exception:
        pass

    cpu_brand = platform.processor()
    try:
        out = subprocess.check_output(["lscpu"], text=True)
        for line in out.splitlines():
            if line.startswith("Model name:"):
                cpu_brand = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass

    mem_total_mb = None
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    mem_total_mb = round(int(line.split()[1]) / 1024.0, 1)
                    break
    except Exception:
        pass

    th = read_throttled()
    return {
        "device_model": device_model,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_brand": cpu_brand,
        "cpu_count": os.cpu_count(),
        "mem_total_mb": mem_total_mb,
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "providers": ort.get_available_providers(),
        "soc_temp_start_c": read_soc_temp_c(),
        "throttled_start": th,
        "active_throttle_start": active_throttle_flags(th),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def worker_mode(args):
    onnx_dir = Path(args[0])
    task_name = args[1]
    threads = int(args[2])
    manifest = json.loads((onnx_dir / "export_manifest.json").read_text())

    if task_name == "tinysleepedgenet_night_8h_960ep_chunked":
        r = bench_chunked_night(
            onnx_dir / "tinysleepedgenet_enc_40ep.onnx",
            onnx_dir / "tinysleepedgenet_dec_960ep.onnx",
            task_name,
            threads,
            3,
            15,
            manifest.get("tinysleepedgenet_night_8h_960ep_chunked_ref"),
        )
    elif task_name == "tinysleepedgenet_night_8h_960ep_monolithic":
        r = bench_single(
            onnx_dir / "tinysleepedgenet_night_8h_960ep.onnx",
            task_name,
            960 * 3840,
            threads,
            3,
            15,
            manifest.get("tinysleepedgenet_night_8h_960ep"),
        )
    elif task_name == "tinysleepedgenet_epoch_30s":
        r = bench_single(
            onnx_dir / "tinysleepedgenet_epoch_30s.onnx",
            task_name,
            3840,
            threads,
            10,
            50,
            manifest.get("tinysleepedgenet_epoch_30s"),
        )
    elif task_name == "somnonet_nano_night_8h_960ep_chunked":
        r = bench_chunked_night(
            onnx_dir / "somnonet_nano_enc_40ep.onnx",
            onnx_dir / "somnonet_nano_dec_960ep.onnx",
            task_name,
            threads,
            2,
            10,
            manifest.get("somnonet_nano_night_8h_960ep_chunked_ref"),
        )
    elif task_name == "somnonet_nano_epoch_30s":
        r = bench_single(
            onnx_dir / "somnonet_nano_epoch_30s.onnx",
            task_name,
            3840,
            threads,
            10,
            50,
            manifest.get("somnonet_nano_epoch_30s"),
        )
    else:
        raise ValueError(f"Unknown task {task_name}")
    print("RESULT_JSON:" + json.dumps(r))


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker":
        worker_mode(sys.argv[2:])
        return

    onnx_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/sleep_mobile_bench/onnx_models")
    out_json = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUT_JSON

    if not (onnx_dir / "export_manifest.json").exists():
        export_py = Path(__file__).resolve().parent / "export_mobile_onnx.py"
        if export_py.exists():
            subprocess.run([sys.executable, str(export_py), str(onnx_dir)], check=True)
        else:
            raise FileNotFoundError(
                f"Missing {onnx_dir / 'export_manifest.json'}. Export ONNX models first via export_mobile_onnx.py."
            )

    hw = get_hw_info()
    tasks = [
        "tinysleepedgenet_night_8h_960ep_chunked",
        "tinysleepedgenet_night_8h_960ep_monolithic",
        "tinysleepedgenet_epoch_30s",
        "somnonet_nano_night_8h_960ep_chunked",
        "somnonet_nano_epoch_30s",
    ]
    res = {k: {} for k in tasks}

    for th in [1, 2, 4]:
        for t in tasks:
            proc = subprocess.run(
                [sys.executable, __file__, "--worker", str(onnx_dir), t, str(th)],
                capture_output=True,
                text=True,
                check=True,
            )
            parsed = None
            for line in proc.stdout.splitlines():
                if line.startswith("RESULT_JSON:"):
                    parsed = json.loads(line[len("RESULT_JSON:"):])
            if parsed is None:
                raise RuntimeError(f"No RESULT_JSON from {t} {th}T:\n{proc.stdout}\n{proc.stderr}")
            res[t][f"cpu_{th}t"] = parsed

        tc = res["tinysleepedgenet_night_8h_960ep_chunked"][f"cpu_{th}t"]
        tm = res["tinysleepedgenet_night_8h_960ep_monolithic"][f"cpu_{th}t"]
        sn = res["somnonet_nano_night_8h_960ep_chunked"][f"cpu_{th}t"]
        print(
            f"[RPi3B CPU {th}T @ {tc['arm_freq_mhz']}MHz] "
            f"TinyNet-40ep 8h={tc['median_ms']:.2f}ms (RSS={tc['peak_rss_mb']}MB) | "
            f"TinyNet-Mono 8h={tm['median_ms']:.2f}ms (RSS={tm['peak_rss_mb']}MB) | "
            f"SomnoNet-40ep 8h={sn['median_ms']:.2f}ms (RSS={sn['peak_rss_mb']}MB) | "
            f"Speedup={sn['median_ms']/tc['median_ms']:.2f}x",
            flush=True,
        )

    th_end = read_throttled()
    hw["soc_temp_end_c"] = read_soc_temp_c()
    hw["throttled_end"] = th_end
    hw["active_throttle_end"] = active_throttle_flags(th_end)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "task": "T013_rpi3b_symmetric_dual_backbone_onnx_benchmark",
        "protocol": "symmetric_40ep_chunked_cnn_plus_full_night_bigru_fp32",
        "isolation_mode": "per_config_subprocess_vmhwm",
        "hardware": hw,
        "benchmarks": res,
    }
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"Saved Raspberry Pi benchmark JSON to {out_json}", flush=True)


if __name__ == "__main__":
    main()
