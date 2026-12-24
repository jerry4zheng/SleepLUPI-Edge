# Three-Tier Post-Sleep Edge Benchmark Kit

This directory reproduces the post-sleep full-night (8 h, 960 epochs, `1 × 1 × 3,686,400` samples @ 128 Hz) and single-epoch (`1 × 1 × 3,840`) ONNX Runtime benchmarks reported in Section IV-E and Supplementary Table S5b–d across three hardware tiers:

1. **Desktop CPU:** Apple M4 Mac mini (`macOS 15.7.3`)
2. **Smartphone:** Android ARM64 (OnePlus Ace 3, Snapdragon 8 Gen 2, native C++ ONNX Runtime `1.20.0`, no APK / no root)
3. **1 GB Embedded SBC:** Raspberry Pi 3 Model B (`4 × 1.2 GHz Cortex-A53`, `905 MB` RAM, ONNX Runtime `1.32.0`)

Both backbones—**`TinySleepEdgeNet`** (`61,797` params; `262.6 KB` 40-epoch chunked ONNX / `264.6 KB` monolithic ONNX) and the **`SomnoNet-Nano` architecture** (`49,237` params, Guo & Sun, *IEEE JBHI* 2026, commit `6b01cac`; `230.4 KB` 40-epoch chunked ONNX)—run under a mathematically equivalent **40-epoch chunked CNN encoder + full-night BiGRU decoder (FP32)** pipeline verified for 100% host PyTorch–ORT argmax parity (`|Δ| ≤ 2.5 × 10⁻⁵`).

---

## 1. Export Self-Contained Single-File ONNX Models (Host Machine)

```bash
python3 edge_benchmark/export_mobile_onnx.py /tmp/sleep_onnx
```

This exports all FP32 `.onnx` graphs and a deterministic PyTorch reference verification manifest (`export_manifest.json`):
- `tinysleepedgenet_enc_40ep.onnx` (`41.6 KB`) + `tinysleepedgenet_dec_960ep.onnx` (`221.0 KB`)
- `tinysleepedgenet_night_8h_960ep.onnx` (`264.6 KB`, monolithic control)
- `tinysleepedgenet_epoch_30s.onnx` (`262.2 KB`, 1-epoch micro-benchmark)
- `somnonet_nano_enc_40ep.onnx` (`176.8 KB`) + `somnonet_nano_dec_960ep.onnx` (`53.6 KB`)
- `somnonet_nano_epoch_30s.onnx` (`230.4 KB`, 1-epoch micro-benchmark)

---

## 2. Desktop CPU Benchmark (Apple Silicon / Linux)

```bash
python3 edge_benchmark/run_mac_host_bench.py /tmp/sleep_onnx
```
For the full Apple M4 Mac mini multi-backend comparison (ONNX CPU vs. CoreML FP32/FP16 vs. PyTorch MPS/CPU, Table S5b), run:
```bash
python3 experiments/t007_m4_edge_bench.py
```

---

## 3. Android Smartphone Benchmark (Native ARM64 C++ ORT via `adb`)

**Prerequisites:** `adb` (Android platform-tools), Android NDK (`ANDROID_NDK_HOME` or standard SDK path), and a USB-connected Android device with USB Debugging enabled.

```bash
bash edge_benchmark/run_android_bench.sh
```

The script automatically exports ONNX models, downloads official `onnxruntime-android 1.20.0`, cross-compiles `sleep_ort_bench.cpp` for `arm64-v8a`, pushes artifacts to `/data/local/tmp/sleep_bench/`, runs isolated per-configuration subprocess benchmarks (`1T / 2T / 4T` CPU + optional NNAPI probe) tracking kernel `VmHWM` peak RSS and numerical logit parity, cleans up the device, and writes JSON results to `raw_outputs/T013_mobile_edge_benchmark/android_results.json`.

---

## 4. 1 GB Raspberry Pi 3 Model B Benchmark (Linux ARM64)

**Prerequisites on Pi 3B (64-bit Raspberry Pi OS / Debian `aarch64`):**
```bash
python3 -m venv ~/bench_venv
~/bench_venv/bin/pip install onnxruntime numpy
```

Copy `/tmp/sleep_onnx` and `edge_benchmark/run_rpi_bench.py` to the Raspberry Pi 3B and run:
```bash
~/bench_venv/bin/python run_rpi_bench.py /tmp/sleep_onnx rpi3b_results.json
```

Each configuration executes in a fresh subprocess reading Linux `/proc/self/status` `VmHWM` (isolated peak RSS), while logging CPU clock, throttling state (`vcgencmd get_throttled`), SoC temperature, and numerical parity against the host PyTorch reference.
