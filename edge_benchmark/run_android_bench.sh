#!/usr/bin/env bash
# One-click real Android smartphone ONNX Runtime benchmark (works on macOS & Linux).
# Benchmarks BOTH TinySleepEdgeNet (61.8K) and the SomnoNet-Nano architecture (49.2K)
# on 8h full-night (960 epochs) and 1-epoch (30s) inputs via adb (no APK / no root).
#
# Output: raw_outputs/T013_mobile_edge_benchmark/android_results.json
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORK_DIR="${WORK_DIR:-/tmp/sleep_mobile_bench}"
OUT_DIR="$REPO_ROOT/raw_outputs/T013_mobile_edge_benchmark"
OUT_JSON="$OUT_DIR/android_results.json"
ORT_VER="${ORT_VER:-1.20.0}"

mkdir -p "$WORK_DIR/onnx_models" "$OUT_DIR"

echo "=== [1/5] Checking connected Android device via adb ==="
command -v adb >/dev/null || { echo "ERROR: adb not found. Install Android platform-tools first."; exit 1; }
DEV_COUNT="$(adb devices | awk 'NR>1 && $2=="device"{c++} END{print c+0}')"
if [ "$DEV_COUNT" -lt 1 ]; then
    echo "ERROR: No authorized Android device detected by 'adb devices'."
    echo "Plug in your Android phone, enable USB Debugging, accept the RSA prompt, and re-run."
    adb devices -l
    exit 1
fi
adb devices -l

echo ""
echo "=== [2/5] Exporting ONNX models (TinySleepEdgeNet 61.8K + SomnoNet-Nano 49.2K) ==="
if [ ! -f "$WORK_DIR/onnx_models/export_manifest.json" ]; then
    PY_BIN="${PYTHON_BIN:-}"
    if [ -z "$PY_BIN" ]; then
        if python3 -c "import torch, onnx, onnxruntime, numpy" 2>/dev/null; then
            PY_BIN="python3"
        else
            echo "Creating temporary CPU-only Python venv at $WORK_DIR/.venv_onnx ..."
            if command -v uv >/dev/null 2>&1; then
                uv venv "$WORK_DIR/.venv_onnx" --python 3.12 >/dev/null
                uv pip install --python "$WORK_DIR/.venv_onnx/bin/python" --index-url https://download.pytorch.org/whl/cpu torch >/dev/null
                uv pip install --python "$WORK_DIR/.venv_onnx/bin/python" onnx onnxruntime onnxscript numpy >/dev/null
            else
                python3 -m venv "$WORK_DIR/.venv_onnx"
                "$WORK_DIR/.venv_onnx/bin/pip" install -q --index-url https://download.pytorch.org/whl/cpu torch
                "$WORK_DIR/.venv_onnx/bin/pip" install -q onnx onnxruntime onnxscript numpy
            fi
            PY_BIN="$WORK_DIR/.venv_onnx/bin/python"
        fi
    fi
    "$PY_BIN" "$SCRIPT_DIR/export_mobile_onnx.py" "$WORK_DIR/onnx_models"
else
    echo "Using cached ONNX models in $WORK_DIR/onnx_models"
fi

echo ""
echo "=== [3/5] Downloading official onnxruntime-android ${ORT_VER} & cross-compiling ARM64 binary ==="
if [ ! -f "$WORK_DIR/ort_aar/jni/arm64-v8a/libonnxruntime.so" ]; then
    curl -fsSL "https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/${ORT_VER}/onnxruntime-android-${ORT_VER}.aar" \
        -o "$WORK_DIR/onnxruntime-android.aar"
    unzip -qo "$WORK_DIR/onnxruntime-android.aar" -d "$WORK_DIR/ort_aar"
fi

find_ndk() {
    for base in "${ANDROID_NDK_HOME:-}" "${ANDROID_NDK_ROOT:-}" \
        "$HOME/Library/Android/sdk/ndk" "$HOME/Android/Sdk/ndk" "/opt/android-sdk-linux/ndk"; do
        [ -n "$base" ] || continue
        if [ -d "$base/toolchains/llvm/prebuilt" ]; then
            echo "$base"; return 0
        fi
        if [ -d "$base" ]; then
            local latest
            latest="$(ls -1 "$base" 2>/dev/null | sort -V | tail -n 1 || true)"
            if [ -n "$latest" ] && [ -d "$base/$latest/toolchains/llvm/prebuilt" ]; then
                echo "$base/$latest"; return 0
            fi
        fi
    done
    return 1
}

NDK_DIR="$(find_ndk)" || { echo "ERROR: Android NDK not found. Set ANDROID_NDK_HOME or install NDK via Android Studio/sdkmanager."; exit 1; }
HOST_TAG="$(ls -1 "$NDK_DIR/toolchains/llvm/prebuilt" | head -n 1)"
CXX="$NDK_DIR/toolchains/llvm/prebuilt/$HOST_TAG/bin/aarch64-linux-android29-clang++"
echo "Using NDK clang++: $CXX"

"$CXX" -O3 -std=c++17 \
    -I"$WORK_DIR/ort_aar/headers" \
    "$SCRIPT_DIR/sleep_ort_bench.cpp" \
    -L"$WORK_DIR/ort_aar/jni/arm64-v8a" -lonnxruntime \
    -Wl,-rpath,'$ORIGIN' \
    -static-libstdc++ \
    -o "$WORK_DIR/sleep_ort_bench_arm64"

echo ""
echo "=== [4/5] Pushing binary, libonnxruntime.so, and ONNX models to Android /data/local/tmp/sleep_bench ==="
adb shell "rm -rf /data/local/tmp/sleep_bench && mkdir -p /data/local/tmp/sleep_bench"
adb push "$WORK_DIR/sleep_ort_bench_arm64" /data/local/tmp/sleep_bench/ >/dev/null
adb push "$WORK_DIR/ort_aar/jni/arm64-v8a/libonnxruntime.so" /data/local/tmp/sleep_bench/ >/dev/null
for f in tinysleepedgenet_epoch_30s.onnx tinysleepedgenet_night_8h_960ep.onnx \
         tinysleepedgenet_enc_40ep.onnx tinysleepedgenet_dec_960ep.onnx \
         somnonet_nano_epoch_30s.onnx somnonet_nano_enc_40ep.onnx somnonet_nano_dec_960ep.onnx; do
    adb push "$WORK_DIR/onnx_models/$f" /data/local/tmp/sleep_bench/ >/dev/null
done
adb shell "chmod +x /data/local/tmp/sleep_bench/sleep_ort_bench_arm64"

echo ""
echo "=== [5/5] Running on-device benchmarks & assembling $OUT_JSON ==="
python3 - "$WORK_DIR" "$OUT_JSON" "$ORT_VER" << 'PYEOF'
import json, os, subprocess, sys, time

work_dir, out_json, ort_ver = sys.argv[1], sys.argv[2], sys.argv[3]

def adb_out(cmd):
    return subprocess.check_output(["adb", "shell", cmd], text=True, stderr=subprocess.STDOUT).strip()

hw = {
    "manufacturer": adb_out("getprop ro.product.manufacturer"),
    "model": adb_out("getprop ro.product.model"),
    "marketname": (
        adb_out("getprop ro.product.marketname")
        or adb_out("getprop ro.product.vendor.marketname")
        or adb_out("getprop ro.vendor.oplus.market.name")
    ),
    "soc_model": adb_out("getprop ro.soc.model") or adb_out("getprop ro.board.platform"),
    "hardware": adb_out("getprop ro.hardware"),
    "android_release": adb_out("getprop ro.build.version.release"),
    "sdk_int": adb_out("getprop ro.build.version.sdk"),
    "abi": adb_out("getprop ro.product.cpu.abi"),
    "cpu_cores": adb_out("nproc"),
    "cpu_online": adb_out("cat /sys/devices/system/cpu/online"),
    "cpu_present": adb_out("cat /sys/devices/system/cpu/present"),
    "mem_total_kb": adb_out("awk '/MemTotal/{print $2}' /proc/meminfo"),
    "onnxruntime_android_version": ort_ver,
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
print("Device:", json.dumps(hw, indent=2))

def run_bench(args_str):
    cmd = f"cd /data/local/tmp/sleep_bench && LD_LIBRARY_PATH=. ./sleep_ort_bench_arm64 {args_str}"
    raw = subprocess.check_output(["adb", "shell", cmd], text=True, stderr=subprocess.STDOUT)
    for line in reversed(raw.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise RuntimeError(f"No JSON line in output:\n{raw}")

manifest = json.load(open(os.path.join(work_dir, "onnx_models", "export_manifest.json")))

benchmarks = {
    "tinysleepedgenet_night_8h_960ep_chunked": {},
    "tinysleepedgenet_night_8h_960ep": {},
    "tinysleepedgenet_epoch_30s": {},
    "somnonet_nano_night_8h_960ep": {},
    "somnonet_nano_epoch_30s": {},
}

for th in [1, 2, 4]:
    print(f"  Running TinySleepEdgeNet 8h (960 ep, symmetric 24x40ep enc + full BiGRU) CPU {th}T ...")
    benchmarks["tinysleepedgenet_night_8h_960ep_chunked"][f"cpu_{th}t"] = run_bench(
        f"--chunked-night tinysleepedgenet_night_8h_960ep_chunked tinysleepedgenet_enc_40ep.onnx tinysleepedgenet_dec_960ep.onnx 6 48 {th} 3 15"
    )
    print(f"    -> median={benchmarks['tinysleepedgenet_night_8h_960ep_chunked'][f'cpu_{th}t']['median_ms']:.2f} ms, RSS={benchmarks['tinysleepedgenet_night_8h_960ep_chunked'][f'cpu_{th}t']['peak_rss_mb']:.1f} MB")

    print(f"  Running TinySleepEdgeNet 8h (960 ep, monolithic ablation) CPU {th}T ...")
    benchmarks["tinysleepedgenet_night_8h_960ep"][f"cpu_{th}t"] = run_bench(
        f"tinysleepedgenet_night_8h_960ep.onnx 3686400 {th} 3 15 0"
    )
    print(f"    -> median={benchmarks['tinysleepedgenet_night_8h_960ep'][f'cpu_{th}t']['median_ms']:.2f} ms, RSS={benchmarks['tinysleepedgenet_night_8h_960ep'][f'cpu_{th}t']['peak_rss_mb']:.1f} MB")

    print(f"  Running TinySleepEdgeNet 30s (1 ep) CPU {th}T ...")
    benchmarks["tinysleepedgenet_epoch_30s"][f"cpu_{th}t"] = run_bench(
        f"tinysleepedgenet_epoch_30s.onnx 3840 {th} 10 50 0"
    )

    print(f"  Running SomnoNet-Nano 8h (960 ep, symmetric 24x40ep enc + full BiGRU) CPU {th}T ...")
    benchmarks["somnonet_nano_night_8h_960ep"][f"cpu_{th}t"] = run_bench(
        f"--chunked-night somnonet_nano_night_8h_960ep somnonet_nano_enc_40ep.onnx somnonet_nano_dec_960ep.onnx 39 32 {th} 2 10"
    )
    print(f"    -> median={benchmarks['somnonet_nano_night_8h_960ep'][f'cpu_{th}t']['median_ms']:.2f} ms, RSS={benchmarks['somnonet_nano_night_8h_960ep'][f'cpu_{th}t']['peak_rss_mb']:.1f} MB")

    print(f"  Running SomnoNet-Nano 30s (1 ep) CPU {th}T ...")
    benchmarks["somnonet_nano_epoch_30s"][f"cpu_{th}t"] = run_bench(
        f"somnonet_nano_epoch_30s.onnx 3840 {th} 10 50 0"
    )

# Optional NNAPI probe for TinySleepEdgeNet 8h (best-effort; may fail on some SoCs with GRU)
try:
    print("  Probing TinySleepEdgeNet 8h with Android NNAPI EP ...")
    benchmarks["tinysleepedgenet_night_8h_960ep"]["nnapi_4t"] = run_bench(
        "tinysleepedgenet_night_8h_960ep.onnx 3686400 4 2 10 1"
    )
    print(f"    -> NNAPI median={benchmarks['tinysleepedgenet_night_8h_960ep']['nnapi_4t']['median_ms']:.2f} ms")
except Exception as e:
    benchmarks["tinysleepedgenet_night_8h_960ep"]["nnapi_4t_error"] = str(e)[:300]

# Numerical parity check vs PyTorch host reference
parity = {}
for k, ref_k in [
    ("tinysleepedgenet_night_8h_960ep_chunked", "tinysleepedgenet_night_8h_960ep_chunked_ref"),
    ("tinysleepedgenet_night_8h_960ep", "tinysleepedgenet_night_8h_960ep"),
    ("tinysleepedgenet_epoch_30s", "tinysleepedgenet_epoch_30s"),
    ("somnonet_nano_night_8h_960ep", "somnonet_nano_night_8h_960ep_chunked_ref"),
    ("somnonet_nano_epoch_30s", "somnonet_nano_epoch_30s"),
]:
    dev = benchmarks[k]["cpu_4t"]
    ref = manifest[ref_k]
    max_first5_diff = max(abs(a - b) for a, b in zip(dev["first5"], ref["pt_first5"]))
    parity[k] = {
        "host_pt_out_sum": ref["pt_out_sum"],
        "android_ort_out_sum": dev["out_sum"],
        "abs_sum_diff": round(abs(dev["out_sum"] - ref["pt_out_sum"]), 6),
        "max_first5_diff": round(max_first5_diff, 7),
        "out_shape_match": dev["out_shape"] == ref["out_shape"],
    }

out_payload = {
    "task": "T013_android_real_device_onnx_benchmark",
    "hardware": hw,
    "export_manifest": manifest,
    "benchmarks": benchmarks,
    "numerical_parity_vs_pytorch": parity,
}
with open(out_json, "w") as f:
    json.dump(out_payload, f, indent=2)
print(f"\nSaved Android benchmark results to: {out_json}")
print("Parity summary:", json.dumps(parity, indent=2))
PYEOF

adb shell "rm -rf /data/local/tmp/sleep_bench"
echo "Done! Cleaned /data/local/tmp/sleep_bench on Android device."
