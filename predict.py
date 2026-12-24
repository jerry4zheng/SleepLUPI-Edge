#!/usr/bin/env python3
"""Minimal end-to-end single-channel EEG sleep staging inference & clinical summary CLI.

Supports trained PyTorch (.pt) checkpoints for both TinySleepEdgeNet (61.8K) and the
reinitialized SomnoNet-Nano architecture (49.2K), as well as exported FP32 ONNX (.onnx) models.
Accepts a 1-D NumPy (.npy) waveform or a clinical EDF file (via mne) and outputs per-epoch
sleep stages (0=W, 1=N1, 2=N2, 3=N3, 4=REM) alongside N3% and Total Sleep Time (TST).

Example usage:
    python3 predict.py --ckpt checkpoints/tinynet_n933_priv5s_seed42.pt --edf night.edf --channel "EEG F4-M1"
    python3 predict.py --ckpt checkpoints/somnonet_nano_n933_priv5s_seed42.pt --npy eeg_128hz.npy --sfreq 128
    python3 predict.py --ckpt checkpoints/tinynet_n933_priv5s_seed42.onnx --npy eeg_128hz.npy --sfreq 128
"""

import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np

from sleep_lupi.preprocessing import bp_chan, resample_to_128

STAGE_NAMES = ["W", "N1", "N2", "N3", "REM"]


def load_eeg(edf_path: str | None, npy_path: str | None, channel: str | None, sfreq: float) -> tuple[np.ndarray, float]:
    if edf_path:
        import mne

        raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
        ch = channel if (channel and channel in raw.ch_names) else raw.ch_names[0]
        sig = raw.get_data(picks=[ch])[0].astype(np.float64)
        return sig, float(raw.info["sfreq"])
    if npy_path:
        sig = np.load(npy_path).reshape(-1).astype(np.float64)
        return sig, float(sfreq)
    raise ValueError("Provide either --edf or --npy.")


def _load_somnonet_nano_cls():
    mod_path = Path(__file__).resolve().parent / "edge_benchmark" / "export_mobile_onnx.py"
    spec = importlib.util.spec_from_file_location("somnonet_nano_arch", str(mod_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OfficialSomnoNetNanoONNX


def run_inference(ckpt_path: Path, x_1ch: np.ndarray) -> np.ndarray:
    """Run full-night single-channel inference and return 30-s stage probabilities (E, 5)."""
    n_ep = len(x_1ch) // 3840
    if n_ep == 0:
        raise ValueError("Input recording is shorter than one 30-s epoch (3,840 samples at 128 Hz).")
    x_in = x_1ch[: n_ep * 3840].reshape(1, 1, n_ep * 3840).astype(np.float32)

    if ckpt_path.suffix == ".onnx":
        import onnxruntime as ort

        sess = ort.InferenceSession(str(ckpt_path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        logits = sess.run(None, {in_name: x_in})[0][0]  # (5, E)
        logits = logits.T  # (E, 5)
    else:
        import torch
        from sleep_lupi.models import TinySleepEdgeNet

        state = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]

        if any(k.startswith("conv_res0.") for k in state.keys()):
            SomnoNetNano = _load_somnonet_nano_cls()
            model = SomnoNetNano()
            model.load_state_dict(state, strict=True)
            model.eval()
            # Chunked 40-epoch CNN encoding + full-night BiGRU decoding (mathematically exact, low RAM)
            chunks = []
            with torch.no_grad():
                x_t = torch.from_numpy(x_in)
                for start_ep in range(0, n_ep, 40):
                    end_ep = min(start_ep + 40, n_ep)
                    chunks.append(model.encode_chunk(x_t[:, :, start_ep * 3840 : end_ep * 3840]))
                logits_30s = model.decode_seq(torch.cat(chunks, dim=1))
        else:
            model = TinySleepEdgeNet()
            model.load_state_dict(state, strict=True)
            model.eval()
            with torch.no_grad():
                _, logits_30s = model(torch.from_numpy(x_in))
        logits = logits_30s[0].T.numpy()  # (E, 5)

    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


def summarize_hypnogram(preds: np.ndarray) -> dict:
    n_ep = int(len(preds))
    counts = {STAGE_NAMES[i]: int((preds == i).sum()) for i in range(5)}
    tst_ep = int((preds > 0).sum())
    tst_min = tst_ep * 0.5
    tib_min = n_ep * 0.5
    return {
        "n_epochs_30s": n_ep,
        "tib_min": round(tib_min, 1),
        "tst_min": round(tst_min, 1),
        "se_pct": round(100.0 * tst_ep / n_ep, 2) if n_ep > 0 else 0.0,
        "n3_pct_tst": round(100.0 * counts["N3"] / tst_ep, 2) if tst_ep > 0 else 0.0,
        "rem_pct_tst": round(100.0 * counts["REM"] / tst_ep, 2) if tst_ep > 0 else 0.0,
        "stage_counts": counts,
    }


def main():
    ap = argparse.ArgumentParser(description="SleepLUPI-Edge single-channel EEG sleep staging inference")
    ap.add_argument("--ckpt", required=True, help="Path to trained .pt (TinySleepEdgeNet or SomnoNet-Nano) or .onnx checkpoint")
    ap.add_argument("--edf", default=None, help="Path to input EDF recording")
    ap.add_argument("--npy", default=None, help="Path to 1-D NumPy EEG array")
    ap.add_argument("--channel", default=None, help="EDF channel name (default: first channel)")
    ap.add_argument("--sfreq", type=float, default=128.0, help="Sampling rate in Hz for --npy inputs")
    ap.add_argument("--out", default=None, help="Optional JSON output path")
    args = ap.parse_args()

    sig, sf = load_eeg(args.edf, args.npy, args.channel, args.sfreq)
    sig_128 = resample_to_128(sig, sf)
    sig_proc = bp_chan(sig_128, 128.0)

    probs = run_inference(Path(args.ckpt), sig_proc)
    preds = probs.argmax(axis=1)
    summary = summarize_hypnogram(preds)

    print(json.dumps(summary, indent=2))
    if args.out:
        out_payload = {"summary": summary, "stages": [STAGE_NAMES[int(i)] for i in preds]}
        Path(args.out).write_text(json.dumps(out_payload, indent=2))


if __name__ == "__main__":
    main()
