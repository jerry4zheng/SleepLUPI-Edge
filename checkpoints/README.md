# Verified $N=933$ Single-Channel Student Checkpoints

This directory contains all **20 verified $N=933$ PyTorch checkpoints (`.pt`)** across both compact single-channel backbones and all three seeds (`42`, `123`, `2026`), plus ready-to-run **FP32 ONNX (`.onnx`)** exports for zero-PyTorch CPU deployment (~5.5 MB total).

## Checkpoint Inventory

| Backbone | Arm | Seeds Included | Files | Params / Size |
| :--- | :--- | :---: | :--- | :---: |
| **`TinySleepEdgeNet`** | **Privileged 5-s Hard KD (`Priv-5s`)** | `42, 123, 2026` | `tinynet_n933_priv5s_seed{42,123,2026}.pt` + `tinynet_n933_priv5s_seed42.onnx` | `61,797` / ~268 KB |
| `TinySleepEdgeNet` | Privileged 30-s Soft KD (`Priv-30s`) | `42` | `tinynet_n933_priv30s_seed42.pt` | `61,797` / ~268 KB |
| `TinySleepEdgeNet` | Matched 1-ch KD Control | `42, 123, 2026` | `tinynet_n933_1chkd_seed{42,123,2026}.pt` | `61,797` / ~268 KB |
| `TinySleepEdgeNet` | 1-ch Scratch Baseline | `42, 123, 2026` | `tinynet_n933_scratch_seed{42,123,2026}.pt` | `61,797` / ~268 KB |
| **`SomnoNet-Nano` (Reinit.)** | **Privileged 5-s Hard KD (`Priv-5s`)** | `42, 123, 2026` | `somnonet_nano_n933_priv5s_seed{42,123,2026}.pt` | `49,237` / ~240 KB |
| `SomnoNet-Nano` (Reinit.) | Privileged 30-s Soft KD (`Priv-30s`) | `42` | `somnonet_nano_n933_priv30s_seed42.pt` | `49,237` / ~240 KB |
| `SomnoNet-Nano` (Reinit.) | Matched 1-ch KD Control | `42, 123, 2026` | `somnonet_nano_n933_1chkd_seed{42,123,2026}.pt` | `49,237` / ~240 KB |
| `SomnoNet-Nano` (Reinit.) | 1-ch Scratch Baseline | `42, 123, 2026` | `somnonet_nano_n933_scratch_seed{42,123,2026}.pt` | `49,237` / ~240 KB |

Checksums are recorded in [`SHA256SUMS.txt`](SHA256SUMS.txt).

## Quick Inference
```bash
# PyTorch (.pt) — works for both TinySleepEdgeNet and SomnoNet-Nano
python3 predict.py --ckpt checkpoints/tinynet_n933_priv5s_seed42.pt --edf path/to/night.edf --channel "EEG F4-M1"

# ONNX Runtime CPU (.onnx) — no PyTorch required
python3 predict.py --ckpt checkpoints/tinynet_n933_priv5s_seed42.onnx --npy path/to/eeg_128hz.npy --sfreq 128
```

## License Compliance
- All `priv5s` and `priv30s` student checkpoints distilled from `braindecode/SleepFMStager` carry **CC BY-NC 4.0** non-commercial academic research terms (see [`../LICENSE-WEIGHTS-CC-BY-NC-4.0.md`](../LICENSE-WEIGHTS-CC-BY-NC-4.0.md)).
- Upstream `SleepFMStager` weights and clinical PSG/EDF recordings are **never** redistributed in this repository.
