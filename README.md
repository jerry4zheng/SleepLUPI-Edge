# SleepLUPI-Edge

Official reproduction code, unified biostatistics audit pipeline, publication plotting suite, and real-hardware edge benchmarking kit for:

> **Privileged Multimodal Foundation-to-Edge Distillation for Cross-Center Single-Channel Sleep Staging and N3 Proportion Estimation**  
> *Manuscript Under Peer Review*

![SleepLUPI-Edge Framework Overview](figures/Fig1_framework_overview.png)

## Overview

Multimodal sleep foundation models (e.g., `SleepFMStager`, Thapa *et al.*, *Nature Medicine*, 2026) generalize strongly across clinical centers when full polysomnography (PSG) is available, yet degrade sharply when restricted to single-channel EEG (`0.7151` $\to$ `0.3992` Macro-F1 on HMC). Conversely, compact single-channel networks trained at a single hospital overfit local scoring habits and systematically underestimate external slow-wave sleep (`N3%`) by `10%–14%`.

**SleepLUPI-Edge** frames single-channel sleep staging as *Learning Using Privileged Information* (LUPI):
- **Training time (Hospital PSG):** A frozen 12-channel `SleepFMStager` teacher provides privileged 5-s hard (`Priv-5s`) or 30-s soft (`Priv-30s`) supervision alongside 30-s clinical labels on **PhysioNet 2018** ($N=240 \to 500 \to 933$ training nights; 60 locked validation nights).
- **Deployment time (Single-Channel EEG Only):** Lightweight student networks—**61.8K `TinySleepEdgeNet`** (`262.2 KB` ONNX) and the **49.2K `SomnoNet-Nano`** architecture (`230.4 KB` ONNX, reinitialized and trained end-to-end)—require **only one raw EEG channel** and zero extra sensors.
- **External Zero-Shot & Wearable Evaluation:** Evaluated across **412 external recordings** from four European cohorts with no reported cohort overlap (**HMC** $n=151$, **CAP** $n=108$ across 8 pathology subgroups, **UCDDB** $n=25$, and **BOAS** dry-electrode headband $n=128$ nights / $100$ unique participants).

## Key Results Summary ($N=933$, 3-Seed Subject-Averaged Means)

| Backbone | Training Arm | HMC ($n=151$) SubF1 / $\kappa$ | CAP ($n=108$) SubF1 / $\kappa$ | UCDDB ($n=25$) SubF1 / $\kappa$ | HMC N3% MAE | CAP N3% MAE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| *External Anchor* | `SleepFMStager` (12-ch Full PSG) | 0.7151 / 0.7038 | — | — | 6.25% | — |
| *External Anchor* | `SleepFMStager` (1-ch EEG) | 0.3992 / 0.3517 | 0.3957 / 0.3800 | 0.3442 / 0.2732 | — | 11.02% |
| `TinySleepEdgeNet` (61.8K) | Matched 1-ch KD Control | 0.7010 / 0.6659 | 0.6972 / 0.6803 | 0.6886 / 0.6511 | 9.08% | 12.83% |
| `TinySleepEdgeNet` (61.8K) | **Privileged 5-s Hard KD (`Priv-5s`)** | **0.7208 / 0.7052** | **0.7316 / 0.7322** | 0.6846 / 0.6566 | **5.91%** | **9.16%** |
| `SomnoNet-Nano` (49.2K, Reinit.) | Matched 1-ch KD Control | 0.7087 / 0.6755 | 0.6970 / 0.6815 | 0.6790 / 0.6519 | 8.67% | 12.80% |
| `SomnoNet-Nano` (49.2K, Reinit.) | **Privileged 5-s Hard KD (`Priv-5s`)** | **0.7199 / 0.7047** | **0.7281 / 0.7321** | **0.7040 / 0.6811** | **5.80%** | **8.49%** |

![Cross-Center Ranking Inversion, Source Scaling, and Dual-Backbone Confirmation](figures/Fig2_source_inversion_and_3seed.png)

### Three-Tier Post-Sleep 8-h Edge Profiling (960 Epochs, FP32 ONNX CPU)

| Device Tier | Backbone | 8-h Latency (Median) | Peak RSS (`VmHWM`) | Speedup vs. SomnoNet-Nano |
| :--- | :--- | :---: | :---: | :---: |
| **Apple M4 Mac mini** (macOS 15.7.3) | `TinySleepEdgeNet` (`262.2 KB`) | **53.57 ms** | — | 39.8$\times$ vs. PyTorch CPU |
| **Android** (Snapdragon 8 Gen 2, 4T C++ ORT 1.20.0) | `TinySleepEdgeNet` (`262.6 KB`) | **0.25 s** | **62.4 MB** | **15.81$\times$** faster / **4.42$\times$** lower RAM |
| **Android** (Snapdragon 8 Gen 2, 4T C++ ORT 1.20.0) | `SomnoNet-Nano` (`230.4 KB`) | 3.98 s | 275.6 MB | 1.00$\times$ |
| **1 GB Raspberry Pi 3B** (Cortex-A53, 4T ORT 1.32.0) | `TinySleepEdgeNet` (`262.6 KB`) | **1.78 s** | **169.8 MB** | **14.48$\times$** faster / **1.91$\times$** lower RAM |
| **1 GB Raspberry Pi 3B** (Cortex-A53, 4T ORT 1.32.0) | `SomnoNet-Nano` (`230.4 KB`) | 25.80 s | 323.6 MB | 1.00$\times$ |

![Three-Tier Post-Sleep 8-h Edge Latency and Peak Memory Footprint](figures/Fig5_m4_edge_benchmark.png)

**Edge Deployment Takeaways:**
- **Zero-PyTorch single-channel deployment:** `TinySleepEdgeNet` runs end-to-end from a `262 KB` FP32 ONNX export (`predict.py --ckpt checkpoints/tinynet_n933_priv5s_seed42.onnx`) using only one raw EEG channel.
- **CPU outperforms mobile accelerators on long-sequence BiGRUs ("accelerator trap"):** FP32 CPU ONNX Runtime is **49$\times$ faster** than CoreML FP16 on Apple M4 (`53.6 ms` vs. `2.62 s`) and **4.2$\times$ faster** (vs. monolithic CPU) while avoiding the `758.5 MB` peak RSS spike of Android NNAPI (`1.10 s`).
- **Memory-safe 40-epoch chunking for 1 GB SBCs:** Mathematically equivalent 40-epoch CNN chunking + full-night BiGRU decoding (`|Δ| ≤ 2.5 × 10⁻⁵`, 100% PyTorch–ORT argmax parity) cuts 1 GB Raspberry Pi 3B peak `VmHWM` RSS from `426.1 MB` (monolithic) to **`169.8 MB`**—well inside its `905 MB` usable RAM ceiling—while staying **14.5$\times$–15.8$\times$ faster** than `SomnoNet-Nano`.

<details>
<summary><strong>Additional Figures: Clinical N3% MAE, CAP Pathology Subgroups &amp; BOAS Wearable Transfer</strong></summary>

<br>

![Clinical N3% MAE and CAP 8 Pathology Subgroups](figures/Fig3_clinical_macro_and_cap_subgroups.png)

![BOAS Dry-Electrode Headband Zero-Shot and Participant-Grouped Recalibration](figures/Fig4_boas_wearable_recalibration.png)

</details>

---

## Repository Structure

```text
SleepLUPI-Edge/
├── predict.py                  # One-command single-channel EEG inference CLI (.pt or .onnx -> stages, N3%, TST)
├── sleep_lupi/                 # Canonical models (61.8K/680.5K/690.5K), float32 losses, preprocessing, strict 5-class metrics
├── experiments/                # End-to-end training, 2x2 ablations, scaling (N=240->933), BOAS CV, and M4 profiling scripts
├── edge_benchmark/             # Reproducible ONNX export + Android (ARM64 C++ ORT), Raspberry Pi 3B, and macOS/Linux CPU kits
├── audit/                      # Deterministic single-source-of-truth statistical audit script (bootstrap CIs, sign/Wilcoxon, Holm/FDR)
├── plotting/                   # Publication figure generation scripts (Vector PDF + 600 DPI PNG, Okabe-Ito palette)
├── data_manifest/              # Public dataset S3/OpenNeuro provenance manifest and LOCKED_METRICS_SUMMARY.json
├── raw_outputs/                # Per-subject raw 5x5 confusion-matrix JSON outputs (T004–T014) for instant verification
├── checkpoints/                # Verified N=933 3-seed student checkpoints (20 .pt + .onnx, 5.3 MB total, CC BY-NC 4.0) + SHA256SUMS.txt
├── requirements.txt            # Python dependencies
├── LICENSE                     # MIT License (source code)
├── LICENSE-WEIGHTS-CC-BY-NC-4.0.md  # CC BY-NC 4.0 notice for SleepFMStager-distilled checkpoints
└── THIRD_PARTY_LICENSES.md     # Verbatim MIT notice for komdec/SomnoNet (commit 6b01cac) & dataset attributions
```

---

## Quick Reproduction

### 1. Environment Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Single-Channel Sleep Staging Inference on Any EDF / NumPy Recording
All 20 verified $N=933$ 3-seed PyTorch checkpoints (`.pt`, for both `TinySleepEdgeNet` and `SomnoNet-Nano`) plus a ready-to-run FP32 ONNX export (`268 KB`) are included directly in [`checkpoints/`](checkpoints/README.md). Run end-to-end staging and clinical N3% / TST estimation with one command:
```bash
# TinySleepEdgeNet (61.8K, PyTorch)
python3 predict.py --ckpt checkpoints/tinynet_n933_priv5s_seed42.pt --edf path/to/night.edf --channel "EEG F4-M1"
# SomnoNet-Nano architecture (49.2K, PyTorch)
python3 predict.py --ckpt checkpoints/somnonet_nano_n933_priv5s_seed42.pt --npy path/to/eeg_128hz.npy --sfreq 128
# Self-contained ONNX CPU model (268 KB, zero PyTorch required)
python3 predict.py --ckpt checkpoints/tinynet_n933_priv5s_seed42.onnx --npy path/to/eeg_128hz.npy --sfreq 128
```

### 3. Verify Every Number in the Paper Offline (< 1 minute, No GPU Required)
All raw per-subject 5-class confusion matrices and hardware profiling logs (`T004`–`T014`) are included in `raw_outputs/`. Recompute every table value, 10,000-resample paired bootstrap 95% CI, exact sign test, Wilcoxon signed-rank test, Bland–Altman 95% LoA, and Holm–Bonferroni / BH-FDR adjustment from scratch:
```bash
python3 audit/audit_all_results.py
```
This deterministically regenerates `data_manifest/LOCKED_METRICS_SUMMARY.json`.

### 4. Rebuild All Five Publication Figures
```bash
python3 plotting/build_all_figures.py
```
Outputs vector PDFs and 600 DPI PNGs into `figures/`.

### 5. Re-Run Full Training & External Evaluation Experiments (GPU Required)
All five international cohorts are publicly accessible without data-use agreements via AWS Open Data S3 (`--no-sign-request`) and OpenNeuro (see [`data_manifest/DATA_AND_PROVENANCE.md`](data_manifest/DATA_AND_PROVENANCE.md)). Set `DRIVE_ROOT` to a local writable cache directory before running:

```bash
export DRIVE_ROOT=/path/to/your/cache_dir

# Stage A: Cache 993 PhysioNet 2018 nights + frozen 12-ch SleepFMStager targets
python3 experiments/t009a_p18_cache_and_somnonet_fetch.py

# Stage B: N=240 3-seed robustness + 2x2 controlled ablations (HMC, CAP, UCDDB)
python3 experiments/t004_source_distill_hmc.py
python3 experiments/t006b_cap_fixed_and_ucddb.py
python3 experiments/t008_multiseed_robustness.py
python3 experiments/t011_sleepfm_1ch_ablation.py
python3 experiments/t012_local_12ch_teacher_ablation.py

# Stage C: Source scaling (N=240 -> 500 -> 933) & dual-backbone 3-seed confirmation
python3 experiments/t009b_p18_scaling.py
python3 experiments/t009c_somnonet_nano_reinit.py
python3 experiments/t010_final_multiseed_and_cap108.py

# Stage D: Dry-electrode headband (BOAS) zero-shot & 5-fold participant-grouped recalibration
python3 experiments/t005_boas_wearable_transfer.py

# Stage E: Training-free N3 logit-bias counterfactual (Table S7) & SleepFM 1-ch CAP/UCDDB baselines
python3 experiments/t014_n3_logit_bias_counterfactual.py
```

### 6. Re-Run Real-Hardware Edge Benchmarks (Apple M4 / Android / Raspberry Pi 3B)
See [`edge_benchmark/README.md`](edge_benchmark/README.md) for single-command ONNX export and real-device profiling instructions across macOS/Linux CPU, Android (native ARM64 C++ ONNX Runtime via `adb`, no root/APK), and 1 GB Raspberry Pi 3B (`VmHWM` isolated subprocess RSS tracking).

---

## Licensing & Upstream Attribution

- **Source Code (`sleep_lupi/`, `experiments/`, `edge_benchmark/`, `audit/`, `plotting/`):** Licensed under the **MIT License** (see [`LICENSE`](LICENSE)).
- **Distilled Student Checkpoints & Upstream Teacher (`braindecode/SleepFMStager`):** Upstream `SleepFMStager` weights (Thapa *et al.*, *Nature Medicine*, 2026) and any student checkpoints distilled from them are governed by the **CC BY-NC 4.0** non-commercial license (see [`LICENSE-WEIGHTS-CC-BY-NC-4.0.md`](LICENSE-WEIGHTS-CC-BY-NC-4.0.md)). Upstream `SleepFMStager` weights are downloaded automatically from public model hubs at runtime and are not redistributed in this repository.
- **SomnoNet-Nano Architecture Attribution:** The `SomnoNet-Nano` backbone evaluated in this work follows Guo & Sun (*IEEE JBHI*, 2026, `komdec/SomnoNet`, commit `6b01cac`, MIT License), reinitialized and trained end-to-end on PhysioNet 2018 (verbatim upstream MIT copyright notice preserved in [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)). No upstream pretrained `SomnoNet` weights are redistributed.

## Citation

Citation details (BibTeX and DOI) will be added upon publication.
