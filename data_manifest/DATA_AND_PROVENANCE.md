# Data Provenance, Cohort-Overlap Verification & Licensing Manifest

## 1. Upstream Teacher Foundation Model
- **Model**: `SleepFMStager` (`braindecode/SleepFMStager`, mirror of Thapa et al., *Nature Medicine*, 2026)
- **Two-Stage Upstream Training Cohorts (US-Only; 0% Overlap with Our 4 European External Test Cohorts; No Known Cohort Overlap with MGH PhysioNet 2018)**:
  - **Self-Supervised Contrastive Multimodal Encoder**: Pretrained on 4 US cohorts — Stanford Sleep Clinic (SSC), BioSerenity, MESA (NSRR), and MrOS (NSRR); SHHS was held out during encoder pretraining.
  - **Released `SleepFMStager` Sleep-Staging Head**: Fine-tuned on frozen multimodal encoder embeddings from **SSC, MESA, MrOS, and SHHS** (all US cohorts; zero cohort overlap with all 4 European test cohorts, and no known cohort overlap with MGH PhysioNet 2018 based on public provenance, though patient-level cross-linkage across de-identified US datasets is unavailable).
- **License**: **CC BY-NC 4.0** (Non-commercial research use only). All experiments, distilled student checkpoints, and released code strictly adhere to academic non-commercial research constraints.

## 2. Five Independent International Sleep Cohorts (1,405 Nights / 1,377 Unique Participants, 0% External Overlap)

| Role | Cohort | Clinical Center / Country | Public Access (No DUA) | Nights / Unique Subjects | Primary 1-ch EEG Montage | Overlap w/ SleepFM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Source Train / Val** | **PhysioNet 2018** | Massachusetts General Hospital (MGH), Boston, USA | `s3://physionet-open/challenge-2018/1.0.0/` | **993 nights** (nested `240 ⊂ 500 ⊂ 933` train; `60` locked val, `split_seed=42`, 0 overlap) | `F4-M1, C4-M1, F3-M2, C3-M2` (train); `F4-M1` (val) | No known overlap (de-identified US) |
| **External Test 1** | **HMC v1.1** | Haaglanden Medisch Centrum, The Hague, Netherlands | `s3://physionet-open/hmc-sleep-staging/1.1/recordings/` | 151 nights / 151 subjects | `EEG F4-M1` (fallback `C4-M1`) | 0% (explicit external test in SleepFM) |
| **External Test 2** | **CAP v1.0.0** | Ospedale Maggiore, Parma, Italy | `s3://physionet-open/capslpdb/1.0.0/` | 108 nights / 108 subjects (16 Healthy + 92 across 7 pathologies) | `F4-A1/M1` or `C4-A1/M1` (fallback `F4-C4` etc.) | 0% |
| **External Test 3** | **UCDDB v1.0.0** | St. Vincent's University Hospital / UCD, Dublin, Ireland | `s3://physionet-open/ucddb/1.0.0/` | 25 OSA nights / 25 subjects | `C4A1` (fallback `C3A2`) | 0% |
| **External Test 4** | **BOAS (`ds005555` v1.1.3)** | Bitbrain, Zaragoza, Spain | `s3://openneuro.org/ds005555/` | 128 nights / **100 unique `pid`s** | Dry-electrode frontal headband `HB_1` | 0% |

## 3. Known Data Quality & Exclusion Notes (Disclosed Transparently)
- **PhysioNet 2018 (`993 / 994`, excluded: `tr07-0023`)**: Of the 994 official training records hosted on S3, exactly **1 record (`tr07-0023`)** was excluded by deterministic quality control (`<30%` valid-label threshold): `761/1,079` epochs (`70.5%`) were unscored (`undefined`), and all remaining `318/1,079` epochs (`29.5%`) carried exclusively REM labels (`0` Wake/N1/N2/N3). The remaining 993 records were shuffled once (`split_seed=42`) into 60 locked validation nights and 933 disjoint training nights (with nested prefixes `N=240 ⊂ 500 ⊂ 933` and `0` train/val overlap).
- **CAP (`brux1` & Full `108/108` `SomnoNet-Nano` Parity via Chunked Inference)**: Annotation onset offset (`+1400s`, `sub_off=20s`) yields `426/1025` overlapping epochs inside the EDF duration; all 108/108 CAP nights use exact timestamp alignment (`delta_first % 30`). Four ultra-long >14 h CAP recordings (`ins5`, `rbd4`, `rbd6`, `rbd15`) originally exceeded cuDNN's 65,535-step un-chunked RNN sequence-length limit on `SomnoNet-Nano` (`T009c`), and were **fully recovered in `T010`** using overlapping chunked inference (`max_ep=1000`, `overlap=60` epochs = 30 min bidirectional context margin) across all 3 seeds (`42, 123, 2026`), achieving complete **108/108 CAP clinical parity** with zero excluded test recordings.
- **UCDDB (`ucddb025`)**: Severe signal noise degrades all models (`~0.194` Macro-F1); legacy EDF gain scaling induces `32.5%` N3→W flips in `YASA 1ch` (`0.4880`), whereas instance-normalized neural models remain much more stable (`0.08%–1.28%` across seed-42 `N=240` students; `0.00%–3.91%` across all seeds and backbones).
- **BOAS (`ds005555`)**: Verified via `participants.tsv` that 128 nights belong to 100 unique `pid`s (20 repeat subjects, max 3 nights/subject). All fine-tuning splits use strict `pid`-grouped 5-fold CV with zero subject leakage. True N3 base rate is `4.36%` of TIB (`5.19%` of TST, pooled).
