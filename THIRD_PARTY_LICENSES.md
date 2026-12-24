# Third-Party Licenses and Attribution

This repository includes original code released under the MIT License (`LICENSE`) together with adaptations and references to the following third-party open-source components and public datasets.

---

## 1. SomnoNet-Nano Architecture (`komdec/SomnoNet`, commit `6b01cac`)

The 49.2K-parameter `SomnoNet-Nano` neural architecture (`MSFEM`, `SomnoNet_encoder`, and `SomnoNet_decoder_timeSeries`) used in `experiments/t009c_somnonet_nano_reinit.py`, `experiments/t010_final_multiseed_and_cap108.py`, and `edge_benchmark/export_mobile_onnx.py` is adapted from:

- **Paper:** S. Guo and G. Sun, *"SomnoNet: A Lightweight and Interpretable Framework for Sleep Staging Using Single-Channel EEG,"* *IEEE Journal of Biomedical and Health Informatics*, 2026, doi: `10.1109/JBHI.2026.3713336`.
- **Source Repository:** https://github.com/komdec/SomnoNet (commit `6b01cac`)
- **Clarification on Checkpoints:** The `checkpoints/somnonet_nano_n933_*.pt` files distributed in this repository are **newly initialized and trained end-to-end by the SleepLUPI-Edge authors on PhysioNet 2018**; they do **not** redistribute any pretrained weights from `komdec/SomnoNet`.

Verbatim upstream MIT License (`komdec/SomnoNet`, commit `6b01cac`):

```text
MIT License

Copyright (c) 2026 Guo

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. Upstream Foundation Teacher (`braindecode/SleepFMStager`)

- **Paper:** R. Thapa *et al.*, *"A multimodal sleep foundation model for disease prediction,"* *Nature Medicine*, vol. 32, no. 2, pp. 752–762, 2026, doi: `10.1038/s41591-025-04133-4`.
- **License:** **CC BY-NC 4.0** (Non-commercial research use only; see `LICENSE-WEIGHTS-CC-BY-NC-4.0.md`).
- **Redistribution Policy:** Upstream `SleepFMStager` weights are **not** redistributed in this repository; they are fetched automatically from public model hubs at runtime. All distilled student checkpoints (`*_priv5s_*`, `*_priv30s_*`) carry CC BY-NC 4.0 non-commercial terms.

---

## 3. Public Sleep Datasets (Not Redistributed)

No raw polysomnography or EEG recordings are included in this repository. All five public datasets are downloaded directly from their official open repositories:
- **PhysioNet 2018 Challenge (MGH):** ODC-By 1.0 (`s3://physionet-open/challenge-2018/1.0.0/`)
- **HMC Sleep Staging Database v1.1:** ODC-By 1.0 (`s3://physionet-open/hmc-sleep-staging/1.1/`)
- **CAP Sleep Database v1.0.0:** ODC-By 1.0 (`s3://physionet-open/capslpdb/1.0.0/`)
- **St. Vincent's University Hospital / UCDDB v1.0.0:** ODC-By 1.0 (`s3://physionet-open/ucddb/1.0.0/`)
- **Bitbrain Open Access Sleep (BOAS, OpenNeuro `ds005555` v1.1.3):** CC0 1.0 (`s3://openneuro.org/ds005555/`)
