#!/usr/bin/env python3
"""
T009c (SomnoNet-Nano Architecture [Guo & Sun, IEEE JBHI 2026, commit 6b01cac],
Reinitialized and Trained End-to-End on PhysioNet 2018):
  - Reads persistent 993-night P18 cache + trained scalefull_teacher_1ch.pt from DRIVE_ROOT.
  - Instantiates the SomnoNet-Nano architecture (Guo & Sun, IEEE JBHI 2026,
    DOI: 10.1109/JBHI.2026.3713336, MIT License, commit 6b01cac), reinitialized and trained
    end-to-end (rather than loading two-stage pretrained encoders):
      * MSFEM + SomnoNet_encoder (sample=128, Unfold 1.5s/0.75s -> 39 sub-segments/epoch)
      * SomnoNet_decoder_timeSeries (1-layer BiGRU 32->32 + AdaptiveAvgPool1d + Linear 64->5)
      * 49,237 parameters (zero extra parameters added for 5s sub-epoch pooling)
  - Trains all 4 arms on Full P18 (N_train=933, locked 60-night Val):
      1) somnonet_nano_scratch  (1-ch scratch baseline)
      2) somnonet_nano_kd_1ch   (Matched full-scale 680.5K single-channel teacher KD)
      3) somnonet_nano_kd30s    (Privileged multimodal SleepFM 30s soft KD)
      4) somnonet_nano_hard5s   (Privileged multimodal SleepFM 5s hard-label KD)
  - Evaluates all 4 arms zero-shot on HMC (151), CAP (108), and UCDDB (25).
"""

import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
warnings.filterwarnings("ignore")


def ensure_packages():
    pkgs = ["mne", "scikit-learn", "scipy", "pandas", "awscli"]
    print("[0/4] Installing/verifying dependencies ...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", *pkgs], check=True)


def main():
    t0_all = time.time()

    drive_root = os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive")
    cache_root = os.path.join(drive_root, "sleep_t009_cache")
    p18_cache = os.path.join(cache_root, "p18_npz")
    manifest_path = os.path.join(cache_root, "split_manifest.json")
    t1ch_ckpt = os.path.join(cache_root, "t009b_ckpts", "scalefull_teacher_1ch.pt")
    if not os.path.isdir(p18_cache) or not os.path.exists(manifest_path):
        raise RuntimeError(
            f"PhysioNet 2018 cache not found at {cache_root}. "
            "Set DRIVE_ROOT to your cache directory and run t009a_p18_cache_and_somnonet_fetch.py first."
        )
    if not os.path.exists(t1ch_ckpt):
        raise RuntimeError(
            f"Missing T009b scalefull_teacher_1ch.pt at {t1ch_ckpt}! Please finish T009b first."
        )

    ensure_packages()

    import mne
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from scipy.signal import butter, resample_poly, sosfiltfilt
    from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

    train_seed = 42
    epochs_train = int(os.environ.get("EPOCHS", "15"))
    batch_size = int(os.environ.get("BATCH_SIZE", "32"))
    window_epochs = int(os.environ.get("WINDOW_EPOCHS", "40"))

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(
        f"Env: gpu={gpu_name} | torch={torch.__version__} | EPOCHS={epochs_train} | BATCH={batch_size} | WIN_EP={window_epochs}",
        flush=True,
    )

    manifest = json.load(open(manifest_path))
    p18_val_ids = manifest["p18_val_locked"]
    p18_scalefull_ids = manifest["p18_scalefull_train"]
    assert set(p18_val_ids).isdisjoint(set(p18_scalefull_ids)), "LEAKAGE: val intersects train!"

    ckpt_dir = os.path.join(cache_root, "t009c_ckpts")
    tmp_dir = "/content/t009c_tmp"
    out_path = "/content/t009c_results.json"
    drive_out_path = os.path.join(cache_root, "t009c_results.json")
    for d in [ckpt_dir, tmp_dir]:
        os.makedirs(d, exist_ok=True)

    arms_cfg = [
        {"key": "official_somnonet_nano_scratch", "w_ce": 1.0, "w_t1ch": 0.0, "w_kd30": 0.0, "w_hard5": 0.0},
        {"key": "official_somnonet_nano_kd_1ch",  "w_ce": 1.0, "w_t1ch": 1.0, "w_kd30": 0.0, "w_hard5": 0.0},
        {"key": "official_somnonet_nano_kd30s",   "w_ce": 1.0, "w_t1ch": 0.0, "w_kd30": 1.0, "w_hard5": 0.0},
        {"key": "official_somnonet_nano_hard5s",  "w_ce": 1.0, "w_t1ch": 0.0, "w_kd30": 0.0, "w_hard5": 1.0},
    ]
    eval_keys = [a["key"] for a in arms_cfg]

    # ==================== Verbatim Official SomnoNet-Nano (komdec/SomnoNet commit 6b01cac) ====================
    def conv_dilation_1d_norelu(in_channel, out_channel, kernel_size=3, strid=1, groups=1, dilation=1, padding=-1):
        if padding == -1:
            padding = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2
        return nn.Sequential(
            nn.Conv1d(in_channel, out_channel, kernel_size, strid, padding=padding, groups=groups, bias=False, dilation=dilation),
            nn.BatchNorm1d(out_channel),
        )

    def conv_dilation_1d_dim2(in_channel, out_channel, kernel_size=3, strid=1, groups=1, dilation=1, padding=-1):
        if padding == -1:
            padding = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2
        return nn.Sequential(
            nn.Conv1d(in_channel, out_channel, kernel_size, strid, padding=padding, groups=groups, bias=False, dilation=dilation),
            nn.BatchNorm1d(out_channel),
            nn.ReLU6(),
            nn.Conv1d(out_channel, out_channel, kernel_size, 1, padding=padding, groups=groups, bias=False, dilation=dilation),
            nn.BatchNorm1d(out_channel),
        )

    class MSFEM(nn.Module):
        """Verbatim official MSFEM block from komdec/SomnoNet/models.py (commit 6b01cac)."""
        def __init__(self, in_channel, out_channel, kernel_size=3, strid=None, groups=1, dilation_list=(1, 3, 5), padding=-1):
            super().__init__()
            if out_channel / in_channel == 2:
                self.downsample = True
            elif out_channel / in_channel == 1 or in_channel == 1:
                self.downsample = False
            else:
                raise ValueError(f"Unsupported channel ratio {in_channel}->{out_channel}")
            if strid is None:
                strid = 2 if self.downsample else 1
            self.convs = nn.ModuleList([
                conv_dilation_1d_dim2(in_channel, out_channel, kernel_size, strid, groups, dilation=d, padding=-1)
                for d in dilation_list
            ])
            self.relu = nn.ReLU6()
            if self.downsample:
                self.ds_layer = conv_dilation_1d_norelu(in_channel, out_channel, 1, strid, groups, dilation=1, padding=-1)

        def forward(self, x0):
            x1 = self.convs[0](x0)
            for conv in self.convs[1:]:
                x1 = x1 + conv(x0)
            if self.downsample:
                x0 = self.ds_layer(x0)
            return self.relu(x1 + x0)

    class OfficialSomnoNetNano(nn.Module):
        """
        Verbatim official SomnoNet-Nano (SomnoNet_encoder + SomnoNet_decoder_timeSeries)
        from komdec/SomnoNet/models.py (commit 6b01cac, IEEE JBHI 2026, MIT License),
        adapted ONLY for arbitrary batch size B >= 1 and zero-parameter 5s sub-epoch pooling.
        """
        def __init__(self, num_classes=5, sample=128):
            super().__init__()
            self.sample = sample
            self.unfold = nn.Unfold(kernel_size=(1, sample * 3 // 2), stride=(1, sample * 3 // 4))
            self.conv_res0 = MSFEM(1, 16, 3, dilation_list=[1, 3, 5])
            self.conv_res1 = MSFEM(16, 32, 3, dilation_list=[1, 3, 5])
            self.conv_res2 = MSFEM(32, 32, 3, dilation_list=[1, 3, 5])
            self.pool1 = nn.MaxPool1d(2, 2)
            self.pool2 = nn.MaxPool1d(2, 2)
            self.avgpool1 = nn.AdaptiveAvgPool1d(1)
            # Official SomnoNet_decoder_timeSeries
            self.rnn0 = nn.GRU(32, 32, num_layers=1, bidirectional=True, batch_first=True)
            self.fc1 = nn.Linear(64, num_classes)

        def forward(self, x):
            # x: (B, 1, T) at 128 Hz
            B, _, T = x.shape
            ep_len = 30 * self.sample
            n_ep = T // ep_len
            x_ep = x[:, :, : n_ep * ep_len].reshape(B * n_ep, 1, 1, ep_len)
            # Official 1.5s window / 0.75s stride -> 39 sub-segments per 30s epoch
            segs = self.unfold(x_ep).transpose(1, 2)  # (B*n_ep, 39, 192)
            n_seg = segs.shape[1]
            s_in = segs.reshape(B * n_ep * n_seg, 1, segs.shape[2])
            if not torch.is_grad_enabled() and s_in.shape[0] > 32768:
                h_chunks = [
                    self.avgpool1(self.conv_res2(self.pool2(self.conv_res1(self.pool1(self.conv_res0(c)))))).squeeze(-1)
                    for c in s_in.split(32768, dim=0)
                ]
                h = torch.cat(h_chunks, dim=0).reshape(B, n_ep * n_seg, 32).contiguous()
            else:
                h = self.pool1(self.conv_res0(s_in))
                h = self.pool2(self.conv_res1(h))
                h = self.conv_res2(h)
                h = self.avgpool1(h).squeeze(-1).reshape(B, n_ep * n_seg, 32).contiguous()
            # Inter-segment bidirectional GRU across the full night (disable cuDNN >40k steps to avoid 65k limit)
            with torch.backends.cudnn.flags(enabled=(h.shape[1] <= 40000)):
                h_seq, _ = self.rnn0(h)  # (B, n_ep * 39, 64)
            h_ep_seg = h_seq.reshape(B * n_ep, n_seg, 64).transpose(1, 2)  # (B*n_ep, 64, 39)
            # Official 30s epoch logits (mean over 39 segments -> fc1)
            h_30s = h_ep_seg.mean(dim=-1).reshape(B, n_ep, 64)
            logits_30s = self.fc1(h_30s).transpose(1, 2)  # (B, 5, n_ep)
            # Zero-parameter 5s sub-epoch logits (6 bins over 39 segments -> shared fc1)
            h_5s = F.adaptive_avg_pool1d(h_ep_seg, 6).transpose(1, 2).reshape(B, n_ep * 6, 64)
            logits_5s = self.fc1(h_5s).transpose(1, 2)  # (B, 5, n_ep * 6)
            return logits_5s, logits_30s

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

    n_nano_params = sum(p.numel() for p in OfficialSomnoNetNano().parameters())
    print(f"Verified OfficialSomnoNetNano parameter count: {n_nano_params:,} (official paper: ~49K)", flush=True)

    results = {
        "config": {
            "version": "t009c_v1_official_somnonet_nano_commit_6b01cac",
            "gpu": gpu_name,
            "train_seed": train_seed,
            "epochs_train": epochs_train,
            "batch_size": batch_size,
            "window_epochs": window_epochs,
            "protocol": "official_somnonet_windowed_train_fullnight_eval",
            "n_train_scalefull": len(p18_scalefull_ids),
            "n_val_locked": len(p18_val_ids),
            "official_somnonet_nano_params": n_nano_params,
            "somnonet_source": "https://github.com/komdec/SomnoNet.git @ 6b01cac (MIT)",
        },
        "stage": "init",
        "models_meta": {},
        "hmc_per_subject": {k: [] for k in eval_keys},
        "cap_per_subject": {k: [] for k in eval_keys},
        "ucddb_per_subject": {k: [] for k in eval_keys},
        "summary": {},
    }

    for cand in [out_path, drive_out_path]:
        if os.path.exists(cand):
            try:
                prev = json.load(open(cand))
                for k in ["models_meta", "hmc_per_subject", "cap_per_subject", "ucddb_per_subject"]:
                    if prev.get(k):
                        if k.endswith("_per_subject"):
                            for mk in eval_keys:
                                if mk in prev[k]:
                                    results[k][mk] = prev[k][mk]
                        else:
                            results[k] = prev[k]
                print(f"  [RESUME from {cand}] trained={len(results['models_meta'])}/4", flush=True)
                break
            except Exception as exc:
                print(f"  [RESUME] Ignored {cand} ({exc}).", flush=True)

    def save_results(stage_tag):
        results["stage"] = stage_tag
        results["elapsed_sec"] = round(time.time() - t0_all, 1)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        shutil.copy2(out_path, drive_out_path)

    # ==================== Helpers ====================
    def bp_chan(x, fs, low, high):
        nyq = 0.5 * fs
        hi = min(high, nyq - 1.0)
        sos = butter(4, [low / nyq, hi / nyq], btype="bandpass", output="sos")
        return sosfiltfilt(sos, x.astype(np.float64)).astype(np.float32)

    def resample_to_128(x, fs_orig):
        fs_int = int(round(fs_orig))
        if fs_int == 128:
            return x.astype(np.float32)
        g = math.gcd(128, fs_int)
        return resample_poly(x.astype(np.float64), up=128 // g, down=fs_int // g).astype(np.float32)

    def preprocess_1ch_eeg(x_128):
        x = bp_chan(x_128, 128.0, 0.3, 35.0)
        mean = float(x.mean())
        std = float(x.std()) + 1e-6
        return np.clip((x - mean) / std, -10.0, 10.0).astype(np.float32)

    def compute_ece(probs, labels, n_bins=15):
        conf = probs.max(axis=1)
        pred = probs.argmax(axis=1)
        acc = (pred == labels).astype(float)
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        for i in range(n_bins):
            m = (conf > bins[i]) & (conf <= bins[i + 1])
            if m.any():
                ece += np.abs(acc[m].mean() - conf[m].mean()) * m.mean()
        return float(ece)

    def eval_preds(probs, y_true):
        n = min(len(probs), len(y_true))
        probs, y_true = probs[:n], y_true[:n]
        valid = (y_true >= 0) & (y_true < 5)
        probs, y_true = probs[valid], y_true[valid]
        if len(y_true) == 0:
            return None
        y_pred = probs.argmax(axis=1)
        pf1 = f1_score(y_true, y_pred, labels=[0, 1, 2, 3, 4], average=None, zero_division=0)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4])
        n3_tot = int(cm[3].sum())
        n3_to_w = float(cm[3, 0] / n3_tot) if n3_tot > 0 else 0.0
        return {
            "n_epochs": int(len(y_true)),
            "acc": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(pf1.mean()),
            "kappa": float(cohen_kappa_score(y_true, y_pred)),
            "ece": compute_ece(probs, y_true),
            "f1_W": float(pf1[0]),
            "f1_N1": float(pf1[1]),
            "f1_N2": float(pf1[2]),
            "f1_N3": float(pf1[3]),
            "f1_REM": float(pf1[4]),
            "n3_to_w_rate": n3_to_w,
            "cm": cm.tolist(),
        }

    def summarize_rows(rows):
        if not rows:
            return {}
        df = pd.DataFrame(rows)
        cm_tot = np.sum([np.array(r["cm"], dtype=np.int64) for r in rows], axis=0)
        tp = np.diag(cm_tot).astype(float)
        fp = cm_tot.sum(axis=0) - tp
        fn = cm_tot.sum(axis=1) - tp
        pf1_pool = np.where((2 * tp + fp + fn) > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        n_tot = cm_tot.sum()
        po = tp.sum() / n_tot if n_tot > 0 else 0.0
        pe = (cm_tot.sum(axis=0) * cm_tot.sum(axis=1)).sum() / (n_tot ** 2) if n_tot > 0 else 0.0
        kap_pool = (po - pe) / (1.0 - pe) if (1.0 - pe) > 0 else 0.0
        return {
            "n_nights": int(len(df)),
            "n_epochs_total": int(n_tot),
            "sub_macro_f1_mean": float(df["macro_f1"].mean()),
            "sub_macro_f1_std": float(df["macro_f1"].std(ddof=1)) if len(df) > 1 else 0.0,
            "sub_kappa_mean": float(df["kappa"].mean()),
            "sub_ece_mean": float(df["ece"].mean()),
            "pool_macro_f1": float(pf1_pool.mean()),
            "pool_kappa": float(kap_pool),
        }

    def gpu_augment_1ch(X):
        B, _, T = X.shape
        scale = torch.empty((B, 1, 1), device=X.device, dtype=X.dtype).uniform_(0.75, 1.25)
        X = X * scale
        flip = torch.where(torch.rand((B, 1, 1), device=X.device) < 0.2, -1.0, 1.0).to(X.dtype)
        X = X * flip
        noise_mask = (torch.rand((B, 1, 1), device=X.device) < 0.5).to(X.dtype)
        X = X + noise_mask * (torch.randn_like(X) * 0.04)
        line_mask = (torch.rand((B, 1, 1), device=X.device) < 0.25).to(X.dtype)
        if line_mask.any():
            freqs = torch.where(torch.rand((B, 1, 1), device=X.device) < 0.5, 50.0, 60.0)
            amps = torch.empty((B, 1, 1), device=X.device).uniform_(0.01, 0.05)
            phases = torch.empty((B, 1, 1), device=X.device).uniform_(0.0, 2.0 * math.pi)
            t = torch.arange(T, device=X.device, dtype=torch.float32).view(1, 1, T) / 128.0
            X = X + (line_mask * amps * torch.sin(2.0 * math.pi * freqs * t + phases)).to(X.dtype)
        return X.clamp_(-10.0, 10.0)

    local_p18_cache = "/content/p18_local_cache"
    os.makedirs(local_p18_cache, exist_ok=True)

    def prefetch_one(rid):
        dst = os.path.join(local_p18_cache, f"{rid}.npz")
        if not os.path.exists(dst):
            src = os.path.join(p18_cache, f"{rid}.npz")
            tmp = dst + ".tmp"
            shutil.copyfile(src, tmp)
            os.replace(tmp, dst)
        return dst

    def load_npz_item(rid):
        p = prefetch_one(rid)
        d = np.load(p)
        return {"id": rid, "x": d["x_eeg"], "p5": d["p5"], "p30": d["p30"], "y30": d["y30"], "t1ch_p30": None}

    def build_epoch_windows(items):
        windows = []
        for idx_n, it in enumerate(items):
            n_ep = min(len(it["y30"]), it["x"].shape[1] // (30 * 128))
            if n_ep < window_epochs:
                continue
            max_shift = min(window_epochs - 1, n_ep - window_epochs)
            shift = random.randint(0, max_shift) if max_shift > 0 else 0
            for s in range(shift, n_ep - window_epochs + 1, window_epochs):
                windows.append((idx_n, s))
        random.shuffle(windows)
        return windows

    def make_window_batch_gpu(items, win_batch, need_t1ch=False):
        W = window_epochs
        T_w = W * 30 * 128
        P_w = W * 6
        B = len(win_batch)
        X = np.empty((B, 1, T_w), dtype=np.float16)
        Y30 = np.empty((B, W), dtype=np.int64)
        P5 = np.empty((B, P_w, 5), dtype=np.float16)
        P30 = np.empty((B, W, 5), dtype=np.float16)
        T1_P30 = np.empty((B, W, 5), dtype=np.float16) if need_t1ch else None
        for i, (idx_n, s) in enumerate(win_batch):
            it = items[idx_n]
            ch_i = random.randrange(it["x"].shape[0])
            t0 = s * 30 * 128
            p0 = s * 6
            X[i, 0] = it["x"][ch_i, t0 : t0 + T_w]
            Y30[i] = it["y30"][s : s + W]
            P5[i] = it["p5"][p0 : p0 + P_w]
            P30[i] = it["p30"][s : s + W]
            if need_t1ch:
                T1_P30[i] = it["t1ch_p30"][s : s + W]
        X_t = gpu_augment_1ch(torch.from_numpy(X).to(device, dtype=torch.float32, non_blocking=True))
        M5 = torch.ones((B, P_w), device=device, dtype=torch.float32)
        return (
            X_t,
            torch.from_numpy(Y30).to(device, non_blocking=True),
            torch.from_numpy(P5).to(device, dtype=torch.float32, non_blocking=True),
            torch.from_numpy(P30).to(device, dtype=torch.float32, non_blocking=True),
            torch.from_numpy(T1_P30).to(device, dtype=torch.float32, non_blocking=True) if need_t1ch else None,
            M5,
        )

    def eval_model_on_val(model, items):
        model.eval()
        f1s = []
        with torch.no_grad():
            for it in items:
                x = torch.from_numpy(it["x"][0:1].astype(np.float32)).unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
                    _, l30 = model(x)
                probs = F.softmax(l30.float(), dim=1).squeeze(0).T.cpu().numpy()
                ev = eval_preds(probs, it["y30"])
                if ev is not None:
                    f1s.append(ev["macro_f1"])
        return float(np.mean(f1s))

    def kl_soft_loss(student_logits, teacher_probs, mask, temp=2.0):
        log_p_s = F.log_softmax(student_logits.transpose(1, 2) / temp, dim=-1)
        t_logits = torch.log(teacher_probs.clamp(min=1e-6)) / temp
        p_t = F.softmax(t_logits, dim=-1)
        kl = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1) * (temp ** 2)
        return (kl * mask).sum() / mask.sum().clamp(min=1.0)

    def hard5s_ce_loss(student_logits_5s, teacher_probs_5s, mask_5s):
        y_hard = teacher_probs_5s.argmax(dim=-1).long().masked_fill(mask_5s < 0.5, -1)
        return F.cross_entropy(student_logits_5s, y_hard, ignore_index=-1)

    # ==================== STAGE 1: Train 4 Official SomnoNet-Nano Arms ====================
    print("\n[1/3] Stage 1: Training 4 Official SomnoNet-Nano Arms on Full P18 (933 nights) ...", flush=True)
    all_trained = all(os.path.exists(os.path.join(ckpt_dir, f"{k}.pt")) for k in eval_keys)

    if not all_trained:
        t_load = time.time()
        all_ids_needed = list(p18_val_ids) + list(p18_scalefull_ids)
        print(f"  Prefetching {len(all_ids_needed)} nights to {local_p18_cache} (8 threads) ...", flush=True)
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(prefetch_one, all_ids_needed))
        val_data = [load_npz_item(rid) for rid in p18_val_ids]
        tr_items = [load_npz_item(rid) for rid in p18_scalefull_ids]
        print(f"  Loaded {len(tr_items)} train + {len(val_data)} val nights in {(time.time()-t_load)/60:.1f}m.", flush=True)

        # Compute frozen full-scale SingleChTeacherNet probabilities from T009b checkpoint
        kd1ch_done = (
            os.path.exists(os.path.join(ckpt_dir, "official_somnonet_nano_kd_1ch.pt"))
            and "official_somnonet_nano_kd_1ch" in results["models_meta"]
        )
        if not kd1ch_done:
            t1ch_model = SingleChTeacherNet().to(device).eval()
            t1ch_model.load_state_dict(torch.load(t1ch_ckpt, map_location=device))
            with torch.no_grad():
                for it in tr_items:
                    probs_acc = None
                    for ci in range(it["x"].shape[0]):
                        x = torch.from_numpy(it["x"][ci : ci + 1].astype(np.float32)).unsqueeze(0).to(device)
                        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
                            _, l30 = t1ch_model(x)
                        p = F.softmax(l30.float(), dim=1).squeeze(0).T.cpu().numpy()
                        probs_acc = p if probs_acc is None else (probs_acc + p)
                    it["t1ch_p30"] = (probs_acc / it["x"].shape[0]).astype(np.float16)
            del t1ch_model
            torch.cuda.empty_cache()
            print("  Computed frozen T009b scalefull_teacher_1ch targets.", flush=True)

        for arm in arms_cfg:
            mkey = arm["key"]
            ckpt_path = os.path.join(ckpt_dir, f"{mkey}.pt")
            resume_path = os.path.join(ckpt_dir, f"{mkey}_resume.pt")
            if os.path.exists(ckpt_path) and mkey in results["models_meta"]:
                print(f"  [SKIP] {mkey} already saved on Drive.", flush=True)
                continue
            print(f"\n  --- Training {mkey} (params={n_nano_params:,}, N={len(tr_items)}, ep={epochs_train}, bs={batch_size}, W={window_epochs}) ---", flush=True)
            torch.manual_seed(train_seed)
            torch.cuda.manual_seed_all(train_seed)
            np.random.seed(train_seed)
            random.seed(train_seed)

            raw_model = OfficialSomnoNetNano(num_classes=5, sample=128).to(device)
            train_model = torch.compile(raw_model) if hasattr(torch, "compile") and torch.cuda.is_available() else raw_model
            opt = torch.optim.AdamW(raw_model.parameters(), lr=1.5e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_train, eta_min=1e-5)

            start_ep, best_val_f1, best_ep, prev_sec = 1, -1.0, 0, 0.0
            if os.path.exists(resume_path):
                try:
                    st = torch.load(resume_path, map_location=device)
                    raw_model.load_state_dict(st["model"])
                    opt.load_state_dict(st["opt"])
                    sched.load_state_dict(st["sched"])
                    start_ep = st["ep"] + 1
                    best_val_f1 = st["best_val_f1"]
                    best_ep = st["best_ep"]
                    prev_sec = st.get("elapsed_sec", 0.0)
                    print(f"  [RESUME {mkey}] from ep={st['ep']} (best_val_f1={best_val_f1:.4f} @ep{best_ep})", flush=True)
                except Exception as exc:
                    print(f"  [RESUME {mkey}] ignored corrupt resume ({exc})", flush=True)

            t_tr = time.time() - prev_sec
            for ep in range(start_ep, epochs_train + 1):
                train_model.train()
                windows = build_epoch_windows(tr_items)
                n_full = (len(windows) // batch_size) * batch_size
                loss_sum, n_batches = 0.0, 0
                for i in range(0, n_full, batch_size):
                    win_batch = windows[i : i + batch_size]
                    X, Y30, P5, P30, T1_P30, M5 = make_window_batch_gpu(tr_items, win_batch, need_t1ch=(arm["w_t1ch"] > 0))
                    M30 = (Y30 >= 0).float()
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
                        l5, l30 = train_model(X)
                        loss = F.cross_entropy(l30, Y30, ignore_index=-1) * arm["w_ce"]
                        if arm["w_t1ch"] > 0:
                            loss = loss + arm["w_t1ch"] * kl_soft_loss(l30, T1_P30, M30, temp=2.0)
                        if arm["w_kd30"] > 0:
                            loss = loss + arm["w_kd30"] * kl_soft_loss(l30, P30, M30, temp=2.0)
                        if arm["w_hard5"] > 0:
                            loss = loss + arm["w_hard5"] * hard5s_ce_loss(l5, P5, M5)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                    opt.step()
                    loss_sum += float(loss.detach())
                    n_batches += 1
                sched.step()
                if ep % 3 == 0 or ep == epochs_train:
                    vf1 = eval_model_on_val(raw_model, val_data)
                    if vf1 > best_val_f1:
                        best_val_f1, best_ep = vf1, ep
                        torch.save(raw_model.state_dict(), ckpt_path)
                    torch.save({
                        "model": raw_model.state_dict(),
                        "opt": opt.state_dict(),
                        "sched": sched.state_dict(),
                        "ep": ep,
                        "best_val_f1": best_val_f1,
                        "best_ep": best_ep,
                        "elapsed_sec": round(time.time() - t_tr, 1),
                    }, resume_path)
                    print(f"    [{mkey}] ep={ep:2d}/{epochs_train} | loss={loss_sum/max(1,n_batches):.4f} | val_F1={vf1:.4f} (best={best_val_f1:.4f} @ep{best_ep}) | {(time.time()-t_tr)/60:.1f}m", flush=True)
                else:
                    print(f"    [{mkey}] ep={ep:2d}/{epochs_train} | loss={loss_sum/max(1,n_batches):.4f} | {(time.time()-t_tr)/60:.1f}m", flush=True)

            results["models_meta"][mkey] = {
                "n_train": len(tr_items),
                "n_params": n_nano_params,
                "best_p18_val_f1": best_val_f1,
                "best_epoch": best_ep,
                "train_sec": round(time.time() - t_tr, 1),
            }
            save_results(f"trained_{mkey}")
            del train_model, raw_model, opt, sched
            torch.cuda.empty_cache()

        del tr_items, val_data

    # ==================== STAGE 2: Zero-Shot Eval on HMC (151), CAP (108), UCDDB (25) ====================
    print("\n[2/3] Stage 2: Evaluating all 4 Official SomnoNet-Nano arms on HMC/CAP/UCDDB ...", flush=True)
    loaded_models = {}
    for k in eval_keys:
        m = OfficialSomnoNetNano(num_classes=5, sample=128).to(device).eval()
        m.load_state_dict(torch.load(os.path.join(ckpt_dir, f"{k}.pt"), map_location=device))
        loaded_models[k] = m

    def eval_all_on_1ch(rec_id, prim_ch, sig_raw, sf_orig, y_true, target_dict):
        x_128 = resample_to_128(sig_raw, sf_orig)
        ep_len = 30 * 128
        n_ep_sig = len(x_128) // ep_len
        if n_ep_sig < 10:
            return
        x_proc = preprocess_1ch_eeg(x_128[: n_ep_sig * ep_len])
        xt = torch.from_numpy(x_proc).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            for k, model in loaded_models.items():
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
                    _, l30 = model(xt)
                probs = F.softmax(l30.float(), dim=1).squeeze(0).T.cpu().numpy()
                ev = eval_preds(probs, y_true)
                if ev is not None:
                    target_dict[k].append({"sub": rec_id, "prim_ch": prim_ch, **ev})

    # 2A: HMC (151)
    hmc_bucket = "s3://physionet-open/hmc-sleep-staging/1.1/recordings"
    hmc_map = {"Sleep stage W": 0, "Sleep stage N1": 1, "Sleep stage N2": 2, "Sleep stage N3": 3, "Sleep stage R": 4}
    ls_hmc = subprocess.check_output(["aws", "s3", "ls", "--no-sign-request", f"{hmc_bucket}/"], text=True, timeout=120)
    hmc_ids = sorted({line.strip().split()[-1][:-4] for line in ls_hmc.splitlines() if line.strip().endswith(".edf") and "sleepscoring" not in line})
    done_hmc = {r["sub"] for r in results["hmc_per_subject"][eval_keys[0]]}
    t_h = time.time()
    for idx, rec_id in enumerate(hmc_ids, 1):
        if rec_id in done_hmc:
            continue
        rec_tmp = os.path.join(tmp_dir, f"hmc_{rec_id}")
        os.makedirs(rec_tmp, exist_ok=True)
        try:
            sig_edf = os.path.join(rec_tmp, f"{rec_id}.edf")
            scr_edf = os.path.join(rec_tmp, f"{rec_id}_sleepscoring.edf")
            subprocess.run(["aws", "s3", "cp", "--no-sign-request", "--only-show-errors", f"{hmc_bucket}/{rec_id}.edf", sig_edf], check=True, timeout=300)
            subprocess.run(["aws", "s3", "cp", "--no-sign-request", "--only-show-errors", f"{hmc_bucket}/{rec_id}_sleepscoring.edf", scr_edf], check=True, timeout=120)
            raw_h = mne.io.read_raw_edf(sig_edf, preload=False, verbose=False)
            eeg_h = [c for c in raw_h.ch_names if "EEG" in c.upper()]
            prim_ch = next((c for c in eeg_h if "F4" in c.upper()), None) or next((c for c in eeg_h if "C4" in c.upper()), eeg_h[0])
            raw_h.pick([prim_ch]).load_data(verbose=False)
            ann = mne.read_annotations(scr_edf)
            n_eps = int(raw_h.times[-1] // 30)
            y_h = np.full(n_eps, -1, dtype=np.int8)
            for onset, dur, desc in zip(ann.onset, ann.duration, ann.description):
                if desc in hmc_map:
                    y_h[max(0, int(round(onset / 30.0))) : min(n_eps, int(round((onset + dur) / 30.0)))] = hmc_map[desc]
            eval_all_on_1ch(rec_id, prim_ch, raw_h.get_data()[0].astype(np.float32), float(raw_h.info["sfreq"]), y_h, results["hmc_per_subject"])
        except Exception as exc:
            print(f"  [Err HMC {rec_id}] {exc}", flush=True)
        finally:
            shutil.rmtree(rec_tmp, ignore_errors=True)
        if idx % 30 == 0 or idx == len(hmc_ids):
            print(f"  [HMC {idx}/{len(hmc_ids)}] {(time.time()-t_h)/60:.1f}m", flush=True)
            save_results(f"eval_hmc_{idx}")

    # 2B: CAP (108, exact timestamp alignment)
    cap_bucket = "s3://physionet-open/capslpdb/1.0.0"
    ls_cap = subprocess.check_output(["aws", "s3", "ls", "--no-sign-request", f"{cap_bucket}/"], text=True, timeout=120)
    cap_edfs = sorted([line.strip().split()[-1][:-4] for line in ls_cap.splitlines() if line.strip().endswith(".edf")])
    cap_txts = {line.strip().split()[-1][:-4] for line in ls_cap.splitlines() if line.strip().endswith(".txt")}
    cap_ids = [rid for rid in cap_edfs if rid in cap_txts]

    def parse_hms_sec(tok):
        m = re.search(r"(\d{1,2})[:.](\d{2})[:.](\d{2})", tok)
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) if m else None

    def read_edf_header_starttime(edf_path, meas_date):
        try:
            with open(edf_path, "rb") as f:
                hdr = f.read(184)
            if len(hdr) >= 184:
                sec = parse_hms_sec(hdr[176:184].decode("latin-1", errors="ignore").strip())
                if sec is not None:
                    return sec
        except Exception:
            pass
        if meas_date is not None:
            return meas_date.hour * 3600 + meas_date.minute * 60 + meas_date.second
        return None

    def parse_cap_txt_exact(txt_path, edf_sec, total_sec):
        stage_map = {"W": 0, "S0": 0, "WAKE": 0, "S1": 1, "N1": 1, "S2": 2, "N2": 2, "S3": 3, "S4": 3, "N3": 3, "R": 4, "REM": 4}
        rows = []
        with open(txt_path, "r", encoding="latin-1", errors="ignore") as f:
            for line in f:
                up = line.upper()
                if "SLEEP-" not in up:
                    continue
                m_ev = re.search(r"SLEEP-([A-Z0-9]+)", up)
                if not m_ev or m_ev.group(1).strip() not in stage_map:
                    continue
                m_t = re.search(r"(\d{1,2}[:.]\d{2}[:.]\d{2})", line)
                if not m_t:
                    continue
                t_sec = parse_hms_sec(m_t.group(1))
                if t_sec is not None:
                    rows.append((t_sec, stage_map[m_ev.group(1).strip()]))
        if not rows or edf_sec is None:
            return None, 0
        deltas = []
        for t_sec, st in rows:
            d = (t_sec - edf_sec) % 86400
            if d > 72000:
                d -= 86400
            deltas.append((d, st))
        valid_deltas = [(d, st) for d, st in deltas if 0 <= d < total_sec]
        if len(valid_deltas) >= 0.4 * len(rows) and len(valid_deltas) >= 100:
            first_d = valid_deltas[0][0]
            sub_off = first_d % 30
            n_eps = int((total_sec - sub_off) // 30)
            y_ts = np.full(n_eps, -1, dtype=np.int8)
            for d, st in valid_deltas:
                ep_i = int(round((d - sub_off) / 30.0))
                if 0 <= ep_i < n_eps:
                    y_ts[ep_i] = st
            return y_ts, sub_off
        return None, 0

    def pick_cap_eeg_ch(ch_names):
        prefs = ["F4-A1", "F4-M1", "C4-A1", "C4-M1", "F3-A2", "F3-M2", "C3-A2", "C3-M2", "F4-C4", "C4-P4", "F3-C3", "C3-P3", "FP2-F4", "FP1-F3", "C4A1", "C3A2", "F4A1", "F3A2"]
        upper_map = {c.upper().replace(" ", ""): c for c in ch_names}
        for p in prefs:
            for u, orig in upper_map.items():
                if p in u:
                    return orig
        for c in ch_names:
            u = c.upper()
            if any(k in u for k in ["F4", "C4", "F3", "C3", "EEG"]) and not any(b in u for b in ["EMG", "EOG", "ECG", "EKG"]):
                return c
        return ch_names[0]

    done_cap = {r["sub"] for r in results["cap_per_subject"][eval_keys[0]]}
    t_c = time.time()
    for idx, rec_id in enumerate(cap_ids, 1):
        if rec_id in done_cap:
            continue
        rec_tmp = os.path.join(tmp_dir, f"cap_{rec_id}")
        os.makedirs(rec_tmp, exist_ok=True)
        try:
            edf_p = os.path.join(rec_tmp, f"{rec_id}.edf")
            txt_p = os.path.join(rec_tmp, f"{rec_id}.txt")
            subprocess.run(["aws", "s3", "cp", "--no-sign-request", "--only-show-errors", f"{cap_bucket}/{rec_id}.edf", edf_p], check=True, timeout=300)
            subprocess.run(["aws", "s3", "cp", "--no-sign-request", "--only-show-errors", f"{cap_bucket}/{rec_id}.txt", txt_p], check=True, timeout=120)
            raw_c = mne.io.read_raw_edf(edf_p, preload=False, verbose=False)
            prim_ch = pick_cap_eeg_ch(raw_c.ch_names)
            raw_c.pick([prim_ch]).load_data(verbose=False)
            sf_orig = float(raw_c.info["sfreq"])
            sig_raw = raw_c.get_data()[0].astype(np.float32)
            edf_sec = read_edf_header_starttime(edf_p, raw_c.info.get("meas_date"))
            y_c, sub_off = parse_cap_txt_exact(txt_p, edf_sec, len(sig_raw) / sf_orig)
            if y_c is None or int((y_c >= 0).sum()) < 100:
                continue
            eval_all_on_1ch(rec_id, prim_ch, sig_raw[int(round(sub_off * sf_orig)):], sf_orig, y_c, results["cap_per_subject"])
        except Exception as exc:
            print(f"  [Err CAP {rec_id}] {exc}", flush=True)
        finally:
            shutil.rmtree(rec_tmp, ignore_errors=True)
        if idx % 30 == 0 or idx == len(cap_ids):
            print(f"  [CAP {idx}/{len(cap_ids)}] {(time.time()-t_c)/60:.1f}m", flush=True)
            save_results(f"eval_cap_{idx}")

    # 2C: UCDDB (25)
    ucd_bucket = "s3://physionet-open/ucddb/1.0.0"
    ls_ucd = subprocess.check_output(["aws", "s3", "ls", "--no-sign-request", f"{ucd_bucket}/"], text=True, timeout=120)
    ucd_recs = sorted([line.strip().split()[-1][:-4] for line in ls_ucd.splitlines() if line.strip().endswith(".rec")])
    ucd_stages = {line.strip().split()[-1].replace("_stage.txt", "") for line in ls_ucd.splitlines() if line.strip().endswith("_stage.txt")}
    ucd_ids = [rid for rid in ucd_recs if rid in ucd_stages]
    ucd_map = {0: 0, 1: 4, 2: 1, 3: 2, 4: 3, 5: 3, 6: -1, 7: -1}
    done_ucd = {r["sub"] for r in results["ucddb_per_subject"][eval_keys[0]]}
    for idx, rec_id in enumerate(ucd_ids, 1):
        if rec_id in done_ucd:
            continue
        rec_tmp = os.path.join(tmp_dir, f"ucd_{rec_id}")
        os.makedirs(rec_tmp, exist_ok=True)
        try:
            edf_p = os.path.join(rec_tmp, f"{rec_id}.edf")
            st_p = os.path.join(rec_tmp, f"{rec_id}_stage.txt")
            subprocess.run(["aws", "s3", "cp", "--no-sign-request", "--only-show-errors", f"{ucd_bucket}/{rec_id}.rec", edf_p], check=True, timeout=300)
            subprocess.run(["aws", "s3", "cp", "--no-sign-request", "--only-show-errors", f"{ucd_bucket}/{rec_id}_stage.txt", st_p], check=True, timeout=120)
            raw_u = mne.io.read_raw_edf(edf_p, preload=False, verbose=False)
            prim_ch = next((c for c in raw_u.ch_names if "C4" in c.upper()), None) or next((c for c in raw_u.ch_names if "C3" in c.upper()), raw_u.ch_names[0])
            raw_u.pick([prim_ch]).load_data(verbose=False)
            y_list = [ucd_map.get(int(line.strip()), -1) for line in open(st_p, "r", encoding="latin-1", errors="ignore") if line.strip().isdigit()]
            y_u = np.array(y_list, dtype=np.int8)
            if len(y_u) >= 100 and int((y_u >= 0).sum()) >= 100:
                eval_all_on_1ch(rec_id, prim_ch, raw_u.get_data()[0].astype(np.float32), float(raw_u.info["sfreq"]), y_u, results["ucddb_per_subject"])
        except Exception as exc:
            print(f"  [Err UCDDB {rec_id}] {exc}", flush=True)
        finally:
            shutil.rmtree(rec_tmp, ignore_errors=True)
    save_results("eval_ucddb_done")

    # ==================== STAGE 3: Summary ====================
    print("\n[3/3] === T009c OFFICIAL SOMNONET-NANO SUMMARY (commit 6b01cac) ===", flush=True)
    for cname, tdict in [("hmc", results["hmc_per_subject"]), ("cap", results["cap_per_subject"]), ("ucddb", results["ucddb_per_subject"])]:
        results["summary"][cname] = {}
        print(f"\n--- {cname.upper()} ---", flush=True)
        for k in eval_keys:
            s = summarize_rows(tdict[k])
            results["summary"][cname][k] = s
            if s:
                print(f"  {k:34s} | N={s['n_nights']:3d} | SubF1={s['sub_macro_f1_mean']:.4f} | Kap={s['sub_kappa_mean']:.4f} | PoolF1={s['pool_macro_f1']:.4f}", flush=True)

    save_results("completed")
    print(f"\nDone! T009c completed in {(time.time()-t0_all)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
