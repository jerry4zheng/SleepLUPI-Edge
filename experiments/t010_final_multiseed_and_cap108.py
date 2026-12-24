#!/usr/bin/env python3
"""
T010 (Final Confirmatory Multi-Seed & CAP-108/108 Recovery):
  1. Stage 1 (~3 min): Recover the 4 ultra-long (>14h) CAP recordings (ins5, rbd4, rbd6, rbd15)
     for all 4 existing seed=42 SomnoNet-Nano (reinitialized) checkpoints (t009c_ckpts/) using overlapping
     chunked inference (max_ep=1000, overlap=60 epochs = 30 min context margin) so the
     SomnoNet-Nano architecture achieves 108/108 CAP parity with zero dropped clinical subjects.
  2. Stage 2 (~1.5-2 h): Train TinySleepEdgeNet (61.8K) at N=933 on 2 new seeds (123, 2026) x
     3 core arms (scratch, kd_1ch, hard5s) using verbatim T009b hyperparameters + frozen
     scalefull_teacher_1ch.pt from cache, with full zero-shot eval on HMC (151), CAP (108), UCDDB (25).
  3. Stage 3 (~5-6 h): Train SomnoNet-Nano architecture (49.2K, commit 6b01cac, reinitialized) at N=933 on 2 new seeds
     (123, 2026) x 3 core arms (scratch, kd_1ch, hard5s) using verbatim T009c hyperparameters +
     frozen scalefull_teacher_1ch.pt from cache, with full zero-shot eval on HMC (151), CAP (108/108),
     and UCDDB (25).

Fully resumable per-arm, per-3-epoch (SomnoNet-Nano), and per-subject via persistent cache.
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
    run_mode = os.environ.get("RUN_MODE", "all")  # "stage1_2" | "stage3" | "all"

    drive_root = os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive")
    cache_root = os.path.join(drive_root, "sleep_t009_cache")
    p18_cache = os.path.join(cache_root, "p18_npz")
    manifest_path = os.path.join(cache_root, "split_manifest.json")
    t1ch_ckpt = os.path.join(cache_root, "t009b_ckpts", "scalefull_teacher_1ch.pt")
    t009c_ckpt_dir = os.path.join(cache_root, "t009c_ckpts")

    for req_p, msg in [
        (p18_cache, "P18 cache dir"),
        (manifest_path, "split_manifest.json"),
        (t1ch_ckpt, "T009b scalefull_teacher_1ch.pt"),
        (t009c_ckpt_dir, "T009c seed42 SomnoNet-Nano ckpts"),
    ]:
        if not os.path.exists(req_p):
            raise RuntimeError(f"Missing required Drive asset ({msg}): {req_p}")

    ensure_packages()

    import mne
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from scipy.signal import butter, resample_poly, sosfiltfilt
    from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Env: gpu={gpu_name} | torch={torch.__version__} | RUN_MODE={run_mode}", flush=True)

    manifest = json.load(open(manifest_path))
    p18_val_ids = manifest["p18_val_locked"]
    p18_scalefull_ids = manifest["p18_scalefull_train"]
    assert set(p18_val_ids).isdisjoint(set(p18_scalefull_ids)), "LEAKAGE: val intersects train!"

    ckpt_dir = os.path.join(cache_root, "t010_ckpts")
    tmp_dir = "/content/t010_tmp"
    out_path = "/content/t010_results.json"
    drive_out_path = os.path.join(cache_root, "t010_results.json")
    for d in [ckpt_dir, tmp_dir]:
        os.makedirs(d, exist_ok=True)

    # ==================== Model Definitions (Verbatim T009b & T009c) ====================
    class DSConvBlock(nn.Module):
        def __init__(self, in_c, out_c, k, s=2):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(in_c, in_c, kernel_size=k, stride=s, padding=k // 2, groups=in_c, bias=False),
                nn.BatchNorm1d(in_c),
                nn.GELU(),
                nn.Conv1d(in_c, out_c, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_c),
                nn.GELU(),
            )

        def forward(self, x):
            return self.net(x)

    class TinySleepEdgeNet(nn.Module):
        def __init__(self, d_model=48, gru_hidden=40, n_classes=5):
            super().__init__()
            self.fine = nn.Sequential(
                nn.Conv1d(1, 16, kernel_size=15, stride=4, padding=7, bias=False),
                nn.BatchNorm1d(16),
                nn.GELU(),
                DSConvBlock(16, 24, k=9, s=4),
                DSConvBlock(24, 24, k=7, s=2),
                nn.AdaptiveAvgPool1d(1),
            )
            self.coarse = nn.Sequential(
                nn.Conv1d(1, 16, kernel_size=65, stride=8, padding=32, bias=False),
                nn.BatchNorm1d(16),
                nn.GELU(),
                DSConvBlock(16, 24, k=15, s=4),
                DSConvBlock(24, 24, k=7, s=2),
                nn.AdaptiveAvgPool1d(1),
            )
            self.patch_proj = nn.Sequential(
                nn.Linear(48, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(0.15),
            )
            self.seq = nn.GRU(
                input_size=d_model, hidden_size=gru_hidden, num_layers=2,
                batch_first=True, bidirectional=True, dropout=0.15,
            )
            self.head_5s = nn.Sequential(
                nn.Linear(gru_hidden * 2, d_model),
                nn.GELU(),
                nn.Dropout(0.1),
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
                input_size=d_model, hidden_size=gru_hidden, num_layers=2,
                batch_first=True, bidirectional=True, dropout=0.2,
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
            self.rnn0 = nn.GRU(32, 32, num_layers=1, bidirectional=True, batch_first=True)
            self.fc1 = nn.Linear(64, num_classes)

        def forward(self, x):
            B, _, T = x.shape
            ep_len = 30 * self.sample
            n_ep = T // ep_len
            x_ep = x[:, :, : n_ep * ep_len].reshape(B * n_ep, 1, 1, ep_len)
            segs = self.unfold(x_ep).transpose(1, 2)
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
            h_seq, _ = self.rnn0(h)
            h_ep_seg = h_seq.reshape(B * n_ep, n_seg, 64).transpose(1, 2)
            h_30s = h_ep_seg.mean(dim=-1).reshape(B, n_ep, 64)
            logits_30s = self.fc1(h_30s).transpose(1, 2)
            h_5s = F.adaptive_avg_pool1d(h_ep_seg, 6).transpose(1, 2).reshape(B, n_ep * 6, 64)
            logits_5s = self.fc1(h_5s).transpose(1, 2)
            return logits_5s, logits_30s

    def infer_model_probs(model, xt, is_nano=False, max_ep_chunk=1000, overlap_ep=60):
        """
        Continuous full-night inference for all standard recordings (<=1000 epochs = 8.3h for Nano;
        always full-night for TinyNet). For ultra-long (>1000 ep) recordings on SomnoNet-Nano,
        uses overlapping chunked inference with 60-epoch (30 min) bidirectional context margin
        so sequence length stays strictly <= 39,000 inside fast cuDNN RNN kernels.
        """
        ep_len = 30 * 128
        n_ep = xt.shape[-1] // ep_len
        with torch.no_grad():
            if (not is_nano) or n_ep <= max_ep_chunk:
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
                    _, l30 = model(xt[:, :, : n_ep * ep_len])
                return F.softmax(l30.float(), dim=1).squeeze(0).T.cpu().numpy()

            probs_out = np.zeros((n_ep, 5), dtype=np.float32)
            stride = max_ep_chunk - 2 * overlap_ep
            start = 0
            while start < n_ep:
                end = min(n_ep, start + max_ep_chunk)
                if end - start < max_ep_chunk and start > 0:
                    start = max(0, n_ep - max_ep_chunk)
                    end = n_ep
                chunk = xt[:, :, start * ep_len : end * ep_len]
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
                    _, l30 = model(chunk)
                p_chunk = F.softmax(l30.float(), dim=1).squeeze(0).T.cpu().numpy()
                keep_lo = 0 if start == 0 else overlap_ep
                keep_hi = (end - start) if end == n_ep else (end - start - overlap_ep)
                probs_out[start + keep_lo : start + keep_hi] = p_chunk[keep_lo:keep_hi]
                if end == n_ep:
                    break
                start += stride
            return probs_out

    # ==================== Config & Resumable Results State ====================
    core_arms = [
        {"suffix": "scratch", "w_ce": 1.0, "w_t1ch": 0.0, "w_hard5": 0.0},
        {"suffix": "kd_1ch",  "w_ce": 1.0, "w_t1ch": 1.0, "w_hard5": 0.0},
        {"suffix": "hard5s",  "w_ce": 1.0, "w_t1ch": 0.0, "w_hard5": 1.0},
    ]
    new_seeds = [123, 2026]
    tiny_keys = [f"s{sd}_scalefull_tiny_{a['suffix']}" for sd in new_seeds for a in core_arms]
    nano_keys = [f"s{sd}_official_somnonet_nano_{a['suffix']}" for sd in new_seeds for a in core_arms]
    nano_s42_keys = [
        "official_somnonet_nano_scratch",
        "official_somnonet_nano_kd_1ch",
        "official_somnonet_nano_kd30s",
        "official_somnonet_nano_hard5s",
    ]
    cap4_ids = ["ins5", "rbd4", "rbd6", "rbd15"]

    results = {
        "config": {
            "version": "t010_v1_final_multiseed_and_cap108",
            "gpu": gpu_name,
            "seeds": new_seeds,
            "arms": ["scratch", "kd_1ch", "hard5s"],
            "n_train": len(p18_scalefull_ids),
            "n_val_locked": len(p18_val_ids),
            "chunk_policy": "nano_n_ep>1000_chunk1000_overlap60",
        },
        "stage": "init",
        "models_meta": {},
        "somnonet_s42_cap4_recovery": {k: [] for k in nano_s42_keys},
        "hmc_per_subject": {k: [] for k in tiny_keys + nano_keys},
        "cap_per_subject": {k: [] for k in tiny_keys + nano_keys},
        "ucddb_per_subject": {k: [] for k in tiny_keys + nano_keys},
    }

    for cand in [out_path, drive_out_path]:
        if os.path.exists(cand):
            try:
                prev = json.load(open(cand))
                if prev.get("models_meta"):
                    results["models_meta"].update(prev["models_meta"])
                for sec in ["somnonet_s42_cap4_recovery", "hmc_per_subject", "cap_per_subject", "ucddb_per_subject"]:
                    if prev.get(sec):
                        for mk, rows in prev[sec].items():
                            if mk in results[sec] and rows:
                                results[sec][mk] = rows
                print(
                    f"  [RESUME {cand}] trained={len(results['models_meta'])} | "
                    f"cap4={len(results['somnonet_s42_cap4_recovery'][nano_s42_keys[0]])}/4",
                    flush=True,
                )
                break
            except Exception as exc:
                print(f"  [RESUME] ignored {cand}: {exc}", flush=True)

    def save_results(stage_tag):
        results["stage"] = stage_tag
        results["elapsed_sec"] = round(time.time() - t0_all, 1)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        shutil.copy2(out_path, drive_out_path)

    # ==================== Signal & Metric Helpers ====================
    def bp_chan(x, fs, low, high):
        nyq = 0.5 * fs
        hi = min(high, nyq - 1.0)
        sos = butter(4, [low / nyq, hi / nyq], btype="bandpass", output="sos")
        return sosfiltfilt(sos, x.astype(np.float64)).astype(np.float32)

    def resample_to_128(x, fs_orig):
        fs_r = int(round(fs_orig))
        if fs_r == 128:
            return x.astype(np.float32)
        g = math.gcd(128, fs_r)
        return resample_poly(x.astype(np.float32), up=128 // g, down=fs_r // g).astype(np.float32)

    def preprocess_1ch_eeg(x_128):
        y = bp_chan(x_128, 128.0, 0.3, 35.0)
        y = (y - float(np.mean(y))) / (float(np.std(y)) + 1e-6)
        return np.clip(y, -10.0, 10.0).astype(np.float32)

    def compute_ece(probs, y_true, n_bins=15):
        confs = probs.max(axis=1)
        preds = probs.argmax(axis=1)
        accs = (preds == y_true).astype(np.float32)
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (confs > lo) & (confs <= hi) if lo > 0 else (confs >= lo) & (confs <= hi)
            if m.any():
                ece += float(m.mean()) * abs(float(accs[m].mean()) - float(confs[m].mean()))
        return float(ece)

    def eval_preds(probs, y_true):
        n = min(len(probs), len(y_true))
        probs, y_true = probs[:n], y_true[:n]
        valid = (y_true >= 0) & (y_true < 5)
        if int(valid.sum()) < 20:
            return None
        p_v, y_v = probs[valid], y_true[valid]
        pred = p_v.argmax(axis=1)
        cm = confusion_matrix(y_v, pred, labels=[0, 1, 2, 3, 4])
        per_f1 = f1_score(y_v, pred, labels=[0, 1, 2, 3, 4], average=None, zero_division=0)
        return {
            "n_epochs": int(valid.sum()),
            "acc": float(accuracy_score(y_v, pred)),
            "macro_f1": float(per_f1.mean()),
            "kappa": float(cohen_kappa_score(y_v, pred)),
            "ece": compute_ece(p_v, y_v),
            "cm": cm.tolist(),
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

    def kl_soft_loss(student_logits, teacher_probs, mask, temp=2.0):
        log_p_s = F.log_softmax(student_logits.transpose(1, 2) / temp, dim=-1)
        t_logits = torch.log(teacher_probs.clamp(min=1e-6)) / temp
        p_t = F.softmax(t_logits, dim=-1)
        kl = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1) * (temp ** 2)
        return (kl * mask).sum() / mask.sum().clamp(min=1.0)

    def hard5s_ce_loss(student_logits_5s, teacher_probs_5s, mask_5s):
        y_hard = teacher_probs_5s.argmax(dim=-1).long().masked_fill(mask_5s < 0.5, -1)
        return F.cross_entropy(student_logits_5s, y_hard, ignore_index=-1)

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

    # ==================== STAGE 1: Recover 4 Missing >14h CAP Nights for SomnoNet-Nano seed=42 ====================
    done_cap4 = {r["sub"] for r in results["somnonet_s42_cap4_recovery"][nano_s42_keys[0]]}
    if len(done_cap4) < len(cap4_ids):
        print("\n[1/4] Stage 1: Recovering 4 ultra-long CAP nights (ins5, rbd4, rbd6, rbd15) for T009c seed=42 SomnoNet-Nano ...", flush=True)
        s42_models = {}
        for k in nano_s42_keys:
            m = OfficialSomnoNetNano(num_classes=5, sample=128).to(device).eval()
            m.load_state_dict(torch.load(os.path.join(t009c_ckpt_dir, f"{k}.pt"), map_location=device))
            s42_models[k] = m
        cap_bucket = "s3://physionet-open/capslpdb/1.0.0"
        for rec_id in cap4_ids:
            if rec_id in done_cap4:
                continue
            rec_tmp = os.path.join(tmp_dir, f"cap4_{rec_id}")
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
                x_128 = resample_to_128(sig_raw[int(round(sub_off * sf_orig)):], sf_orig)
                ep_len = 30 * 128
                n_ep_sig = len(x_128) // ep_len
                x_proc = preprocess_1ch_eeg(x_128[: n_ep_sig * ep_len])
                xt = torch.from_numpy(x_proc).unsqueeze(0).unsqueeze(0).to(device)
                for k, model in s42_models.items():
                    probs = infer_model_probs(model, xt, is_nano=True)
                    ev = eval_preds(probs, y_c)
                    if ev is not None:
                        results["somnonet_s42_cap4_recovery"][k].append({"sub": rec_id, "prim_ch": prim_ch, **ev})
                print(f"  [CAP4 OK] {rec_id} (n_ep={n_ep_sig}, hard5s_f1={results['somnonet_s42_cap4_recovery']['official_somnonet_nano_hard5s'][-1]['macro_f1']:.4f})", flush=True)
            finally:
                shutil.rmtree(rec_tmp, ignore_errors=True)
        del s42_models
        torch.cuda.empty_cache()
        save_results("stage1_cap4_done")
    else:
        print("\n[1/4] Stage 1: CAP4 recovery already completed.", flush=True)

    # ==================== Shared P18 Local Prefetch + Teacher Probs ====================
    need_tiny_train = run_mode in ("all", "stage1_2") and any(
        (not os.path.exists(os.path.join(ckpt_dir, f"{k}.pt")) or k not in results["models_meta"])
        for k in tiny_keys
    )
    need_nano_train = run_mode in ("all", "stage3") and any(
        (not os.path.exists(os.path.join(ckpt_dir, f"{k}.pt")) or k not in results["models_meta"])
        for k in nano_keys
    )

    tr_items, val_data = None, None
    if need_tiny_train or need_nano_train:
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
            d = np.load(prefetch_one(rid))
            return {"id": rid, "x": d["x_eeg"], "p5": d["p5"], "p30": d["p30"], "y30": d["y30"], "t1ch_p30": None}

        t_ld = time.time()
        all_ids = list(p18_val_ids) + list(p18_scalefull_ids)
        print(f"\nPrefetching {len(all_ids)} P18 nights to local SSD (8 threads) ...", flush=True)
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(prefetch_one, all_ids))
        val_data = [load_npz_item(rid) for rid in p18_val_ids]
        tr_items = [load_npz_item(rid) for rid in p18_scalefull_ids]
        print(f"Loaded {len(tr_items)} train + {len(val_data)} val nights in {(time.time()-t_ld)/60:.1f}m.", flush=True)

        # Compute frozen T009b scalefull_teacher_1ch targets once for all kd_1ch runs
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
        print("Computed frozen scalefull_teacher_1ch targets.", flush=True)

    def eval_model_on_val(model, items, is_nano=False):
        model.eval()
        f1s = []
        with torch.no_grad():
            for it in items:
                x = torch.from_numpy(it["x"][0:1].astype(np.float32)).unsqueeze(0).to(device)
                probs = infer_model_probs(model, x, is_nano=is_nano)
                ev = eval_preds(probs, it["y30"])
                if ev is not None:
                    f1s.append(ev["macro_f1"])
        return float(np.mean(f1s))

    # ==================== STAGE 2: TinySleepEdgeNet N=933 x 2 New Seeds (123, 2026) x 3 Core Arms ====================
    if run_mode in ("all", "stage1_2"):
        print("\n[2/4] Stage 2: Training TinySleepEdgeNet N=933 (seeds 123, 2026 x 3 core arms) ...", flush=True)

        def make_tiny_batch_gpu(batch_items, need_t1ch=False):
            max_ep = max(len(it["y30"]) for it in batch_items)
            max_T = max_ep * 30 * 128
            max_p = max_ep * 6
            B = len(batch_items)
            X = np.zeros((B, 1, max_T), dtype=np.float16)
            Y30 = np.full((B, max_ep), -1, dtype=np.int64)
            P5 = np.zeros((B, max_p, 5), dtype=np.float16)
            T1_P30 = np.zeros((B, max_ep, 5), dtype=np.float16) if need_t1ch else None
            M5 = np.zeros((B, max_p), dtype=np.float32)
            for i, it in enumerate(batch_items):
                ch_i = random.randrange(it["x"].shape[0])
                n_ep = len(it["y30"])
                n_T = min(it["x"].shape[1], n_ep * 30 * 128)
                X[i, 0, :n_T] = it["x"][ch_i, :n_T]
                Y30[i, :n_ep] = it["y30"]
                P5[i, : n_ep * 6] = it["p5"][: n_ep * 6]
                if need_t1ch:
                    T1_P30[i, :n_ep] = it["t1ch_p30"][:n_ep]
                M5[i, : n_ep * 6] = 1.0
            X_t = gpu_augment_1ch(torch.from_numpy(X).to(device, dtype=torch.float32, non_blocking=True))
            return (
                X_t,
                torch.from_numpy(Y30).to(device, non_blocking=True),
                torch.from_numpy(P5).to(device, dtype=torch.float32, non_blocking=True),
                torch.from_numpy(T1_P30).to(device, dtype=torch.float32, non_blocking=True) if need_t1ch else None,
                torch.from_numpy(M5).to(device, non_blocking=True),
            )

        for sd in new_seeds:
            for arm in core_arms:
                mkey = f"s{sd}_scalefull_tiny_{arm['suffix']}"
                ckpt_path = os.path.join(ckpt_dir, f"{mkey}.pt")
                if os.path.exists(ckpt_path) and mkey in results["models_meta"]:
                    print(f"  [SKIP] {mkey} already trained.", flush=True)
                    continue
                print(f"\n  --- Training {mkey} (seed={sd}, ep=40, bs=16) ---", flush=True)
                torch.manual_seed(sd)
                torch.cuda.manual_seed_all(sd)
                np.random.seed(sd)
                random.seed(sd)

                model = TinySleepEdgeNet().to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40, eta_min=1e-5)
                best_val_f1, best_ep = -1.0, 0
                t_tr = time.time()
                for ep in range(1, 41):
                    model.train()
                    order = list(range(len(tr_items)))
                    random.shuffle(order)
                    for i in range(0, len(order), 16):
                        batch_items = [tr_items[j] for j in order[i : i + 16]]
                        X, Y30, P5, T1_P30, M5 = make_tiny_batch_gpu(batch_items, need_t1ch=(arm["w_t1ch"] > 0))
                        M30 = (Y30 >= 0).float()
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
                            l5, l30 = model(X)
                            loss = F.cross_entropy(l30, Y30, ignore_index=-1) * arm["w_ce"]
                            if arm["w_t1ch"] > 0:
                                loss = loss + arm["w_t1ch"] * kl_soft_loss(l30, T1_P30, M30, temp=2.0)
                            if arm["w_hard5"] > 0:
                                loss = loss + arm["w_hard5"] * hard5s_ce_loss(l5, P5, M5)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                    sched.step()
                    if ep % 10 == 0 or ep == 40:
                        vf1 = eval_model_on_val(model, val_data, is_nano=False)
                        if vf1 > best_val_f1:
                            best_val_f1, best_ep = vf1, ep
                            torch.save(model.state_dict(), ckpt_path)
                        print(f"    [{mkey}] ep={ep:2d}/40 | val_F1={vf1:.4f} (best={best_val_f1:.4f} @ep{best_ep}) | {(time.time()-t_tr)/60:.1f}m", flush=True)

                results["models_meta"][mkey] = {
                    "arch": "TinySleepEdgeNet",
                    "seed": sd,
                    "n_train": len(tr_items),
                    "n_params": sum(p.numel() for p in model.parameters()),
                    "best_p18_val_f1": best_val_f1,
                    "best_epoch": best_ep,
                    "train_sec": round(time.time() - t_tr, 1),
                }
                save_results(f"trained_{mkey}")
                del model, opt, sched
                torch.cuda.empty_cache()

    # ==================== STAGE 3: Official SomnoNet-Nano N=933 x 2 New Seeds (123, 2026) x 3 Core Arms ====================
    if run_mode in ("all", "stage3"):
        print("\n[3/4] Stage 3: Training Official SomnoNet-Nano N=933 (seeds 123, 2026 x 3 core arms) ...", flush=True)
        window_epochs = 40
        epochs_nano = 15
        bs_nano = 32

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

        def make_nano_window_batch_gpu(items, win_batch, need_t1ch=False):
            W = window_epochs
            T_w = W * 30 * 128
            P_w = W * 6
            B = len(win_batch)
            X = np.empty((B, 1, T_w), dtype=np.float16)
            Y30 = np.empty((B, W), dtype=np.int64)
            P5 = np.empty((B, P_w, 5), dtype=np.float16)
            T1_P30 = np.empty((B, W, 5), dtype=np.float16) if need_t1ch else None
            for i, (idx_n, s) in enumerate(win_batch):
                it = items[idx_n]
                ch_i = random.randrange(it["x"].shape[0])
                t0 = s * 30 * 128
                p0 = s * 6
                X[i, 0] = it["x"][ch_i, t0 : t0 + T_w]
                Y30[i] = it["y30"][s : s + W]
                P5[i] = it["p5"][p0 : p0 + P_w]
                if need_t1ch:
                    T1_P30[i] = it["t1ch_p30"][s : s + W]
            X_t = gpu_augment_1ch(torch.from_numpy(X).to(device, dtype=torch.float32, non_blocking=True))
            M5 = torch.ones((B, P_w), device=device, dtype=torch.float32)
            return (
                X_t,
                torch.from_numpy(Y30).to(device, non_blocking=True),
                torch.from_numpy(P5).to(device, dtype=torch.float32, non_blocking=True),
                torch.from_numpy(T1_P30).to(device, dtype=torch.float32, non_blocking=True) if need_t1ch else None,
                M5,
            )

        for sd in new_seeds:
            for arm in core_arms:
                mkey = f"s{sd}_official_somnonet_nano_{arm['suffix']}"
                ckpt_path = os.path.join(ckpt_dir, f"{mkey}.pt")
                resume_path = os.path.join(ckpt_dir, f"{mkey}_resume.pt")
                if os.path.exists(ckpt_path) and mkey in results["models_meta"]:
                    print(f"  [SKIP] {mkey} already trained.", flush=True)
                    continue
                print(f"\n  --- Training {mkey} (seed={sd}, ep={epochs_nano}, bs={bs_nano}, W={window_epochs}) ---", flush=True)
                torch.manual_seed(sd)
                torch.cuda.manual_seed_all(sd)
                np.random.seed(sd)
                random.seed(sd)

                raw_model = OfficialSomnoNetNano(num_classes=5, sample=128).to(device)
                train_model = torch.compile(raw_model) if hasattr(torch, "compile") and torch.cuda.is_available() else raw_model
                opt = torch.optim.AdamW(raw_model.parameters(), lr=1.5e-3, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_nano, eta_min=1e-5)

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
                        print(f"  [RESUME {mkey}] ep={st['ep']} (best={best_val_f1:.4f})", flush=True)
                    except Exception as exc:
                        print(f"  [RESUME {mkey}] ignored: {exc}", flush=True)

                t_tr = time.time() - prev_sec
                for ep in range(start_ep, epochs_nano + 1):
                    train_model.train()
                    windows = build_epoch_windows(tr_items)
                    n_full = (len(windows) // bs_nano) * bs_nano
                    loss_sum, n_batches = 0.0, 0
                    for i in range(0, n_full, bs_nano):
                        win_batch = windows[i : i + bs_nano]
                        X, Y30, P5, T1_P30, M5 = make_nano_window_batch_gpu(tr_items, win_batch, need_t1ch=(arm["w_t1ch"] > 0))
                        M30 = (Y30 >= 0).float()
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
                            l5, l30 = train_model(X)
                            loss = F.cross_entropy(l30, Y30, ignore_index=-1) * arm["w_ce"]
                            if arm["w_t1ch"] > 0:
                                loss = loss + arm["w_t1ch"] * kl_soft_loss(l30, T1_P30, M30, temp=2.0)
                            if arm["w_hard5"] > 0:
                                loss = loss + arm["w_hard5"] * hard5s_ce_loss(l5, P5, M5)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                        opt.step()
                        loss_sum += float(loss.detach())
                        n_batches += 1
                    sched.step()
                    if ep % 3 == 0 or ep == epochs_nano:
                        vf1 = eval_model_on_val(raw_model, val_data, is_nano=True)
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
                        print(f"    [{mkey}] ep={ep:2d}/{epochs_nano} | loss={loss_sum/max(1,n_batches):.4f} | val_F1={vf1:.4f} (best={best_val_f1:.4f} @ep{best_ep}) | {(time.time()-t_tr)/60:.1f}m", flush=True)
                    else:
                        print(f"    [{mkey}] ep={ep:2d}/{epochs_nano} | loss={loss_sum/max(1,n_batches):.4f} | {(time.time()-t_tr)/60:.1f}m", flush=True)

                results["models_meta"][mkey] = {
                    "arch": "OfficialSomnoNetNano",
                    "seed": sd,
                    "n_train": len(tr_items),
                    "n_params": sum(p.numel() for p in raw_model.parameters()),
                    "best_p18_val_f1": best_val_f1,
                    "best_epoch": best_ep,
                    "train_sec": round(time.time() - t_tr, 1),
                }
                save_results(f"trained_{mkey}")
                del train_model, raw_model, opt, sched
                torch.cuda.empty_cache()

    if tr_items is not None:
        del tr_items, val_data
        torch.cuda.empty_cache()

    # ==================== STAGE 4: Unified Zero-Shot Evaluation on HMC (151), CAP (108/108), UCDDB (25) ====================
    eval_keys = []
    if run_mode in ("all", "stage1_2"):
        eval_keys.extend([k for k in tiny_keys if os.path.exists(os.path.join(ckpt_dir, f"{k}.pt"))])
    if run_mode in ("all", "stage3"):
        eval_keys.extend([k for k in nano_keys if os.path.exists(os.path.join(ckpt_dir, f"{k}.pt"))])

    print(f"\n[4/4] Stage 4: Evaluating {len(eval_keys)} trained T010 models on HMC (151), CAP (108), UCDDB (25) ...", flush=True)
    loaded_models = {}
    for k in eval_keys:
        is_n = "somnonet_nano" in k
        m = (OfficialSomnoNetNano(num_classes=5, sample=128) if is_n else TinySleepEdgeNet()).to(device).eval()
        m.load_state_dict(torch.load(os.path.join(ckpt_dir, f"{k}.pt"), map_location=device))
        loaded_models[k] = (m, is_n)

    def eval_missing_on_1ch(rec_id, prim_ch, sig_raw, sf_orig, y_true, target_dict, keys_needed):
        x_128 = resample_to_128(sig_raw, sf_orig)
        ep_len = 30 * 128
        n_ep_sig = len(x_128) // ep_len
        if n_ep_sig < 10:
            return
        x_proc = preprocess_1ch_eeg(x_128[: n_ep_sig * ep_len])
        xt = torch.from_numpy(x_proc).unsqueeze(0).unsqueeze(0).to(device)
        for k in keys_needed:
            m, is_n = loaded_models[k]
            probs = infer_model_probs(m, xt, is_nano=is_n)
            ev = eval_preds(probs, y_true)
            if ev is not None:
                target_dict[k].append({"sub": rec_id, "prim_ch": prim_ch, **ev})

    # 4A: HMC (151)
    hmc_bucket = "s3://physionet-open/hmc-sleep-staging/1.1/recordings"
    hmc_map = {"Sleep stage W": 0, "Sleep stage N1": 1, "Sleep stage N2": 2, "Sleep stage N3": 3, "Sleep stage R": 4}
    ls_hmc = subprocess.check_output(["aws", "s3", "ls", "--no-sign-request", f"{hmc_bucket}/"], text=True, timeout=120)
    hmc_ids = sorted({line.strip().split()[-1][:-4] for line in ls_hmc.splitlines() if line.strip().endswith(".edf") and "sleepscoring" not in line})
    done_map_hmc = {k: {r["sub"] for r in results["hmc_per_subject"][k]} for k in eval_keys}
    t_h = time.time()
    for idx, rec_id in enumerate(hmc_ids, 1):
        keys_needed = [k for k in eval_keys if rec_id not in done_map_hmc[k]]
        if not keys_needed:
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
            eval_missing_on_1ch(rec_id, prim_ch, raw_h.get_data()[0].astype(np.float32), float(raw_h.info["sfreq"]), y_h, results["hmc_per_subject"], keys_needed)
        except Exception as exc:
            print(f"  [Err HMC {rec_id}] {exc}", flush=True)
        finally:
            shutil.rmtree(rec_tmp, ignore_errors=True)
        if idx % 30 == 0 or idx == len(hmc_ids):
            print(f"  [HMC {idx}/{len(hmc_ids)}] {(time.time()-t_h)/60:.1f}m", flush=True)
            save_results(f"eval_hmc_{idx}")

    # 4B: CAP (108/108 with chunked fallback >1000 ep)
    cap_bucket = "s3://physionet-open/capslpdb/1.0.0"
    ls_cap = subprocess.check_output(["aws", "s3", "ls", "--no-sign-request", f"{cap_bucket}/"], text=True, timeout=120)
    cap_edfs = sorted([line.strip().split()[-1][:-4] for line in ls_cap.splitlines() if line.strip().endswith(".edf")])
    cap_txts = {line.strip().split()[-1][:-4] for line in ls_cap.splitlines() if line.strip().endswith(".txt")}
    cap_ids = [rid for rid in cap_edfs if rid in cap_txts]
    done_map_cap = {k: {r["sub"] for r in results["cap_per_subject"][k]} for k in eval_keys}
    t_c = time.time()
    for idx, rec_id in enumerate(cap_ids, 1):
        keys_needed = [k for k in eval_keys if rec_id not in done_map_cap[k]]
        if not keys_needed:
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
            eval_missing_on_1ch(rec_id, prim_ch, sig_raw[int(round(sub_off * sf_orig)):], sf_orig, y_c, results["cap_per_subject"], keys_needed)
        except Exception as exc:
            print(f"  [Err CAP {rec_id}] {exc}", flush=True)
        finally:
            shutil.rmtree(rec_tmp, ignore_errors=True)
        if idx % 30 == 0 or idx == len(cap_ids):
            print(f"  [CAP {idx}/{len(cap_ids)}] {(time.time()-t_c)/60:.1f}m", flush=True)
            save_results(f"eval_cap_{idx}")

    # 4C: UCDDB (25)
    ucd_bucket = "s3://physionet-open/ucddb/1.0.0"
    ls_ucd = subprocess.check_output(["aws", "s3", "ls", "--no-sign-request", f"{ucd_bucket}/"], text=True, timeout=120)
    ucd_recs = sorted([line.strip().split()[-1][:-4] for line in ls_ucd.splitlines() if line.strip().endswith(".rec")])
    ucd_stages = {line.strip().split()[-1].replace("_stage.txt", "") for line in ls_ucd.splitlines() if line.strip().endswith("_stage.txt")}
    ucd_ids = [rid for rid in ucd_recs if rid in ucd_stages]
    ucd_map = {0: 0, 1: 4, 2: 1, 3: 2, 4: 3, 5: 3, 6: -1, 7: -1}
    done_map_ucd = {k: {r["sub"] for r in results["ucddb_per_subject"][k]} for k in eval_keys}
    for idx, rec_id in enumerate(ucd_ids, 1):
        keys_needed = [k for k in eval_keys if rec_id not in done_map_ucd[k]]
        if not keys_needed:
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
                eval_missing_on_1ch(rec_id, prim_ch, raw_u.get_data()[0].astype(np.float32), float(raw_u.info["sfreq"]), y_u, results["ucddb_per_subject"], keys_needed)
        except Exception as exc:
            print(f"  [Err UCDDB {rec_id}] {exc}", flush=True)
        finally:
            shutil.rmtree(rec_tmp, ignore_errors=True)

    save_results(f"completed_{run_mode}")
    print(f"\nDone! T010 ({run_mode}) completed in {(time.time()-t0_all)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
