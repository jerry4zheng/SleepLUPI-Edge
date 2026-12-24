#!/usr/bin/env python3
"""
T012 (Non-Foundation Local 12-ch PhysioNet 2018 Teacher Control on Colab T4):
  Fills the remaining (Multimodal=Yes, Foundation=No) cell of the 2x2 causal matrix:
    1. Downloads the exact T004/T008 PhysioNet 2018 split (N=240 train + 60 locked val) from S3
       to extract the 12 full-PSG channels (identical order & clinical bandpass to t009a).
    2. Trains a non-foundation Local12chTeacherNet (~700K params, dual-scale 1D-CNN + 2-layer BiGRU,
       5s & 30s heads) from scratch on T004_TRAIN_240 (40 epochs, bs=8, AdamW).
    3. Generates 5s & 30s teacher targets (p5_local12ch, p30_local12ch) on P18 Train (240) & Val (60).
    4. Trains TinySleepEdgeNet (61.8K) across all 3 seeds (42, 123, 2026) x 2 causal arms
       (local12ch_kd30s, local12ch_hard5s) using verbatim T004/T008 hyperparameters (ep=40, bs=8).
    5. Evaluates all 6 models zero-shot on HMC (151), CAP (108), and UCDDB (25).
"""

import gc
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

T004_TRAIN_240 = ["tr11-0481", "tr03-1119", "tr03-0536", "tr03-0494", "tr13-0220", "tr11-0377", "tr07-0102", "tr12-0685", "tr05-0924", "tr06-0126", "tr05-0459", "tr12-0684", "tr06-0556", "tr11-0590", "tr06-0315", "tr03-0759", "tr04-0374", "tr12-0229", "tr05-0994", "tr10-0752", "tr11-0563", "tr13-0464", "tr06-1010", "tr07-0804", "tr13-0425", "tr09-0246", "tr03-0300", "tr05-0315", "tr12-0519", "tr04-0342", "tr10-0141", "tr05-1604", "tr11-0050", "tr07-0610", "tr06-0825", "tr12-0503", "tr04-0468", "tr06-0785", "tr05-1234", "tr05-1452", "tr05-0226", "tr05-1521", "tr05-0849", "tr03-0434", "tr10-0368", "tr09-0065", "tr14-0268", "tr14-0182", "tr05-1551", "tr04-0933", "tr04-0864", "tr10-0704", "tr04-0471", "tr05-1681", "tr04-0915", "tr08-0030", "tr06-0447", "tr05-1190", "tr03-0816", "tr07-0579", "tr05-1258", "tr03-0167", "tr12-0646", "tr04-0649", "tr11-0786", "tr07-0568", "tr03-0152", "tr03-0029", "tr03-0373", "tr12-0425", "tr07-0918", "tr05-1225", "tr12-0497", "tr11-0125", "tr05-1372", "tr07-0235", "tr06-0302", "tr05-1229", "tr09-0558", "tr06-0696", "tr05-0074", "tr06-0764", "tr05-1371", "tr08-0303", "tr06-0379", "tr07-0179", "tr03-0216", "tr10-0598", "tr06-0117", "tr06-0880", "tr12-0244", "tr03-0304", "tr08-0113", "tr05-0596", "tr04-0551", "tr04-0726", "tr07-0418", "tr09-0070", "tr06-0282", "tr13-0367", "tr12-0364", "tr10-0864", "tr06-0333", "tr11-0503", "tr08-0157", "tr07-0451", "tr05-1572", "tr06-0567", "tr05-0404", "tr12-0439", "tr03-0257", "tr12-0169", "tr11-0659", "tr06-0397", "tr04-0587", "tr11-0537", "tr12-0120", "tr06-0570", "tr04-0120", "tr11-0577", "tr09-0331", "tr13-0069", "tr09-0328", "tr13-0170", "tr12-0426", "tr13-0621", "tr07-0162", "tr12-0682", "tr10-0635", "tr12-0106", "tr05-1247", "tr05-1624", "tr04-0613", "tr13-0576", "tr03-0674", "tr07-0625", "tr05-1197", "tr05-1233", "tr13-0084", "tr07-0874", "tr05-0860", "tr05-0880", "tr08-0140", "tr13-0379", "tr05-0655", "tr04-0117", "tr07-0848", "tr05-0011", "tr06-0390", "tr04-0536", "tr08-0105", "tr05-1404", "tr05-0627", "tr07-0601", "tr10-0731", "tr12-0339", "tr07-0564", "tr04-0209", "tr09-0527", "tr11-0792", "tr07-0359", "tr09-0453", "tr12-0135", "tr11-0640", "tr10-0169", "tr03-0904", "tr07-0027", "tr04-0658", "tr07-0761", "tr04-1096", "tr05-0471", "tr11-0025", "tr09-0334", "tr03-1333", "tr06-0876", "tr07-0691", "tr05-0613", "tr06-0538", "tr03-1387", "tr03-0876", "tr07-0416", "tr05-0932", "tr14-0016", "tr14-0167", "tr12-0509", "tr07-0586", "tr04-0393", "tr03-0251", "tr06-0014", "tr07-0262", "tr07-0703", "tr06-0107", "tr11-0612", "tr03-0473", "tr06-0677", "tr06-0827", "tr09-0575", "tr04-0332", "tr04-0075", "tr11-0350", "tr13-0549", "tr04-0079", "tr13-0685", "tr03-0780", "tr05-0686", "tr10-0251", "tr05-1453", "tr12-0121", "tr04-1023", "tr04-0710", "tr10-0626", "tr13-0686", "tr07-0401", "tr07-0770", "tr05-1118", "tr06-0750", "tr03-1181", "tr06-0544", "tr04-0030", "tr03-0267", "tr11-0072", "tr03-1185", "tr05-1457", "tr03-0592", "tr05-0744", "tr07-0509", "tr03-0079", "tr06-0041", "tr08-0159", "tr06-0202", "tr10-0350", "tr04-0579", "tr05-0531", "tr05-0253", "tr11-0074", "tr03-0166", "tr07-0105", "tr12-0414", "tr05-1720", "tr07-0895"]
T004_VAL_60 = ["tr03-1397", "tr04-0569", "tr03-0078", "tr05-0738", "tr03-0184", "tr04-0746", "tr03-0645", "tr05-1653", "tr05-0574", "tr05-0900", "tr04-0570", "tr13-0093", "tr06-0404", "tr12-0185", "tr06-0709", "tr11-0573", "tr09-0600", "tr04-0939", "tr11-0436", "tr06-0122", "tr08-0314", "tr06-0576", "tr05-1163", "tr12-0115", "tr04-0966", "tr11-0354", "tr10-0059", "tr07-0212", "tr14-0206", "tr04-0653", "tr03-0135", "tr07-0100", "tr04-1013", "tr03-0802", "tr05-1687", "tr04-0287", "tr05-0449", "tr11-0471", "tr07-0752", "tr06-0363", "tr05-1716", "tr06-0103", "tr04-1105", "tr05-1183", "tr05-0379", "tr06-0332", "tr12-0559", "tr07-0178", "tr08-0139", "tr04-0402", "tr09-0086", "tr07-0796", "tr06-0883", "tr03-0100", "tr04-0631", "tr06-0850", "tr07-0153", "tr03-0289", "tr13-0187", "tr08-0347"]


def ensure_packages():
    pkgs = ["wfdb", "h5py", "mne", "scikit-learn", "scipy", "awscli"]
    print("[0/5] Installing/verifying dependencies ...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def main():
    t0_all = time.time()
    drive_root = os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive")
    work_root = os.environ.get("WORK_DIR", "/content")
    cache_root = os.path.join(drive_root, "sleep_t009_cache") if os.path.exists(drive_root) else os.path.join(work_root, "t012_cache")
    p18_cache = os.path.join(cache_root, "p18_npz")
    has_p18_cache = os.path.exists(p18_cache)
    print(f"Cache root: {cache_root} (has_p18_cache={has_p18_cache})", flush=True)

    ensure_packages()

    import h5py
    import mne
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import wfdb
    from scipy.signal import butter, resample_poly, sosfiltfilt
    from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cc_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
    use_amp = torch.cuda.is_available() and (cc_major >= 7)
    amp_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Env: gpu={gpu_name} | torch={torch.__version__} | use_amp={use_amp} ({amp_dtype})", flush=True)

    ckpt_dir = os.path.join(cache_root, "t012_ckpts_618k")
    teacher_ckpt_dir = os.path.join(cache_root, "t012_ckpts")
    local12_cache = os.path.join(cache_root, "t012_local12ch_targets")
    tmp_dir = os.path.join(work_root, "t012_tmp")
    local_p18 = os.path.join(work_root, "t012_p18_npz")
    local_p18_12ch = os.path.join(work_root, "t012_p18_12ch")
    out_path = os.path.join(work_root, "t012_results_618k.json")
    drive_out_path = os.path.join(cache_root, "t012_results_618k.json")
    for d in [ckpt_dir, teacher_ckpt_dir, local12_cache, tmp_dir, local_p18, local_p18_12ch]:
        os.makedirs(d, exist_ok=True)

    # ==================== Models (exact canonical 61,797-param TinySleepEdgeNet) ====================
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
                input_size=d_model,
                hidden_size=gru_hidden,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=0.15,
            )
            self.head_5s = nn.Sequential(
                nn.Linear(gru_hidden * 2, d_model),
                nn.GELU(),
                nn.Dropout(0.10),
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

    assert sum(p.numel() for p in TinySleepEdgeNet().parameters()) == 61797, "TinySleepEdgeNet param count mismatch!"

    class Local12chTeacherNet(nn.Module):
        """
        Non-foundation 12-channel PSG teacher (~700K params, matching SingleChTeacherNet capacity)
        trained solely on PhysioNet 2018 N=240 full 12-ch PSG + 30s ground-truth labels.
        """

        def __init__(self, in_chans=12, d_model=128, gru_hidden=128, n_classes=5):
            super().__init__()
            self.fine = nn.Sequential(
                nn.Conv1d(in_chans, 48, kernel_size=15, stride=4, padding=7, bias=False),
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
                nn.Conv1d(in_chans, 48, kernel_size=65, stride=8, padding=32, bias=False),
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
            self.head = nn.Linear(gru_hidden * 2, n_classes)

        def forward(self, x):
            B, C, T = x.shape
            n_ep = T // (30 * 128)
            n_p = n_ep * 6
            xp = x[:, :, : n_p * 640].contiguous().view(B, C, n_p, 640).permute(0, 2, 1, 3).reshape(B * n_p, C, 640)
            f1 = self.fine(xp).squeeze(-1)
            f2 = self.coarse(xp).squeeze(-1)
            h = self.patch_proj(torch.cat([f1, f2], dim=-1)).view(B, n_p, -1)
            h, _ = self.seq(h)
            z5 = self.head(h).transpose(1, 2)
            z30 = z5.view(B, 5, n_ep, 6).mean(dim=-1)
            return z5, z30

    seeds = [42, 123, 2026]
    arms = [
        {"suffix": "local12ch_kd30s", "mode": "kd30s"},
        {"suffix": "local12ch_hard5s", "mode": "hard5s"},
    ]
    model_keys = [f"s{sd}_tiny_{arm['suffix']}" for sd in seeds for arm in arms]

    results = {
        "task": "T012_local_12ch_teacher_ablation",
        "seeds": seeds,
        "arms": [a["suffix"] for a in arms],
        "p18_local12ch_teacher": {"train_240": [], "val_60": [], "params": 0},
        "models_meta": {},
        "hmc_per_subject": {k: [] for k in model_keys},
        "cap_per_subject": {k: [] for k in model_keys},
        "ucddb_per_subject": {k: [] for k in model_keys},
    }
    if os.path.exists(drive_out_path):
        try:
            old = json.load(open(drive_out_path))
            for k in ["p18_local12ch_teacher", "models_meta"]:
                if k in old:
                    results[k] = old[k]
            for c in ["hmc_per_subject", "cap_per_subject", "ucddb_per_subject"]:
                if c in old:
                    for mk in model_keys:
                        if mk in old[c]:
                            results[c][mk] = old[c][mk]
            print("Resumed partial T012 (61.8K) state from cache.", flush=True)
        except Exception as exc:
            print(f"Could not resume T012 state: {exc}", flush=True)

    def save_results(tag=""):
        results["last_tag"] = tag
        results["elapsed_min"] = round((time.time() - t0_all) / 60.0, 2)
        for p in [out_path, drive_out_path]:
            tmp = p + ".tmp"
            with open(tmp, "w") as f:
                json.dump(results, f)
            os.replace(tmp, p)

    # ==================== Signal & Metric Helpers ====================
    def bp_chan(x, fs, low, high):
        nyq = 0.5 * fs
        hi = min(high, nyq - 1.0)
        sos = butter(4, [low / nyq, hi / nyq], btype="bandpass", output="sos")
        return sosfiltfilt(sos, x.astype(np.float64)).astype(np.float32)

    def preprocess_sleepfm(X_128, mods):
        X = X_128.astype(np.float32, copy=True)
        for ci, m in enumerate(mods):
            if m == "BAS":
                X[ci] = bp_chan(X[ci], 128.0, 0.3, 35.0)
            elif m == "EMG":
                X[ci] = bp_chan(X[ci], 128.0, 10.0, 50.0)
            elif m == "RESP":
                X[ci] = bp_chan(X[ci], 128.0, 0.1, 15.0)
            elif m == "EKG":
                X[ci] = bp_chan(X[ci], 128.0, 0.5, 40.0)
        mean = X.mean(axis=1, keepdims=True)
        std = X.std(axis=1, keepdims=True) + 1e-6
        return np.clip((X - mean) / std, -10.0, 10.0).astype(np.float32)

    def resample_to_128(x, fs_orig):
        fs_r = int(round(fs_orig))
        if fs_r == 128:
            return x.astype(np.float32)
        g = math.gcd(128, fs_r)
        return resample_poly(x.astype(np.float32), up=128 // g, down=fs_r // g, axis=-1).astype(np.float32)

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

    def gpu_augment_mc(X):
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

    def read_edf_header_starttime(edf_path, meas_date=None):
        with open(edf_path, "rb") as f:
            f.seek(176)
            t_str = f.read(8).decode("ascii", errors="ignore").strip()
        m = re.match(r"^(\d{2})[\.:](\d{2})[\.:](\d{2})$", t_str)
        if m:
            hh, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3))
            return hh * 3600 + mm * 60 + ss
        if meas_date is not None:
            return meas_date.hour * 3600 + meas_date.minute * 60 + meas_date.second
        return 0

    def parse_cap_txt_exact(txt_path, edf_sec, total_sec):
        stage_map = {
            "W": 0, "S0": 0, "WAKE": 0,
            "S1": 1, "N1": 1, "S2": 2, "N2": 2,
            "S3": 3, "S4": 3, "N3": 3, "R": 4, "REM": 4,
        }
        rows = []
        with open(txt_path, "r", encoding="latin-1", errors="ignore") as f:
            for ln in f:
                ln = ln.strip()
                if not ln or ("SLEEP-" not in ln and not ln.startswith(("W\t", "S0\t", "S1\t", "S2\t", "S3\t", "S4\t", "R\t"))):
                    continue
                parts = ln.split("\t")
                if len(parts) < 5:
                    parts = re.split(r"\s+", ln)
                if len(parts) < 5:
                    continue
                stage = None
                for tok in parts[:3]:
                    tu = tok.strip().upper()
                    if tu in stage_map:
                        stage = stage_map[tu]
                        break
                    if tu.startswith("SLEEP-"):
                        s_code = tu.replace("SLEEP-", "")
                        if s_code in stage_map:
                            stage = stage_map[s_code]
                            break
                if stage is None:
                    continue
                t_sec = None
                for tok in parts[1:5]:
                    mt = re.match(r"^(\d{1,2})[.:](\d{2})[.:](\d{2})$", tok.strip())
                    if mt:
                        t_sec = int(mt.group(1)) * 3600 + int(mt.group(2)) * 60 + int(mt.group(3))
                        break
                dur = 30
                for tok in parts[2:6]:
                    if tok.strip().isdigit() and int(tok.strip()) in (30, 60, 90, 120):
                        dur = int(tok.strip())
                        break
                if t_sec is not None:
                    rows.append((t_sec, stage, dur))
        if not rows:
            return None, 0.0
        n_ep_edf = int(total_sec // 30.0)
        deltas, prev_d = [], None
        for t_sec, st, dur in rows:
            d = t_sec - edf_sec
            if d < -43200:
                d += 86400
            elif d > 43200:
                d -= 86400
            if prev_d is not None and d < prev_d - 43200:
                d += 86400
            deltas.append((d, st, dur))
            prev_d = d
        valid_deltas = [x for x in deltas if 0 <= x[0] < n_ep_edf * 30]
        if len(valid_deltas) < max(100, int(0.4 * len(rows))):
            return None, 0.0
        sub_off = int(valid_deltas[0][0] % 30)
        n_eps = (n_ep_edf * 30 - sub_off) // 30
        y = np.full(n_eps, -1, dtype=np.int8)
        for d, st, dur in valid_deltas:
            ep_idx = int(round((d - sub_off) / 30.0))
            for k in range(max(1, int(round(dur / 30.0)))):
                if 0 <= ep_idx + k < n_eps:
                    y[ep_idx + k] = st
        return y, float(sub_off)

    def pick_cap_eeg_ch(ch_names):
        prefs = [
            "F4-A1", "F4-M1", "C4-A1", "C4-M1", "F3-A2", "F3-M2", "C3-A2", "C3-M2",
            "F4-C4", "C4-P4", "F3-C3", "C3-P3", "FP2-F4", "FP1-F3", "C4A1", "C3A2", "F4A1", "F3A2",
        ]
        up_map = {c.upper().replace("EEG ", "").strip(): c for c in ch_names}
        for p in prefs:
            if p in up_map:
                return up_map[p]
        for p in prefs:
            for k, orig in up_map.items():
                if p in k:
                    return orig
        for c in ch_names:
            cu = c.upper()
            if any(tag in cu for tag in ["C4", "C3", "F4", "F3", "EEG"]):
                if not any(bad in cu for bad in ["EOG", "EMG", "ECG", "EKG", "LOC", "ROC"]):
                    return c
        return ch_names[0]

    # ==================== STAGE 1: Prefetch P18 1-ch NPZ & 12-ch PSG ====================
    all_ids = T004_TRAIN_240 + T004_VAL_60
    ep_len = 30 * 128

    def parse_p18_stages(arousal_mat_path, n_ep, fs_orig=200):
        ep_samp = 30 * fs_orig
        with h5py.File(arousal_mat_path, "r") as f:
            st = f["data"]["sleep_stages"]
            keys = ["wake", "nonrem1", "nonrem2", "nonrem3", "rem"]
            arrs = [np.array(st[k]).reshape(-1)[: n_ep * ep_samp] for k in keys]
            M = np.stack(arrs, axis=0).reshape(5, n_ep, ep_samp).sum(axis=2)
            tot = M.sum(axis=0)
            y = M.argmax(axis=0).astype(np.int8)
            y[tot < (ep_samp * 0.5)] = -1
            return y

    p18_bucket = "s3://physionet-open/challenge-2018/1.0.0"
    p18_eeg_order = ["F4-M1", "C4-M1", "F3-M2", "C3-M2"]
    p18_full_order = [
        ("F3-M2", "BAS"), ("F4-M1", "BAS"), ("C3-M2", "BAS"), ("C4-M1", "BAS"),
        ("O1-M2", "BAS"), ("O2-M1", "BAS"), ("E1-M2", "BAS"),
        ("Chin1-Chin2", "EMG"), ("ABD", "RESP"), ("CHEST", "RESP"), ("AIRFLOW", "RESP"),
        ("ECG", "EKG"),
    ]

    def fetch_12ch_and_1ch(rid):
        out_12 = os.path.join(local_p18_12ch, f"{rid}_12ch.npz")
        out_1 = os.path.join(local_p18, f"{rid}.npz")
        if has_p18_cache and not os.path.exists(out_1):
            src = os.path.join(p18_cache, f"{rid}.npz")
            if os.path.exists(src):
                tmp = out_1 + ".tmp"
                shutil.copyfile(src, tmp)
                os.replace(tmp, out_1)
        if os.path.exists(out_12) and os.path.exists(out_1):
            return out_12
        rec_tmp = os.path.join(tmp_dir, f"p18_{rid}")
        os.makedirs(rec_tmp, exist_ok=True)
        try:
            for ext in [f"{rid}.hea", f"{rid}.mat", f"{rid}-arousal.mat"]:
                subprocess.run(
                    ["aws", "s3", "cp", "--no-sign-request", "--only-show-errors",
                     f"{p18_bucket}/training/{rid}/{ext}", os.path.join(rec_tmp, ext)],
                    check=True, timeout=180,
                )
            rec = wfdb.rdrecord(os.path.join(rec_tmp, rid))
            fs_orig = int(round(rec.fs))
            sig = np.nan_to_num(rec.p_signal.T.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            ch_to_idx = {c.strip(): i for i, c in enumerate(rec.sig_name)}
            X_full = np.zeros((12, sig.shape[1]), dtype=np.float32)
            mods = [m for _, m in p18_full_order]
            for ci, (cname, _) in enumerate(p18_full_order):
                if cname in ch_to_idx:
                    X_full[ci] = sig[ch_to_idx[cname]]
            X_128 = resample_to_128(X_full, fs_orig)
            X_prep = preprocess_sleepfm(X_128, mods).astype(np.float16)

            if os.path.exists(out_1):
                y30 = np.load(out_1)["y30"]
            else:
                n_ep_orig = sig.shape[1] // (30 * fs_orig)
                y30 = parse_p18_stages(os.path.join(rec_tmp, f"{rid}-arousal.mat"), n_ep_orig, fs_orig=fs_orig)
                x_eeg_list = [preprocess_1ch_eeg(resample_to_128(sig[ch_to_idx[c]], fs_orig)) for c in p18_eeg_order]
                x_eeg = np.stack(x_eeg_list, axis=0).astype(np.float16)
                tmp_1 = out_1 + ".tmp.npz"
                np.savez_compressed(tmp_1, x_eeg=x_eeg, y30=y30)
                os.replace(tmp_1, out_1)

            tmp_npz = out_12 + ".tmp.npz"
            np.savez_compressed(tmp_npz, x12=X_prep, y30=y30)
            os.replace(tmp_npz, out_12)
            return out_12
        finally:
            shutil.rmtree(rec_tmp, ignore_errors=True)

    missing_targets = [rid for rid in all_ids if not os.path.exists(os.path.join(local12_cache, f"{rid}_local12ch.npz"))]
    teacher_ckpt = os.path.join(teacher_ckpt_dir, "local12ch_teacher_s42.pt")
    need_12ch = bool(missing_targets) or (not os.path.exists(teacher_ckpt))
    need_students = any(
        not (os.path.exists(os.path.join(ckpt_dir, f"{k}.pt")) and k in results["models_meta"])
        for k in model_keys
    )

    def fetch_1ch_only(rid):
        out_1 = os.path.join(local_p18, f"{rid}.npz")
        if os.path.exists(out_1):
            return out_1
        if has_p18_cache:
            src = os.path.join(p18_cache, f"{rid}.npz")
            if os.path.exists(src):
                tmp = out_1 + ".tmp"
                shutil.copyfile(src, tmp)
                os.replace(tmp, out_1)
                return out_1
        return fetch_12ch_and_1ch(rid)

    t_s3 = time.time()
    if need_12ch:
        print(f"\n[1/5] Preparing {len(all_ids)} PhysioNet 2018 12-ch + 1-ch PSGs (parallel x6; missing_targets={len(missing_targets)}) ...", flush=True)
        with ThreadPoolExecutor(max_workers=6) as ex:
            for done_i, _ in enumerate(ex.map(fetch_12ch_and_1ch, all_ids), 1):
                if done_i % 30 == 0 or done_i == len(all_ids):
                    print(f"  [P18 12ch {done_i}/{len(all_ids)}] {(time.time()-t_s3)/60:.1f}m", flush=True)
    elif need_students:
        print(f"\n[1/5] All {len(all_ids)} Local12ch teacher targets cached on Drive! Copying 1-ch NPZ only (parallel x8) ...", flush=True)
        with ThreadPoolExecutor(max_workers=8) as ex:
            for done_i, _ in enumerate(ex.map(fetch_1ch_only, all_ids), 1):
                if done_i % 60 == 0 or done_i == len(all_ids):
                    print(f"  [P18 1ch {done_i}/{len(all_ids)}] {(time.time()-t_s3)/60:.1f}m", flush=True)
    else:
        print("\n[1/5] All 6/6 student checkpoints & teacher targets already complete; skipping P18 loading!", flush=True)
    print(f"Prepared P18 stage in {(time.time()-t_s3)/60:.1f}m.", flush=True)

    # ==================== STAGE 2: Train Non-Foundation Local 12-ch Teacher ====================
    teacher = Local12chTeacherNet(in_chans=12).to(device)
    t_params = sum(p.numel() for p in teacher.parameters())
    results["p18_local12ch_teacher"]["params"] = int(t_params)
    print(f"\n[3/5] Local12chTeacherNet params={t_params:,} (need_12ch={need_12ch})", flush=True)

    if need_12ch:
        def load_12ch(rid):
            with np.load(os.path.join(local_p18_12ch, f"{rid}_12ch.npz")) as d:
                return {"x12": d["x12"], "y30": d["y30"]}

        if not os.path.exists(teacher_ckpt):
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
            np.random.seed(42)
            random.seed(42)
            opt_t = torch.optim.AdamW(teacher.parameters(), lr=1.5e-3, weight_decay=1e-4)
            sched_t = torch.optim.lr_scheduler.CosineAnnealingLR(opt_t, T_max=40, eta_min=1e-5)
            scaler_t = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
            best_f1, best_ep = -1.0, 0
            t_tt = time.time()
            for ep in range(1, 41):
                teacher.train()
                order = list(T004_TRAIN_240)
                random.shuffle(order)
                for i in range(0, len(order), 8):
                    sub_ids = order[i : i + 8]
                    opt_t.zero_grad(set_to_none=True)
                    # Micro-batch of 4 with grad_accum=2 to keep peak VRAM < 4 GB
                    for mb_start in range(0, len(sub_ids), 4):
                        mb_ids = sub_ids[mb_start : mb_start + 4]
                        batch_recs = [load_12ch(rid) for rid in mb_ids]
                        max_ep = max(len(r["y30"]) for r in batch_recs)
                        X = np.zeros((len(batch_recs), 12, max_ep * ep_len), dtype=np.float32)
                        Y = np.full((len(batch_recs), max_ep), -1, dtype=np.int64)
                        for bi, r in enumerate(batch_recs):
                            n_ep = min(len(r["y30"]), r["x12"].shape[1] // ep_len)
                            X[bi, :, : n_ep * ep_len] = r["x12"][:, : n_ep * ep_len]
                            Y[bi, :n_ep] = r["y30"][:n_ep]
                        Xt = gpu_augment_mc(torch.from_numpy(X).to(device))
                        Yt = torch.from_numpy(Y).to(device)
                        scale_mb = len(mb_ids) / float(len(sub_ids))
                        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                            _, z30 = teacher(Xt)
                            loss = F.cross_entropy(z30, Yt, ignore_index=-1) * scale_mb
                        scaler_t.scale(loss).backward()
                    scaler_t.unscale_(opt_t)
                    torch.nn.utils.clip_grad_norm_(teacher.parameters(), 2.0)
                    scaler_t.step(opt_t)
                    scaler_t.update()
                sched_t.step()
                if ep in [1, 10, 20, 30, 35, 40]:
                    teacher.eval()
                    f1s = []
                    with torch.no_grad():
                        for rid_v in T004_VAL_60:
                            v = load_12ch(rid_v)
                            n_ep = min(len(v["y30"]), v["x12"].shape[1] // ep_len)
                            xv = torch.from_numpy(v["x12"][:, : n_ep * ep_len].astype(np.float32)).unsqueeze(0).to(device)
                            _, z30 = teacher(xv)
                            pr = F.softmax(z30.float(), dim=1).squeeze(0).T.cpu().numpy()
                            ev = eval_preds(pr, v["y30"][:n_ep])
                            if ev is not None:
                                f1s.append(ev["macro_f1"])
                    vf1 = float(np.mean(f1s))
                    if vf1 > best_f1:
                        best_f1, best_ep = vf1, ep
                        torch.save(teacher.state_dict(), teacher_ckpt)
                    print(f"  [Local12chTeacher ep {ep:2d}/40] val_SubF1={vf1:.4f} (best={best_f1:.4f}@{best_ep}) ({(time.time()-t_tt)/60:.1f}m)", flush=True)

        teacher.load_state_dict(torch.load(teacher_ckpt, map_location=device))
        teacher.eval()

        # Generate & cache 5s / 30s teacher targets
        for split_name, id_list in [("train_240", T004_TRAIN_240), ("val_60", T004_VAL_60)]:
            res_list = []
            with torch.no_grad():
                for rid in id_list:
                    d = load_12ch(rid)
                    n_ep = min(len(d["y30"]), d["x12"].shape[1] // ep_len)
                    xt = torch.from_numpy(d["x12"][:, : n_ep * ep_len].astype(np.float32)).unsqueeze(0).to(device)
                    z5, z30 = teacher(xt)
                    p5 = F.softmax(z5.float(), dim=1).squeeze(0).T.cpu().numpy().astype(np.float16)
                    p30 = F.softmax(z30.float(), dim=1).squeeze(0).T.cpu().numpy().astype(np.float16)
                    c_path = os.path.join(local12_cache, f"{rid}_local12ch.npz")
                    tmp_c = c_path + ".tmp.npz"
                    np.savez_compressed(tmp_c, p5=p5, p30=p30)
                    os.replace(tmp_c, c_path)
                    ev = eval_preds(p30.astype(np.float32), d["y30"][:n_ep])
                    if ev is not None:
                        res_list.append({"sub": rid, **ev})
            results["p18_local12ch_teacher"][split_name] = res_list
            mf1 = np.mean([x["macro_f1"] for x in res_list])
            mkap = np.mean([x["kappa"] for x in res_list])
            print(f"  [Local12chTeacher P18 {split_name}] SubF1={mf1:.4f}, Kappa={mkap:.4f}", flush=True)
        save_results("local12ch_teacher_done")
        # Free 12-ch SSD space before student training
        shutil.rmtree(local_p18_12ch, ignore_errors=True)
    del teacher
    torch.cuda.empty_cache()

    # ==================== STAGE 3: Train TinySleepEdgeNet (N=240, 3 Seeds x 2 Arms) ====================
    print(f"\n[4/5] Training TinySleepEdgeNet (61.8K, N=240, 3 seeds x 2 Local-12ch arms; need_students={need_students}) ...", flush=True)
    if need_students:
        tr_items, val_data = [], []
        for rid in T004_VAL_60:
            d = np.load(os.path.join(local_p18, f"{rid}.npz"))
            val_data.append({"id": rid, "x": d["x_eeg"], "y30": d["y30"]})
        for rid in T004_TRAIN_240:
            d = np.load(os.path.join(local_p18, f"{rid}.npz"))
            td = np.load(os.path.join(local12_cache, f"{rid}_local12ch.npz"))
            tr_items.append({"id": rid, "x": d["x_eeg"], "y30": d["y30"], "p5": td["p5"], "p30": td["p30"]})

        def eval_student_val(model):
            model.eval()
            f1s = []
            with torch.no_grad():
                for it in val_data:
                    x = torch.from_numpy(it["x"][0:1].astype(np.float32)).unsqueeze(0).to(device)
                    _, l30 = model(x)
                    probs = F.softmax(l30.float(), dim=1).squeeze(0).T.cpu().numpy()
                    ev = eval_preds(probs, it["y30"])
                    if ev is not None:
                        f1s.append(ev["macro_f1"])
            return float(np.mean(f1s))

        def augment_1ch_np(x_np):
            scale = np.random.uniform(0.75, 1.25)
            x = x_np.astype(np.float32) * scale
            if np.random.rand() < 0.2:
                x = -x
            if np.random.rand() < 0.5:
                x = x + np.random.normal(0.0, 0.04, size=x.shape).astype(np.float32)
            if np.random.rand() < 0.25:
                freq = 50.0 if np.random.rand() < 0.5 else 60.0
                amp = np.random.uniform(0.01, 0.05)
                t = np.arange(len(x), dtype=np.float32) / 128.0
                x = x + amp * np.sin(2.0 * np.pi * freq * t + np.random.uniform(0, 2 * np.pi))
            return np.clip(x, -10.0, 10.0).astype(np.float32)

        def make_batch(batch_items):
            max_ep = max(len(it["y30"]) for it in batch_items)
            B = len(batch_items)
            X = np.zeros((B, 1, max_ep * ep_len), dtype=np.float32)
            Y30 = np.full((B, max_ep), -1, dtype=np.int64)
            P5 = np.zeros((B, max_ep * 6, 5), dtype=np.float32)
            P30 = np.zeros((B, max_ep, 5), dtype=np.float32)
            M5 = np.zeros((B, max_ep * 6), dtype=np.float32)
            for i, it in enumerate(batch_items):
                ch_i = random.randrange(it["x"].shape[0])
                n_ep = min(len(it["y30"]), it["x"].shape[1] // ep_len, it["p30"].shape[0])
                X[i, 0, : n_ep * ep_len] = augment_1ch_np(it["x"][ch_i, : n_ep * ep_len])
                Y30[i, :n_ep] = it["y30"][:n_ep]
                P5[i, : n_ep * 6] = it["p5"][: n_ep * 6]
                P30[i, :n_ep] = it["p30"][:n_ep]
                M5[i, : n_ep * 6] = 1.0
            Y30_t = torch.from_numpy(Y30).to(device)
            M30_t = (Y30_t >= 0).float()
            return (
                torch.from_numpy(X).to(device),
                Y30_t,
                torch.from_numpy(P5).to(device),
                torch.from_numpy(P30).to(device),
                torch.from_numpy(M5).to(device),
                M30_t,
            )

        for sd in seeds:
            for arm in arms:
                mkey = f"s{sd}_tiny_{arm['suffix']}"
                ckpt_path = os.path.join(ckpt_dir, f"{mkey}.pt")
                if os.path.exists(ckpt_path) and mkey in results["models_meta"]:
                    print(f"  [SKIP] {mkey} already trained.", flush=True)
                    continue
                print(f"  --- Training {mkey} (seed={sd}, ep=40, bs=8) ---", flush=True)
                torch.manual_seed(sd)
                torch.cuda.manual_seed_all(sd)
                np.random.seed(sd)
                random.seed(sd)

                model = TinySleepEdgeNet().to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40, eta_min=1e-5)
                scaler_s = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
                best_val_f1, best_ep = -1.0, 0
                t_tr = time.time()
                for ep in range(1, 41):
                    model.train()
                    order = list(range(len(tr_items)))
                    random.shuffle(order)
                    for i in range(0, len(order), 8):
                        X_b, Y30_b, P5_b, P30_b, M5_b, M30_b = make_batch([tr_items[j] for j in order[i : i + 8]])
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                            z5, z30 = model(X_b)
                            loss_gt = F.cross_entropy(z30, Y30_b, ignore_index=-1)
                            if arm["mode"] == "kd30s":
                                loss = loss_gt + kl_soft_loss(z30, P30_b, M30_b, temp=2.0)
                            else:
                                loss = loss_gt + hard5s_ce_loss(z5, P5_b, M5_b)
                        scaler_s.scale(loss).backward()
                        scaler_s.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler_s.step(opt)
                        scaler_s.update()
                    sched.step()
                    if ep % 5 == 0 or ep == 40:
                        vf1 = eval_student_val(model)
                        if vf1 > best_val_f1:
                            best_val_f1, best_ep = vf1, ep
                            torch.save(model.state_dict(), ckpt_path)
                        print(f"    ep {ep:2d}/40 | val_SubF1={vf1:.4f} (best={best_val_f1:.4f}@{best_ep})", flush=True)

                results["models_meta"][mkey] = {
                    "seed": sd, "arm": arm["suffix"], "best_ep": best_ep,
                    "best_val_f1": round(best_val_f1, 6), "train_min": round((time.time() - t_tr) / 60.0, 2),
                }
                save_results(f"trained_{mkey}")
        del tr_items, val_data
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print("  [SKIP] All 6/6 student checkpoints already trained.", flush=True)

    # ==================== STAGE 4: Zero-Shot External Eval (HMC, CAP, UCDDB) ====================
    print("\n[5/5] Zero-shot evaluation on HMC (151), CAP (108), UCDDB (25) ...", flush=True)
    loaded_models = {}
    for k in model_keys:
        m = TinySleepEdgeNet().to(device)
        m.load_state_dict(torch.load(os.path.join(ckpt_dir, f"{k}.pt"), map_location=device))
        m.eval()
        loaded_models[k] = m

    def eval_prepped(rec_id, prim_ch, x_pre, y_true, target_dict, keys_needed):
        n_ep = min(len(y_true), len(x_pre) // ep_len)
        if n_ep < 20 or int((y_true[:n_ep] >= 0).sum()) < 20:
            return
        xt = torch.from_numpy(x_pre[: n_ep * ep_len]).view(1, 1, n_ep * ep_len).to(device)
        with torch.no_grad():
            for k in keys_needed:
                _, l30 = loaded_models[k](xt)
                probs = F.softmax(l30.float(), dim=1).squeeze(0).T.cpu().numpy()
                ev = eval_preds(probs, y_true[:n_ep])
                if ev is not None:
                    target_dict[k].append({"sub": rec_id, "prim_ch": prim_ch, **ev})

    # 5A: HMC (151) — parallel S3 download + CPU preprocess x6
    hmc_bucket = "s3://physionet-open/hmc-sleep-staging/1.1/recordings"
    hmc_map = {"Sleep stage W": 0, "Sleep stage N1": 1, "Sleep stage N2": 2, "Sleep stage N3": 3, "Sleep stage R": 4}
    ls_hmc = subprocess.check_output(["aws", "s3", "ls", "--no-sign-request", f"{hmc_bucket}/"], text=True, timeout=120)
    hmc_ids = sorted({line.strip().split()[-1][:-4] for line in ls_hmc.splitlines() if line.strip().endswith(".edf") and "sleepscoring" not in line})
    done_hmc = {k: {r["sub"] for r in results["hmc_per_subject"][k]} for k in model_keys}
    hmc_todo = [(rid, [k for k in model_keys if rid not in done_hmc[k]]) for rid in hmc_ids]
    hmc_todo = [x for x in hmc_todo if x[1]]

    def prep_hmc(item):
        rec_id, keys_needed = item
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
            x_pre = preprocess_1ch_eeg(resample_to_128(raw_h.get_data()[0].astype(np.float32), float(raw_h.info["sfreq"])))
            return (rec_id, prim_ch, x_pre, y_h, keys_needed, None)
        except Exception as exc:
            return (rec_id, None, None, None, keys_needed, str(exc))
        finally:
            shutil.rmtree(rec_tmp, ignore_errors=True)

    t_h = time.time()
    for start in range(0, len(hmc_todo), 6):
        chunk = hmc_todo[start : start + 6]
        with ThreadPoolExecutor(max_workers=3) as ex:
            for offset, (rec_id, prim_ch, x_pre, y_h, keys_needed, err) in enumerate(ex.map(prep_hmc, chunk), 1):
                idx = start + offset
                if err:
                    print(f"  [Err HMC {rec_id}] {err}", flush=True)
                else:
                    eval_prepped(rec_id, prim_ch, x_pre, y_h, results["hmc_per_subject"], keys_needed)
                del x_pre, y_h
        gc.collect()
        done_n = min(start + len(chunk), len(hmc_todo))
        if done_n % 18 == 0 or done_n == len(hmc_todo):
            print(f"  [HMC {done_n}/{len(hmc_todo)}] {(time.time()-t_h)/60:.1f}m", flush=True)
        if done_n % 30 == 0 or done_n == len(hmc_todo):
            save_results(f"eval_hmc_{done_n}")

    # 5B: CAP (108) — bounded-RAM parallel S3 download + CPU preprocess x3
    cap_bucket = "s3://physionet-open/capslpdb/1.0.0"
    ls_cap = subprocess.check_output(["aws", "s3", "ls", "--no-sign-request", f"{cap_bucket}/"], text=True, timeout=120)
    cap_edfs = sorted([line.strip().split()[-1][:-4] for line in ls_cap.splitlines() if line.strip().endswith(".edf")])
    cap_txts = {line.strip().split()[-1][:-4] for line in ls_cap.splitlines() if line.strip().endswith(".txt")}
    cap_ids = [rid for rid in cap_edfs if rid in cap_txts]
    done_cap = {k: {r["sub"] for r in results["cap_per_subject"][k]} for k in model_keys}
    cap_todo = [(rid, [k for k in model_keys if rid not in done_cap[k]]) for rid in cap_ids]
    cap_todo = [x for x in cap_todo if x[1]]

    def prep_cap(item):
        rec_id, keys_needed = item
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
                return (rec_id, None, None, None, keys_needed, "insufficient_valid_cap")
            x_pre = preprocess_1ch_eeg(resample_to_128(sig_raw[int(round(sub_off * sf_orig)):], sf_orig))
            return (rec_id, prim_ch, x_pre, y_c, keys_needed, None)
        except Exception as exc:
            return (rec_id, None, None, None, keys_needed, str(exc))
        finally:
            shutil.rmtree(rec_tmp, ignore_errors=True)

    t_c = time.time()
    for start in range(0, len(cap_todo), 6):
        chunk = cap_todo[start : start + 6]
        with ThreadPoolExecutor(max_workers=3) as ex:
            for offset, (rec_id, prim_ch, x_pre, y_c, keys_needed, err) in enumerate(ex.map(prep_cap, chunk), 1):
                if err:
                    print(f"  [Err CAP {rec_id}] {err}", flush=True)
                else:
                    eval_prepped(rec_id, prim_ch, x_pre, y_c, results["cap_per_subject"], keys_needed)
                del x_pre, y_c
        gc.collect()
        done_n = min(start + len(chunk), len(cap_todo))
        if done_n % 18 == 0 or done_n == len(cap_todo):
            print(f"  [CAP {done_n}/{len(cap_todo)}] {(time.time()-t_c)/60:.1f}m", flush=True)
        if done_n % 24 == 0 or done_n == len(cap_todo):
            save_results(f"eval_cap_{done_n}")

    # 5C: UCDDB (25) — bounded-RAM parallel S3 download + CPU preprocess x3
    ucd_bucket = "s3://physionet-open/ucddb/1.0.0"
    ls_ucd = subprocess.check_output(["aws", "s3", "ls", "--no-sign-request", f"{ucd_bucket}/"], text=True, timeout=120)
    ucd_recs = sorted([line.strip().split()[-1][:-4] for line in ls_ucd.splitlines() if line.strip().endswith(".rec")])
    ucd_stages = {line.strip().split()[-1].replace("_stage.txt", "") for line in ls_ucd.splitlines() if line.strip().endswith("_stage.txt")}
    ucd_ids = [rid for rid in ucd_recs if rid in ucd_stages]
    ucd_map = {0: 0, 1: 4, 2: 1, 3: 2, 4: 3, 5: 3, 6: -1, 7: -1}
    done_ucd = {k: {r["sub"] for r in results["ucddb_per_subject"][k]} for k in model_keys}
    ucd_todo = [(rid, [k for k in model_keys if rid not in done_ucd[k]]) for rid in ucd_ids]
    ucd_todo = [x for x in ucd_todo if x[1]]

    def prep_ucd(item):
        rec_id, keys_needed = item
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
            if len(y_u) < 100 or int((y_u >= 0).sum()) < 100:
                return (rec_id, None, None, None, keys_needed, "insufficient_valid_ucd")
            x_pre = preprocess_1ch_eeg(resample_to_128(raw_u.get_data()[0].astype(np.float32), float(raw_u.info["sfreq"])))
            return (rec_id, prim_ch, x_pre, y_u, keys_needed, None)
        except Exception as exc:
            return (rec_id, None, None, None, keys_needed, str(exc))
        finally:
            shutil.rmtree(rec_tmp, ignore_errors=True)

    t_u = time.time()
    for start in range(0, len(ucd_todo), 6):
        chunk = ucd_todo[start : start + 6]
        with ThreadPoolExecutor(max_workers=3) as ex:
            for offset, (rec_id, prim_ch, x_pre, y_u, keys_needed, err) in enumerate(ex.map(prep_ucd, chunk), 1):
                if err:
                    print(f"  [Err UCDDB {rec_id}] {err}", flush=True)
                else:
                    eval_prepped(rec_id, prim_ch, x_pre, y_u, results["ucddb_per_subject"], keys_needed)
                del x_pre, y_u
        gc.collect()
    print(f"  [UCDDB {len(ucd_todo)}/{len(ucd_todo)}] {(time.time()-t_u)/60:.1f}m", flush=True)

    save_results("completed_t012")
    print(f"\nDone! T012 completed in {(time.time()-t0_all)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
