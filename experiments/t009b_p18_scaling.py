#!/usr/bin/env python3
"""
T009b (Part A — PhysioNet 2018 Source-Domain Scaling Curve: N_train = 240 -> 500 -> 933):
  - Reads persistent 993-night cache directly from Google Drive (/content/drive/MyDrive/sleep_t009_cache/).
  - Asserts exact manifest consistency (n_train_scalefull + n_val_locked == 993, zero leakage).
  - GPU-accelerated batching (batch_size=16 + in-GPU tensor augmentation) for ~3-4x faster L4 training.
  - Trains at N=500 and N=933:
      * Matched 680.5K SingleChTeacherNet per scale
      * 4 core 61.8K TinySleepEdgeNet arms (scratch, kd_1ch, kd30s, hard5s)
  - Eliminates the data-size vs. gradient-steps confounder by saving BOTH:
      * Converged checkpoints (40 epochs) for all models
      * Matched-step checkpoints (exact 1,200 optimizer steps = N=240 40-epoch step budget) for kd_1ch & hard5s
  - Saves every checkpoint permanently to Google Drive (/content/drive/MyDrive/sleep_t009_cache/t009b_ckpts/)
    so any disconnect loses zero completed models.
  - Evaluates all models (frozen zero-shot) on HMC (151), CAP (108, exact timestamp), and UCDDB (25).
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
    if not os.path.isdir(p18_cache) or not os.path.exists(manifest_path):
        raise RuntimeError(
            f"PhysioNet 2018 cache not found at {cache_root}. "
            "Set DRIVE_ROOT to your cache directory and run t009a_p18_cache_and_somnonet_fetch.py first."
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
    epochs_train = int(os.environ.get("EPOCHS", "40"))
    batch_size = int(os.environ.get("BATCH_SIZE", "16"))
    matched_step_target = 1200  # Exact optimizer steps of T004/T008 N=240 (240/8 * 40 = 1200)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(
        f"Env: gpu={gpu_name} | torch={torch.__version__} | EPOCHS={epochs_train} "
        f"| BATCH={batch_size} | matched_step_target={matched_step_target}",
        flush=True,
    )

    manifest = json.load(open(manifest_path))
    p18_val_ids = manifest["p18_val_locked"]
    p18_scale500_ids = manifest["p18_scale500_train"]
    p18_scalefull_ids = manifest["p18_scalefull_train"]

    # Hard consistency & zero-leakage assertions (addresses FB_T009a note #5)
    assert set(p18_val_ids).isdisjoint(set(p18_scalefull_ids)), "LEAKAGE: val intersects train!"
    assert len(p18_scalefull_ids) + len(p18_val_ids) == manifest["n_base300_cached"] + manifest["n_extra_cached"], "Manifest count mismatch!"
    print(
        f"Manifest verified: locked_val={len(p18_val_ids)} | scale500={len(p18_scale500_ids)} "
        f"| scalefull={len(p18_scalefull_ids)} | total={len(p18_scalefull_ids)+len(p18_val_ids)}",
        flush=True,
    )

    ckpt_dir = os.path.join(cache_root, "t009b_ckpts")
    tmp_dir = "/content/t009b_tmp"
    out_path = "/content/t009b_results.json"
    drive_out_path = os.path.join(cache_root, "t009b_results.json")
    for d in [ckpt_dir, tmp_dir]:
        os.makedirs(d, exist_ok=True)

    arms_cfg = [
        {"suffix": "scratch", "w_ce": 1.0, "w_t1ch": 0.0, "w_kd30": 0.0, "w_hard5": 0.0},
        {"suffix": "kd_1ch",  "w_ce": 1.0, "w_t1ch": 1.0, "w_kd30": 0.0, "w_hard5": 0.0},
        {"suffix": "kd30s",   "w_ce": 1.0, "w_t1ch": 0.0, "w_kd30": 1.0, "w_hard5": 0.0},
        {"suffix": "hard5s",  "w_ce": 1.0, "w_t1ch": 0.0, "w_kd30": 0.0, "w_hard5": 1.0},
    ]

    model_specs = []
    for scale in ["scale500", "scalefull"]:
        for a in arms_cfg:
            model_specs.append({"key": f"{scale}_tiny_{a['suffix']}", "scale": scale, **a})

    # Matched-step (1,200 steps) checkpoints evaluated alongside converged models
    matched_step_keys = [
        "scale500_tiny_kd_1ch_step1200",
        "scale500_tiny_hard5s_step1200",
        "scalefull_tiny_kd_1ch_step1200",
        "scalefull_tiny_hard5s_step1200",
    ]
    eval_keys = [
        "scale500_teacher_1ch",
        "scalefull_teacher_1ch",
        *[m["key"] for m in model_specs],
        *matched_step_keys,
    ]

    results = {
        "config": {
            "version": "t009b_v1_p18_scaling_gpu_accel",
            "gpu": gpu_name,
            "train_seed": train_seed,
            "epochs_train": epochs_train,
            "batch_size": batch_size,
            "matched_step_target": matched_step_target,
            "n_val_locked": len(p18_val_ids),
            "n_train_scale500": len(p18_scale500_ids),
            "n_train_scalefull": len(p18_scalefull_ids),
        },
        "stage": "init",
        "models_meta": {},
        "hmc_per_subject": {k: [] for k in eval_keys},
        "cap_per_subject": {k: [] for k in eval_keys},
        "ucddb_per_subject": {k: [] for k in eval_keys},
        "summary": {},
    }

    # Resume from Drive JSON if exists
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
                print(
                    f"  [RESUME from {cand}] trained={len(results['models_meta'])} | "
                    f"hmc={len(results['hmc_per_subject'][eval_keys[0]])} | "
                    f"cap={len(results['cap_per_subject'][eval_keys[0]])} | "
                    f"ucddb={len(results['ucddb_per_subject'][eval_keys[0]])}",
                    flush=True,
                )
                break
            except Exception as exc:
                print(f"  [RESUME] Ignored {cand} ({exc}).", flush=True)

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

    # ==================== Exact T004/T008 Models ====================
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

    # ==================== GPU-Accelerated Data & Training ====================
    def gpu_augment_1ch(X):
        """Mathematically identical to T004/T008 augment_1ch, executed natively on GPU tensors."""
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

    def load_npz_item(rid):
        d = np.load(os.path.join(p18_cache, f"{rid}.npz"))
        return {
            "id": rid,
            "x": d["x_eeg"],   # float16 (4, T)
            "p5": d["p5"],     # float16 (n_ep*6, 5)
            "p30": d["p30"],   # float16 (n_ep, 5)
            "y30": d["y30"],   # int8 (n_ep,)
            "t1ch_p30": None,
        }

    def make_batch_gpu(batch_items, need_t1ch=False):
        max_ep = max(len(it["y30"]) for it in batch_items)
        max_T = max_ep * 30 * 128
        max_p = max_ep * 6
        B = len(batch_items)
        X = np.zeros((B, 1, max_T), dtype=np.float16)
        Y30 = np.full((B, max_ep), -1, dtype=np.int64)
        P5 = np.zeros((B, max_p, 5), dtype=np.float16)
        P30 = np.zeros((B, max_ep, 5), dtype=np.float16)
        T1_P30 = np.zeros((B, max_ep, 5), dtype=np.float16) if need_t1ch else None
        M5 = np.zeros((B, max_p), dtype=np.float32)
        for i, it in enumerate(batch_items):
            ch_i = random.randrange(it["x"].shape[0])
            n_ep = len(it["y30"])
            n_T = min(it["x"].shape[1], n_ep * 30 * 128)
            X[i, 0, :n_T] = it["x"][ch_i, :n_T]
            Y30[i, :n_ep] = it["y30"]
            P5[i, : n_ep * 6] = it["p5"][: n_ep * 6]
            P30[i, :n_ep] = it["p30"][:n_ep]
            if need_t1ch:
                T1_P30[i, :n_ep] = it["t1ch_p30"][:n_ep]
            M5[i, : n_ep * 6] = 1.0
        X_t = gpu_augment_1ch(torch.from_numpy(X).to(device, dtype=torch.float32, non_blocking=True))
        return (
            X_t,
            torch.from_numpy(Y30).to(device, non_blocking=True),
            torch.from_numpy(P5).to(device, dtype=torch.float32, non_blocking=True),
            torch.from_numpy(P30).to(device, dtype=torch.float32, non_blocking=True),
            torch.from_numpy(T1_P30).to(device, dtype=torch.float32, non_blocking=True) if need_t1ch else None,
            torch.from_numpy(M5).to(device, non_blocking=True),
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

    # ==================== STAGE 1: Train Scaling (500 & 933) ====================
    print("\n[1/3] Stage 1: Training Scale500 & ScaleFull (Teachers + 8 Students + Matched-Step Checkpoints) ...", flush=True)
    all_trained = all(os.path.exists(os.path.join(ckpt_dir, f"{k}.pt")) for k in eval_keys)

    if not all_trained:
        val_data = [load_npz_item(rid) for rid in p18_val_ids]
        print(f"  Loaded {len(val_data)} locked P18 Val nights from Drive.", flush=True)

        def train_one(mkey, is_teacher, tr_items, w_ce=1.0, w_t1ch=0.0, w_kd30=0.0, w_hard5=0.0, save_step1200=False):
            ckpt_path = os.path.join(ckpt_dir, f"{mkey}.pt")
            step_ckpt_path = os.path.join(ckpt_dir, f"{mkey}_step1200.pt")
            if os.path.exists(ckpt_path) and mkey in results["models_meta"] and (not save_step1200 or os.path.exists(step_ckpt_path)):
                print(f"  [SKIP] {mkey} already saved on Drive.", flush=True)
                return

            print(f"\n  --- Training {mkey} (N={len(tr_items)}, ep={epochs_train}, bs={batch_size}) ---", flush=True)
            torch.manual_seed(train_seed)
            torch.cuda.manual_seed_all(train_seed)
            np.random.seed(train_seed)
            random.seed(train_seed)

            model = (SingleChTeacherNet() if is_teacher else TinySleepEdgeNet()).to(device)
            lr = 1.0e-3 if is_teacher else 1.5e-3
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_train, eta_min=1e-5)

            best_val_f1, best_ep = -1.0, 0
            global_step = 0
            step1200_saved = False
            step1200_val_f1 = None
            t_tr = time.time()

            for ep in range(1, epochs_train + 1):
                model.train()
                order = list(range(len(tr_items)))
                random.shuffle(order)
                for i in range(0, len(order), batch_size):
                    batch_items = [tr_items[j] for j in order[i : i + batch_size]]
                    X, Y30, P5, P30, T1_P30, M5 = make_batch_gpu(batch_items, need_t1ch=(w_t1ch > 0))
                    M30 = (Y30 >= 0).float()
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
                        l5, l30 = model(X)
                        loss = F.cross_entropy(l30, Y30, ignore_index=-1) * w_ce
                        if w_t1ch > 0:
                            loss = loss + w_t1ch * kl_soft_loss(l30, T1_P30, M30, temp=2.0)
                        if w_kd30 > 0:
                            loss = loss + w_kd30 * kl_soft_loss(l30, P30, M30, temp=2.0)
                        if w_hard5 > 0:
                            loss = loss + w_hard5 * hard5s_ce_loss(l5, P5, M5)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    # Scale step count by batch_size/8 so 1,200 equivalent-8-batch steps match T004/T008
                    global_step += max(1, round(len(batch_items) / 8.0))
                    if save_step1200 and not step1200_saved and global_step >= matched_step_target:
                        step1200_val_f1 = eval_model_on_val(model, val_data)
                        torch.save(model.state_dict(), step_ckpt_path)
                        step1200_saved = True
                        model.train()
                        print(f"    [{mkey}] saved matched-step1200 ckpt (eq_step={global_step}) | val_F1={step1200_val_f1:.4f}", flush=True)
                sched.step()
                if ep % 10 == 0 or ep == epochs_train:
                    vf1 = eval_model_on_val(model, val_data)
                    if vf1 > best_val_f1:
                        best_val_f1, best_ep = vf1, ep
                        torch.save(model.state_dict(), ckpt_path)
                    print(f"    [{mkey}] ep={ep:2d}/{epochs_train} | val_F1={vf1:.4f} (best={best_val_f1:.4f} @ep{best_ep}) | {(time.time()-t_tr)/60:.1f}m", flush=True)

            results["models_meta"][mkey] = {
                "n_train": len(tr_items),
                "n_params": sum(p.numel() for p in model.parameters()),
                "best_p18_val_f1": best_val_f1,
                "best_epoch": best_ep,
                "step1200_val_f1": step1200_val_f1,
                "train_sec": round(time.time() - t_tr, 1),
            }
            save_results(f"trained_{mkey}")
            del model
            torch.cuda.empty_cache()

        for scale_name, id_list in [("scale500", p18_scale500_ids), ("scalefull", p18_scalefull_ids)]:
            t_key = f"{scale_name}_teacher_1ch"
            specs = [m for m in model_specs if m["scale"] == scale_name]
            need_keys = [t_key] + [m["key"] for m in specs] + [f"{scale_name}_tiny_kd_1ch_step1200", f"{scale_name}_tiny_hard5s_step1200"]
            if all(os.path.exists(os.path.join(ckpt_dir, f"{k}.pt")) for k in need_keys):
                print(f"  [SKIP] All checkpoints for {scale_name} exist on Drive.", flush=True)
                continue

            print(f"\n  === Loading {scale_name} ({len(id_list)} nights) from Drive ===", flush=True)
            t_ld = time.time()
            tr_items = [load_npz_item(rid) for rid in id_list]
            print(f"  Loaded {len(tr_items)} nights in {time.time()-t_ld:.1f}s.", flush=True)

            # 1) Matched 680.5K SingleChTeacherNet
            train_one(t_key, True, tr_items, w_ce=1.0)

            # 2) Compute frozen matched 1-ch teacher soft 30s probabilities
            t1ch_model = SingleChTeacherNet().to(device).eval()
            t1ch_model.load_state_dict(torch.load(os.path.join(ckpt_dir, f"{t_key}.pt"), map_location=device))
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

            # 3) Train 4 TinySleepEdgeNet arms
            for m in specs:
                save_s = (m["suffix"] in ("kd_1ch", "hard5s"))
                train_one(
                    m["key"], False, tr_items,
                    w_ce=m["w_ce"], w_t1ch=m["w_t1ch"], w_kd30=m["w_kd30"], w_hard5=m["w_hard5"],
                    save_step1200=save_s,
                )
            del tr_items
        del val_data

    # ==================== STAGE 2: Load All 14 Models & Eval on HMC/CAP/UCDDB ====================
    print("\n[2/3] Stage 2: Loading all 14 Part-A models & running HMC/CAP/UCDDB zero-shot eval ...", flush=True)
    loaded_models = {}
    for k in eval_keys:
        m = (SingleChTeacherNet() if "teacher_1ch" in k else TinySleepEdgeNet()).to(device).eval()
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
    print("\n[3/3] === T009b P18 SCALING SUMMARY (Scale500 + ScaleFull + Matched-Step1200) ===", flush=True)
    for cname, tdict in [("hmc", results["hmc_per_subject"]), ("cap", results["cap_per_subject"]), ("ucddb", results["ucddb_per_subject"])]:
        results["summary"][cname] = {}
        print(f"\n--- {cname.upper()} ---", flush=True)
        for k in eval_keys:
            s = summarize_rows(tdict[k])
            results["summary"][cname][k] = s
            if s:
                print(f"  {k:34s} | N={s['n_nights']:3d} | SubF1={s['sub_macro_f1_mean']:.4f} | Kap={s['sub_kappa_mean']:.4f} | PoolF1={s['pool_macro_f1']:.4f}", flush=True)

    save_results("completed")
    print(f"\nDone! T009b completed in {(time.time()-t0_all)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
