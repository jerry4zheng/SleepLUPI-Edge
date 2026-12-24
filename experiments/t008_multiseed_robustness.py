#!/usr/bin/env python3
"""
T008 (3-Seed Robustness Verification on Colab L4):
  Complements T004 + T006b (seed=42) with 2 additional random seeds (seed=123, 2026) on the
  EXACT same PhysioNet 2018 300-night split (240 Train / 60 Val) and frozen teachers
  (SleepFM FullPSG + uploaded T004 SingleChTeacherNet 680.5K).
  Trains the 4 core causal 61.8K TinySleepEdgeNet arms per seed:
    1) student_scratch
    2) student_kd_1ch_teacher (DistillSleep paradigm)
    3) student_kd30s          (Privileged Multimodal 30s KD)
    4) student_hard5s         (Privileged Multimodal 5s Hard-Label KD)
  Then evaluates all 8 trained checkpoints (frozen zero-shot) across all 3 clinical PSG external cohorts:
    - HMC (151 nights)
    - CAP (108 nights, exact T006b timestamp + sub-epoch alignment)
    - UCDDB (25 clinical OSA nights, zero overlap with SleepFM SSC)
  Supports full incremental JSON & checkpoint resume on disconnect.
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
    pkgs = [
        "braindecode>=2.1.0",
        "mne",
        "wfdb",
        "h5py",
        "scikit-learn",
        "scipy",
        "pandas",
        "huggingface_hub",
        "safetensors",
        "awscli",
    ]
    print("[0/4] Installing/verifying dependencies ...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--upgrade", *pkgs],
        check=True,
    )


def main():
    t0_all = time.time()
    ensure_packages()

    import braindecode
    import h5py
    import mne
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import wfdb
    from braindecode.models import SleepFMStager
    from scipy.signal import butter, resample_poly, sosfiltfilt
    from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

    split_seed = 42  # Locked to T004 split
    extra_seeds = [123, 2026]
    n_p18_target = int(os.environ.get("N_P18", "300"))
    epochs_train = int(os.environ.get("EPOCHS", "40"))
    batch_size = int(os.environ.get("BATCH_SIZE", "8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(
        f"Env: gpu={gpu_name} | torch={torch.__version__} | braindecode={braindecode.__version__} "
        f"| split_seed={split_seed} | extra_seeds={extra_seeds} | EPOCHS={epochs_train}",
        flush=True,
    )

    root_work = os.environ.get("WORK_DIR", "/content")
    work_dir = os.path.join(root_work, "t008_work")
    p18_cache = os.path.join(work_dir, "cache_p18")
    tmp_dir = os.path.join(work_dir, "tmp_raw")
    ckpt_dir = os.path.join(root_work, "t008_ckpts")
    t1ch_ckpt = os.path.join(root_work, "teacher_1ch_big.pt")
    out_path = os.path.join(root_work, "t008_results.json")
    for d in [work_dir, p18_cache, tmp_dir, ckpt_dir]:
        os.makedirs(d, exist_ok=True)

    if not os.path.exists(t1ch_ckpt):
        raise FileNotFoundError(f"Missing uploaded T004 SingleChTeacherNet checkpoint: {t1ch_ckpt}")

    arms = [
        {"name": "student_scratch",        "w_ce": 1.0, "w_t1ch": 0.0, "w_kd30": 0.0, "w_hard5": 0.0},
        {"name": "student_kd_1ch_teacher", "w_ce": 1.0, "w_t1ch": 1.0, "w_kd30": 0.0, "w_hard5": 0.0},
        {"name": "student_kd30s",          "w_ce": 1.0, "w_t1ch": 0.0, "w_kd30": 1.0, "w_hard5": 0.0},
        {"name": "student_hard5s",         "w_ce": 1.0, "w_t1ch": 0.0, "w_kd30": 0.0, "w_hard5": 1.0},
    ]
    model_keys = [f"s{sd}_{a['name']}" for sd in extra_seeds for a in arms]

    results = {
        "config": {
            "version": "t008_v1_multiseed_robustness",
            "gpu": gpu_name,
            "split_seed": split_seed,
            "extra_seeds": extra_seeds,
            "n_p18_target": n_p18_target,
            "epochs_train": epochs_train,
            "batch_size": batch_size,
        },
        "stage": "init",
        "p18_meta": {},
        "models_meta": {},
        "hmc_per_subject": {k: [] for k in model_keys},
        "cap_per_subject": {k: [] for k in model_keys},
        "ucddb_per_subject": {k: [] for k in model_keys},
        "summary": {},
    }

    if os.path.exists(out_path):
        try:
            prev = json.load(open(out_path))
            for k in ["p18_meta", "models_meta", "hmc_per_subject", "cap_per_subject", "ucddb_per_subject"]:
                if prev.get(k):
                    results[k] = prev[k]
            print(
                f"  [RESUME] Loaded partial T008: trained={len(results['models_meta'])}/8 | "
                f"hmc={len(results['hmc_per_subject'][model_keys[0]])} | "
                f"cap={len(results['cap_per_subject'][model_keys[0]])} | "
                f"ucddb={len(results['ucddb_per_subject'][model_keys[0]])}",
                flush=True,
            )
        except Exception as exc:
            print(f"  [RESUME] Ignored previous JSON ({exc}).", flush=True)

    def save_results(stage_tag):
        results["stage"] = stage_tag
        results["elapsed_sec"] = round(time.time() - t0_all, 1)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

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

    def run_sleepfm_5s_and_30s(X_128, mods):
        ep_len = 30 * 128
        C, T = X_128.shape
        n_ep = T // ep_len
        n_times = n_ep * ep_len
        X = preprocess_sleepfm(X_128[:, :n_times], mods)
        model = SleepFMStager.from_pretrained(
            n_chans=C, n_outputs=5, n_times=n_times, sfreq=128, channel_modalities=list(mods)
        ).to(device).eval()
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
            logits = model(torch.from_numpy(X).unsqueeze(0).to(device))
            pp = F.softmax(logits.float(), dim=1).squeeze(0).cpu().numpy()
        p5 = pp.T.astype(np.float32)
        p30 = pp.reshape(5, n_ep, 6).mean(axis=2).T.astype(np.float32)
        del model
        return p5, p30, X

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
            "macro_f1": float(pf1.mean()),  # strict 5-class CM Macro-F1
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

    # ==================== Exact T004 Models ====================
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

    # ==================== STAGE 1: Stream-Cache PhysioNet 2018 (Locked T004 split_seed=42) ====================
    print("\n[1/4] Stage 1: Stream-caching PhysioNet 2018 (exact T004 seed=42 split) ...", flush=True)
    p18_bucket = "s3://physionet-open/challenge-2018/1.0.0"
    ls_out = subprocess.check_output(
        ["aws", "s3", "ls", "--no-sign-request", f"{p18_bucket}/training/"],
        text=True, timeout=120,
    )
    all_p18_ids = sorted(
        [line.strip().split()[-1].rstrip("/") for line in ls_out.splitlines() if "PRE " in line]
    )
    rng_split = random.Random(split_seed)
    shuffled_p18 = list(all_p18_ids)
    rng_split.shuffle(shuffled_p18)
    selected_p18 = shuffled_p18[:n_p18_target]

    p18_eeg_order = ["F4-M1", "C4-M1", "F3-M2", "C3-M2"]
    p18_full_order = [
        ("F3-M2", "BAS"), ("F4-M1", "BAS"), ("C3-M2", "BAS"), ("C4-M1", "BAS"),
        ("O1-M2", "BAS"), ("O2-M1", "BAS"), ("E1-M2", "BAS"),
        ("Chin1-Chin2", "EMG"), ("ABD", "RESP"), ("CHEST", "RESP"), ("AIRFLOW", "RESP"),
        ("ECG", "EKG"),
    ]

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

    p18_cached_ids = []
    t_s1 = time.time()
    all_trained = all(os.path.exists(os.path.join(ckpt_dir, f"{k}.pt")) for k in model_keys)

    if not all_trained:
        for idx, rec_id in enumerate(selected_p18, 1):
            npz_path = os.path.join(p18_cache, f"{rec_id}.npz")
            if os.path.exists(npz_path):
                p18_cached_ids.append(rec_id)
                continue
            rec_tmp = os.path.join(tmp_dir, rec_id)
            os.makedirs(rec_tmp, exist_ok=True)
            try:
                subprocess.run(
                    ["aws", "s3", "sync", "--no-sign-request", "--only-show-errors",
                     f"{p18_bucket}/training/{rec_id}/", rec_tmp],
                    check=True, timeout=300,
                )
                rec = wfdb.rdrecord(os.path.join(rec_tmp, rec_id))
                fs_orig = int(round(rec.fs))
                sig = np.nan_to_num(rec.p_signal.T.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                ch_to_idx = {c.strip(): i for i, c in enumerate(rec.sig_name)}

                sel_chs, sel_mods = [], []
                for cname, m in p18_full_order:
                    if cname in ch_to_idx:
                        sel_chs.append(cname)
                        sel_mods.append(m)
                if len(sel_chs) < 6 or not all(c in ch_to_idx for c in p18_eeg_order):
                    continue

                sub_sig = np.stack([sig[ch_to_idx[c]] for c in sel_chs], axis=0)
                if fs_orig == 200:
                    X_128 = resample_poly(sub_sig, up=16, down=25, axis=1).astype(np.float32)
                else:
                    g = math.gcd(128, fs_orig)
                    X_128 = resample_poly(sub_sig, up=128 // g, down=fs_orig // g, axis=1).astype(np.float32)

                p5, p30, X_proc = run_sleepfm_5s_and_30s(X_128, sel_mods)
                n_ep = len(p30)
                y30 = parse_p18_stages(os.path.join(rec_tmp, f"{rec_id}-arousal.mat"), n_ep, fs_orig=fs_orig)
                if float((y30 >= 0).mean()) < 0.3 or n_ep < 120:
                    continue

                sel_map = {c: i for i, c in enumerate(sel_chs)}
                X_stu = np.stack([X_proc[sel_map[c]] for c in p18_eeg_order], axis=0).astype(np.float16)
                np.savez_compressed(
                    npz_path,
                    x_eeg=X_stu,
                    p5=p5.astype(np.float16),
                    p30=p30.astype(np.float16),
                    y30=y30.astype(np.int8),
                )
                p18_cached_ids.append(rec_id)
                if idx % 30 == 0 or idx == len(selected_p18):
                    rate = idx / max(1.0, time.time() - t_s1)
                    print(f"  [P18 {idx}/{len(selected_p18)}] cached={len(p18_cached_ids)} | {rate*60:.1f} nights/min", flush=True)
            except Exception as exc:
                print(f"  [Err P18 {rec_id}] {exc}", flush=True)
            finally:
                shutil.rmtree(rec_tmp, ignore_errors=True)

        n_train = int(round(len(p18_cached_ids) * 0.8))
        p18_train_ids = p18_cached_ids[:n_train]
        p18_val_ids = p18_cached_ids[n_train:]
        results["p18_meta"] = {"n_cached": len(p18_cached_ids), "n_train": len(p18_train_ids), "n_val": len(p18_val_ids)}
        save_results("stage1_p18_cached")
        print(f"  Stage 1 done ({(time.time()-t_s1)/60:.1f}m): cached={len(p18_cached_ids)}", flush=True)

    # ==================== STAGE 2: Train 4 Core Arms x 2 Extra Seeds (123, 2026) ====================
    print("\n[2/4] Stage 2: Training 4 Core Arms x 2 Seeds (123, 2026) ...", flush=True)

    if not all_trained:
        def load_p18_split(id_list):
            items = []
            for rid in id_list:
                d = np.load(os.path.join(p18_cache, f"{rid}.npz"))
                items.append({
                    "id": rid,
                    "x": d["x_eeg"],
                    "p5": d["p5"],
                    "p30": d["p30"],
                    "y30": d["y30"],
                    "t1ch_p30": None,
                })
            return items

        train_data = load_p18_split(p18_train_ids)
        val_data = load_p18_split(p18_val_ids)

        # Compute frozen SingleChTeacherNet soft targets on P18 train (identical to T004)
        t1ch_model = SingleChTeacherNet().to(device).eval()
        t1ch_model.load_state_dict(torch.load(t1ch_ckpt, map_location=device))
        with torch.no_grad():
            for it in train_data:
                probs_acc = None
                for ci in range(it["x"].shape[0]):
                    x = torch.from_numpy(it["x"][ci : ci + 1].astype(np.float32)).unsqueeze(0).to(device)
                    with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
                        _, l30 = t1ch_model(x)
                    p = F.softmax(l30.float(), dim=1).squeeze(0).T.cpu().numpy()
                    probs_acc = p if probs_acc is None else (probs_acc + p)
                it["t1ch_p30"] = (probs_acc / it["x"].shape[0]).astype(np.float16)
        del t1ch_model
        print("  Computed frozen T004 SingleChTeacherNet targets on P18 train.", flush=True)

        def augment_1ch(x_np):
            scale = np.random.uniform(0.75, 1.25)
            x = x_np * scale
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

        def make_batch(batch_items, is_train=True):
            max_ep = max(len(it["y30"]) for it in batch_items)
            max_T = max_ep * 30 * 128
            max_p = max_ep * 6
            B = len(batch_items)
            X = np.zeros((B, 1, max_T), dtype=np.float32)
            Y30 = np.full((B, max_ep), -1, dtype=np.int64)
            P5 = np.zeros((B, max_p, 5), dtype=np.float32)
            P30 = np.zeros((B, max_ep, 5), dtype=np.float32)
            T1_P30 = np.zeros((B, max_ep, 5), dtype=np.float32)
            M5 = np.zeros((B, max_p), dtype=np.float32)
            for i, it in enumerate(batch_items):
                ch_i = np.random.randint(0, it["x"].shape[0]) if is_train else 0
                sig = it["x"][ch_i].astype(np.float32)
                if is_train:
                    sig = augment_1ch(sig)
                n_ep = len(it["y30"])
                n_T = min(len(sig), n_ep * 30 * 128)
                X[i, 0, :n_T] = sig[:n_T]
                Y30[i, :n_ep] = it["y30"]
                P5[i, : n_ep * 6] = it["p5"][: n_ep * 6].astype(np.float32)
                P30[i, :n_ep] = it["p30"][:n_ep].astype(np.float32)
                T1_P30[i, :n_ep] = it["t1ch_p30"][:n_ep].astype(np.float32)
                M5[i, : n_ep * 6] = 1.0
            return (
                torch.from_numpy(X).to(device),
                torch.from_numpy(Y30).to(device),
                torch.from_numpy(P5).to(device),
                torch.from_numpy(P30).to(device),
                torch.from_numpy(T1_P30).to(device),
                torch.from_numpy(M5).to(device),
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

        for sd in extra_seeds:
            for arm in arms:
                mkey = f"s{sd}_{arm['name']}"
                ckpt_path = os.path.join(ckpt_dir, f"{mkey}.pt")
                if os.path.exists(ckpt_path) and mkey in results["models_meta"]:
                    print(f"  [SKIP] {mkey} already trained.", flush=True)
                    continue

                print(f"\n  --- Training {mkey} (seed={sd}, {epochs_train} epochs) ---", flush=True)
                torch.manual_seed(sd)
                torch.cuda.manual_seed_all(sd)
                np.random.seed(sd)
                random.seed(sd)

                model = TinySleepEdgeNet().to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_train, eta_min=1e-5)

                best_val_f1, best_ep = -1.0, 0
                t_tr = time.time()
                for ep in range(1, epochs_train + 1):
                    model.train()
                    order = list(range(len(train_data)))
                    random.shuffle(order)
                    for i in range(0, len(order), batch_size):
                        batch_items = [train_data[j] for j in order[i : i + batch_size]]
                        X, Y30, P5, P30, T1_P30, M5 = make_batch(batch_items, is_train=True)
                        M30 = (Y30 >= 0).float()
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
                            l5, l30 = model(X)
                            loss = F.cross_entropy(l30, Y30, ignore_index=-1) * arm["w_ce"]
                            if arm["w_t1ch"] > 0:
                                loss = loss + arm["w_t1ch"] * kl_soft_loss(l30, T1_P30, M30, temp=2.0)
                            if arm["w_kd30"] > 0:
                                loss = loss + arm["w_kd30"] * kl_soft_loss(l30, P30, M30, temp=2.0)
                            if arm["w_hard5"] > 0:
                                loss = loss + arm["w_hard5"] * hard5s_ce_loss(l5, P5, M5)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                    sched.step()
                    if ep % 10 == 0 or ep == epochs_train:
                        vf1 = eval_model_on_val(model, val_data)
                        if vf1 > best_val_f1:
                            best_val_f1, best_ep = vf1, ep
                            torch.save(model.state_dict(), ckpt_path)
                        print(f"    [{mkey}] ep={ep:2d}/{epochs_train} | P18_val_F1={vf1:.4f} (best={best_val_f1:.4f} @ep{best_ep})", flush=True)

                results["models_meta"][mkey] = {
                    "seed": sd,
                    "arm": arm["name"],
                    "best_p18_val_f1": best_val_f1,
                    "best_epoch": best_ep,
                    "train_sec": round(time.time() - t_tr, 1),
                }
                save_results(f"stage2_trained_{mkey}")

        del train_data, val_data
        shutil.rmtree(p18_cache, ignore_errors=True)

    # Load all 8 trained models for zero-shot evaluation
    loaded_models = {}
    for k in model_keys:
        m = TinySleepEdgeNet().to(device).eval()
        m.load_state_dict(torch.load(os.path.join(ckpt_dir, f"{k}.pt"), map_location=device))
        loaded_models[k] = m
    print(f"  Loaded all {len(loaded_models)} trained multi-seed models on {device}.", flush=True)

    def eval_all_on_1ch(rec_id, prim_ch, sig_raw, sf_orig, y_true, target_dict, extra_meta=None):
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
                    row = {"sub": rec_id, "prim_ch": prim_ch, **ev}
                    if extra_meta:
                        row.update(extra_meta)
                    target_dict[k].append(row)

    # ==================== STAGE 3: Zero-Shot Eval on HMC (151), CAP (108), UCDDB (25) ====================
    # 3A: HMC (151 nights)
    print("\n[3/4] Stage 3A: Frozen Zero-Shot Eval on HMC (151 nights) ...", flush=True)
    hmc_bucket = "s3://physionet-open/hmc-sleep-staging/1.1/recordings"
    hmc_map = {"Sleep stage W": 0, "Sleep stage N1": 1, "Sleep stage N2": 2, "Sleep stage N3": 3, "Sleep stage R": 4}
    ls_hmc = subprocess.check_output(["aws", "s3", "ls", "--no-sign-request", f"{hmc_bucket}/"], text=True, timeout=120)
    hmc_ids = sorted({line.strip().split()[-1][:-4] for line in ls_hmc.splitlines() if line.strip().endswith(".edf") and "sleepscoring" not in line})
    done_hmc = {r["sub"] for r in results["hmc_per_subject"][model_keys[0]]}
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
            print(f"  [HMC {idx}/{len(hmc_ids)}] elapsed={(time.time()-t_h)/60:.1f}m", flush=True)
            save_results(f"stage3_hmc_{idx}")

    # 3B: CAP (108 nights, exact T006b timestamp alignment)
    print("\n[3/4] Stage 3B: Frozen Zero-Shot Eval on CAP (108 nights, exact timestamp alignment) ...", flush=True)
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

    done_cap = {r["sub"] for r in results["cap_per_subject"][model_keys[0]]}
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
            print(f"  [CAP {idx}/{len(cap_ids)}] elapsed={(time.time()-t_c)/60:.1f}m", flush=True)
            save_results(f"stage3_cap_{idx}")

    # 3C: UCDDB (25 clinical OSA nights)
    print("\n[3/4] Stage 3C: Frozen Zero-Shot Eval on UCDDB (25 OSA nights) ...", flush=True)
    ucd_bucket = "s3://physionet-open/ucddb/1.0.0"
    ls_ucd = subprocess.check_output(["aws", "s3", "ls", "--no-sign-request", f"{ucd_bucket}/"], text=True, timeout=120)
    ucd_recs = sorted([line.strip().split()[-1][:-4] for line in ls_ucd.splitlines() if line.strip().endswith(".rec")])
    ucd_stages = {line.strip().split()[-1].replace("_stage.txt", "") for line in ls_ucd.splitlines() if line.strip().endswith("_stage.txt")}
    ucd_ids = [rid for rid in ucd_recs if rid in ucd_stages]
    ucd_map = {0: 0, 1: 4, 2: 1, 3: 2, 4: 3, 5: 3, 6: -1, 7: -1}
    done_ucd = {r["sub"] for r in results["ucddb_per_subject"][model_keys[0]]}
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
    save_results("stage3_ucddb_done")

    # ==================== STAGE 4: Summary ====================
    print("\n[4/4] === T008 MULTI-SEED SUMMARY (SEEDS 123 & 2026) ===", flush=True)
    for cname, target_dict in [
        ("hmc", results["hmc_per_subject"]),
        ("cap", results["cap_per_subject"]),
        ("ucddb", results["ucddb_per_subject"]),
    ]:
        results["summary"][cname] = {}
        print(f"\n--- {cname.upper()} ---", flush=True)
        for k in model_keys:
            s = summarize_rows(target_dict[k])
            results["summary"][cname][k] = s
            if s:
                print(
                    f"  {k:28s} | N={s['n_nights']:3d} | SubF1={s['sub_macro_f1_mean']:.4f} | "
                    f"Kap={s['sub_kappa_mean']:.4f} | PoolF1={s['pool_macro_f1']:.4f} | ECE={s['sub_ece_mean']:.4f}",
                    flush=True,
                )

    save_results("completed")
    print(f"\nDone! Saved T008 multi-seed results to {out_path} in {(time.time()-t0_all)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
