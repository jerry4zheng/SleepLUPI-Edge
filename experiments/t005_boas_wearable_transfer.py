#!/usr/bin/env python3
"""
T005 (BOAS Wearable Headband Zero-Shot & Strict pid-Grouped 5-Fold Few-Shot Transfer):
  - Stage 1 (STRICT PURE-CPU BEFORE importing torch/CUDA to prevent fork deadlock):
      * Sync BOAS (OpenNeuro ds005555) participants.tsv + *headband*eeg.edf + *psg*events.tsv (128 nights / 108 unique pids).
      * Preprocess primary dry-electrode headband channel (HB_1) @ 128 Hz (0.3-35 Hz BP + per-night z-score, matching T004).
      * Run YASA Headband baseline across all 128 nights using multiprocessing spawn pool (4 workers).
  - Stage 2 (Frozen Zero-Shot Wearable Benchmark on all 128 BOAS nights):
      * Evaluate all 7 T004 checkpoints (680.5K SingleChTeacherNet + 6 matched 61.8K TinySleepEdgeNet arms) zero-shot on HB_1.
  - Stage 3 (Strict 5-Fold GroupKFold by pid + Few-Shot Label-Efficiency Curve: 10%, 25%, 100%):
      * For each fold & nested subject budget (10%, 25%, 100% of non-test pids, split 80/20 internally into train/val pids):
        Fine-tune identical 61,797-param TinySleepEdgeNet from 5 initializations:
          1) boas_from_scratch      : Random init
          2) ft_from_p18_scratch    : T004 student_scratch.pt
          3) ft_from_1ch_kd         : T004 student_kd_1ch_teacher.pt (DistillSleep single-ch KD transfer)
          4) ft_from_priv_kd30s     : T004 student_kd30s.pt (Privileged SleepFM FullPSG 30s soft KD)
          5) ft_from_priv_hard5s    : T004 student_hard5s.pt (Privileged SleepFM FullPSG 5s hard KD)
      * Zero pid leakage between train / internal-val / test. Save all per-night metrics, pids, folds, and 5x5 CMs.
"""

import concurrent.futures
import glob
import json
import multiprocessing as mp
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
import warnings

warnings.filterwarnings("ignore")


def ensure_packages():
    pkgs = [
        "mne",
        "yasa",
        "scikit-learn",
        "scipy",
        "pandas",
        "awscli",
    ]
    print("[0/3] Installing/verifying dependencies ...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--upgrade", *pkgs],
        check=True,
    )


def numeric_sub_key(name):
    m = re.search(r"(\d+)", str(name))
    return int(m.group(1)) if m else 999999


def _yasa_worker(args):
    """Run YASA on a single raw 1-channel headband EEG array in an isolated spawn CPU process."""
    rec_id, pid, prim_ch, sig_1ch, sfreq, y_h = args
    import warnings as _w
    _w.filterwarnings("ignore")
    import mne
    import numpy as np
    import yasa
    from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

    try:
        info = mne.create_info(ch_names=[prim_ch], sfreq=float(sfreq), ch_types=["eeg"])
        raw_1ch = mne.io.RawArray(sig_1ch[np.newaxis, :].astype(np.float64), info, verbose=False)
        sls = yasa.SleepStaging(raw_1ch, eeg_name=prim_ch)
        probs = None
        if hasattr(sls, "predict_proba"):
            df_p = sls.predict_proba()
            cols = [c for c in ["W", "N1", "N2", "N3", "R"] if c in df_p.columns]
            if len(cols) == 5:
                probs = df_p[cols].values
        if probs is None:
            hyp = sls.predict()
            df_p = hyp.proba if hasattr(hyp, "proba") else sls.proba
            if "WAKE" in df_p.columns:
                probs = df_p[["WAKE", "N1", "N2", "N3", "REM"]].values
            else:
                probs = df_p[["W", "N1", "N2", "N3", "R"]].values

        ny = min(len(y_h), len(probs))
        probs, y_true = probs[:ny], y_h[:ny]
        valid = (y_true >= 0) & (y_true < 5)
        probs, y_true = probs[valid], y_true[valid]
        if len(y_true) == 0:
            return rec_id, None
        y_pred = probs.argmax(axis=1)
        pf1 = f1_score(y_true, y_pred, labels=[0, 1, 2, 3, 4], average=None, zero_division=0)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4])
        n3_tot = int(cm[3].sum())
        n3_to_w = float(cm[3, 0] / n3_tot) if n3_tot > 0 else 0.0
        conf = probs.max(axis=1)
        acc_arr = (y_pred == y_true).astype(float)
        bins = np.linspace(0.0, 1.0, 16)
        ece = 0.0
        for i in range(15):
            m = (conf > bins[i]) & (conf <= bins[i + 1])
            if m.any():
                ece += np.abs(acc_arr[m].mean() - conf[m].mean()) * m.mean()
        return rec_id, {
            "sub": rec_id,
            "pid": pid,
            "prim_ch": prim_ch,
            "n_epochs": int(len(y_true)),
            "acc": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "kappa": float(cohen_kappa_score(y_true, y_pred)),
            "ece": float(ece),
            "f1_W": float(pf1[0]),
            "f1_N1": float(pf1[1]),
            "f1_N2": float(pf1[2]),
            "f1_N3": float(pf1[3]),
            "f1_REM": float(pf1[4]),
            "n3_to_w_rate": n3_to_w,
            "cm": cm.tolist(),
        }
    except Exception as exc:
        return rec_id, {"error": str(exc)}


def main():
    t0_all = time.time()
    ensure_packages()

    # Pure-CPU imports ONLY for Stage 1 (torch is intentionally imported AFTER Stage 1!)
    import mne
    import numpy as np
    import pandas as pd
    import yasa
    from scipy.signal import butter, sosfiltfilt
    from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

    seed = int(os.environ.get("SEED", "42"))
    ft_epochs = int(os.environ.get("FT_EPOCHS", "30"))
    batch_size = int(os.environ.get("BATCH_SIZE", "8"))
    n_folds = 5
    fracs = [0.10, 0.25, 1.00]

    random.seed(seed)
    np.random.seed(seed)

    root_work = os.environ.get("WORK_DIR", "/content")
    work_dir = os.path.join(root_work, "t005_work")
    raw_boas_dir = os.path.join(work_dir, "raw_boas")
    boas_cache = os.path.join(work_dir, "cache_boas")
    ckpt_dir = os.path.join(root_work, "t004_ckpts")
    ckpt_tar = os.path.join(root_work, "t004_ckpts.tar.gz")
    out_path = os.path.join(root_work, "t005_results.json")
    for d in [work_dir, raw_boas_dir, boas_cache, ckpt_dir]:
        os.makedirs(d, exist_ok=True)

    # Unpack T004 checkpoints tarball if uploaded as tar.gz
    if os.path.exists(ckpt_tar):
        print(f"  Unpacking {ckpt_tar} -> {ckpt_dir} ...", flush=True)
        with tarfile.open(ckpt_tar, "r:gz") as tf:
            tf.extractall(ckpt_dir)

    results = {
        "config": {
            "version": "t005_v1_boas_wearable_transfer",
            "seed": seed,
            "ft_epochs": ft_epochs,
            "batch_size": batch_size,
            "n_folds": n_folds,
            "fracs": fracs,
            "yasa_version": yasa.__version__,
        },
        "stage": "init",
        "boas_meta": {},
        "zeroshot_per_night": {
            "yasa_headband": [],
        },
        "fewshot_per_night": {},
        "fold_meta": {},
        "summary": {},
    }

    def save_results(stage_tag):
        results["stage"] = stage_tag
        results["elapsed_sec"] = round(time.time() - t0_all, 1)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    def bp_chan(x, fs, low, high):
        nyq = 0.5 * fs
        hi = min(high, nyq - 1.0)
        sos = butter(4, [low / nyq, hi / nyq], btype="bandpass", output="sos")
        return sosfiltfilt(sos, x.astype(np.float64)).astype(np.float32)

    def preprocess_1ch_eeg(x_128):
        x = bp_chan(x_128, 128.0, 0.3, 35.0)
        mean = float(x.mean())
        std = float(x.std()) + 1e-6
        return np.clip((x - mean) / std, -10.0, 10.0).astype(np.float32)

    def parse_boas_labels(ev_tsv_path):
        df = pd.read_csv(ev_tsv_path, sep="\t")
        label_col = (
            "stage_hum"
            if "stage_hum" in df.columns
            else [c for c in df.columns if "stage" in c.lower()][0]
        )
        str_map = {
            "W": 0, "Wake": 0, "WAKE": 0, "0": 0,
            "N1": 1, "1": 1,
            "N2": 2, "2": 2,
            "N3": 3, "3": 3, "N4": 3,
            "R": 4, "REM": 4, "4": 4, "5": 4,
        }
        y = []
        for v in df[label_col].values:
            if pd.isna(v):
                y.append(-1)
            else:
                s = str(v).strip().replace(".0", "")
                y.append(str_map.get(s, -1))
        return np.array(y, dtype=np.int8)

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
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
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
        n3_to_w_pool = float(cm_tot[3, 0] / cm_tot[3].sum()) if cm_tot[3].sum() > 0 else 0.0
        # Also compute participant-level (pid) aggregated macro_f1 & kappa
        pid_f1 = df.groupby("pid")["macro_f1"].mean() if "pid" in df.columns else df["macro_f1"]
        pid_kap = df.groupby("pid")["kappa"].mean() if "pid" in df.columns else df["kappa"]
        return {
            "n_nights": int(len(df)),
            "n_unique_pids": int(df["pid"].nunique()) if "pid" in df.columns else int(len(df)),
            "n_epochs_total": int(n_tot),
            "night_macro_f1_mean": float(df["macro_f1"].mean()),
            "night_macro_f1_std": float(df["macro_f1"].std(ddof=1)) if len(df) > 1 else 0.0,
            "pid_macro_f1_mean": float(pid_f1.mean()),
            "pid_macro_f1_std": float(pid_f1.std(ddof=1)) if len(pid_f1) > 1 else 0.0,
            "night_kappa_mean": float(df["kappa"].mean()),
            "pid_kappa_mean": float(pid_kap.mean()),
            "night_ece_mean": float(df["ece"].mean()),
            "pool_acc": float(po),
            "pool_macro_f1": float(pf1_pool.mean()),
            "pool_kappa": float(kap_pool),
            "pool_f1_W": float(pf1_pool[0]),
            "pool_f1_N1": float(pf1_pool[1]),
            "pool_f1_N2": float(pf1_pool[2]),
            "pool_f1_N3": float(pf1_pool[3]),
            "pool_f1_REM": float(pf1_pool[4]),
            "pool_n3_to_w_rate": n3_to_w_pool,
            "n3_flip_gt20_count": int((df["n3_to_w_rate"] > 0.20).sum()),
        }

    # ==================== STAGE 1: Pure-CPU BOAS Sync + Preprocess + Parallel YASA ====================
    print("\n[1/3] Stage 1 (Pure CPU, Pre-CUDA): Syncing BOAS headband EDF + events + participants.tsv ...", flush=True)
    t_s1 = time.time()
    subprocess.run(
        [
            "aws", "s3", "sync", "--no-sign-request", "--only-show-errors",
            "s3://openneuro.org/ds005555/", raw_boas_dir,
            "--exclude", "*",
            "--include", "participants.tsv",
            "--include", "*headband*eeg.edf",
            "--include", "*psg*events.tsv",
        ],
        check=True,
        timeout=900,
    )
    print(f"  S3 sync completed in {(time.time()-t_s1):.1f}s", flush=True)

    # Parse participants.tsv for exact pid mapping
    part_tsv = os.path.join(raw_boas_dir, "participants.tsv")
    df_part = pd.read_csv(part_tsv, sep="\t")
    print(f"  participants.tsv shape={df_part.shape}, columns={list(df_part.columns)}", flush=True)
    id_col = "participant_id" if "participant_id" in df_part.columns else df_part.columns[0]
    pid_col = "pid" if "pid" in df_part.columns else None
    if pid_col is None:
        raise RuntimeError(f"Expected 'pid' column in participants.tsv, got {list(df_part.columns)}")

    sub_to_pid = {}
    sub_num_to_pid = {}
    for _, row in df_part.iterrows():
        sid = str(row[id_col]).strip()
        pval = str(row[pid_col]).strip()
        sub_to_pid[sid] = pval
        sub_num_to_pid[numeric_sub_key(sid)] = pval

    sub_dirs = sorted(
        [d for d in os.listdir(raw_boas_dir) if d.startswith("sub-") and os.path.isdir(os.path.join(raw_boas_dir, d))],
        key=numeric_sub_key,
    )
    print(f"  Found {len(sub_dirs)} BOAS recording directories ({sub_dirs[0]} .. {sub_dirs[-1]})", flush=True)

    boas_records = []  # list of dicts: {sub, pid, prim_ch, npz_path}
    yasa_tasks = []
    skipped = []

    for idx, sub in enumerate(sub_dirs, 1):
        hb_edfs = sorted(glob.glob(os.path.join(raw_boas_dir, sub, "**", "*headband*eeg.edf"), recursive=True))
        ev_tsvs = sorted(glob.glob(os.path.join(raw_boas_dir, sub, "**", "*psg*events.tsv"), recursive=True))
        if not (hb_edfs and ev_tsvs):
            skipped.append({"sub": sub, "reason": "missing_hb_or_events"})
            continue

        pid = sub_to_pid.get(sub) or sub_num_to_pid.get(numeric_sub_key(sub))
        if not pid or pid.lower() == "nan":
            skipped.append({"sub": sub, "reason": "missing_pid"})
            continue

        try:
            y_true = parse_boas_labels(ev_tsvs[0])
            raw_hb = mne.io.read_raw_edf(hb_edfs[0], preload=True, verbose=False)
            hb_chs = [c for c in raw_hb.ch_names if "HB" in c.upper() and "IMU" not in c.upper()]
            if not hb_chs:
                hb_chs = [raw_hb.ch_names[0]]
            prim_ch = hb_chs[0]

            # Raw un-zscored signal for YASA
            sig_yasa = raw_hb.get_data(picks=[prim_ch])[0].astype(np.float32)
            sf_orig = float(raw_hb.info["sfreq"])

            # Preprocessed 128 Hz signal matching T004 student input
            raw_128 = raw_hb.copy().pick([prim_ch]).resample(128, verbose=False)
            x_128 = raw_128.get_data()[0].astype(np.float32)
            ep_len = 30 * 128
            n_ep_sig = len(x_128) // ep_len
            n_ep = min(n_ep_sig, len(y_true))
            if n_ep < 120 or float((y_true[:n_ep] >= 0).mean()) < 0.3:
                skipped.append({"sub": sub, "reason": f"short_or_invalid_n_ep={n_ep}"})
                continue

            x_proc = preprocess_1ch_eeg(x_128[: n_ep * ep_len])
            npz_path = os.path.join(boas_cache, f"{sub}.npz")
            np.savez_compressed(
                npz_path,
                x_hb1=x_proc[np.newaxis, :].astype(np.float16),
                y30=y_true[:n_ep].astype(np.int8),
            )
            boas_records.append({
                "sub": sub,
                "pid": pid,
                "prim_ch": prim_ch,
                "n_ep": int(n_ep),
                "npz_path": npz_path,
            })
            yasa_tasks.append((sub, pid, prim_ch, sig_yasa, sf_orig, y_true[:n_ep].copy()))
        except Exception as exc:
            skipped.append({"sub": sub, "reason": str(exc)})

        if idx % 32 == 0 or idx == len(sub_dirs):
            print(f"  [BOAS preprocess {idx}/{len(sub_dirs)}] cached={len(boas_records)}, skipped={len(skipped)}", flush=True)

    # Run YASA Headband in 4-worker spawn pool BEFORE importing torch/CUDA
    print(f"  Running YASA Headband across {len(yasa_tasks)} nights (4-worker spawn pool, pre-CUDA) ...", flush=True)
    t_yasa = time.time()
    # Run sequentially to avoid multiprocessing pickle issues in __main__ (128 nights take ~5-6 min).
    done_cnt = 0
    for t in yasa_tasks:
        rid, res = _yasa_worker(t)
        done_cnt += 1
        if res is not None and "error" not in res:
            results["zeroshot_per_night"]["yasa_headband"].append(res)
        elif res is not None and "error" in res:
            print(f"  [YASA Err {rid}] {res['error']}", flush=True)
        if done_cnt % 32 == 0 or done_cnt == len(yasa_tasks):
            print(f"  [YASA {done_cnt}/{len(yasa_tasks)}] elapsed={(time.time()-t_yasa):.1f}s", flush=True)
    results["zeroshot_per_night"]["yasa_headband"].sort(key=lambda r: numeric_sub_key(r["sub"]))

    # Free raw EDFs now that compact .npz cache is complete
    shutil.rmtree(raw_boas_dir, ignore_errors=True)

    # Record exact BOAS pid metadata
    pid_counts = {}
    for rec in boas_records:
        pid_counts[rec["pid"]] = pid_counts.get(rec["pid"], 0) + 1
    results["boas_meta"] = {
        "n_nights_cached": len(boas_records),
        "n_unique_pids": len(pid_counts),
        "n_repeat_pids": sum(1 for c in pid_counts.values() if c > 1),
        "max_nights_per_pid": max(pid_counts.values()) if pid_counts else 0,
        "skipped": skipped,
        "yasa_done": len(results["zeroshot_per_night"]["yasa_headband"]),
    }
    save_results("stage1_boas_cached_yasa")
    y_sum = summarize_rows(results["zeroshot_per_night"]["yasa_headband"])
    print(
        f"  Stage 1 done ({(time.time()-t_s1)/60:.1f}m): nights={len(boas_records)}, unique_pids={len(pid_counts)}, "
        f"repeat_pids={results['boas_meta']['n_repeat_pids']} | "
        f"YASA_HB NightF1={y_sum.get('night_macro_f1_mean', 0):.4f}, PidF1={y_sum.get('pid_macro_f1_mean', 0):.4f}, "
        f"Kap={y_sum.get('night_kappa_mean', 0):.4f}",
        flush=True,
    )

    # ==================== STAGE 2: GPU Zero-Shot Evaluation of T004 Models ====================
    print("\n[2/3] Stage 2 (GPU): Zero-Shot Evaluation of T004 Models on All BOAS Headband Nights ...", flush=True)
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    results["config"]["gpu"] = gpu_name
    results["config"]["torch_version"] = torch.__version__
    print(f"  GPU={gpu_name} | torch={torch.__version__}", flush=True)

    # Exact model architectures from T004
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

    # Load all BOAS cached items into RAM (~128 * 3.5 MB ≈ 450 MB)
    boas_items = []
    for rec in boas_records:
        d = np.load(rec["npz_path"])
        boas_items.append({
            "sub": rec["sub"],
            "pid": rec["pid"],
            "prim_ch": rec["prim_ch"],
            "x": d["x_hb1"],   # (1, T) float16
            "y30": d["y30"],   # (n_ep,) int8
        })

    def eval_model_on_items(model, items, extra_meta=None):
        model.eval()
        rows = []
        with torch.no_grad():
            for it in items:
                x = torch.from_numpy(it["x"].astype(np.float32)).unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
                    _, l30 = model(x)
                probs = F.softmax(l30.float(), dim=1).squeeze(0).T.cpu().numpy()
                n = min(len(probs), len(it["y30"]))
                ev = eval_preds(probs[:n], it["y30"][:n])
                if ev is not None:
                    row = {"sub": it["sub"], "pid": it["pid"], "prim_ch": it["prim_ch"], **ev}
                    if extra_meta:
                        row.update(extra_meta)
                    rows.append(row)
        return rows

    zs_ckpts = [
        ("zs_teacher_1ch_big", SingleChTeacherNet, os.path.join(ckpt_dir, "teacher_1ch_big.pt")),
        ("zs_student_scratch", TinySleepEdgeNet, os.path.join(ckpt_dir, "student_scratch.pt")),
        ("zs_student_kd_1ch_teacher", TinySleepEdgeNet, os.path.join(ckpt_dir, "student_kd_1ch_teacher.pt")),
        ("zs_student_kd30s", TinySleepEdgeNet, os.path.join(ckpt_dir, "student_kd30s.pt")),
        ("zs_student_hard5s", TinySleepEdgeNet, os.path.join(ckpt_dir, "student_hard5s.pt")),
        ("zs_ours_kd5s", TinySleepEdgeNet, os.path.join(ckpt_dir, "ours_kd5s.pt")),
        ("zs_ours_full", TinySleepEdgeNet, os.path.join(ckpt_dir, "ours_full.pt")),
    ]

    for arm_name, cls, path in zs_ckpts:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing T004 checkpoint: {path}")
        model = cls().to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        rows = eval_model_on_items(model, boas_items)
        results["zeroshot_per_night"][arm_name] = rows
        s = summarize_rows(rows)
        print(
            f"  [ZS] {arm_name:26s} | N={s['n_nights']:3d} ({s['n_unique_pids']} pids) "
            f"| NightF1={s['night_macro_f1_mean']:.4f} | PidF1={s['pid_macro_f1_mean']:.4f} "
            f"| Kap={s['night_kappa_mean']:.4f} | ECE={s['night_ece_mean']:.4f} "
            f"| N3={s['pool_f1_N3']:.3f} | REM={s['pool_f1_REM']:.3f} | N3->W={s['pool_n3_to_w_rate']:.1%}",
            flush=True,
        )

    save_results("stage2_zeroshot_done")

    # ==================== STAGE 3: Strict 5-Fold pid-Grouped Few-Shot Transfer ====================
    print("\n[3/3] Stage 3: Strict 5-Fold pid-Grouped Transfer (10% / 25% / 100% Label Efficiency) ...", flush=True)

    # Deterministic balanced 5-fold split over unique pids
    unique_pids = sorted(pid_counts.keys())
    rng_fold = random.Random(seed)
    shuffled_pids = list(unique_pids)
    rng_fold.shuffle(shuffled_pids)
    fold_test_pids = [set(shuffled_pids[k::n_folds]) for k in range(n_folds)]

    # Verify disjointness and full coverage
    assert sum(len(s) for s in fold_test_pids) == len(unique_pids), "pid fold count mismatch"
    for i in range(n_folds):
        for j in range(i + 1, n_folds):
            assert fold_test_pids[i].isdisjoint(fold_test_pids[j]), "pid overlap across folds!"

    ft_arms = [
        {"name": "boas_from_scratch",    "ckpt": None, "lr": 1.2e-3},
        {"name": "ft_from_p18_scratch",  "ckpt": os.path.join(ckpt_dir, "student_scratch.pt"), "lr": 5.0e-4},
        {"name": "ft_from_1ch_kd",       "ckpt": os.path.join(ckpt_dir, "student_kd_1ch_teacher.pt"), "lr": 5.0e-4},
        {"name": "ft_from_priv_kd30s",   "ckpt": os.path.join(ckpt_dir, "student_kd30s.pt"), "lr": 5.0e-4},
        {"name": "ft_from_priv_hard5s",  "ckpt": os.path.join(ckpt_dir, "student_hard5s.pt"), "lr": 5.0e-4},
    ]

    for frac in fracs:
        fk = f"frac_{int(round(frac * 100))}"
        results["fewshot_per_night"][fk] = {arm["name"]: [] for arm in ft_arms}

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
        B = len(batch_items)
        X = np.zeros((B, 1, max_T), dtype=np.float32)
        Y30 = np.full((B, max_ep), -1, dtype=np.int64)
        for i, it in enumerate(batch_items):
            sig = it["x"][0].astype(np.float32)
            if is_train:
                sig = augment_1ch(sig)
            n_ep = len(it["y30"])
            n_T = min(len(sig), n_ep * 30 * 128)
            X[i, 0, :n_T] = sig[:n_T]
            Y30[i, :n_ep] = it["y30"]
        return torch.from_numpy(X).to(device), torch.from_numpy(Y30).to(device)

    t_s3 = time.time()
    for fold in range(n_folds):
        t_fold = time.time()
        test_pids = fold_test_pids[fold]
        pool_pids = sorted([p for p in unique_pids if p not in test_pids])
        rng_sub = random.Random(seed + 100 * fold)
        rng_sub.shuffle(pool_pids)

        test_items = [it for it in boas_items if it["pid"] in test_pids]
        results["fold_meta"][f"fold_{fold}"] = {
            "n_test_pids": len(test_pids),
            "n_test_nights": len(test_items),
            "budgets": {},
        }

        for frac in fracs:
            fk = f"frac_{int(round(frac * 100))}"
            n_budget = max(8, int(round(len(pool_pids) * frac)))
            budget_pids = pool_pids[:n_budget]  # strictly nested: 10% ⊂ 25% ⊂ 100%
            n_val = max(2, int(round(len(budget_pids) * 0.20)))
            val_pids = set(budget_pids[:n_val])
            train_pids = set(budget_pids[n_val:])

            assert train_pids.isdisjoint(val_pids), "train/val pid overlap!"
            assert train_pids.isdisjoint(test_pids), "train/test pid overlap!"
            assert val_pids.isdisjoint(test_pids), "val/test pid overlap!"

            tr_items = [it for it in boas_items if it["pid"] in train_pids]
            va_items = [it for it in boas_items if it["pid"] in val_pids]

            results["fold_meta"][f"fold_{fold}"]["budgets"][fk] = {
                "n_budget_pids": len(budget_pids),
                "n_train_pids": len(train_pids),
                "n_val_pids": len(val_pids),
                "n_train_nights": len(tr_items),
                "n_val_nights": len(va_items),
            }

            for arm in ft_arms:
                arm_name = arm["name"]
                run_seed = seed + fold * 1000 + int(round(frac * 100))
                random.seed(run_seed)
                np.random.seed(run_seed)
                torch.manual_seed(run_seed)
                torch.cuda.manual_seed_all(run_seed)

                model = TinySleepEdgeNet().to(device)
                if arm["ckpt"] is not None:
                    model.load_state_dict(torch.load(arm["ckpt"], map_location=device))

                opt = torch.optim.AdamW(model.parameters(), lr=arm["lr"], weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ft_epochs, eta_min=1e-5)

                # Evaluate epoch 0 on internal val so fine-tuning never regresses on tiny budgets
                best_val_f1 = -1.0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if arm["ckpt"] is not None:
                    v0 = eval_model_on_items(model, va_items)
                    if v0:
                        best_val_f1 = float(np.mean([r["macro_f1"] for r in v0]))

                eff_bs = min(batch_size, len(tr_items))
                for ep in range(1, ft_epochs + 1):
                    model.train()
                    order = list(range(len(tr_items)))
                    random.shuffle(order)
                    for i in range(0, len(order), eff_bs):
                        b_items = [tr_items[j] for j in order[i : i + eff_bs]]
                        X, Y30 = make_batch(b_items, is_train=True)
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
                            _, l30 = model(X)
                            loss = F.cross_entropy(l30, Y30, ignore_index=-1)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                    sched.step()

                    if ep % 3 == 0 or ep == ft_epochs:
                        v_rows = eval_model_on_items(model, va_items)
                        vf1 = float(np.mean([r["macro_f1"] for r in v_rows])) if v_rows else -1.0
                        if vf1 > best_val_f1:
                            best_val_f1 = vf1
                            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

                model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                te_rows = eval_model_on_items(
                    model,
                    test_items,
                    extra_meta={"fold": fold, "frac": fk, "best_val_f1": round(best_val_f1, 4)},
                )
                results["fewshot_per_night"][fk][arm_name].extend(te_rows)

        print(f"  [Fold {fold}/{n_folds-1} done in {(time.time()-t_fold):.1f}s]", flush=True)
        for frac in fracs:
            fk = f"frac_{int(round(frac * 100))}"
            line_parts = []
            for arm in ft_arms:
                an = arm["name"]
                f_rows = [r for r in results["fewshot_per_night"][fk][an] if r["fold"] == fold]
                mf1 = float(np.mean([r["macro_f1"] for r in f_rows])) if f_rows else 0.0
                line_parts.append(f"{an}={mf1:.3f}")
            print(f"    {fk}: " + " | ".join(line_parts), flush=True)
        save_results(f"stage3_fold_{fold}_done")

    # ==================== FINAL SUMMARY ====================
    print("\n=== T005 BOAS WEARABLE SUMMARY (Zero-Shot & 5-Fold pid-Grouped Transfer) ===", flush=True)
    results["summary"]["zeroshot"] = {}
    for k, rows in results["zeroshot_per_night"].items():
        s = summarize_rows(rows)
        results["summary"]["zeroshot"][k] = s
        if s:
            print(
                f"  [ZS] {k:26s} | N={s['n_nights']:3d} ({s['n_unique_pids']} pids) "
                f"| NightF1={s['night_macro_f1_mean']:.4f}±{s['night_macro_f1_std']:.4f} "
                f"| PidF1={s['pid_macro_f1_mean']:.4f} | Kap={s['night_kappa_mean']:.4f} "
                f"| ECE={s['night_ece_mean']:.4f} | N3={s['pool_f1_N3']:.3f} | REM={s['pool_f1_REM']:.3f} | N3->W={s['pool_n3_to_w_rate']:.1%}",
                flush=True,
            )

    results["summary"]["fewshot"] = {}
    for frac in fracs:
        fk = f"frac_{int(round(frac * 100))}"
        results["summary"]["fewshot"][fk] = {}
        print(f"\n  --- 5-Fold pid-Grouped Transfer ({fk}) ---", flush=True)
        for arm in ft_arms:
            an = arm["name"]
            rows = results["fewshot_per_night"][fk][an]
            s = summarize_rows(rows)
            results["summary"]["fewshot"][fk][an] = s
            if s:
                print(
                    f"  [{fk}] {an:22s} | N={s['n_nights']:3d} ({s['n_unique_pids']} pids) "
                    f"| NightF1={s['night_macro_f1_mean']:.4f}±{s['night_macro_f1_std']:.4f} "
                    f"| PidF1={s['pid_macro_f1_mean']:.4f} | Kap={s['night_kappa_mean']:.4f} "
                    f"| ECE={s['night_ece_mean']:.4f} | N3={s['pool_f1_N3']:.3f} | REM={s['pool_f1_REM']:.3f}",
                    flush=True,
                )

    save_results("completed")
    print(f"\nDone! Saved T005 results to {out_path} in {(time.time()-t0_all)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
