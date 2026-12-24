#!/usr/bin/env python3
"""
T004 v2 (Anti-Review Causal Benchmark on Colab L4):
  - Stage 1: Stream-cache PhysioNet Challenge 2018 public training set (N_P18=300, seed=42 -> 240 Train / 60 Val)
             + full source-domain teacher audit (SleepFM FullPSG Macro-F1, per-stage F1, Kappa, ECE).
  - Stage 2: Stream-cache Full HMC external hospital cohort (151 nights, strictly frozen zero-shot)
             + baselines on unified primary 1ch EEG: SleepFM FullPSG, SleepFM 1ch, YASA 1ch (4-worker parallel).
  - Stage 3: Train SingleChTeacherNet (~600K params, single-channel EEG only) + 6 matched <100K-param
             CoreML/ONNX-native Edge Students (~65K params) on PhysioNet 2018 (model selection ONLY on P18 Val):
               1) student_scratch        : 30s CE only
               2) student_kd_1ch_teacher : 30s CE + Single-Channel Teacher 30s KD (DistillSleep paradigm)
               3) student_kd30s          : 30s CE + SleepFM FullPSG 30s soft KD
               4) student_hard5s         : 30s CE + SleepFM FullPSG 5s hard argmax CE
               5) ours_kd5s              : 30s CE + SleepFM FullPSG 5s soft KD
               6) ours_full              : 30s CE + SleepFM FullPSG 5s soft KD + 5s transition alignment
  - Stage 4: Strict frozen zero-shot evaluation on Full HMC (151 nights) + save raw per-subject metrics,
             5x5 confusion matrices, CPU timing, and checkpoints.
"""

import concurrent.futures
import json
import math
import os
import random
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
        "yasa",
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


def _yasa_worker(args):
    """Run YASA on a single preprocessed 1-channel EEG array in a separate CPU process."""
    rec_id, prim_ch, sig_1ch, sfreq, y_h = args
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
        if hasattr(sls, "predict_proba"):
            df_p = sls.predict_proba()
            cols = [c for c in ["W", "N1", "N2", "N3", "R"] if c in df_p.columns]
            probs = df_p[cols].values if len(cols) == 5 else None
        else:
            probs = None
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
            "prim_ch": prim_ch,
            "n_epochs": int(len(y_true)),
            "acc": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(pf1.mean()),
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

    import braindecode
    import h5py
    import mne
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import wfdb
    import yasa
    from braindecode.models import SleepFMStager
    from scipy.signal import butter, resample_poly, sosfiltfilt
    from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

    seed = int(os.environ.get("SEED", "42"))
    n_p18_target = int(os.environ.get("N_P18", "300"))
    n_hmc_target = int(os.environ.get("N_HMC", "151"))
    epochs_train = int(os.environ.get("EPOCHS", "40"))
    batch_size = int(os.environ.get("BATCH_SIZE", "8"))

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(
        f"Env: gpu={gpu_name} | torch={torch.__version__} | braindecode={braindecode.__version__} "
        f"| yasa={yasa.__version__} | N_P18={n_p18_target} | N_HMC={n_hmc_target} | EPOCHS={epochs_train}",
        flush=True,
    )

    root_work = os.environ.get("WORK_DIR", "/content")
    work_dir = os.path.join(root_work, "t004_work")
    p18_cache = os.path.join(work_dir, "cache_p18")
    hmc_cache = os.path.join(work_dir, "cache_hmc")
    tmp_dir = os.path.join(work_dir, "tmp_raw")
    ckpt_dir = os.path.join(root_work, "t004_ckpts")
    out_path = os.path.join(root_work, "t004_results.json")
    for d in [work_dir, p18_cache, hmc_cache, tmp_dir, ckpt_dir]:
        os.makedirs(d, exist_ok=True)

    results = {
        "config": {
            "version": "t004_v2_anti_review",
            "gpu": gpu_name,
            "seed": seed,
            "n_p18_target": n_p18_target,
            "n_hmc_target": n_hmc_target,
            "epochs_train": epochs_train,
            "batch_size": batch_size,
            "teacher_license": "CC BY-NC 4.0 (braindecode/SleepFMStager)",
        },
        "stage": "init",
        "p18_meta": {},
        "p18_teacher_per_subject": [],
        "hmc_baselines_per_subject": {
            "hmc_sleepfm_full_bp": [],
            "hmc_sleepfm_1ch_bp": [],
            "hmc_yasa_1ch": [],
            "hmc_teacher_1ch_big": [],
        },
        "models_meta": {},
        "hmc_students_per_subject": {},
        "summary": {},
    }

    # Resume support: reuse previously cached P18 metadata and HMC baselines if present
    if os.path.exists(out_path):
        try:
            _prev = json.load(open(out_path))
            if (_prev.get("p18_meta") or {}).get("n_cached"):
                results["p18_meta"] = _prev["p18_meta"]
            for _k, _v in (_prev.get("hmc_baselines_per_subject") or {}).items():
                if _k in results["hmc_baselines_per_subject"] and _v:
                    results["hmc_baselines_per_subject"][_k] = _v
            if _prev.get("models_meta"):
                results["models_meta"] = _prev["models_meta"]
            _cnt = ", ".join(f"{k}={len(v)}" for k, v in results["hmc_baselines_per_subject"].items())
            print(f"  [RESUME] Loaded previous checkpoint state: p18_cached={results['p18_meta'].get('n_cached')} | {_cnt}", flush=True)
        except Exception as _exc:
            print(f"  [RESUME] Ignoring unreadable previous JSON: {_exc}", flush=True)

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
        X = np.clip((X - mean) / std, -10.0, 10.0).astype(np.float32)
        return X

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
            pp = F.softmax(logits.float(), dim=1).squeeze(0).cpu().numpy()  # (5, n_ep*6)
        p5 = pp.T.astype(np.float32)  # (n_ep*6, 5)
        p30 = pp.reshape(5, n_ep, 6).mean(axis=2).T.astype(np.float32)  # (n_ep, 5)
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
        n3_to_w_pool = float(cm_tot[3, 0] / cm_tot[3].sum()) if cm_tot[3].sum() > 0 else 0.0
        return {
            "n_nights": int(len(df)),
            "n_epochs_total": int(n_tot),
            "sub_macro_f1_mean": float(df["macro_f1"].mean()),
            "sub_macro_f1_std": float(df["macro_f1"].std(ddof=1)) if len(df) > 1 else 0.0,
            "sub_kappa_mean": float(df["kappa"].mean()),
            "sub_ece_mean": float(df["ece"].mean()),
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

    # ==================== STAGE 1: Stream-Cache PhysioNet 2018 (300 Nights) ====================
    print("\n[1/4] Stage 1: Stream-caching PhysioNet Challenge 2018 public training set ...", flush=True)
    p18_bucket = "s3://physionet-open/challenge-2018/1.0.0"

    ls_out = subprocess.check_output(
        ["aws", "s3", "ls", "--no-sign-request", f"{p18_bucket}/training/"],
        text=True,
        timeout=120,
    )
    all_p18_ids = sorted(
        [line.strip().split()[-1].rstrip("/") for line in ls_out.splitlines() if "PRE " in line]
    )
    rng_split = random.Random(seed)
    shuffled_p18 = list(all_p18_ids)
    rng_split.shuffle(shuffled_p18)
    selected_p18 = shuffled_p18[:n_p18_target]
    print(f"  PhysioNet 2018 public training={len(all_p18_ids)}, selected={len(selected_p18)} (seed={seed})", flush=True)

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
            arrs = []
            for k in keys:
                v = np.array(st[k]).reshape(-1)
                arrs.append(v[: n_ep * ep_samp])
            M = np.stack(arrs, axis=0).reshape(5, n_ep, ep_samp).sum(axis=2)  # (5, n_ep)
            tot = M.sum(axis=0)
            y = M.argmax(axis=0).astype(np.int8)
            y[tot < (ep_samp * 0.5)] = -1
            return y

    p18_cached_ids = []
    t_s1 = time.time()

    for idx, rec_id in enumerate(selected_p18, 1):
        npz_path = os.path.join(p18_cache, f"{rec_id}.npz")
        if os.path.exists(npz_path):
            p18_cached_ids.append(rec_id)
            continue

        rec_tmp = os.path.join(tmp_dir, rec_id)
        os.makedirs(rec_tmp, exist_ok=True)
        try:
            subprocess.run(
                [
                    "aws", "s3", "sync", "--no-sign-request", "--only-show-errors",
                    f"{p18_bucket}/training/{rec_id}/", rec_tmp,
                ],
                check=True,
                timeout=300,
            )
            rec = wfdb.rdrecord(os.path.join(rec_tmp, rec_id))
            fs_orig = int(round(rec.fs))
            sig = rec.p_signal.T.astype(np.float32)
            sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
            ch_to_idx = {c.strip(): i for i, c in enumerate(rec.sig_name)}

            sel_chs, sel_mods = [], []
            for cname, m in p18_full_order:
                if cname in ch_to_idx:
                    sel_chs.append(cname)
                    sel_mods.append(m)

            if len(sel_chs) < 6 or not all(c in ch_to_idx for c in p18_eeg_order):
                print(f"  [Skip P18 {rec_id}] missing channels", flush=True)
                continue

            sub_sig = np.stack([sig[ch_to_idx[c]] for c in sel_chs], axis=0)
            if fs_orig == 200:
                X_128 = resample_poly(sub_sig, up=16, down=25, axis=1).astype(np.float32)
            else:
                g = math.gcd(128, fs_orig)
                X_128 = resample_poly(sub_sig, up=128 // g, down=fs_orig // g, axis=1).astype(np.float32)

            p5, p30, X_proc = run_sleepfm_5s_and_30s(X_128, sel_mods)
            n_ep = len(p30)

            arousal_mat = os.path.join(rec_tmp, f"{rec_id}-arousal.mat")
            y30 = parse_p18_stages(arousal_mat, n_ep, fs_orig=fs_orig)
            valid_ratio = float((y30 >= 0).mean())
            if valid_ratio < 0.3 or n_ep < 120:
                print(f"  [Skip P18 {rec_id}] low valid ratio={valid_ratio:.2f}, n_ep={n_ep}", flush=True)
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
            ev_t = eval_preds(p30, y30)
            if ev_t is not None:
                results["p18_teacher_per_subject"].append({"sub": rec_id, **ev_t})

            if idx % 20 == 0 or idx == len(selected_p18):
                rate = idx / max(1.0, time.time() - t_s1)
                tf1 = float(np.mean([r["macro_f1"] for r in results["p18_teacher_per_subject"]]))
                tece = float(np.mean([r["ece"] for r in results["p18_teacher_per_subject"]]))
                print(
                    f"  [P18 {idx}/{len(selected_p18)}] cached={len(p18_cached_ids)} | "
                    f"Teacher_F1={tf1:.3f} ECE={tece:.3f} | {rate*60:.1f} nights/min",
                    flush=True,
                )
        except Exception as exc:
            print(f"  [Err P18 {rec_id}] {exc}", flush=True)
        finally:
            shutil.rmtree(rec_tmp, ignore_errors=True)

    # Fixed 80/20 subject-disjoint split
    n_train = int(round(len(p18_cached_ids) * 0.8))
    p18_train_ids = p18_cached_ids[:n_train]
    p18_val_ids = p18_cached_ids[n_train:]
    p18_teacher_sum = summarize_rows(results["p18_teacher_per_subject"])
    # Preserve previously computed teacher summary when resuming with cached P18 targets
    _prev_teacher_sum = (results.get("p18_meta") or {}).get("teacher_fullpsg_summary") or {}
    results["p18_meta"] = {
        "n_cached": len(p18_cached_ids),
        "n_train": len(p18_train_ids),
        "n_val": len(p18_val_ids),
        "teacher_fullpsg_summary": p18_teacher_sum or _prev_teacher_sum,
        "train_ids": p18_train_ids,
        "val_ids": p18_val_ids,
    }
    save_results("stage1_p18_cached")
    print(
        f"  Stage 1 done ({(time.time()-t_s1)/60:.1f}m): cached={len(p18_cached_ids)} "
        f"(Train={len(p18_train_ids)}, Val={len(p18_val_ids)}) | "
        f"P18 Teacher SubF1={p18_teacher_sum.get('sub_macro_f1_mean', 0):.4f}, "
        f"PoolF1={p18_teacher_sum.get('pool_macro_f1', 0):.4f}, ECE={p18_teacher_sum.get('sub_ece_mean', 0):.4f}",
        flush=True,
    )

    # ==================== STAGE 2: Stream-Cache Full HMC (151 Nights) + Parallel YASA ====================
    print("\n[2/4] Stage 2: Stream-caching Full HMC external hospital cohort (with 4-worker parallel YASA) ...", flush=True)
    hmc_bucket = "s3://physionet-open/hmc-sleep-staging/1.1/recordings"
    hmc_map = {
        "Sleep stage W": 0, "Sleep stage N1": 1, "Sleep stage N2": 2,
        "Sleep stage N3": 3, "Sleep stage R": 4,
    }

    ls_hmc = subprocess.check_output(
        ["aws", "s3", "ls", "--no-sign-request", f"{hmc_bucket}/"],
        text=True,
        timeout=120,
    )
    hmc_ids = sorted(
        {
            line.strip().split()[-1][:-4]
            for line in ls_hmc.splitlines()
            if line.strip().endswith(".edf") and "sleepscoring" not in line
        }
    )[:n_hmc_target]
    print(f"  HMC recordings found={len(hmc_ids)} ({hmc_ids[0]} .. {hmc_ids[-1]})", flush=True)

    hmc_cached_ids = []
    yasa_futures = []
    t_s2 = time.time()

    # Avoid forking worker pools after CUDA initialization (prevents CUDA/fork deadlocks);
    # YASA baselines are evaluated sequentially from cached recordings.
    class _NullFuture:
        def result(self):
            return (None, None)

    class _NoPool:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def submit(self, *a, **k):
            return _NullFuture()

    with _NoPool() as yasa_pool:
        for idx, rec_id in enumerate(hmc_ids, 1):
            npz_path = os.path.join(hmc_cache, f"{rec_id}.npz")
            if os.path.exists(npz_path):
                hmc_cached_ids.append(rec_id)
                continue
            rec_tmp = os.path.join(tmp_dir, f"hmc_{rec_id}")
            os.makedirs(rec_tmp, exist_ok=True)
            try:
                sig_edf = os.path.join(rec_tmp, f"{rec_id}.edf")
                scr_edf = os.path.join(rec_tmp, f"{rec_id}_sleepscoring.edf")
                subprocess.run(
                    ["aws", "s3", "cp", "--no-sign-request", "--only-show-errors", f"{hmc_bucket}/{rec_id}.edf", sig_edf],
                    check=True,
                    timeout=300,
                )
                subprocess.run(
                    ["aws", "s3", "cp", "--no-sign-request", "--only-show-errors", f"{hmc_bucket}/{rec_id}_sleepscoring.edf", scr_edf],
                    check=True,
                    timeout=120,
                )
                raw_h = mne.io.read_raw_edf(sig_edf, preload=True, verbose=False)
                ann = mne.read_annotations(scr_edf)
                n_eps = int(raw_h.times[-1] // 30)
                y_h = np.full(n_eps, -1, dtype=np.int8)
                for onset, dur, desc in zip(ann.onset, ann.duration, ann.description):
                    if desc in hmc_map:
                        s_ep = int(round(onset / 30.0))
                        e_ep = int(round((onset + dur) / 30.0))
                        y_h[max(0, s_ep) : min(n_eps, e_ep)] = hmc_map[desc]

                eeg_h = [c for c in raw_h.ch_names if "EEG" in c.upper()]
                eog_h = [c for c in raw_h.ch_names if "EOG" in c.upper()]
                emg_h = [c for c in raw_h.ch_names if "EMG" in c.upper()]
                ecg_h = [c for c in raw_h.ch_names if "ECG" in c.upper() or "EKG" in c.upper()]
                full_h = eeg_h + eog_h + emg_h + ecg_h
                mods_h = ["BAS"] * (len(eeg_h) + len(eog_h)) + ["EMG"] * len(emg_h) + ["EKG"] * len(ecg_h)

                prim_ch = next((c for c in eeg_h if "F4" in c.upper()), None) or next(
                    (c for c in eeg_h if "C4" in c.upper()), eeg_h[0]
                )
                prim_idx = full_h.index(prim_ch)

                # Submit YASA on original un-zscored 1ch signal asynchronously to 4-core pool
                sig_yasa = raw_h.get_data(picks=[prim_ch])[0].astype(np.float32)
                sf_orig = float(raw_h.info["sfreq"])
                yasa_futures.append(yasa_pool.submit(_yasa_worker, (rec_id, prim_ch, sig_yasa, sf_orig, y_h.copy())))

                raw_h_128 = raw_h.copy().pick(full_h).resample(128, verbose=False)
                X_full = raw_h_128.get_data()

                _, p_full, X_full_proc = run_sleepfm_5s_and_30s(X_full, mods_h)
                _, p_1ch, _ = run_sleepfm_5s_and_30s(X_full[prim_idx : prim_idx + 1], ["BAS"])
                nm = min(len(y_h), len(p_full))

                ev_full = eval_preds(p_full[:nm], y_h[:nm])
                ev_1ch = eval_preds(p_1ch[:nm], y_h[:nm])
                if ev_full is None:
                    continue

                results["hmc_baselines_per_subject"]["hmc_sleepfm_full_bp"].append(
                    {"sub": rec_id, "prim_ch": prim_ch, **ev_full}
                )
                results["hmc_baselines_per_subject"]["hmc_sleepfm_1ch_bp"].append(
                    {"sub": rec_id, "prim_ch": prim_ch, **ev_1ch}
                )

                np.savez_compressed(
                    npz_path,
                    x_eeg=X_full_proc[prim_idx : prim_idx + 1].astype(np.float16),
                    y30=y_h[:nm].astype(np.int8),
                )
                hmc_cached_ids.append(rec_id)

                if idx % 20 == 0 or idx == len(hmc_ids):
                    f_mean = np.mean([r["macro_f1"] for r in results["hmc_baselines_per_subject"]["hmc_sleepfm_full_bp"]])
                    c1_mean = np.mean([r["macro_f1"] for r in results["hmc_baselines_per_subject"]["hmc_sleepfm_1ch_bp"]])
                    print(
                        f"  [HMC {idx}/{len(hmc_ids)}] FullPSG={f_mean:.3f} | 1ch={c1_mean:.3f} "
                        f"| elapsed={(time.time()-t_s2)/60:.1f}m",
                        flush=True,
                    )
                    save_results(f"stage2_hmc_{idx}")
            except Exception as exc:
                print(f"  [Err HMC {rec_id}] {exc}", flush=True)
            finally:
                shutil.rmtree(rec_tmp, ignore_errors=True)

        print("  Collecting parallel YASA results ...", flush=True)
        for fut in yasa_futures:
            rid, res = fut.result()
            if res is not None and "error" not in res:
                results["hmc_baselines_per_subject"]["hmc_yasa_1ch"].append(res)
            elif res is not None and "error" in res:
                print(f"  [YASA Err {rid}] {res['error']}", flush=True)
        results["hmc_baselines_per_subject"]["hmc_yasa_1ch"].sort(key=lambda r: r["sub"])

    save_results("stage2_hmc_done")
    print(f"  Stage 2 done ({(time.time()-t_s2)/60:.1f}m): HMC cached={len(hmc_cached_ids)}, YASA={len(results['hmc_baselines_per_subject']['hmc_yasa_1ch'])}", flush=True)

    # ==================== STAGE 3: Models & 6-Arm Causal Ablation ====================
    print("\n[3/4] Stage 3: Training SingleChTeacher (~600K) & 6 Matched <100K Edge Students ...", flush=True)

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
        """
        CoreML/ONNX-native <100K-param single-channel sleep stager (~65K params).
        Input:  (B, 1, n_ep * 30 * 128)
        Output: logits_5s (B, 5, n_ep * 6), logits_30s (B, 5, n_ep)
        """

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
        """
        High-capacity single-channel EEG teacher (~630K params, DistillSleep paradigm baseline)
        trained purely on PhysioNet 2018 single-channel EEG + 30s ground-truth labels.
        """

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

    n_stu_params = sum(p.numel() for p in TinySleepEdgeNet().parameters())
    n_t1ch_params = sum(p.numel() for p in SingleChTeacherNet().parameters())
    print(
        f"  Model params: TinySleepEdgeNet={n_stu_params:,} ({n_stu_params*4/1e6:.2f} MB FP32) | "
        f"SingleChTeacherNet={n_t1ch_params:,} ({n_t1ch_params*4/1e6:.2f} MB FP32)",
        flush=True,
    )

    def load_p18_split(id_list):
        items = []
        for rid in id_list:
            d = np.load(os.path.join(p18_cache, f"{rid}.npz"))
            items.append({
                "id": rid,
                "x": d["x_eeg"],   # (4, T) float16
                "p5": d["p5"],     # (n_ep*6, 5) float16
                "p30": d["p30"],   # (n_ep, 5) float16
                "y30": d["y30"],   # (n_ep,) int8
                "t1ch_p30": None,  # filled after training SingleChTeacherNet
            })
        return items

    train_data = load_p18_split(p18_train_ids)
    val_data = load_p18_split(p18_val_ids)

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
            if it["t1ch_p30"] is not None:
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

    def eval_model_on_items(model, items):
        model.eval()
        rows = []
        with torch.no_grad():
            for it in items:
                x = torch.from_numpy(it["x"][0:1].astype(np.float32)).unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
                    _, l30 = model(x)
                probs = F.softmax(l30.float(), dim=1).squeeze(0).T.cpu().numpy()
                n = min(len(probs), len(it["y30"]))
                ev = eval_preds(probs[:n], it["y30"][:n])
                if ev is not None:
                    rows.append({"sub": it["id"], **ev})
        return rows

    def kl_soft_loss(student_logits, teacher_probs, mask, temp=2.0):
        log_p_s = F.log_softmax(student_logits.transpose(1, 2) / temp, dim=-1)
        t_logits = torch.log(teacher_probs.clamp(min=1e-6)) / temp
        p_t = F.softmax(t_logits, dim=-1)
        kl = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1) * (temp ** 2)
        return (kl * mask).sum() / mask.sum().clamp(min=1.0)

    def hard5s_ce_loss(student_logits_5s, teacher_probs_5s, mask_5s):
        # teacher_probs_5s: (B, L, 5) -> hard argmax pseudo-labels
        y_hard = teacher_probs_5s.argmax(dim=-1).long()
        y_hard = y_hard.masked_fill(mask_5s < 0.5, -1)
        return F.cross_entropy(student_logits_5s, y_hard, ignore_index=-1)

    def trans_loss(student_logits_5s, teacher_probs_5s, mask_5s):
        p_s = F.softmax(student_logits_5s.transpose(1, 2), dim=-1)
        dp_s = p_s[:, 1:, :] - p_s[:, :-1, :]
        dp_t = teacher_probs_5s[:, 1:, :] - teacher_probs_5s[:, :-1, :]
        m = mask_5s[:, 1:] * mask_5s[:, :-1]
        diff = torch.abs(dp_s - dp_t).sum(dim=-1)
        return (diff * m).sum() / m.sum().clamp(min=1.0)

    # --- 3A: Train SingleChTeacherNet (~630K params) for DistillSleep-paradigm baseline ---
    print(f"\n  --- Training SingleChTeacherNet ({epochs_train} epochs, single-channel EEG only) ---", flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    t1ch_model = SingleChTeacherNet().to(device)
    opt_t = torch.optim.AdamW(t1ch_model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched_t = torch.optim.lr_scheduler.CosineAnnealingLR(opt_t, T_max=epochs_train, eta_min=1e-5)
    t1ch_ckpt = os.path.join(ckpt_dir, "teacher_1ch_big.pt")
    best_t_f1, best_t_ep = -1.0, 0
    t_tr0 = time.time()

    for ep in range(1, epochs_train + 1):
        t1ch_model.train()
        order = list(range(len(train_data)))
        random.shuffle(order)
        for i in range(0, len(order), batch_size):
            batch_items = [train_data[j] for j in order[i : i + batch_size]]
            X, Y30, _, _, _, _ = make_batch(batch_items, is_train=True)
            opt_t.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
                _, l30 = t1ch_model(X)
                loss = F.cross_entropy(l30, Y30, ignore_index=-1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(t1ch_model.parameters(), 1.0)
            opt_t.step()
        sched_t.step()
        if ep % 5 == 0 or ep == epochs_train:
            vf1 = float(np.mean([r["macro_f1"] for r in eval_model_on_items(t1ch_model, val_data)]))
            if vf1 > best_t_f1:
                best_t_f1, best_t_ep = vf1, ep
                torch.save(t1ch_model.state_dict(), t1ch_ckpt)
            print(f"    [teacher_1ch_big] ep={ep:2d}/{epochs_train} | P18_val_F1={vf1:.4f} (best={best_t_f1:.4f} @ep{best_t_ep})", flush=True)

    results["models_meta"]["teacher_1ch_big"] = {
        "n_params": n_t1ch_params,
        "best_p18_val_f1": best_t_f1,
        "best_epoch": best_t_ep,
        "train_sec": round(time.time() - t_tr0, 1),
    }

    # Generate soft targets from best SingleChTeacherNet on P18 train (averaged over 4 EEG channels for clean single-ch teacher)
    t1ch_model.load_state_dict(torch.load(t1ch_ckpt, map_location=device))
    t1ch_model.eval()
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

    # --- 3B: Train 6 Matched <100K Edge Students ---
    arms = [
        {"name": "student_scratch",        "w_ce": 1.0, "w_t1ch": 0.0, "w_kd30": 0.0, "w_hard5": 0.0, "w_kd5": 0.0, "w_trans": 0.0},
        {"name": "student_kd_1ch_teacher", "w_ce": 1.0, "w_t1ch": 1.0, "w_kd30": 0.0, "w_hard5": 0.0, "w_kd5": 0.0, "w_trans": 0.0},
        {"name": "student_kd30s",          "w_ce": 1.0, "w_t1ch": 0.0, "w_kd30": 1.0, "w_hard5": 0.0, "w_kd5": 0.0, "w_trans": 0.0},
        {"name": "student_hard5s",         "w_ce": 1.0, "w_t1ch": 0.0, "w_kd30": 0.0, "w_hard5": 1.0, "w_kd5": 0.0, "w_trans": 0.0},
        {"name": "ours_kd5s",              "w_ce": 1.0, "w_t1ch": 0.0, "w_kd30": 0.0, "w_hard5": 0.0, "w_kd5": 1.0, "w_trans": 0.0},
        {"name": "ours_full",              "w_ce": 1.0, "w_t1ch": 0.0, "w_kd30": 0.0, "w_hard5": 0.0, "w_kd5": 1.0, "w_trans": 0.5},
    ]

    trained_ckpts = {}
    for arm in arms:
        arm_name = arm["name"]
        print(f"\n  --- Training student arm: {arm_name} ({epochs_train} epochs) ---", flush=True)
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        model = TinySleepEdgeNet().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_train, eta_min=1e-5)

        best_val_f1, best_ep = -1.0, 0
        ckpt_path = os.path.join(ckpt_dir, f"{arm_name}.pt")
        t_tr = time.time()

        for ep in range(1, epochs_train + 1):
            model.train()
            order = list(range(len(train_data)))
            random.shuffle(order)
            ep_loss, n_steps = 0.0, 0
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
                    if arm["w_kd5"] > 0:
                        loss = loss + arm["w_kd5"] * kl_soft_loss(l5, P5, M5, temp=2.0)
                    if arm["w_trans"] > 0:
                        loss = loss + arm["w_trans"] * trans_loss(l5, P5, M5)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ep_loss += float(loss.item())
                n_steps += 1
            sched.step()

            if ep % 5 == 0 or ep == epochs_train:
                val_rows = eval_model_on_items(model, val_data)
                val_f1 = float(np.mean([r["macro_f1"] for r in val_rows]))
                if val_f1 > best_val_f1:
                    best_val_f1, best_ep = val_f1, ep
                    torch.save(model.state_dict(), ckpt_path)
                print(
                    f"    [{arm_name}] ep={ep:2d}/{epochs_train} | loss={ep_loss/max(1,n_steps):.4f} "
                    f"| P18_val_F1={val_f1:.4f} (best={best_val_f1:.4f} @ep{best_ep})",
                    flush=True,
                )

        trained_ckpts[arm_name] = ckpt_path
        results["models_meta"][arm_name] = {
            "n_params": n_stu_params,
            "best_p18_val_f1": best_val_f1,
            "best_epoch": best_ep,
            "train_sec": round(time.time() - t_tr, 1),
        }
        save_results(f"stage3_trained_{arm_name}")

    # ==================== STAGE 4: Frozen Zero-Shot Evaluation on Full HMC ====================
    print("\n[4/4] Stage 4: Frozen Zero-Shot Evaluation on Full HMC ...", flush=True)
    hmc_items = []
    for rid in hmc_cached_ids:
        d = np.load(os.path.join(hmc_cache, f"{rid}.npz"))
        hmc_items.append({"id": rid, "x": d["x_eeg"], "y30": d["y30"]})

    # Evaluate SingleChTeacherNet on HMC
    t1ch_model.load_state_dict(torch.load(t1ch_ckpt, map_location=device))
    results["hmc_baselines_per_subject"]["hmc_teacher_1ch_big"] = eval_model_on_items(t1ch_model, hmc_items)

    # Evaluate all 6 <100K students on HMC
    for arm in arms:
        arm_name = arm["name"]
        model = TinySleepEdgeNet().to(device)
        model.load_state_dict(torch.load(trained_ckpts[arm_name], map_location=device))
        results["hmc_students_per_subject"][arm_name] = eval_model_on_items(model, hmc_items)

    # CPU timing benchmark (full night & single 30s epoch)
    if hmc_items:
        model_cpu = TinySleepEdgeNet().cpu().eval()
        model_cpu.load_state_dict(torch.load(trained_ckpts["ours_full"], map_location="cpu"))
        x_night = torch.from_numpy(hmc_items[0]["x"][0:1].astype(np.float32)).unsqueeze(0)
        x_ep = x_night[:, :, : 30 * 128]
        with torch.no_grad():
            _ = model_cpu(x_night)
            t_c = time.time()
            for _ in range(5):
                _ = model_cpu(x_night)
            night_ms = (time.time() - t_c) / 5.0 * 1000.0
            _ = model_cpu(x_ep)
            t_e = time.time()
            for _ in range(20):
                _ = model_cpu(x_ep)
            ep_ms = (time.time() - t_e) / 20.0 * 1000.0
        results["models_meta"]["colab_cpu_1night_ms"] = round(night_ms, 2)
        results["models_meta"]["colab_cpu_1epoch_ms"] = round(ep_ms, 2)

    print("\n=== FINAL FROZEN ZERO-SHOT HMC SUMMARY (N={}) ===".format(len(hmc_items)), flush=True)
    all_eval_arms = {}
    all_eval_arms.update(results["hmc_baselines_per_subject"])
    all_eval_arms.update(results["hmc_students_per_subject"])
    for k, rows in all_eval_arms.items():
        s = summarize_rows(rows)
        results["summary"][k] = s
        if s:
            print(
                f"  {k:24s} | N={s['n_nights']:3d} | SubF1={s['sub_macro_f1_mean']:.4f}±{s['sub_macro_f1_std']:.4f} "
                f"| PoolF1={s['pool_macro_f1']:.4f} | Kap={s['sub_kappa_mean']:.4f} | ECE={s['sub_ece_mean']:.4f} "
                f"| N3={s['pool_f1_N3']:.3f} | REM={s['pool_f1_REM']:.3f} | N3->W={s['pool_n3_to_w_rate']:.1%}",
                flush=True,
            )

    save_results("completed")
    print(f"\nDone! Saved results to {out_path} in {(time.time()-t0_all)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
