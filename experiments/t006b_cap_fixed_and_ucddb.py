#!/usr/bin/env python3
"""
T006b (CAP 108-Night Timestamp-Alignment Fix + UCDDB 25-Night Zero-Overlap OSA Benchmark on Colab L4):
  Reuses all 7 frozen T004 checkpoints (680.5K SingleChTeacherNet + 6 matched 61.8K TinySleepEdgeNet arms) + YASA 1ch:
    - Stage 1: CAP Sleep Database (108 nights: 16 Healthy + 92 across 7 pathology subgroups)
               * Fixes T006 bug where re.match anchored to column start caused 108/108 fallback to sequential alignment.
               * Reads exact raw EDF header starttime (bytes 176:184) + regex-searches HH[:.]MM[:.]SS across the line.
               * Aligns sub-epoch start offset (delta_first % 30) so every 30s model window matches the .txt epoch to the second.
               * Logs full alignment diagnostics (edf_start, first_txt_time, delta_first_sec, align_mode) per recording.
    - Stage 2: UCDDB (25 clinical OSA patients, s3://physionet-open/ucddb/1.0.0/, 100% zero overlap with SleepFM SSC)
               * Official R&K -> AASM mapping: 0->W(0), 1->REM(4), 2->N1(1), 3->N2(2), 4/5->N3(3), 6/7->Invalid(-1).
               * Primary 1ch EEG: C4A1 preferred, else C3A2.
  Supports incremental JSON checkpointing & automatic resume.
"""

import json
import math
import os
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
    print("[0/2] Installing/verifying dependencies ...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--upgrade", *pkgs],
        check=True,
    )


def main():
    t0_all = time.time()
    ensure_packages()

    import mne
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import yasa
    from scipy.signal import butter, resample_poly, sosfiltfilt
    from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Env: gpu={gpu_name} | torch={torch.__version__} | yasa={yasa.__version__}", flush=True)

    root_work = os.environ.get("WORK_DIR", "/content")
    work_dir = os.path.join(root_work, "t006b_work")
    tmp_dir = os.path.join(work_dir, "tmp")
    ckpt_dir = os.path.join(root_work, "t004_ckpts")
    ckpt_tar = os.path.join(root_work, "t004_ckpts.tar.gz")
    out_path = os.path.join(root_work, "t006b_results.json")
    for d in [work_dir, tmp_dir, ckpt_dir]:
        os.makedirs(d, exist_ok=True)

    if os.path.exists(ckpt_tar):
        print(f"  Unpacking {ckpt_tar} -> {ckpt_dir} ...", flush=True)
        with tarfile.open(ckpt_tar, "r:gz") as tf:
            tf.extractall(ckpt_dir)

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

    model_specs = [
        ("teacher_1ch_big", SingleChTeacherNet, os.path.join(ckpt_dir, "teacher_1ch_big.pt")),
        ("student_scratch", TinySleepEdgeNet, os.path.join(ckpt_dir, "student_scratch.pt")),
        ("student_kd_1ch_teacher", TinySleepEdgeNet, os.path.join(ckpt_dir, "student_kd_1ch_teacher.pt")),
        ("student_kd30s", TinySleepEdgeNet, os.path.join(ckpt_dir, "student_kd30s.pt")),
        ("student_hard5s", TinySleepEdgeNet, os.path.join(ckpt_dir, "student_hard5s.pt")),
        ("ours_kd5s", TinySleepEdgeNet, os.path.join(ckpt_dir, "ours_kd5s.pt")),
        ("ours_full", TinySleepEdgeNet, os.path.join(ckpt_dir, "ours_full.pt")),
    ]
    loaded_models = {}
    for name, cls, path in model_specs:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing T004 checkpoint: {path}")
        m = cls().to(device).eval()
        m.load_state_dict(torch.load(path, map_location=device))
        loaded_models[name] = m
    all_arms = ["yasa_1ch"] + [s[0] for s in model_specs]
    print(f"  Loaded {len(loaded_models)} frozen T004 models on {device}.", flush=True)

    results = {
        "config": {
            "version": "t006b_v1_cap_align_fix_and_ucddb",
            "gpu": gpu_name,
            "torch_version": torch.__version__,
            "yasa_version": yasa.__version__,
        },
        "stage": "init",
        "cap_per_subject": {a: [] for a in all_arms},
        "ucddb_per_subject": {a: [] for a in all_arms},
        "cohort_meta": {},
        "summary": {},
    }

    if os.path.exists(out_path):
        try:
            prev = json.load(open(out_path))
            for k in ["cap_per_subject", "ucddb_per_subject", "cohort_meta"]:
                if prev.get(k):
                    results[k] = prev[k]
            print(
                f"  [RESUME] Loaded partial T006b: cap={len(results['cap_per_subject']['student_kd30s'])}, "
                f"ucddb={len(results['ucddb_per_subject']['student_kd30s'])}",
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

    def run_yasa_1ch(sig_raw, sf_orig, ch_name):
        arr = sig_raw.astype(np.float64)
        if np.std(arr) > 1.0:
            arr = arr * 1e-6
        info = mne.create_info(ch_names=[ch_name], sfreq=float(sf_orig), ch_types=["eeg"])
        raw_1ch = mne.io.RawArray(arr[np.newaxis, :], info, verbose=False)
        sls = yasa.SleepStaging(raw_1ch, eeg_name=ch_name)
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
        return probs.astype(np.float32)

    def eval_all_models_on_night(rec_id, prim_ch, sig_raw, sf_orig, y_true, target_dict, extra_meta=None):
        # 1) YASA 1ch (sequential CPU)
        try:
            p_yasa = run_yasa_1ch(sig_raw, sf_orig, prim_ch)
            ev_y = eval_preds(p_yasa, y_true)
            if ev_y is not None:
                row = {"sub": rec_id, "prim_ch": prim_ch, **ev_y}
                if extra_meta:
                    row.update(extra_meta)
                target_dict["yasa_1ch"].append(row)
        except Exception as exc:
            print(f"    [YASA Err {rec_id}] {exc}", flush=True)

        # 2) All 7 frozen T004 models on GPU
        x_128 = resample_to_128(sig_raw, sf_orig)
        ep_len = 30 * 128
        n_ep_sig = len(x_128) // ep_len
        if n_ep_sig < 10:
            return
        x_proc = preprocess_1ch_eeg(x_128[: n_ep_sig * ep_len])
        xt = torch.from_numpy(x_proc).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            for name, model in loaded_models.items():
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
                    _, l30 = model(xt)
                probs = F.softmax(l30.float(), dim=1).squeeze(0).T.cpu().numpy()
                ev = eval_preds(probs, y_true)
                if ev is not None:
                    row = {"sub": rec_id, "prim_ch": prim_ch, **ev}
                    if extra_meta:
                        row.update(extra_meta)
                    target_dict[name].append(row)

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

    # ==================== STAGE 1: CAP Sleep Database (108 Nights, Fixed Timestamp Alignment) ====================
    print("\n[1/2] Stage 1: CAP Sleep Database (108 Nights, Exact Timestamp & Sub-Epoch Alignment) ...", flush=True)
    t_s1 = time.time()
    cap_bucket = "s3://physionet-open/capslpdb/1.0.0"
    ls_cap = subprocess.check_output(
        ["aws", "s3", "ls", "--no-sign-request", f"{cap_bucket}/"],
        text=True,
        timeout=120,
    )
    cap_edfs = sorted(
        [line.strip().split()[-1][:-4] for line in ls_cap.splitlines() if line.strip().endswith(".edf")]
    )
    cap_txts = {
        line.strip().split()[-1][:-4] for line in ls_cap.splitlines() if line.strip().endswith(".txt")
    }
    cap_ids = [rid for rid in cap_edfs if rid in cap_txts]
    print(f"  CAP paired (.edf + .txt) recordings found: {len(cap_ids)}", flush=True)
    results["cohort_meta"]["cap_paired_found"] = len(cap_ids)

    def cap_subgroup(rec_id):
        low = rec_id.lower()
        for pref, grp in [
            ("nfle", "NFLE"), ("rbd", "RBD"), ("plm", "PLM"), ("ins", "Insomnia"),
            ("narco", "Narcolepsy"), ("sdb", "SDB"), ("brux", "Bruxism"), ("n", "Healthy"),
        ]:
            if low.startswith(pref):
                return grp
        return "Other"

    def parse_hms_sec(tok):
        m = re.search(r"(\d{1,2})[:.](\d{2})[:.](\d{2})", tok)
        if m:
            return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        return None

    def read_edf_header_starttime(edf_path, meas_date):
        # EDF standard header: bytes 176..184 = starttime "hh.mm.ss"
        raw_str = ""
        try:
            with open(edf_path, "rb") as f:
                hdr = f.read(184)
            if len(hdr) >= 184:
                raw_str = hdr[176:184].decode("latin-1", errors="ignore").strip()
                sec = parse_hms_sec(raw_str)
                if sec is not None:
                    return sec, raw_str
        except Exception:
            pass
        if meas_date is not None:
            sec = meas_date.hour * 3600 + meas_date.minute * 60 + meas_date.second
            return sec, f"{meas_date.hour:02d}:{meas_date.minute:02d}:{meas_date.second:02d}"
        return None, raw_str

    def parse_cap_txt_exact(txt_path, edf_sec, total_sec):
        stage_map = {
            "W": 0, "S0": 0, "WAKE": 0,
            "S1": 1, "N1": 1,
            "S2": 2, "N2": 2,
            "S3": 3, "S4": 3, "N3": 3,
            "R": 4, "REM": 4,
        }
        rows = []  # (t_sec, t_str, stage_int)
        with open(txt_path, "r", encoding="latin-1", errors="ignore") as f:
            for line in f:
                up = line.upper()
                if "SLEEP-" not in up:
                    continue
                m_ev = re.search(r"SLEEP-([A-Z0-9]+)", up)
                if not m_ev:
                    continue
                st_str = m_ev.group(1).strip()
                if st_str not in stage_map:
                    continue
                m_t = re.search(r"(\d{1,2}[:.]\d{2}[:.]\d{2})", line)
                # Skip header lines ("Events Included:") that list SLEEP-xxx tags without timestamps.
                if not m_t:
                    continue
                t_str = m_t.group(1)
                t_sec = parse_hms_sec(t_str) if t_str else None
                if t_sec is None:
                    continue
                rows.append((t_sec, t_str, stage_map[st_str]))

        if not rows:
            return None, 0, {"align_mode": "empty", "n_rows": 0}

        if edf_sec is not None and rows[0][0] is not None:
            # Compute unwrapped offsets relative to edf_sec
            deltas = []
            for t_sec, t_str, st in rows:
                if t_sec is None:
                    continue
                d = (t_sec - edf_sec) % 86400
                # If annotation starts slightly before EDF (e.g. up to 2h before -> d > 79200), treat as negative
                if d > 72000:
                    d -= 86400
                deltas.append((d, st))

            valid_deltas = [(d, st) for d, st in deltas if 0 <= d < total_sec]
            if len(valid_deltas) >= 0.4 * len(rows) and len(valid_deltas) >= 100:
                first_d = valid_deltas[0][0]
                sub_offset_sec = first_d % 30  # align 30s grid to exact scoring boundary!
                n_eps_grid = int((total_sec - sub_offset_sec) // 30)
                y_ts = np.full(n_eps_grid, -1, dtype=np.int8)
                placed = 0
                for d, st in valid_deltas:
                    ep_i = int(round((d - sub_offset_sec) / 30.0))
                    if 0 <= ep_i < n_eps_grid:
                        y_ts[ep_i] = st
                        placed += 1
                return y_ts, sub_offset_sec, {
                    "align_mode": "timestamp",
                    "first_txt_time": rows[0][1],
                    "delta_first_sec": int(first_d),
                    "sub_offset_sec": int(sub_offset_sec),
                    "n_rows": len(rows),
                    "placed": int(placed),
                }

        # Fallback: sequential from 0
        n_eps_grid = int(total_sec // 30)
        y_seq = np.full(n_eps_grid, -1, dtype=np.int8)
        for i, (_, _, st) in enumerate(rows[:n_eps_grid]):
            y_seq[i] = st
        return y_seq, 0, {
            "align_mode": "sequential_fallback",
            "first_txt_time": rows[0][1],
            "delta_first_sec": -99999,
            "sub_offset_sec": 0,
            "n_rows": len(rows),
            "placed": int(min(len(rows), n_eps_grid)),
        }

    def pick_cap_eeg_ch(ch_names):
        prefs = [
            "F4-A1", "F4-M1", "C4-A1", "C4-M1", "F3-A2", "F3-M2", "C3-A2", "C3-M2",
            "F4-C4", "C4-P4", "F3-C3", "C3-P3", "FP2-F4", "FP1-F3", "C4A1", "C3A2", "F4A1", "F3A2",
        ]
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

    done_cap = {r["sub"] for r in results["cap_per_subject"]["student_kd30s"]}
    diag_printed = 0
    for idx, rec_id in enumerate(cap_ids, 1):
        if rec_id in done_cap:
            continue
        rec_tmp = os.path.join(tmp_dir, f"cap_{rec_id}")
        os.makedirs(rec_tmp, exist_ok=True)
        try:
            edf_p = os.path.join(rec_tmp, f"{rec_id}.edf")
            txt_p = os.path.join(rec_tmp, f"{rec_id}.txt")
            subprocess.run(
                ["aws", "s3", "cp", "--no-sign-request", "--only-show-errors", f"{cap_bucket}/{rec_id}.edf", edf_p],
                check=True, timeout=300,
            )
            subprocess.run(
                ["aws", "s3", "cp", "--no-sign-request", "--only-show-errors", f"{cap_bucket}/{rec_id}.txt", txt_p],
                check=True, timeout=120,
            )
            raw_c = mne.io.read_raw_edf(edf_p, preload=False, verbose=False)
            prim_ch = pick_cap_eeg_ch(raw_c.ch_names)
            raw_c.pick([prim_ch]).load_data(verbose=False)
            sf_orig = float(raw_c.info["sfreq"])
            sig_raw = raw_c.get_data()[0].astype(np.float32)
            total_sec = len(sig_raw) / sf_orig

            edf_sec, edf_start_str = read_edf_header_starttime(edf_p, raw_c.info.get("meas_date"))
            y_c, sub_offset_sec, align_info = parse_cap_txt_exact(txt_p, edf_sec, total_sec)
            if y_c is None or int((y_c >= 0).sum()) < 100:
                print(f"  [Skip CAP {rec_id}] align={align_info}", flush=True)
                continue

            # Trim signal start by sub_offset_sec so 30s model grid matches .txt epoch grid to the exact second
            start_samp = int(round(sub_offset_sec * sf_orig))
            sig_aligned = sig_raw[start_samp:]

            if diag_printed < 5 or rec_id in ("n1", "n3", "rbd6"):
                print(
                    f"  [CAP DIAG {rec_id}] ch={prim_ch} sf={sf_orig:.0f} | edf_start={edf_start_str} | "
                    f"first_txt={align_info.get('first_txt_time')} | delta_first={align_info.get('delta_first_sec')}s | "
                    f"sub_off={sub_offset_sec}s | mode={align_info.get('align_mode')} | placed={align_info.get('placed')}/{align_info.get('n_rows')}",
                    flush=True,
                )
                diag_printed += 1

            eval_all_models_on_night(
                rec_id, prim_ch, sig_aligned, sf_orig, y_c, results["cap_per_subject"],
                extra_meta={
                    "subgroup": cap_subgroup(rec_id),
                    "edf_start": edf_start_str,
                    "fs_orig": sf_orig,
                    **align_info,
                },
            )
        except Exception as exc:
            print(f"  [Err CAP {rec_id}] {exc}", flush=True)
        finally:
            shutil.rmtree(rec_tmp, ignore_errors=True)

        if idx % 20 == 0 or idx == len(cap_ids):
            kf1 = np.mean([r["macro_f1"] for r in results["cap_per_subject"]["student_kd30s"]]) if results["cap_per_subject"]["student_kd30s"] else 0.0
            c1f1 = np.mean([r["macro_f1"] for r in results["cap_per_subject"]["student_kd_1ch_teacher"]]) if results["cap_per_subject"]["student_kd_1ch_teacher"] else 0.0
            ts_cnt = sum(1 for r in results["cap_per_subject"]["student_kd30s"] if r.get("align_mode") == "timestamp")
            print(
                f"  [CAP {idx}/{len(cap_ids)}] done={len(results['cap_per_subject']['student_kd30s'])} (ts={ts_cnt}) "
                f"| kd30s={kf1:.4f} | 1ch_kd={c1f1:.4f} | {(time.time()-t_s1)/60:.1f}m",
                flush=True,
            )
            save_results(f"stage1_cap_{idx}")

    save_results("stage1_cap_done")

    # ==================== STAGE 2: UCDDB (25 Clinical OSA Patients, 100% Zero Overlap) ====================
    print("\n[2/2] Stage 2: UCDDB (25 Clinical OSA Patients, Zero Overlap with SleepFM SSC) ...", flush=True)
    t_s2 = time.time()
    ucd_bucket = "s3://physionet-open/ucddb/1.0.0"
    ls_ucd = subprocess.check_output(
        ["aws", "s3", "ls", "--no-sign-request", f"{ucd_bucket}/"],
        text=True,
        timeout=120,
    )
    ucd_recs = sorted(
        [line.strip().split()[-1][:-4] for line in ls_ucd.splitlines() if line.strip().endswith(".rec")]
    )
    ucd_stages = {
        line.strip().split()[-1].replace("_stage.txt", "")
        for line in ls_ucd.splitlines()
        if line.strip().endswith("_stage.txt")
    }
    ucd_ids = [rid for rid in ucd_recs if rid in ucd_stages]
    print(f"  UCDDB paired (.rec + _stage.txt) recordings found: {len(ucd_ids)}", flush=True)
    results["cohort_meta"]["ucddb_paired_found"] = len(ucd_ids)

    # Official UCDDB R&K -> AASM mapping: 0=W, 1=REM, 2=N1, 3=N2, 4=N3, 5=N3(S4), 6/7=Invalid
    ucd_map = {0: 0, 1: 4, 2: 1, 3: 2, 4: 3, 5: 3, 6: -1, 7: -1}

    done_ucd = {r["sub"] for r in results["ucddb_per_subject"]["student_kd30s"]}
    for idx, rec_id in enumerate(ucd_ids, 1):
        if rec_id in done_ucd:
            continue
        rec_tmp = os.path.join(tmp_dir, f"ucd_{rec_id}")
        os.makedirs(rec_tmp, exist_ok=True)
        try:
            edf_p = os.path.join(rec_tmp, f"{rec_id}.edf")
            st_p = os.path.join(rec_tmp, f"{rec_id}_stage.txt")
            subprocess.run(
                ["aws", "s3", "cp", "--no-sign-request", "--only-show-errors", f"{ucd_bucket}/{rec_id}.rec", edf_p],
                check=True, timeout=300,
            )
            subprocess.run(
                ["aws", "s3", "cp", "--no-sign-request", "--only-show-errors", f"{ucd_bucket}/{rec_id}_stage.txt", st_p],
                check=True, timeout=120,
            )
            raw_u = mne.io.read_raw_edf(edf_p, preload=False, verbose=False)
            ch_u = raw_u.ch_names
            prim_ch = next((c for c in ch_u if "C4" in c.upper()), None) or next(
                (c for c in ch_u if "C3" in c.upper()), ch_u[0]
            )
            raw_u.pick([prim_ch]).load_data(verbose=False)
            sf_orig = float(raw_u.info["sfreq"])
            sig_raw = raw_u.get_data()[0].astype(np.float32)

            y_list = []
            with open(st_p, "r", encoding="latin-1", errors="ignore") as f:
                for line in f:
                    s = line.strip()
                    if s.isdigit():
                        y_list.append(ucd_map.get(int(s), -1))
            y_u = np.array(y_list, dtype=np.int8)
            if len(y_u) < 100 or int((y_u >= 0).sum()) < 100:
                print(f"  [Skip UCDDB {rec_id}] n_ep={len(y_u)}", flush=True)
                continue

            if idx <= 3:
                print(f"  [UCDDB DIAG {rec_id}] ch={prim_ch} sf={sf_orig:.0f} | sig_eps={int(len(sig_raw)//(30*sf_orig))} | label_eps={len(y_u)}", flush=True)

            eval_all_models_on_night(
                rec_id, prim_ch, sig_raw, sf_orig, y_u, results["ucddb_per_subject"],
                extra_meta={"fs_orig": sf_orig},
            )
        except Exception as exc:
            print(f"  [Err UCDDB {rec_id}] {exc}", flush=True)
        finally:
            shutil.rmtree(rec_tmp, ignore_errors=True)

        if idx % 10 == 0 or idx == len(ucd_ids):
            kf1 = np.mean([r["macro_f1"] for r in results["ucddb_per_subject"]["student_kd30s"]]) if results["ucddb_per_subject"]["student_kd30s"] else 0.0
            c1f1 = np.mean([r["macro_f1"] for r in results["ucddb_per_subject"]["student_kd_1ch_teacher"]]) if results["ucddb_per_subject"]["student_kd_1ch_teacher"] else 0.0
            print(f"  [UCDDB {idx}/{len(ucd_ids)}] kd30s={kf1:.4f} | 1ch_kd={c1f1:.4f} | {(time.time()-t_s2)/60:.1f}m", flush=True)
            save_results(f"stage2_ucddb_{idx}")

    # ==================== FINAL SUMMARY ====================
    print("\n=== T006b SUMMARY (CAP FIXED + UCDDB OSA) ===", flush=True)
    for cname, target_dict in [
        ("cap_fixed", results["cap_per_subject"]),
        ("ucddb", results["ucddb_per_subject"]),
    ]:
        results["summary"][cname] = {}
        print(f"\n--- {cname.upper()} ---", flush=True)
        for arm in all_arms:
            s = summarize_rows(target_dict[arm])
            results["summary"][cname][arm] = s
            if s:
                print(
                    f"  {arm:24s} | N={s['n_nights']:3d} | SubF1={s['sub_macro_f1_mean']:.4f}±{s['sub_macro_f1_std']:.4f} "
                    f"| PoolF1={s['pool_macro_f1']:.4f} | Kap={s['sub_kappa_mean']:.4f} | ECE={s['sub_ece_mean']:.4f} "
                    f"| N3={s['pool_f1_N3']:.3f} | REM={s['pool_f1_REM']:.3f}",
                    flush=True,
                )

    save_results("completed")
    print(f"\nDone! Saved T006b results to {out_path} in {(time.time()-t0_all)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
