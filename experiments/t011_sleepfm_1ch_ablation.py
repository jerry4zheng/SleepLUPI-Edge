#!/usr/bin/env python3
"""
T011 (Same-Weight SleepFMStager 1-ch EEG vs. 12-ch Full-PSG Teacher Ablation on Colab L4):
  Isolates the necessity of training-time multimodal privileged inputs while holding the exact
  frozen foundation model weights, architecture, and pretraining corpus (braindecode/SleepFMStager)
  100% identical:
    1. Generates 5s and 30s teacher targets from frozen SleepFMStager fed ONLY a single EEG lead
       (channel_modalities=["BAS"], per-channel so each EEG lead gets its own strictly 1-ch target)
       on the exact T004/T008 PhysioNet 2018 split (N=240 train + 60 locked val).
    2. Logs SleepFMStager(1-ch) vs. SleepFMStager(12-ch) source-domain teacher accuracy on P18.
    3. Trains TinySleepEdgeNet (61.8K) across all 3 seeds (42, 123, 2026) x 2 causal arms
       (sfm1ch_kd30s, sfm1ch_hard5s) using verbatim T004/T008 hyperparameters (ep=40, bs=8).
    4. Evaluates all 6 models zero-shot on HMC (151), CAP (108), and UCDDB (25).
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

T004_TRAIN_240 = ["tr11-0481", "tr03-1119", "tr03-0536", "tr03-0494", "tr13-0220", "tr11-0377", "tr07-0102", "tr12-0685", "tr05-0924", "tr06-0126", "tr05-0459", "tr12-0684", "tr06-0556", "tr11-0590", "tr06-0315", "tr03-0759", "tr04-0374", "tr12-0229", "tr05-0994", "tr10-0752", "tr11-0563", "tr13-0464", "tr06-1010", "tr07-0804", "tr13-0425", "tr09-0246", "tr03-0300", "tr05-0315", "tr12-0519", "tr04-0342", "tr10-0141", "tr05-1604", "tr11-0050", "tr07-0610", "tr06-0825", "tr12-0503", "tr04-0468", "tr06-0785", "tr05-1234", "tr05-1452", "tr05-0226", "tr05-1521", "tr05-0849", "tr03-0434", "tr10-0368", "tr09-0065", "tr14-0268", "tr14-0182", "tr05-1551", "tr04-0933", "tr04-0864", "tr10-0704", "tr04-0471", "tr05-1681", "tr04-0915", "tr08-0030", "tr06-0447", "tr05-1190", "tr03-0816", "tr07-0579", "tr05-1258", "tr03-0167", "tr12-0646", "tr04-0649", "tr11-0786", "tr07-0568", "tr03-0152", "tr03-0029", "tr03-0373", "tr12-0425", "tr07-0918", "tr05-1225", "tr12-0497", "tr11-0125", "tr05-1372", "tr07-0235", "tr06-0302", "tr05-1229", "tr09-0558", "tr06-0696", "tr05-0074", "tr06-0764", "tr05-1371", "tr08-0303", "tr06-0379", "tr07-0179", "tr03-0216", "tr10-0598", "tr06-0117", "tr06-0880", "tr12-0244", "tr03-0304", "tr08-0113", "tr05-0596", "tr04-0551", "tr04-0726", "tr07-0418", "tr09-0070", "tr06-0282", "tr13-0367", "tr12-0364", "tr10-0864", "tr06-0333", "tr11-0503", "tr08-0157", "tr07-0451", "tr05-1572", "tr06-0567", "tr05-0404", "tr12-0439", "tr03-0257", "tr12-0169", "tr11-0659", "tr06-0397", "tr04-0587", "tr11-0537", "tr12-0120", "tr06-0570", "tr04-0120", "tr11-0577", "tr09-0331", "tr13-0069", "tr09-0328", "tr13-0170", "tr12-0426", "tr13-0621", "tr07-0162", "tr12-0682", "tr10-0635", "tr12-0106", "tr05-1247", "tr05-1624", "tr04-0613", "tr13-0576", "tr03-0674", "tr07-0625", "tr05-1197", "tr05-1233", "tr13-0084", "tr07-0874", "tr05-0860", "tr05-0880", "tr08-0140", "tr13-0379", "tr05-0655", "tr04-0117", "tr07-0848", "tr05-0011", "tr06-0390", "tr04-0536", "tr08-0105", "tr05-1404", "tr05-0627", "tr07-0601", "tr10-0731", "tr12-0339", "tr07-0564", "tr04-0209", "tr09-0527", "tr11-0792", "tr07-0359", "tr09-0453", "tr12-0135", "tr11-0640", "tr10-0169", "tr03-0904", "tr07-0027", "tr04-0658", "tr07-0761", "tr04-1096", "tr05-0471", "tr11-0025", "tr09-0334", "tr03-1333", "tr06-0876", "tr07-0691", "tr05-0613", "tr06-0538", "tr03-1387", "tr03-0876", "tr07-0416", "tr05-0932", "tr14-0016", "tr14-0167", "tr12-0509", "tr07-0586", "tr04-0393", "tr03-0251", "tr06-0014", "tr07-0262", "tr07-0703", "tr06-0107", "tr11-0612", "tr03-0473", "tr06-0677", "tr06-0827", "tr09-0575", "tr04-0332", "tr04-0075", "tr11-0350", "tr13-0549", "tr04-0079", "tr13-0685", "tr03-0780", "tr05-0686", "tr10-0251", "tr05-1453", "tr12-0121", "tr04-1023", "tr04-0710", "tr10-0626", "tr13-0686", "tr07-0401", "tr07-0770", "tr05-1118", "tr06-0750", "tr03-1181", "tr06-0544", "tr04-0030", "tr03-0267", "tr11-0072", "tr03-1185", "tr05-1457", "tr03-0592", "tr05-0744", "tr07-0509", "tr03-0079", "tr06-0041", "tr08-0159", "tr06-0202", "tr10-0350", "tr04-0579", "tr05-0531", "tr05-0253", "tr11-0074", "tr03-0166", "tr07-0105", "tr12-0414", "tr05-1720", "tr07-0895"]
T004_VAL_60 = ["tr03-1397", "tr04-0569", "tr03-0078", "tr05-0738", "tr03-0184", "tr04-0746", "tr03-0645", "tr05-1653", "tr05-0574", "tr05-0900", "tr04-0570", "tr13-0093", "tr06-0404", "tr12-0185", "tr06-0709", "tr11-0573", "tr09-0600", "tr04-0939", "tr11-0436", "tr06-0122", "tr08-0314", "tr06-0576", "tr05-1163", "tr12-0115", "tr04-0966", "tr11-0354", "tr10-0059", "tr07-0212", "tr14-0206", "tr04-0653", "tr03-0135", "tr07-0100", "tr04-1013", "tr03-0802", "tr05-1687", "tr04-0287", "tr05-0449", "tr11-0471", "tr07-0752", "tr06-0363", "tr05-1716", "tr06-0103", "tr04-1105", "tr05-1183", "tr05-0379", "tr06-0332", "tr12-0559", "tr07-0178", "tr08-0139", "tr04-0402", "tr09-0086", "tr07-0796", "tr06-0883", "tr03-0100", "tr04-0631", "tr06-0850", "tr07-0153", "tr03-0289", "tr13-0187", "tr08-0347"]


def ensure_packages():
    pkgs = ["braindecode>=1.3", "huggingface_hub", "mne", "scikit-learn", "scipy", "pandas", "awscli"]
    print("[0/4] Installing/verifying dependencies ...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", *pkgs], check=True)


def main():
    t0_all = time.time()
    drive_root = os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive")
    cache_root = os.path.join(drive_root, "sleep_t009_cache")
    p18_cache = os.path.join(cache_root, "p18_npz")
    if not os.path.exists(p18_cache):
        raise RuntimeError(f"Missing P18 cache on Drive: {p18_cache}")

    ensure_packages()

    import braindecode
    import mne
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from braindecode.models import SleepFMStager
    from scipy.signal import butter, resample_poly, sosfiltfilt
    from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = torch.cuda.is_available() and (torch.cuda.get_device_capability(0)[0] >= 8)
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Env: gpu={gpu_name} | torch={torch.__version__} | braindecode={braindecode.__version__} | use_amp={use_amp} ({amp_dtype})", flush=True)

    ckpt_dir = os.path.join(cache_root, "t011_ckpts")
    sfm1ch_cache = os.path.join(cache_root, "t011_sfm1ch_p18_npz")
    tmp_dir = "/content/t011_tmp"
    out_path = "/content/t011_results.json"
    drive_out_path = os.path.join(cache_root, "t011_results.json")
    for d in [ckpt_dir, sfm1ch_cache, tmp_dir]:
        os.makedirs(d, exist_ok=True)

    # ==================== Verbatim TinySleepEdgeNet (T004/T008) ====================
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

    seeds = [42, 123, 2026]
    arms = [
        {"suffix": "sfm1ch_kd30s",  "w_ce": 1.0, "w_kl30": 1.0, "w_hard5": 0.0},
        {"suffix": "sfm1ch_hard5s", "w_ce": 1.0, "w_kl30": 0.0, "w_hard5": 1.0},
    ]
    model_keys = [f"s{sd}_tiny_{a['suffix']}" for sd in seeds for a in arms]

    results = {
        "config": {
            "version": "t011_v1_sleepfm_1ch_sameweight_ablation",
            "gpu": gpu_name,
            "seeds": seeds,
            "n_train": len(T004_TRAIN_240),
            "n_val": len(T004_VAL_60),
            "epochs": 40,
            "batch_size": 8,
            "teacher_weights": "braindecode/SleepFMStager (CC BY-NC 4.0), identical weights fed 1-ch EEG only (channel_modalities=['BAS'])",
        },
        "stage": "init",
        "p18_teacher_1ch_vs_12ch": {"train_240_1ch": [], "train_240_12ch": [], "val_60_1ch": [], "val_60_12ch": []},
        "models_meta": {},
        "hmc_per_subject": {k: [] for k in model_keys},
        "cap_per_subject": {k: [] for k in model_keys},
        "ucddb_per_subject": {k: [] for k in model_keys},
        "elapsed_sec": 0.0,
    }

    for cand in [out_path, drive_out_path]:
        if os.path.exists(cand):
            try:
                prev = json.load(open(cand))
                results["models_meta"].update(prev.get("models_meta", {}))
                for tk in ["train_240_1ch", "train_240_12ch", "val_60_1ch", "val_60_12ch"]:
                    if prev.get("p18_teacher_1ch_vs_12ch", {}).get(tk):
                        results["p18_teacher_1ch_vs_12ch"][tk] = prev["p18_teacher_1ch_vs_12ch"][tk]
                for c in ["hmc_per_subject", "cap_per_subject", "ucddb_per_subject"]:
                    for k in model_keys:
                        if prev.get(c, {}).get(k):
                            results[c][k] = prev[c][k]
                print(f"  [RESUME {cand}] trained={len(results['models_meta'])}/{len(model_keys)}", flush=True)
                break
            except Exception as exc:
                print(f"  [RESUME] ignored {cand}: {exc}", flush=True)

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

    # ==================== STAGE 1: Prefetch P18 (240+60) & Compute Frozen SleepFMStager (1-ch EEG) Targets ====================
    local_p18 = "/content/p18_local_240"
    os.makedirs(local_p18, exist_ok=True)
    all_ids = list(T004_VAL_60) + list(T004_TRAIN_240)

    def prefetch_one(rid):
        dst = os.path.join(local_p18, f"{rid}.npz")
        if not os.path.exists(dst):
            src = os.path.join(p18_cache, f"{rid}.npz")
            tmp = dst + ".tmp"
            shutil.copyfile(src, tmp)
            os.replace(tmp, dst)
        return dst

    t_pf = time.time()
    print(f"\n[1/4] Prefetching {len(all_ids)} exact T004/T008 P18 nights to local SSD ...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(prefetch_one, all_ids))
    print(f"Prefetched {len(all_ids)} nights in {(time.time()-t_pf)/60:.1f}m.", flush=True)

    # Load SleepFMStager ONCE for 1-ch EEG (n_chans=1, channel_modalities=["BAS"])
    print("\n[2/4] Generating frozen SleepFMStager (1-ch EEG only) 5s & 30s teacher targets ...", flush=True)
    t_sfm = time.time()
    ep_len = 30 * 128
    sfm_model_shared = SleepFMStager.from_pretrained(
        n_chans=1, n_outputs=5, n_times=960 * ep_len, sfreq=128, channel_modalities=["BAS"]
    ).to(device).eval()

    def infer_sfm_1ch_array(x_1d):
        n_ep = len(x_1d) // ep_len
        n_times = n_ep * ep_len
        xt = torch.from_numpy(x_1d[:n_times].astype(np.float32)).view(1, 1, n_times).to(device)
        try:
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                logits = sfm_model_shared(xt)
        except Exception:
            m_tmp = SleepFMStager.from_pretrained(
                n_chans=1, n_outputs=5, n_times=n_times, sfreq=128, channel_modalities=["BAS"]
            ).to(device).eval()
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                logits = m_tmp(xt)
            del m_tmp
        pp = F.softmax(logits.float(), dim=1).squeeze(0).cpu().numpy()  # (5, n_ep*6)
        p5 = pp.T.astype(np.float16)  # (n_ep*6, 5)
        p30 = pp.reshape(5, n_ep, 6).mean(axis=2).T.astype(np.float16)  # (n_ep, 5)
        return p5, p30

    def load_or_compute_sfm1ch(rid, is_train):
        d = np.load(os.path.join(local_p18, f"{rid}.npz"))
        x_eeg = d["x_eeg"]  # (C_eeg, T) float16, already 0.3-35Hz bp + Z-norm
        y30 = d["y30"]
        p30_12ch = d["p30"].astype(np.float32)
        c_path = os.path.join(sfm1ch_cache, f"{rid}_sfm1ch.npz")
        if os.path.exists(c_path):
            cd = np.load(c_path)
            p5_all = cd["p5_1ch"]
            p30_all = cd["p30_1ch"]
        else:
            # For train: compute per-channel strictly 1-ch SleepFM targets so channel ch_i gets SleepFM(x_eeg[ch_i])
            # For val: only channel 0 (F4-M1) is needed for diagnostic logging
            n_c = x_eeg.shape[0] if is_train else 1
            p5_list, p30_list = [], []
            for ci in range(n_c):
                p5_c, p30_c = infer_sfm_1ch_array(x_eeg[ci])
                p5_list.append(p5_c)
                p30_list.append(p30_c)
            p5_all = np.stack(p5_list, axis=0)   # (n_c, n_ep*6, 5)
            p30_all = np.stack(p30_list, axis=0) # (n_c, n_ep, 5)
            tmp_c = c_path + ".tmp.npz"
            np.savez_compressed(tmp_c, p5_1ch=p5_all, p30_1ch=p30_all)
            os.replace(tmp_c, c_path)
        return {
            "id": rid,
            "x": x_eeg,
            "y30": y30,
            "p5_1ch": p5_all,
            "p30_1ch": p30_all,
            "p30_12ch": p30_12ch,
        }

    val_data = []
    for idx, rid in enumerate(T004_VAL_60, 1):
        val_data.append(load_or_compute_sfm1ch(rid, is_train=False))
    tr_items = []
    for idx, rid in enumerate(T004_TRAIN_240, 1):
        tr_items.append(load_or_compute_sfm1ch(rid, is_train=True))
        if idx % 60 == 0 or idx == len(T004_TRAIN_240):
            print(f"  [SleepFM 1-ch P18 Train {idx}/{len(T004_TRAIN_240)}] {(time.time()-t_sfm)/60:.1f}m", flush=True)

    del sfm_model_shared
    torch.cuda.empty_cache()

    # Log SleepFM(1-ch) vs SleepFM(12-ch) teacher accuracy on P18 Train (240) and Val (60)
    if not results["p18_teacher_1ch_vs_12ch"]["val_60_1ch"]:
        for split_name, items in [("train_240", tr_items), ("val_60", val_data)]:
            r1, r12 = [], []
            for it in items:
                ev1 = eval_preds(it["p30_1ch"][0].astype(np.float32), it["y30"])
                ev12 = eval_preds(it["p30_12ch"], it["y30"])
                if ev1 is not None:
                    r1.append({"sub": it["id"], **ev1})
                if ev12 is not None:
                    r12.append({"sub": it["id"], **ev12})
            results["p18_teacher_1ch_vs_12ch"][f"{split_name}_1ch"] = r1
            results["p18_teacher_1ch_vs_12ch"][f"{split_name}_12ch"] = r12
            f1_1 = np.mean([x["macro_f1"] for x in r1])
            f1_12 = np.mean([x["macro_f1"] for x in r12])
            print(f"  [P18 {split_name}] SleepFM 1-ch Teacher SubF1={f1_1:.4f} vs. SleepFM 12-ch Teacher SubF1={f1_12:.4f}", flush=True)
        save_results("sfm1ch_targets_done")

    # ==================== STAGE 3: Train TinySleepEdgeNet N=240 x 3 Seeds x 2 Arms ====================
    print("\n[3/4] Training TinySleepEdgeNet (61.8K, N=240, 3 seeds x 2 SleepFM-1ch arms) ...", flush=True)

    def eval_model_on_val(model):
        model.eval()
        f1s = []
        with torch.no_grad():
            for it in val_data:
                x = torch.from_numpy(it["x"][0:1].astype(np.float32)).unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    _, l30 = model(x)
                probs = F.softmax(l30.float(), dim=1).squeeze(0).T.cpu().numpy()
                ev = eval_preds(probs, it["y30"])
                if ev is not None:
                    f1s.append(ev["macro_f1"])
        return float(np.mean(f1s))

    def make_batch(batch_items):
        max_ep = max(len(it["y30"]) for it in batch_items)
        max_t = max_ep * ep_len
        max_p5 = max_ep * 6
        B = len(batch_items)
        X = np.zeros((B, 1, max_t), dtype=np.float32)
        Y30 = np.full((B, max_ep), -1, dtype=np.int64)
        P5 = np.zeros((B, max_p5, 5), dtype=np.float32)
        P30 = np.zeros((B, max_ep, 5), dtype=np.float32)
        M5 = np.zeros((B, max_p5), dtype=np.float32)
        M30 = np.zeros((B, max_ep), dtype=np.float32)
        for i, it in enumerate(batch_items):
            ch_i = random.randrange(it["x"].shape[0])
            n_ep = min(len(it["y30"]), it["x"].shape[1] // ep_len, it["p30_1ch"].shape[1])
            X[i, 0, : n_ep * ep_len] = it["x"][ch_i, : n_ep * ep_len]
            Y30[i, :n_ep] = it["y30"][:n_ep]
            P5[i, : n_ep * 6] = it["p5_1ch"][ch_i, : n_ep * 6]
            P30[i, :n_ep] = it["p30_1ch"][ch_i, :n_ep]
            M5[i, : n_ep * 6] = 1.0
            M30[i, :n_ep] = 1.0
        X_t = gpu_augment_1ch(torch.from_numpy(X).to(device))
        return (
            X_t,
            torch.from_numpy(Y30).to(device),
            torch.from_numpy(P5).to(device),
            torch.from_numpy(P30).to(device),
            torch.from_numpy(M5).to(device),
            torch.from_numpy(M30).to(device),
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
            best_val_f1, best_ep = -1.0, 0
            t_tr = time.time()
            for ep in range(1, 41):
                model.train()
                order = list(range(len(tr_items)))
                random.shuffle(order)
                for i in range(0, len(order), 8):
                    batch_items = [tr_items[j] for j in order[i : i + 8]]
                    X, Y30, P5, P30, M5, M30 = make_batch(batch_items)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                        l5, l30 = model(X)
                        loss = F.cross_entropy(l30, Y30, ignore_index=-1) * arm["w_ce"]
                        if arm["w_kl30"] > 0:
                            loss = loss + arm["w_kl30"] * kl_soft_loss(l30, P30, M30, temp=2.0)
                        if arm["w_hard5"] > 0:
                            loss = loss + arm["w_hard5"] * hard5s_ce_loss(l5, P5, M5)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
                if ep % 10 == 0 or ep == 40:
                    vf1 = eval_model_on_val(model)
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

    del tr_items, val_data
    torch.cuda.empty_cache()

    # ==================== STAGE 4: Zero-Shot Evaluation on HMC (151), CAP (108), UCDDB (25) ====================
    print(f"\n[4/4] Evaluating {len(model_keys)} T011 models on HMC (151), CAP (108), UCDDB (25) ...", flush=True)
    loaded_models = {}
    for k in model_keys:
        m = TinySleepEdgeNet().to(device).eval()
        m.load_state_dict(torch.load(os.path.join(ckpt_dir, f"{k}.pt"), map_location=device))
        loaded_models[k] = m

    def eval_missing(rec_id, prim_ch, sig_raw, sf_orig, y_true, target_dict, keys_needed):
        x_128 = resample_to_128(sig_raw, sf_orig)
        n_ep_sig = len(x_128) // ep_len
        if n_ep_sig < 10:
            return
        x_proc = preprocess_1ch_eeg(x_128[: n_ep_sig * ep_len])
        xt = torch.from_numpy(x_proc).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            for k in keys_needed:
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    _, l30 = loaded_models[k](xt)
                probs = F.softmax(l30.float(), dim=1).squeeze(0).T.cpu().numpy()
                ev = eval_preds(probs, y_true)
                if ev is not None:
                    target_dict[k].append({"sub": rec_id, "prim_ch": prim_ch, **ev})

    # 4A: HMC (151)
    hmc_bucket = "s3://physionet-open/hmc-sleep-staging/1.1/recordings"
    hmc_map = {"Sleep stage W": 0, "Sleep stage N1": 1, "Sleep stage N2": 2, "Sleep stage N3": 3, "Sleep stage R": 4}
    ls_hmc = subprocess.check_output(["aws", "s3", "ls", "--no-sign-request", f"{hmc_bucket}/"], text=True, timeout=120)
    hmc_ids = sorted({line.strip().split()[-1][:-4] for line in ls_hmc.splitlines() if line.strip().endswith(".edf") and "sleepscoring" not in line})
    done_hmc = {k: {r["sub"] for r in results["hmc_per_subject"][k]} for k in model_keys}
    t_h = time.time()
    for idx, rec_id in enumerate(hmc_ids, 1):
        keys_needed = [k for k in model_keys if rec_id not in done_hmc[k]]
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
            eval_missing(rec_id, prim_ch, raw_h.get_data()[0].astype(np.float32), float(raw_h.info["sfreq"]), y_h, results["hmc_per_subject"], keys_needed)
        except Exception as exc:
            print(f"  [Err HMC {rec_id}] {exc}", flush=True)
        finally:
            shutil.rmtree(rec_tmp, ignore_errors=True)
        if idx % 50 == 0 or idx == len(hmc_ids):
            print(f"  [HMC {idx}/{len(hmc_ids)}] {(time.time()-t_h)/60:.1f}m", flush=True)
            save_results(f"eval_hmc_{idx}")

    # 4B: CAP (108)
    cap_bucket = "s3://physionet-open/capslpdb/1.0.0"
    ls_cap = subprocess.check_output(["aws", "s3", "ls", "--no-sign-request", f"{cap_bucket}/"], text=True, timeout=120)
    cap_edfs = sorted([line.strip().split()[-1][:-4] for line in ls_cap.splitlines() if line.strip().endswith(".edf")])
    cap_txts = {line.strip().split()[-1][:-4] for line in ls_cap.splitlines() if line.strip().endswith(".txt")}
    cap_ids = [rid for rid in cap_edfs if rid in cap_txts]
    done_cap = {k: {r["sub"] for r in results["cap_per_subject"][k]} for k in model_keys}
    t_c = time.time()
    for idx, rec_id in enumerate(cap_ids, 1):
        keys_needed = [k for k in model_keys if rec_id not in done_cap[k]]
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
            eval_missing(rec_id, prim_ch, sig_raw[int(round(sub_off * sf_orig)):], sf_orig, y_c, results["cap_per_subject"], keys_needed)
        except Exception as exc:
            print(f"  [Err CAP {rec_id}] {exc}", flush=True)
        finally:
            shutil.rmtree(rec_tmp, ignore_errors=True)
        if idx % 36 == 0 or idx == len(cap_ids):
            print(f"  [CAP {idx}/{len(cap_ids)}] {(time.time()-t_c)/60:.1f}m", flush=True)
            save_results(f"eval_cap_{idx}")

    # 4C: UCDDB (25)
    ucd_bucket = "s3://physionet-open/ucddb/1.0.0"
    ls_ucd = subprocess.check_output(["aws", "s3", "ls", "--no-sign-request", f"{ucd_bucket}/"], text=True, timeout=120)
    ucd_recs = sorted([line.strip().split()[-1][:-4] for line in ls_ucd.splitlines() if line.strip().endswith(".rec")])
    ucd_stages = {line.strip().split()[-1].replace("_stage.txt", "") for line in ls_ucd.splitlines() if line.strip().endswith("_stage.txt")}
    ucd_ids = [rid for rid in ucd_recs if rid in ucd_stages]
    ucd_map = {0: 0, 1: 4, 2: 1, 3: 2, 4: 3, 5: 3, 6: -1, 7: -1}
    done_ucd = {k: {r["sub"] for r in results["ucddb_per_subject"][k]} for k in model_keys}
    for idx, rec_id in enumerate(ucd_ids, 1):
        keys_needed = [k for k in model_keys if rec_id not in done_ucd[k]]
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
                eval_missing(rec_id, prim_ch, raw_u.get_data()[0].astype(np.float32), float(raw_u.info["sfreq"]), y_u, results["ucddb_per_subject"], keys_needed)
        except Exception as exc:
            print(f"  [Err UCDDB {rec_id}] {exc}", flush=True)
        finally:
            shutil.rmtree(rec_tmp, ignore_errors=True)

    save_results("completed_t011")
    print(f"\nDone! T011 completed in {(time.time()-t0_all)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
