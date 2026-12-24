#!/usr/bin/env python3
"""T014: Training-Free N3 Logit-Bias Counterfactual Audit (HMC 151 + CAP 108, N=933, 3 Seeds, Both Backbones)
+ Zero-Shot SleepFMStager 1-ch EEG External Baselines on CAP (108) and UCDDB (25).

Evaluates whether a post-hoc scalar N3 logit bias (+b_N3) applied to trained N=933
Matched 1-ch KD checkpoints can reproduce the staging, clinical TST/SE%/N3%, Bland-Altman
95% LoA, and per-stage F1 gains of Privileged 5s Distillation (Priv-5s).
Also fills zero-shot SleepFM 1-ch EEG baselines on CAP (n=108) and UCDDB (n=25).
"""

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import shutil
import statistics
import sys
import tempfile
import time
import urllib.request
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

warnings.filterwarnings("ignore")

import mne
import numpy as np
from scipy.stats import wilcoxon
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from sleep_lupi.models import TinySleepEdgeNet
from sleep_lupi.preprocessing import bp_chan, resample_to_128

CKPT_DIR = REPO_ROOT / "checkpoints"
OUT_DIR = REPO_ROOT / "raw_outputs" / "T014_n3_logit_bias_counterfactual"
CACHE_DIR = Path("/tmp/t014_cache")
S3_BASE = "https://physionet-open.s3.amazonaws.com"
HMC_STAGE_MAP = {
    "Sleep stage W": 0,
    "Sleep stage N1": 1,
    "Sleep stage N2": 2,
    "Sleep stage N3": 3,
    "Sleep stage R": 4,
}
UCD_STAGE_MAP = {0: 0, 1: 4, 2: 1, 3: 2, 4: 3, 5: 3, 6: -1, 7: -1}


def _conv_dil_norelu(in_c, out_c, k=3, s=1, groups=1, d=1):
    pad = (k + (k - 1) * (d - 1) - 1) // 2
    return nn.Sequential(
        nn.Conv1d(in_c, out_c, k, s, padding=pad, groups=groups, bias=False, dilation=d),
        nn.BatchNorm1d(out_c),
    )


def _conv_dil_dim2(in_c, out_c, k=3, s=1, groups=1, d=1):
    pad = (k + (k - 1) * (d - 1) - 1) // 2
    return nn.Sequential(
        nn.Conv1d(in_c, out_c, k, s, padding=pad, groups=groups, bias=False, dilation=d),
        nn.BatchNorm1d(out_c),
        nn.ReLU6(),
        nn.Conv1d(out_c, out_c, k, 1, padding=pad, groups=groups, bias=False, dilation=d),
        nn.BatchNorm1d(out_c),
    )


class _MSFEM(nn.Module):
    def __init__(self, in_c, out_c, k=3, dilation_list=(1, 3, 5)):
        super().__init__()
        if out_c / in_c == 2:
            self.downsample = True
        elif out_c / in_c == 1 or in_c == 1:
            self.downsample = False
        else:
            raise ValueError(f"Unsupported channel ratio {in_c}->{out_c}")
        s = 2 if self.downsample else 1
        self.convs = nn.ModuleList([_conv_dil_dim2(in_c, out_c, k, s, 1, d) for d in dilation_list])
        self.relu = nn.ReLU6()
        if self.downsample:
            self.ds_layer = _conv_dil_norelu(in_c, out_c, 1, s, 1, 1)

    def forward(self, x0):
        x1 = self.convs[0](x0)
        for conv in self.convs[1:]:
            x1 = x1 + conv(x0)
        if self.downsample:
            x0 = self.ds_layer(x0)
        return self.relu(x1 + x0)


class SomnoNetNanoArch(nn.Module):
    """Exact 49,237-param SomnoNet-Nano architecture (Guo & Sun, IEEE JBHI 2026, commit 6b01cac)."""

    def __init__(self, num_classes=5, sample=128):
        super().__init__()
        self.sample = sample
        self.win = sample * 3 // 2
        self.stride = sample * 3 // 4
        self.conv_res0 = _MSFEM(1, 16, 3, dilation_list=[1, 3, 5])
        self.conv_res1 = _MSFEM(16, 32, 3, dilation_list=[1, 3, 5])
        self.conv_res2 = _MSFEM(32, 32, 3, dilation_list=[1, 3, 5])
        self.pool1 = nn.MaxPool1d(2, 2)
        self.pool2 = nn.MaxPool1d(2, 2)
        self.rnn0 = nn.GRU(32, 32, num_layers=1, bidirectional=True, batch_first=True)
        self.fc1 = nn.Linear(64, num_classes)

    def encode_chunk(self, x):
        B, _, T = x.shape
        ep_len = 30 * self.sample
        n_ep = T // ep_len
        x_ep = x[:, :, : n_ep * ep_len].reshape(B * n_ep, ep_len)
        segs = torch.stack([x_ep[:, i * self.stride : i * self.stride + self.win] for i in range(39)], dim=1)
        s_in = segs.reshape(B * n_ep * 39, 1, self.win)
        h = self.pool1(self.conv_res0(s_in))
        h = self.pool2(self.conv_res1(h))
        h = self.conv_res2(h)
        return h.mean(dim=-1).reshape(B, n_ep * 39, 32)

    def decode_seq(self, h):
        B, L, _ = h.shape
        n_ep = L // 39
        h_seq, _ = self.rnn0(h)
        h_30s = h_seq.reshape(B * n_ep, 39, 64).mean(dim=1).reshape(B, n_ep, 64)
        return self.fc1(h_30s).transpose(1, 2)

    def forward_full(self, xt: torch.Tensor, max_ep: int = 1000, overlap: int = 60) -> torch.Tensor:
        """Full-night forward with 1000-epoch overlap chunking for >14 h CAP nights (matches T010)."""
        ep_len = 30 * self.sample
        n_ep = xt.shape[-1] // ep_len
        if n_ep <= max_ep:
            chunks = [self.encode_chunk(xt[:, :, e0 * ep_len : min(e0 + 160, n_ep) * ep_len]) for e0 in range(0, n_ep, 160)]
            return self.decode_seq(torch.cat(chunks, dim=1))
        out = torch.zeros((1, 5, n_ep), device=xt.device, dtype=torch.float32)
        step = max_ep - 2 * overlap
        start = 0
        while start < n_ep:
            end = min(start + max_ep, n_ep)
            sub_x = xt[:, :, start * ep_len : end * ep_len]
            n_sub = end - start
            chunks = [self.encode_chunk(sub_x[:, :, e0 * ep_len : min(e0 + 160, n_sub) * ep_len]) for e0 in range(0, n_sub, 160)]
            l_sub = self.decode_seq(torch.cat(chunks, dim=1)).float()
            keep_l = 0 if start == 0 else overlap
            keep_r = n_sub if end == n_ep else (n_sub - overlap)
            out[:, :, start + keep_l : start + keep_r] = l_sub[:, :, keep_l:keep_r]
            if end == n_ep:
                break
            start += step
        return out


def list_s3_keys(prefix: str) -> list[str]:
    keys = []
    token = None
    while True:
        url = f"{S3_BASE}/?list-type=2&prefix={prefix}"
        if token:
            url += f"&continuation-token={urllib.request.quote(token, safe='')}"
        xml_bytes = urllib.request.urlopen(url, timeout=60).read()
        root = ET.fromstring(xml_bytes)
        ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        for c in root.findall("s3:Contents", ns):
            keys.append(c.find("s3:Key", ns).text)
        trunc = root.find("s3:IsTruncated", ns)
        if trunc is not None and trunc.text == "true":
            token = root.find("s3:NextContinuationToken", ns).text
        else:
            break
    return keys


def parse_hms_sec(tok: str):
    m = re.search(r"(\d{1,2})[:.](\d{2})[:.](\d{2})", tok)
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) if m else None


def read_edf_header_starttime(edf_path: Path, meas_date):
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


def parse_cap_txt_exact(txt_path: Path, edf_sec, total_sec: float):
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


def pick_cap_eeg_ch(ch_names: list[str]) -> str:
    prefs = ["F4-A1", "F4-M1", "C4-A1", "C4-M1", "F3-A2", "F3-M2", "C3-A2", "C3-M2",
             "F4-C4", "C4-P4", "F3-C3", "C3-P3", "FP2-F4", "FP1-F3", "C4A1", "C3A2", "F4A1", "F3A2"]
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


def fetch_hmc(rec_id: str) -> tuple[str, str]:
    cdir = CACHE_DIR / "hmc"
    cdir.mkdir(parents=True, exist_ok=True)
    npz_path = cdir / f"{rec_id}.npz"
    if npz_path.exists():
        return rec_id, "cached"
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"hmc_{rec_id}_", dir="/tmp"))
    try:
        sig_edf = tmp_dir / f"{rec_id}.edf"
        scr_edf = tmp_dir / f"{rec_id}_sleepscoring.edf"
        urllib.request.urlretrieve(f"{S3_BASE}/hmc-sleep-staging/1.1/recordings/{rec_id}.edf", str(sig_edf))
        urllib.request.urlretrieve(f"{S3_BASE}/hmc-sleep-staging/1.1/recordings/{rec_id}_sleepscoring.edf", str(scr_edf))
        raw_h = mne.io.read_raw_edf(str(sig_edf), preload=False, verbose=False)
        eeg_h = [c for c in raw_h.ch_names if "EEG" in c.upper()]
        prim_ch = next((c for c in eeg_h if "F4" in c.upper()), None) or next((c for c in eeg_h if "C4" in c.upper()), eeg_h[0])
        raw_h.pick([prim_ch]).load_data(verbose=False)
        ann = mne.read_annotations(str(scr_edf))
        n_eps = int(raw_h.times[-1] // 30)
        y_h = np.full(n_eps, -1, dtype=np.int8)
        for onset, dur, desc in zip(ann.onset, ann.duration, ann.description):
            if desc in HMC_STAGE_MAP:
                y_h[max(0, int(round(onset / 30.0))) : min(n_eps, int(round((onset + dur) / 30.0)))] = HMC_STAGE_MAP[desc]
        x_128 = resample_to_128(raw_h.get_data()[0].astype(np.float64), float(raw_h.info["sfreq"]))
        ep_len = 30 * 128
        n_ep_sig = len(x_128) // ep_len
        x_proc = bp_chan(x_128[: n_ep_sig * ep_len], 128.0)
        np.savez_compressed(str(npz_path), x_proc=x_proc.astype(np.float32), y30=y_h.astype(np.int8), prim_ch=np.array(prim_ch))
        return rec_id, "ok"
    except Exception as exc:
        return rec_id, f"ERR:{exc}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def fetch_cap(rec_id: str) -> tuple[str, str]:
    cdir = CACHE_DIR / "cap"
    cdir.mkdir(parents=True, exist_ok=True)
    npz_path = cdir / f"{rec_id}.npz"
    if npz_path.exists():
        return rec_id, "cached"
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"cap_{rec_id}_", dir="/tmp"))
    try:
        edf_p = tmp_dir / f"{rec_id}.edf"
        txt_p = tmp_dir / f"{rec_id}.txt"
        urllib.request.urlretrieve(f"{S3_BASE}/capslpdb/1.0.0/{rec_id}.edf", str(edf_p))
        urllib.request.urlretrieve(f"{S3_BASE}/capslpdb/1.0.0/{rec_id}.txt", str(txt_p))
        raw_c = mne.io.read_raw_edf(str(edf_p), preload=False, verbose=False)
        prim_ch = pick_cap_eeg_ch(raw_c.ch_names)
        raw_c.pick([prim_ch]).load_data(verbose=False)
        sf_orig = float(raw_c.info["sfreq"])
        sig_raw = raw_c.get_data()[0].astype(np.float64)
        edf_sec = read_edf_header_starttime(edf_p, raw_c.info.get("meas_date"))
        y_c, sub_off = parse_cap_txt_exact(txt_p, edf_sec, len(sig_raw) / sf_orig)
        if y_c is None or int((y_c >= 0).sum()) < 100:
            return rec_id, "SKIP"
        sig_aligned = sig_raw[int(round(sub_off * sf_orig)):]
        x_128 = resample_to_128(sig_aligned, sf_orig)
        ep_len = 30 * 128
        n_ep_sig = len(x_128) // ep_len
        x_proc = bp_chan(x_128[: n_ep_sig * ep_len], 128.0)
        np.savez_compressed(str(npz_path), x_proc=x_proc.astype(np.float32), y30=y_c.astype(np.int8), prim_ch=np.array(prim_ch))
        return rec_id, "ok"
    except Exception as exc:
        return rec_id, f"ERR:{exc}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def fetch_ucddb(rec_id: str) -> tuple[str, str]:
    cdir = CACHE_DIR / "ucddb"
    cdir.mkdir(parents=True, exist_ok=True)
    npz_path = cdir / f"{rec_id}.npz"
    if npz_path.exists():
        return rec_id, "cached"
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"ucd_{rec_id}_", dir="/tmp"))
    try:
        edf_p = tmp_dir / f"{rec_id}.edf"
        st_p = tmp_dir / f"{rec_id}_stage.txt"
        urllib.request.urlretrieve(f"{S3_BASE}/ucddb/1.0.0/{rec_id}.rec", str(edf_p))
        urllib.request.urlretrieve(f"{S3_BASE}/ucddb/1.0.0/{rec_id}_stage.txt", str(st_p))
        raw_u = mne.io.read_raw_edf(str(edf_p), preload=False, verbose=False)
        prim_ch = next((c for c in raw_u.ch_names if "C4" in c.upper()), None) or next((c for c in raw_u.ch_names if "C3" in c.upper()), raw_u.ch_names[0])
        raw_u.pick([prim_ch]).load_data(verbose=False)
        y_list = [UCD_STAGE_MAP.get(int(line.strip()), -1) for line in open(st_p, "r", encoding="latin-1", errors="ignore") if line.strip().isdigit()]
        y_u = np.array(y_list, dtype=np.int8)
        x_128 = resample_to_128(raw_u.get_data()[0].astype(np.float64), float(raw_u.info["sfreq"]))
        ep_len = 30 * 128
        n_ep_sig = len(x_128) // ep_len
        x_proc = bp_chan(x_128[: n_ep_sig * ep_len], 128.0)
        np.savez_compressed(str(npz_path), x_proc=x_proc.astype(np.float32), y30=y_u.astype(np.int8), prim_ch=np.array(prim_ch))
        return rec_id, "ok"
    except Exception as exc:
        return rec_id, f"ERR:{exc}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def cm_from_logits(logits: np.ndarray, y_true: np.ndarray, b_n3: float = 0.0) -> np.ndarray:
    n = min(len(logits), len(y_true))
    y = y_true[:n]
    valid = (y >= 0) & (y < 5)
    yv = y[valid]
    lv = logits[:n][valid]
    if b_n3 != 0.0:
        lv = lv.copy()
        lv[:, 3] += b_n3
    yp = lv.argmax(axis=1)
    cm = np.zeros((5, 5), dtype=np.int64)
    np.add.at(cm, (yv, yp), 1)
    return cm


def metrics_from_cm(cm: np.ndarray) -> dict:
    cm_f = cm.astype(np.float64)
    tot = float(cm_f.sum())
    rs = cm_f.sum(axis=1)
    cs = cm_f.sum(axis=0)
    f1s = [(2.0 * cm_f[i, i] / (rs[i] + cs[i])) if (rs[i] + cs[i]) > 0 else 0.0 for i in range(5)]
    po = float(np.trace(cm_f) / tot)
    pe = float(np.dot(rs, cs) / (tot * tot))
    kap = (po - pe) / (1.0 - pe) if (1.0 - pe) > 0 else 0.0
    t_tst = float(rs[1:].sum() * 0.5)
    p_tst = float(cs[1:].sum() * 0.5)
    t_se = float(rs[1:].sum() / tot * 100.0)
    p_se = float(cs[1:].sum() / tot * 100.0)
    t_n3p = float(rs[3] * 0.5 / t_tst * 100.0) if t_tst > 0 else 0.0
    p_n3p = float(cs[3] * 0.5 / p_tst * 100.0) if p_tst > 0 else 0.0
    return {
        "f1": sum(f1s) / 5.0,
        "kap": kap,
        "f1_per_stage": f1s,
        "n3_mae": abs(p_n3p - t_n3p),
        "n3_err": p_n3p - t_n3p,
        "tst_mae": abs(p_tst - t_tst),
        "tst_err": p_tst - t_tst,
        "se_mae": abs(p_se - t_se),
        "se_err": p_se - t_se,
    }


def exact_sign_p(wins: int, n_non_tie: int) -> float:
    if n_non_tie == 0:
        return 1.0
    k = min(wins, n_non_tie - wins)
    tail = sum(math.comb(n_non_tie, i) for i in range(k + 1)) * (0.5 ** n_non_tie)
    return min(1.0, 2.0 * tail)


def boot_ci(diffs: list[float], n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(n_boot))
    return sum(diffs) / n, means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def summarize_3seed(cms_by_seed: dict[int, dict[str, np.ndarray]], subs: list[str]) -> dict:
    seeds = sorted(cms_by_seed.keys())
    per_seed = {}
    for sd in seeds:
        ms = [metrics_from_cm(cms_by_seed[sd][s]) for s in subs]
        per_seed[sd] = {
            "sub_f1": statistics.mean(m["f1"] for m in ms),
            "sub_kap": statistics.mean(m["kap"] for m in ms),
        }
    subj_avg = {}
    for s in subs:
        ms = [metrics_from_cm(cms_by_seed[sd][s]) for sd in seeds]
        subj_avg[s] = {
            "f1": statistics.mean(m["f1"] for m in ms),
            "kap": statistics.mean(m["kap"] for m in ms),
            "n3_mae": statistics.mean(m["n3_mae"] for m in ms),
            "n3_err": statistics.mean(m["n3_err"] for m in ms),
            "tst_mae": statistics.mean(m["tst_mae"] for m in ms),
            "tst_err": statistics.mean(m["tst_err"] for m in ms),
            "se_mae": statistics.mean(m["se_mae"] for m in ms),
        }
    n3_errs = [subj_avg[s]["n3_err"] for s in subs]
    tst_errs = [subj_avg[s]["tst_err"] for s in subs]
    n3_mean, n3_sd = statistics.mean(n3_errs), statistics.stdev(n3_errs)
    tst_mean, tst_sd = statistics.mean(tst_errs), statistics.stdev(tst_errs)

    cm_pool = np.zeros((5, 5), dtype=np.int64)
    for sd in seeds:
        for s in subs:
            cm_pool += cms_by_seed[sd][s]
    pm = metrics_from_cm(cm_pool)
    return {
        "n_nights": len(subs),
        "sub_f1_mean": round(statistics.mean(per_seed[sd]["sub_f1"] for sd in seeds), 4),
        "sub_f1_sd": round(statistics.stdev(per_seed[sd]["sub_f1"] for sd in seeds), 4),
        "sub_kap_mean": round(statistics.mean(per_seed[sd]["sub_kap"] for sd in seeds), 4),
        "sub_kap_sd": round(statistics.stdev(per_seed[sd]["sub_kap"] for sd in seeds), 4),
        "n3_mae": round(statistics.mean(subj_avg[s]["n3_mae"] for s in subs), 2),
        "n3_bias": round(n3_mean, 2),
        "n3_loa": [round(n3_mean - 1.96 * n3_sd, 1), round(n3_mean + 1.96 * n3_sd, 1)],
        "n3_loa_width": round(2 * 1.96 * n3_sd, 1),
        "tst_mae": round(statistics.mean(subj_avg[s]["tst_mae"] for s in subs), 2),
        "tst_bias": round(tst_mean, 2),
        "tst_loa": [round(tst_mean - 1.96 * tst_sd, 1), round(tst_mean + 1.96 * tst_sd, 1)],
        "tst_loa_width": round(2 * 1.96 * tst_sd, 1),
        "se_mae": round(statistics.mean(subj_avg[s]["se_mae"] for s in subs), 2),
        "n3_to_n2_pct": round(float(cm_pool[3, 2] / cm_pool[3].sum() * 100.0), 1),
        "n2_to_n3_pct": round(float(cm_pool[2, 3] / cm_pool[2].sum() * 100.0), 1),
        "pool_f1_stages_pct": [round(x * 100.0, 1) for x in pm["f1_per_stage"]],
        "_subj_avg": subj_avg,
    }


def paired_compare(sa_priv: dict, sa_cf: dict, subs: list[str]) -> dict:
    out = {}
    for metric, scale, higher_better in [
        ("f1", 100.0, True),
        ("kap", 100.0, True),
        ("n3_mae", 1.0, False),
        ("tst_mae", 1.0, False),
        ("se_mae", 1.0, False),
    ]:
        diffs = [(sa_priv[s][metric] - sa_cf[s][metric]) * scale for s in subs]
        m, lo, hi = boot_ci(diffs)
        wins = sum(1 for d in diffs if (d > 0 if higher_better else d < 0))
        nt = sum(1 for d in diffs if d != 0)
        p_sign = exact_sign_p(wins, nt)
        try:
            p_wilc = float(wilcoxon(diffs).pvalue)
        except Exception:
            p_wilc = 1.0
        out[metric] = {
            "delta": round(m, 2),
            "ci95": [round(lo, 2), round(hi, 2)],
            "wins": f"{wins}/{nt}",
            "p_sign": p_sign,
            "p_wilc": p_wilc,
        }
    return out


def run_counterfactual_cohort(cohort_name: str, ids: list[str], models: dict, device: torch.device) -> dict:
    seeds = [42, 123, 2026]
    logits_store = {(arch, arm, sd): {} for arch in ["tinynet", "somnonet_nano"] for arm in ["1chkd", "priv5s"] for sd in seeds}
    y_store = {}
    t_inf = time.time()
    cdir = CACHE_DIR / cohort_name
    for idx, rec_id in enumerate(ids, 1):
        d = np.load(str(cdir / f"{rec_id}.npz"))
        x_proc = d["x_proc"]
        y_store[rec_id] = d["y30"]
        n_ep = len(x_proc) // 3840
        xt = torch.from_numpy(x_proc[: n_ep * 3840]).reshape(1, 1, n_ep * 3840).to(device)
        with torch.no_grad():
            for arm in ["1chkd", "priv5s"]:
                for sd in seeds:
                    _, l30_t = models[("tinynet", arm, sd)](xt)
                    logits_store[("tinynet", arm, sd)][rec_id] = l30_t[0].T.float().cpu().numpy()
                    l30_n = models[("somnonet_nano", arm, sd)].forward_full(xt)
                    logits_store[("somnonet_nano", arm, sd)][rec_id] = l30_n[0].T.float().cpu().numpy()
        if idx % 30 == 0 or idx == len(ids):
            print(f"  [{cohort_name.upper()}] Inferred {idx}/{len(ids)} nights ({time.time()-t_inf:.1f}s)", flush=True)

    b_grid = [round(0.05 * i, 2) for i in range(51)]
    res = {"cohort": cohort_name.upper(), "n_nights": len(ids), "backbones": {}}
    for arch in ["tinynet", "somnonet_nano"]:
        cms_priv = {sd: {s: cm_from_logits(logits_store[(arch, "priv5s", sd)][s], y_store[s], 0.0) for s in ids} for sd in seeds}
        cms_base = {sd: {s: cm_from_logits(logits_store[(arch, "1chkd", sd)][s], y_store[s], 0.0) for s in ids} for sd in seeds}
        s_priv = summarize_3seed(cms_priv, ids)
        s_base = summarize_3seed(cms_base, ids)

        sweep = []
        for b in b_grid:
            cms_b = {sd: {s: cm_from_logits(logits_store[(arch, "1chkd", sd)][s], y_store[s], b) for s in ids} for sd in seeds}
            sb = summarize_3seed(cms_b, ids)
            sweep.append({"b_n3": b, **{k: v for k, v in sb.items() if k != "_subj_avg"}})

        best_n3 = min(sweep, key=lambda r: r["n3_mae"])
        best_f1 = max(sweep, key=lambda r: r["sub_f1_mean"])
        best_kap = max(sweep, key=lambda r: r["sub_kap_mean"])

        cms_opt_n3 = {sd: {s: cm_from_logits(logits_store[(arch, "1chkd", sd)][s], y_store[s], best_n3["b_n3"]) for s in ids} for sd in seeds}
        s_opt_n3 = summarize_3seed(cms_opt_n3, ids)
        paired_n3 = paired_compare(s_priv["_subj_avg"], s_opt_n3["_subj_avg"], ids)

        cms_opt_f1 = {sd: {s: cm_from_logits(logits_store[(arch, "1chkd", sd)][s], y_store[s], best_f1["b_n3"]) for s in ids} for sd in seeds}
        s_opt_f1 = summarize_3seed(cms_opt_f1, ids)
        paired_f1 = paired_compare(s_priv["_subj_avg"], s_opt_f1["_subj_avg"], ids)

        res["backbones"][arch] = {
            "matched_1ch_kd_b0": {k: v for k, v in s_base.items() if k != "_subj_avg"},
            "priv5s": {k: v for k, v in s_priv.items() if k != "_subj_avg"},
            "oracle_n3_mae_opt": best_n3,
            "oracle_subf1_opt": best_f1,
            "oracle_kap_opt": best_kap,
            "paired_priv5s_vs_oracle_n3_mae_opt": paired_n3,
            "paired_priv5s_vs_oracle_subf1_opt": paired_f1,
        }
        print(f"\n=== {cohort_name.upper()} / {arch.upper()} (n={len(ids)}, 3-seed) ===", flush=True)
        print(f"  1ch-KD (b=0.00): SubF1={s_base['sub_f1_mean']:.4f}, Kap={s_base['sub_kap_mean']:.4f}, N3MAE={s_base['n3_mae']:.2f}%, N3Bias={s_base['n3_bias']:+.2f}%, TSTMAE={s_base['tst_mae']:.2f}m (LoA={s_base['tst_loa_width']:.1f}m), SE={s_base['se_mae']:.2f}%, 5F1={s_base['pool_f1_stages_pct']}", flush=True)
        print(f"  Oracle N3-opt (b={best_n3['b_n3']:.2f}): SubF1={best_n3['sub_f1_mean']:.4f}, Kap={best_n3['sub_kap_mean']:.4f}, N3MAE={best_n3['n3_mae']:.2f}%, N3Bias={best_n3['n3_bias']:+.2f}%, TSTMAE={best_n3['tst_mae']:.2f}m (LoA={best_n3['tst_loa_width']:.1f}m), SE={best_n3['se_mae']:.2f}%, 5F1={best_n3['pool_f1_stages_pct']}", flush=True)
        print(f"  Oracle F1-opt (b={best_f1['b_n3']:.2f}): SubF1={best_f1['sub_f1_mean']:.4f}, Kap={best_f1['sub_kap_mean']:.4f}, N3MAE={best_f1['n3_mae']:.2f}%, N3Bias={best_f1['n3_bias']:+.2f}%, TSTMAE={best_f1['tst_mae']:.2f}m (LoA={best_f1['tst_loa_width']:.1f}m), SE={best_f1['se_mae']:.2f}%, 5F1={best_f1['pool_f1_stages_pct']}", flush=True)
        print(f"  Priv-5s (Ours):  SubF1={s_priv['sub_f1_mean']:.4f}, Kap={s_priv['sub_kap_mean']:.4f}, N3MAE={s_priv['n3_mae']:.2f}%, N3Bias={s_priv['n3_bias']:+.2f}%, TSTMAE={s_priv['tst_mae']:.2f}m (LoA={s_priv['tst_loa_width']:.1f}m), SE={s_priv['se_mae']:.2f}%, 5F1={s_priv['pool_f1_stages_pct']}", flush=True)
        print(f"  Paired Priv-5s vs Oracle N3-opt: {json.dumps(paired_n3)}", flush=True)
        print(f"  Paired Priv-5s vs Oracle F1-opt: {json.dumps(paired_f1)}", flush=True)
    return res


def eval_sleepfm_1ch(cohort_name: str, ids: list[str], device: torch.device) -> dict:
    from braindecode.models import SleepFMStager

    ep_len = 30 * 128
    max_ep = 1300
    overlap = 60
    sfm = SleepFMStager.from_pretrained(
        n_chans=1, n_outputs=5, n_times=max_ep * ep_len, sfreq=128, channel_modalities=["BAS"]
    ).to(device).eval()

    cdir = CACHE_DIR / cohort_name
    rows = []
    cm_pool = np.zeros((5, 5), dtype=np.int64)
    for rec_id in ids:
        d = np.load(str(cdir / f"{rec_id}.npz"))
        x_proc = d["x_proc"]
        y_true = d["y30"]
        n_ep = len(x_proc) // ep_len
        if n_ep <= max_ep:
            n_times = n_ep * ep_len
            xt = torch.from_numpy(x_proc[:n_times].astype(np.float32)).view(1, 1, n_times).to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.float16):
                logits = sfm(xt)
            pp = F.softmax(logits.float(), dim=1).squeeze(0).cpu().numpy()  # (5, n_ep*6)
        else:
            pp = np.zeros((5, n_ep * 6), dtype=np.float32)
            step = max_ep - 2 * overlap
            start = 0
            while start < n_ep:
                end = min(start + max_ep, n_ep)
                n_sub = end - start
                xt = torch.from_numpy(
                    x_proc[start * ep_len : end * ep_len].astype(np.float32)
                ).view(1, 1, n_sub * ep_len).to(device)
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.float16):
                    logits = sfm(xt)
                pp_sub = F.softmax(logits.float(), dim=1).squeeze(0).cpu().numpy()
                keep_l = 0 if start == 0 else overlap
                keep_r = n_sub if end == n_ep else (n_sub - overlap)
                pp[:, (start + keep_l) * 6 : (start + keep_r) * 6] = pp_sub[:, keep_l * 6 : keep_r * 6]
                if end == n_ep:
                    break
                start += step
        p30 = pp.reshape(5, n_ep, 6).mean(axis=2).T  # (n_ep, 5)
        n = min(len(p30), len(y_true))
        yv = y_true[:n]
        valid = (yv >= 0) & (yv < 5)
        if int(valid.sum()) < 20:
            continue
        yp = p30[:n][valid].argmax(axis=1)
        cm = np.zeros((5, 5), dtype=np.int64)
        np.add.at(cm, (yv[valid], yp), 1)
        cm_pool += cm
        m = metrics_from_cm(cm)
        rows.append({
            "sub": rec_id,
            "f1": m["f1"],
            "kap": m["kap"],
            "n3_mae": m["n3_mae"],
            "n3_err": m["n3_err"],
            "tst_mae": m["tst_mae"],
            "se_mae": m["se_mae"],
            "cm": cm.tolist(),
        })

    pm = metrics_from_cm(cm_pool)
    out = {
        "cohort": cohort_name.upper(),
        "n_nights": len(rows),
        "sub_f1_mean": round(statistics.mean(r["f1"] for r in rows), 4),
        "sub_f1_sd": round(statistics.stdev(r["f1"] for r in rows), 4),
        "sub_kap_mean": round(statistics.mean(r["kap"] for r in rows), 4),
        "sub_kap_sd": round(statistics.stdev(r["kap"] for r in rows), 4),
        "n3_mae": round(statistics.mean(r["n3_mae"] for r in rows), 2),
        "n3_bias": round(statistics.mean(r["n3_err"] for r in rows), 2),
        "tst_mae": round(statistics.mean(r["tst_mae"] for r in rows), 2),
        "se_mae": round(statistics.mean(r["se_mae"] for r in rows), 2),
        "pool_f1_stages_pct": [round(x * 100.0, 1) for x in pm["f1_per_stage"]],
        "per_subject": rows,
    }
    print(
        f"=== SleepFM 1-ch EEG Zero-Shot on {cohort_name.upper()} (n={len(rows)}): "
        f"SubF1={out['sub_f1_mean']:.4f}, Kap={out['sub_kap_mean']:.4f}, "
        f"N3MAE={out['n3_mae']:.2f}%, TSTMAE={out['tst_mae']:.2f}m, 5F1={out['pool_f1_stages_pct']} ===",
        flush=True,
    )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sleepfm-only", action="store_true", help="Run only SleepFM 1-ch EEG on CAP (108) & UCDDB (25)")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def run_pool(fn, ids, tag):
        t_s = time.time()
        ok_ids, errs = [], []
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            for i, (rid, st) in enumerate(pool.map(fn, ids), 1):
                if st in ("ok", "cached"):
                    ok_ids.append(rid)
                elif st.startswith("ERR:"):
                    errs.append((rid, st))
                if i % 30 == 0 or i == len(ids):
                    print(f"  [{tag}] {i}/{len(ids)} ok={len(ok_ids)} err={len(errs)} ({time.time()-t_s:.1f}s)", flush=True)
        if errs:
            print(f"  [{tag}] WARN errors: {errs[:5]}", flush=True)
        return sorted(ok_ids)

    cap_keys = list_s3_keys("capslpdb/1.0.0/")
    cap_edfs = sorted([k.split("/")[-1][:-4] for k in cap_keys if k.endswith(".edf")])
    cap_txts = {k.split("/")[-1][:-4] for k in cap_keys if k.endswith(".txt")}
    cap_ids = [r for r in cap_edfs if r in cap_txts]
    ucd_keys = list_s3_keys("ucddb/1.0.0/")
    ucd_recs = sorted([k.split("/")[-1][:-4] for k in ucd_keys if k.endswith(".rec")])
    ucd_st = {k.split("/")[-1].replace("_stage.txt", "") for k in ucd_keys if k.endswith("_stage.txt")}
    ucd_ids = [r for r in ucd_recs if r in ucd_st]

    if args.sleepfm_only:
        print(f"[SleepFM-Only] Streaming CAP ({len(cap_ids)}) & UCDDB ({len(ucd_ids)}) ...", flush=True)
        cap_ok = run_pool(fetch_cap, cap_ids, "CAP")
        ucd_ok = run_pool(fetch_ucddb, ucd_ids, "UCDDB")
        sfm_cap = eval_sleepfm_1ch("cap", cap_ok, device)
        sfm_ucd = eval_sleepfm_1ch("ucddb", ucd_ok, device)
        payload = {
            "elapsed_sec": round(time.time() - t0, 1),
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "sleepfm_1ch_external": {"cap": sfm_cap, "ucddb": sfm_ucd},
        }
        out_path = OUT_DIR / "t014_sleepfm_1ch.json"
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"Saved {out_path} in {(time.time()-t0)/60:.1f} min!", flush=True)
        return

    # 1. Load all 12 student checkpoints cleanly first
    print("[1/5] Loading all 12 N=933 checkpoints (2 backbones x 2 arms x 3 seeds) ...", flush=True)
    seeds = [42, 123, 2026]
    models = {}
    for arch in ["tinynet", "somnonet_nano"]:
        for arm in ["1chkd", "priv5s"]:
            for sd in seeds:
                p = CKPT_DIR / f"{arch}_n933_{arm}_seed{sd}.pt"
                m = TinySleepEdgeNet() if arch == "tinynet" else SomnoNetNanoArch()
                m.load_state_dict(torch.load(str(p), map_location="cpu", weights_only=True), strict=True)
                models[(arch, arm, sd)] = m.to(device).eval()
    print("  All 12 checkpoints loaded cleanly!", flush=True)

    # 2. Stream-cache HMC (151), CAP (108), UCDDB (25) in parallel
    print("[2/5] Streaming HMC (151), CAP (108), and UCDDB (25) from AWS Open Data S3 ...", flush=True)
    hmc_keys = list_s3_keys("hmc-sleep-staging/1.1/recordings/")
    hmc_ids = sorted({k.split("/")[-1][:-4] for k in hmc_keys if k.endswith(".edf") and "sleepscoring" not in k})
    print(f"  Discovered: HMC={len(hmc_ids)}, CAP={len(cap_ids)}, UCDDB={len(ucd_ids)}", flush=True)

    hmc_ok = run_pool(fetch_hmc, hmc_ids, "HMC")
    cap_ok = run_pool(fetch_cap, cap_ids, "CAP")
    ucd_ok = run_pool(fetch_ucddb, ucd_ids, "UCDDB")

    # 3. Counterfactual N3 logit-bias sweep on HMC (151) & CAP (108)
    print("\n[3/5] Running N3 logit-bias counterfactual on HMC & CAP (both backbones, 3 seeds) ...", flush=True)
    cf_hmc = run_counterfactual_cohort("hmc", hmc_ok, models, device)
    cf_cap = run_counterfactual_cohort("cap", cap_ok, models, device)

    # 4. Zero-shot SleepFM 1-ch EEG on CAP (108) & UCDDB (25)
    print("\n[4/5] Running zero-shot SleepFMStager 1-ch EEG on CAP (108) & UCDDB (25) ...", flush=True)
    sfm_cap = eval_sleepfm_1ch("cap", cap_ok, device)
    sfm_ucd = eval_sleepfm_1ch("ucddb", ucd_ok, device)

    payload = {
        "elapsed_sec": round(time.time() - t0, 1),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "counterfactual_n3_logit_bias": {"hmc": cf_hmc, "cap": cf_cap},
        "sleepfm_1ch_external": {"cap": sfm_cap, "ucddb": sfm_ucd},
    }
    out_path = OUT_DIR / "t014_results.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\n[5/5] Saved {out_path} in {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
