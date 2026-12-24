"""Canonical signal preprocessing, pre-padding augmentation, and CAP timestamp alignment."""

from math import gcd
import re
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

P18_EEG_ORDER = ["F4-M1", "C4-M1", "F3-M2", "C3-M2"]

CAP_EEG_PRIORITY = [
    "F4-A1", "F4-M1", "C4-A1", "C4-M1",
    "F3-A2", "F3-M2", "C3-A2", "C3-M2",
    "F4-C4", "C4-P4", "F3-C3", "C3-P3",
    "FP2-F4", "FP1-F3", "C4A1", "C3A2", "F4A1", "F3A2",
]


def bp_chan(sig: np.ndarray, sf: float, low: float = 0.3, high: float = 35.0) -> np.ndarray:
    """Zero-phase 4th-order Butterworth SOS bandpass + per-recording Z-norm clipped to [-10, 10]."""
    nyq = 0.5 * sf
    hi = min(high, nyq * 0.95)
    lo = max(0.01, low)
    sos = butter(4, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    y = sosfiltfilt(sos, sig.astype(np.float64))
    y = (y - y.mean()) / (y.std() + 1e-8)
    return np.clip(y, -10.0, 10.0).astype(np.float32)


def resample_to_128(sig: np.ndarray, sf_orig: float) -> np.ndarray:
    """Polyphase resampling to 128 Hz in float64 precision."""
    sf_i = int(round(sf_orig))
    if sf_i == 128:
        return sig.astype(np.float32)
    g = gcd(128, sf_i)
    return resample_poly(sig.astype(np.float64), 128 // g, sf_i // g).astype(np.float32)


def augment_1ch(x_np: np.ndarray) -> np.ndarray:
    """Pre-padding single-channel waveform augmentation (never applied to padded zero tails)."""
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


def pick_cap_eeg_ch(ch_names: list[str]) -> str | None:
    """Fixed a-priori CAP single-channel EEG lead selection hierarchy."""
    up_map = {c.upper().replace("EEG ", "").strip(): c for c in ch_names}
    for p in CAP_EEG_PRIORITY:
        if p in up_map:
            return up_map[p]
    for p in CAP_EEG_PRIORITY:
        for k, orig in up_map.items():
            if p in k:
                return orig
    for c in ch_names:
        cu = c.upper()
        if any(tag in cu for tag in ["C4", "C3", "F4", "F3", "EEG"]):
            if not any(bad in cu for bad in ["EOG", "EMG", "ECG", "EKG", "LOC", "ROC"]):
                return c
    return None


def parse_cap_txt_exact(txt_path: str, edf_path: str, n_ep_edf: int) -> tuple[np.ndarray | None, int]:
    """Exact EDF header start-time + sub-epoch offset CAP sleep-stage parser (108/108 parity)."""
    with open(edf_path, "rb") as f:
        hdr = f.read(256)
    st_str = hdr[176:184].decode("ascii", errors="ignore").strip()
    m_st = re.match(r"(\d{1,2})[.:](\d{2})[.:](\d{2})", st_str)
    edf_start_sec = (
        int(m_st.group(1)) * 3600 + int(m_st.group(2)) * 60 + int(m_st.group(3))
        if m_st else None
    )

    stage_map = {
        "W": 0, "S0": 0, "WAKE": 0,
        "S1": 1, "N1": 1,
        "S2": 2, "N2": 2,
        "S3": 3, "S4": 3, "N3": 3,
        "R": 4, "REM": 4,
    }
    rows = []
    with open(txt_path, "r", encoding="latin-1", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or ("SLEEP-" not in line and not line.startswith(("W\t", "S0\t", "S1\t", "S2\t", "S3\t", "S4\t", "R\t"))):
                continue
            parts = line.split("\t")
            if len(parts) < 5:
                parts = re.split(r"\s+", line)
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

    if not rows or edf_start_sec is None:
        return None, 0

    deltas = []
    prev_d = None
    for t_sec, st, dur in rows:
        d = t_sec - edf_start_sec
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
        return None, 0

    sub_offset_sec = int(valid_deltas[0][0] % 30)
    n_ep_aligned = (n_ep_edf * 30 - sub_offset_sec) // 30
    y = np.full(n_ep_aligned, -1, dtype=np.int64)
    for d, st, dur in valid_deltas:
        ep_idx = int(round((d - sub_offset_sec) / 30.0))
        n_fill = max(1, int(round(dur / 30.0)))
        for k in range(n_fill):
            if 0 <= ep_idx + k < n_ep_aligned:
                y[ep_idx + k] = st
    return y, sub_offset_sec
