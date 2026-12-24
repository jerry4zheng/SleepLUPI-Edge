"""Unified strict 5-class sleep-staging evaluation metrics (0=W, 1=N1, 2=N2, 3=N3, 4=REM)."""

import numpy as np


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """15-bin Expected Calibration Error (Guo et al., ICML 2017)."""
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if np.any(m):
            ece += (m.sum() / n) * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def metrics_from_cm(cm) -> dict | None:
    """Compute strict 5-class Macro-F1, Cohen's kappa, accuracy, and clinical macro-architecture."""
    cm = np.asarray(cm, dtype=np.float64)
    tot = float(cm.sum())
    if tot == 0:
        return None
    row_sums = cm.sum(axis=1)
    col_sums = cm.sum(axis=0)
    f1s = []
    for i in range(5):
        tp = cm[i, i]
        denom = row_sums[i] + col_sums[i]
        f1s.append(float(2.0 * tp / denom) if denom > 0 else 0.0)
    po = float(np.trace(cm) / tot)
    pe = float(np.dot(row_sums, col_sums) / (tot * tot))
    kap = (po - pe) / (1.0 - pe) if (1.0 - pe) > 0 else 0.0
    n3_to_w = float(cm[3, 0] / row_sums[3]) if row_sums[3] > 0 else 0.0
    t_tst = float(row_sums[1:].sum() * 0.5)
    p_tst = float(col_sums[1:].sum() * 0.5)
    return {
        "n_epochs": int(tot),
        "acc": po,
        "macro_f1": float(sum(f1s) / 5.0),
        "f1_per_stage": f1s,
        "kappa": float(kap),
        "n3_to_w_rate": n3_to_w,
        "t_tst": t_tst,
        "p_tst": p_tst,
        "t_n3p": float(row_sums[3] * 0.5 / t_tst * 100.0) if t_tst > 0 else 0.0,
        "p_n3p": float(col_sums[3] * 0.5 / p_tst * 100.0) if p_tst > 0 else 0.0,
    }


def eval_preds(y_true: np.ndarray, probs: np.ndarray) -> dict | None:
    """Strict 5-class evaluation (always averages over all 5 classes via CM, never present-only)."""
    n = min(len(y_true), len(probs))
    y_true = np.asarray(y_true[:n], dtype=np.int64)
    probs = np.asarray(probs[:n], dtype=np.float64)
    valid = (y_true >= 0) & (y_true < 5)
    if valid.sum() == 0:
        return None
    yv = y_true[valid]
    pv = probs[valid]
    yp = pv.argmax(axis=1)
    cm = np.zeros((5, 5), dtype=np.int64)
    for t, p in zip(yv, yp):
        cm[t, p] += 1
    m = metrics_from_cm(cm)
    return {
        "n_epochs": m["n_epochs"],
        "acc": m["acc"],
        "macro_f1": m["macro_f1"],
        "kappa": m["kappa"],
        "ece": compute_ece(yv, pv),
        "f1_W": m["f1_per_stage"][0],
        "f1_N1": m["f1_per_stage"][1],
        "f1_N2": m["f1_per_stage"][2],
        "f1_N3": m["f1_per_stage"][3],
        "f1_REM": m["f1_per_stage"][4],
        "n3_to_w_rate": m["n3_to_w_rate"],
        "cm": cm.tolist(),
    }


def summarize_rows(rows: list[dict]) -> dict:
    """Aggregate subject-level metrics and pooled 5x5 confusion matrix across recordings."""
    if not rows:
        return {"n_nights": 0}
    cm = np.sum([np.asarray(r["cm"], dtype=np.int64) for r in rows], axis=0)
    pm = metrics_from_cm(cm)
    return {
        "n_nights": len(rows),
        "n_epochs_total": pm["n_epochs"],
        "sub_macro_f1_mean": float(np.mean([r["macro_f1"] for r in rows])),
        "sub_macro_f1_std": float(np.std([r["macro_f1"] for r in rows], ddof=1)) if len(rows) > 1 else 0.0,
        "sub_kappa_mean": float(np.mean([r["kappa"] for r in rows])),
        "sub_ece_mean": float(np.mean([r["ece"] for r in rows])),
        "pool_acc": pm["acc"],
        "pool_macro_f1": pm["macro_f1"],
        "pool_kappa": pm["kappa"],
        "pool_f1_W": pm["f1_per_stage"][0],
        "pool_f1_N1": pm["f1_per_stage"][1],
        "pool_f1_N2": pm["f1_per_stage"][2],
        "pool_f1_N3": pm["f1_per_stage"][3],
        "pool_f1_REM": pm["f1_per_stage"][4],
        "pool_n3_to_w_rate": pm["n3_to_w_rate"],
    }
