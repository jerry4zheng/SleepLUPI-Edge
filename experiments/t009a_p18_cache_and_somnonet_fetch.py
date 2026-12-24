#!/usr/bin/env python3
"""
T009a (Persistent Drive Cache + Official SomnoNet Repo Fetch on Colab L4):
  1. Verifies Google Drive is mounted at /content/drive/MyDrive (fails fast if not, zero wasted CU).
  2. Clones official https://github.com/komdec/SomnoNet.git (IEEE JBHI 2026) and packages its
     source files into /content/somnonet_src.tar.gz so Planner can inspect & wire the genuine
     official SomnoNet-Nano implementation verbatim into T009b.
  3. Stream-caches all 994 PhysioNet Challenge 2018 training records into persistent Google Drive
     (/content/drive/MyDrive/sleep_t009_cache/p18_npz/) using a 4-worker CPU/S3 prefetch pipeline
     overlapped with L4 GPU SleepFMStager full-night inference (~3-4x faster than sequential).
  4. Locks the exact T004/T008 split_seed=42 order & 60-night validation set, exporting
     split_manifest.json (base240 / scale500 / scalefull / locked_val60) with zero-leakage assert.
  Fully resumable per-night with atomic writes (safe across any disconnect).
"""

import concurrent.futures
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
import warnings

warnings.filterwarnings("ignore")


def ensure_packages():
    pkgs = [
        "braindecode>=2.1.0",
        "wfdb",
        "h5py",
        "scipy",
        "huggingface_hub",
        "safetensors",
        "awscli",
    ]
    print("[0/3] Installing/verifying dependencies ...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--upgrade", *pkgs],
        check=True,
    )


def main():
    t0_all = time.time()

    drive_root = os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive")
    work_root = os.environ.get("WORK_DIR", "/content")
    if not os.path.isdir(drive_root):
        raise RuntimeError(
            f"Cache root directory not found at {drive_root}! "
            "Set DRIVE_ROOT=/your/cache/dir or mount Google Drive first."
        )

    ensure_packages()

    import braindecode
    import h5py
    import numpy as np
    import torch
    import torch.nn.functional as F
    import wfdb
    from braindecode.models import SleepFMStager
    from scipy.signal import butter, resample_poly, sosfiltfilt

    split_seed = 42  # Locked to T004/T008
    prefetch_workers = int(os.environ.get("PREFETCH_WORKERS", "4"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(
        f"Env: gpu={gpu_name} | torch={torch.__version__} | braindecode={braindecode.__version__} "
        f"| workers={prefetch_workers} | Drive OK",
        flush=True,
    )

    cache_root = os.path.join(drive_root, "sleep_t009_cache")
    p18_cache = os.path.join(cache_root, "p18_npz")
    tmp_dir = "/content/t009a_tmp"
    out_path = "/content/t009a_results.json"
    manifest_path = os.path.join(cache_root, "split_manifest.json")
    somnonet_tar = "/content/somnonet_src.tar.gz"
    for d in [cache_root, p18_cache, tmp_dir]:
        os.makedirs(d, exist_ok=True)

    # ==================== STEP 1: Fetch Official SomnoNet Repo ====================
    print("\n[1/3] Fetching official https://github.com/komdec/SomnoNet.git ...", flush=True)
    repo_dir = "/content/SomnoNet_official"
    repo_info = {"url": "https://github.com/komdec/SomnoNet.git", "cloned": False, "commit": "", "files": []}
    if not os.path.exists(repo_dir):
        try:
            subprocess.run(["git", "clone", repo_info["url"], repo_dir], check=True, timeout=120)
            subprocess.run(["git", "-C", repo_dir, "checkout", "6b01cac"], check=True, timeout=60)
        except Exception as exc:
            repo_info["clone_error"] = str(exc)
    if os.path.exists(repo_dir):
        repo_info["cloned"] = True
        try:
            repo_info["commit"] = subprocess.check_output(
                ["git", "-C", repo_dir, "rev-parse", "--short", "HEAD"], text=True
            ).strip()
        except Exception:
            pass
        kept = []
        with tarfile.open(somnonet_tar, "w:gz") as tf:
            for root, _, fns in os.walk(repo_dir):
                if ".git" in root:
                    continue
                for fn in sorted(fns):
                    if fn.endswith((".py", ".md", ".txt", ".yaml", ".yml", ".json")):
                        full_p = os.path.join(root, fn)
                        rel_p = os.path.relpath(full_p, repo_dir)
                        tf.add(full_p, arcname=rel_p)
                        kept.append(rel_p)
        repo_info["files"] = kept
        shutil.copy2(somnonet_tar, os.path.join(cache_root, "somnonet_src.tar.gz"))
    print(f"  SomnoNet repo: cloned={repo_info['cloned']} commit={repo_info['commit']} files={len(repo_info['files'])}", flush=True)

    results = {
        "config": {
            "version": "t009a_v1_drive_cache_and_somnonet_fetch",
            "gpu": gpu_name,
            "split_seed": split_seed,
            "prefetch_workers": prefetch_workers,
            "cache_root": cache_root,
        },
        "somnonet_repo_info": repo_info,
        "stage": "init",
        "p18_meta": {},
        "failed_ids": [],
    }

    def save_results(stage_tag):
        results["stage"] = stage_tag
        results["elapsed_sec"] = round(time.time() - t0_all, 1)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        with open(os.path.join(cache_root, "t009a_results.json"), "w") as f:
            json.dump(results, f, indent=2)

    # ==================== Signal Helpers (Identical to T004/T008) ====================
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

    # ==================== STEP 2: Parallel Prefetch + SleepFM Full-Night Cache ====================
    print("\n[2/3] Listing & caching all 994 PhysioNet 2018 nights to Google Drive ...", flush=True)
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

    # Pre-warm HuggingFace cache once before loop
    _warm = SleepFMStager.from_pretrained(
        n_chans=12, n_outputs=5, n_times=30 * 128 * 10, sfreq=128,
        channel_modalities=["BAS"] * 7 + ["EMG"] + ["RESP"] * 3 + ["EKG"],
    )
    del _warm

    def fetch_and_preprocess(rec_id):
        """Runs in CPU/IO thread pool: S3 sync + wfdb read + resample + clinical bandpass + stage parse."""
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
                return {"id": rec_id, "skip": "missing_channels"}

            sub_sig = np.stack([sig[ch_to_idx[c]] for c in sel_chs], axis=0)
            if fs_orig == 200:
                X_128 = resample_poly(sub_sig, up=16, down=25, axis=1).astype(np.float32)
            else:
                g = math.gcd(128, fs_orig)
                X_128 = resample_poly(sub_sig, up=128 // g, down=fs_orig // g, axis=1).astype(np.float32)

            ep_len = 30 * 128
            n_ep = X_128.shape[1] // ep_len
            if n_ep < 120:
                return {"id": rec_id, "skip": "too_short"}
            n_times = n_ep * ep_len
            X_proc = preprocess_sleepfm(X_128[:, :n_times], sel_mods)
            y30 = parse_p18_stages(os.path.join(rec_tmp, f"{rec_id}-arousal.mat"), n_ep, fs_orig=fs_orig)
            if float((y30 >= 0).mean()) < 0.3:
                return {"id": rec_id, "skip": "low_valid_labels"}

            sel_map = {c: i for i, c in enumerate(sel_chs)}
            X_stu = np.stack([X_proc[sel_map[c]] for c in p18_eeg_order], axis=0).astype(np.float16)
            return {
                "id": rec_id,
                "X_proc": X_proc,
                "sel_mods": sel_mods,
                "X_stu": X_stu,
                "y30": y30,
                "n_ep": n_ep,
            }
        except Exception as exc:
            return {"id": rec_id, "error": str(exc)}
        finally:
            shutil.rmtree(rec_tmp, ignore_errors=True)

    # Identify which IDs still need caching
    todo_ids = []
    already_cached = 0
    for rec_id in shuffled_p18:
        npz_path = os.path.join(p18_cache, f"{rec_id}.npz")
        if os.path.exists(npz_path) and os.path.getsize(npz_path) > 10000:
            already_cached += 1
        else:
            todo_ids.append(rec_id)

    print(f"  Total P18={len(shuffled_p18)} | Already on Drive={already_cached} | To process={len(todo_ids)}", flush=True)

    t_s2 = time.time()
    done_new = 0
    failed = []
    max_in_flight = prefetch_workers + 2

    with concurrent.futures.ThreadPoolExecutor(max_workers=prefetch_workers) as pool:
        in_flight = {}
        todo_iter = iter(todo_ids)

        # Seed initial prefetch window
        for _ in range(min(max_in_flight, len(todo_ids))):
            rid = next(todo_iter, None)
            if rid is not None:
                in_flight[pool.submit(fetch_and_preprocess, rid)] = rid

        while in_flight:
            done_futs, _ = concurrent.futures.wait(
                in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
            )
            for fut in done_futs:
                rid = in_flight.pop(fut)
                # Keep prefetch pipeline full
                nxt = next(todo_iter, None)
                if nxt is not None:
                    in_flight[pool.submit(fetch_and_preprocess, nxt)] = nxt

                item = fut.result()
                if "skip" in item:
                    continue
                if "error" in item:
                    failed.append({"id": rid, "error": item["error"]})
                    print(f"  [Err P18 {rid}] {item['error']}", flush=True)
                    continue

                # Run SleepFM full-night inference on GPU
                X_proc = item["X_proc"]
                sel_mods = item["sel_mods"]
                n_ep = item["n_ep"]
                C, n_times = X_proc.shape
                try:
                    model = SleepFMStager.from_pretrained(
                        n_chans=C, n_outputs=5, n_times=n_times, sfreq=128, channel_modalities=list(sel_mods)
                    ).to(device).eval()
                    with torch.no_grad(), torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
                        logits = model(torch.from_numpy(X_proc).unsqueeze(0).to(device))
                        pp = F.softmax(logits.float(), dim=1).squeeze(0).cpu().numpy()
                    p5 = pp.T.astype(np.float16)
                    p30 = pp.reshape(5, n_ep, 6).mean(axis=2).T.astype(np.float16)
                    del model

                    # Atomic save to Drive (local tmp -> copy -> rename)
                    local_tmp = os.path.join(tmp_dir, f"{rid}.npz")
                    np.savez_compressed(
                        local_tmp,
                        x_eeg=item["X_stu"],
                        p5=p5,
                        p30=p30,
                        y30=item["y30"].astype(np.int8),
                    )
                    drive_tmp = os.path.join(p18_cache, f".{rid}.npz.tmp")
                    drive_dst = os.path.join(p18_cache, f"{rid}.npz")
                    shutil.copy2(local_tmp, drive_tmp)
                    os.replace(drive_tmp, drive_dst)
                    os.remove(local_tmp)

                    done_new += 1
                    if done_new % 40 == 0 or done_new == len(todo_ids):
                        rate = done_new / max(1.0, time.time() - t_s2) * 60.0
                        eta_m = (len(todo_ids) - done_new) / max(0.1, rate)
                        print(
                            f"  [P18 +{done_new}/{len(todo_ids)}] total_on_drive={already_cached+done_new} | "
                            f"{rate:.1f} nights/min | ETA ~{eta_m:.1f}m",
                            flush=True,
                        )
                        results["failed_ids"] = failed
                        save_results(f"caching_{already_cached+done_new}")
                except Exception as exc:
                    failed.append({"id": rid, "error": str(exc)})
                    print(f"  [GPU/Save Err {rid}] {exc}", flush=True)

    # ==================== STEP 3: Build & Lock Zero-Leakage Split Manifest ====================
    print("\n[3/3] Building locked zero-leakage split manifest ...", flush=True)
    cached_base300, cached_extra = [], []
    for idx, rec_id in enumerate(shuffled_p18, 1):
        npz_path = os.path.join(p18_cache, f"{rec_id}.npz")
        if os.path.exists(npz_path) and os.path.getsize(npz_path) > 10000:
            (cached_base300 if idx <= 300 else cached_extra).append(rec_id)

    n_base_train = int(round(len(cached_base300) * 0.8))
    p18_base240_train = cached_base300[:n_base_train]
    p18_val_locked = cached_base300[n_base_train:]
    p18_scale500_train = p18_base240_train + cached_extra[: max(0, 500 - len(p18_base240_train))]
    p18_scalefull_train = p18_base240_train + cached_extra

    assert set(p18_val_locked).isdisjoint(set(p18_scalefull_train)), "LEAKAGE: val intersects train!"

    manifest = {
        "split_seed": split_seed,
        "total_listed": len(all_p18_ids),
        "n_base300_cached": len(cached_base300),
        "n_extra_cached": len(cached_extra),
        "p18_val_locked": p18_val_locked,
        "p18_base240_train": p18_base240_train,
        "p18_scale500_train": p18_scale500_train,
        "p18_scalefull_train": p18_scalefull_train,
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    shutil.copy2(manifest_path, "/content/split_manifest.json")

    results["p18_meta"] = {
        "total_listed": len(all_p18_ids),
        "cached_total": len(cached_base300) + len(cached_extra),
        "n_val_locked": len(p18_val_locked),
        "n_train_base240": len(p18_base240_train),
        "n_train_scale500": len(p18_scale500_train),
        "n_train_scalefull": len(p18_scalefull_train),
        "n_failed": len(failed),
    }
    results["failed_ids"] = failed
    save_results("completed")
    print(
        f"\nDone! T009a completed in {(time.time()-t0_all)/60:.1f} min | "
        f"Cached={len(cached_base300)+len(cached_extra)} | Val(locked)={len(p18_val_locked)} | "
        f"Scale500={len(p18_scale500_train)} | ScaleFull={len(p18_scalefull_train)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
