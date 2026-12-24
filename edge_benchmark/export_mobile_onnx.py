#!/usr/bin/env python3
"""Export self-contained single-file ONNX models for both TinySleepEdgeNet (61,797 params)
and the SomnoNet-Nano architecture (49,237 params, Guo & Sun, IEEE JBHI 2026, commit 6b01cac)
for real Apple M4 Mac mini, Android, and Raspberry Pi 3B ONNX Runtime benchmarking.

Usage:
    python3 edge_benchmark/export_mobile_onnx.py [out_dir]
"""

import importlib.util
import json
import math
import os
import sys
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "sleep_lupi_models",
    str(REPO_ROOT / "sleep_lupi" / "models.py"),
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
TinySleepEdgeNet = _mod.TinySleepEdgeNet


def conv_dilation_1d_norelu(in_channel, out_channel, kernel_size=3, strid=1, groups=1, dilation=1, padding=-1):
    if padding == -1:
        padding = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2
    return nn.Sequential(
        nn.Conv1d(in_channel, out_channel, kernel_size, strid, padding=padding, groups=groups, bias=False, dilation=dilation),
        nn.BatchNorm1d(out_channel),
    )


def conv_dilation_1d_dim2(in_channel, out_channel, kernel_size=3, strid=1, groups=1, dilation=1, padding=-1):
    if padding == -1:
        padding = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2
    return nn.Sequential(
        nn.Conv1d(in_channel, out_channel, kernel_size, strid, padding=padding, groups=groups, bias=False, dilation=dilation),
        nn.BatchNorm1d(out_channel),
        nn.ReLU6(),
        nn.Conv1d(out_channel, out_channel, kernel_size, 1, padding=padding, groups=groups, bias=False, dilation=dilation),
        nn.BatchNorm1d(out_channel),
    )


class MSFEM(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size=3, strid=None, groups=1, dilation_list=(1, 3, 5), padding=-1):
        super().__init__()
        if out_channel / in_channel == 2:
            self.downsample = True
        elif out_channel / in_channel == 1 or in_channel == 1:
            self.downsample = False
        else:
            raise ValueError(f"Unsupported channel ratio {in_channel}->{out_channel}")
        if strid is None:
            strid = 2 if self.downsample else 1
        self.convs = nn.ModuleList([
            conv_dilation_1d_dim2(in_channel, out_channel, kernel_size, strid, groups, dilation=d, padding=-1)
            for d in dilation_list
        ])
        self.relu = nn.ReLU6()
        if self.downsample:
            self.ds_layer = conv_dilation_1d_norelu(in_channel, out_channel, 1, strid, groups, dilation=1, padding=-1)

    def forward(self, x0):
        x1 = self.convs[0](x0)
        for conv in self.convs[1:]:
            x1 = x1 + conv(x0)
        if self.downsample:
            x0 = self.ds_layer(x0)
        return self.relu(x1 + x0)


class OfficialSomnoNetNanoONNX(nn.Module):
    """Exact 49,237-param SomnoNet-Nano (komdec/SomnoNet commit 6b01cac)."""

    def __init__(self, num_classes=5, sample=128):
        super().__init__()
        self.sample = sample
        self.win = sample * 3 // 2      # 192 samples (1.5 s)
        self.stride = sample * 3 // 4   # 96 samples (0.75 s) -> 39 sub-segments/epoch
        self.conv_res0 = MSFEM(1, 16, 3, dilation_list=[1, 3, 5])
        self.conv_res1 = MSFEM(16, 32, 3, dilation_list=[1, 3, 5])
        self.conv_res2 = MSFEM(32, 32, 3, dilation_list=[1, 3, 5])
        self.pool1 = nn.MaxPool1d(2, 2)
        self.pool2 = nn.MaxPool1d(2, 2)
        self.rnn0 = nn.GRU(32, 32, num_layers=1, bidirectional=True, batch_first=True)
        self.fc1 = nn.Linear(64, num_classes)

    def encode_chunk(self, x):
        B, _, T = x.shape
        ep_len = 30 * self.sample
        n_ep = T // ep_len
        x_ep = x[:, :, : n_ep * ep_len].reshape(B * n_ep, ep_len)
        segs = torch.stack(
            [x_ep[:, i * self.stride : i * self.stride + self.win] for i in range(39)],
            dim=1,
        )
        s_in = segs.reshape(B * n_ep * 39, 1, self.win)
        h = self.pool1(self.conv_res0(s_in))
        h = self.pool2(self.conv_res1(h))
        h = self.conv_res2(h)
        return h.mean(dim=-1).reshape(B, n_ep * 39, 32)

    def decode_seq(self, h):
        B, L, _ = h.shape
        n_ep = L // 39
        h_seq, _ = self.rnn0(h)
        h_ep_seg = h_seq.reshape(B * n_ep, 39, 64).transpose(1, 2)
        h_30s = h_ep_seg.mean(dim=-1).reshape(B, n_ep, 64)
        return self.fc1(h_30s).transpose(1, 2)

    def forward(self, x):
        return self.decode_seq(self.encode_chunk(x))


class SomnoNetNanoEncoder(nn.Module):
    def __init__(self, parent: OfficialSomnoNetNanoONNX):
        super().__init__()
        self.parent = parent

    def forward(self, x):
        return self.parent.encode_chunk(x)


class SomnoNetNanoDecoder(nn.Module):
    def __init__(self, parent: OfficialSomnoNetNanoONNX):
        super().__init__()
        self.parent = parent

    def forward(self, h):
        return self.parent.decode_seq(h)


class TinySleepEdgeNetInfer(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = TinySleepEdgeNet()

    def forward(self, x):
        _, l30 = self.net(x)
        return l30


class TinySleepEdgeNetEncoder(nn.Module):
    """Stateless 40-epoch patch CNN encoder (mathematically identical to monolithic)."""

    def __init__(self, parent: TinySleepEdgeNet):
        super().__init__()
        self.fine = parent.fine
        self.coarse = parent.coarse
        self.patch_proj = parent.patch_proj

    def forward(self, x):
        B, _, T = x.shape
        n_patches = T // 640
        xp = x[:, :, : n_patches * 640].reshape(B * n_patches, 1, 640)
        f1 = self.fine(xp).squeeze(-1)
        f2 = self.coarse(xp).squeeze(-1)
        return self.patch_proj(torch.cat([f1, f2], dim=-1)).reshape(B, n_patches, -1)


class TinySleepEdgeNetDecoder(nn.Module):
    """Full-night 5,760-step BiGRU + 30 s epoch aggregation decoder."""

    def __init__(self, parent: TinySleepEdgeNet):
        super().__init__()
        self.seq = parent.seq
        self.head_5s = parent.head_5s

    def forward(self, h):
        B, n_patches, _ = h.shape
        h_seq, _ = self.seq(h)
        logits_5s = self.head_5s(h_seq)
        n_ep = n_patches // 6
        logits_30s = logits_5s[:, : n_ep * 6, :].reshape(B, n_ep, 6, 5).mean(dim=2)
        return logits_30s.transpose(1, 2)


def make_det_input(n_samples: int) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float64) / 128.0
    x = 0.7 * np.sin(2.0 * math.pi * 1.5 * t) + 0.3 * np.cos(2.0 * math.pi * 10.0 * t)
    return x.astype(np.float32).reshape(1, 1, n_samples)


def export_one(model: nn.Module, name: str, x_np: np.ndarray, out_dir: Path, in_name="eeg", out_name="logits_30s") -> dict:
    model.eval()
    x_pt = torch.from_numpy(x_np)
    with torch.no_grad():
        y_pt = model(x_pt).numpy()

    raw_path = out_dir / f"{name}.onnx"
    torch.onnx.export(
        model,
        x_pt,
        str(raw_path),
        opset_version=17,
        input_names=[in_name],
        output_names=[out_name],
        do_constant_folding=True,
        dynamo=False,
    )
    m_proto = onnx.load(str(raw_path), load_external_data=True)
    onnx.save_model(m_proto, str(raw_path), save_as_external_data=False)
    sidecar = Path(str(raw_path) + ".data")
    if sidecar.exists():
        sidecar.unlink()

    sess = ort.InferenceSession(str(raw_path), providers=["CPUExecutionProvider"])
    y_ort = sess.run(None, {in_name: x_np})[0]
    max_diff = float(np.max(np.abs(y_pt - y_ort)))
    size_kb = raw_path.stat().st_size / 1024.0
    meta = {
        "name": name,
        "file": raw_path.name,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "in_shape": list(x_np.shape),
        "out_shape": list(y_pt.shape),
        "size_kb": round(size_kb, 2),
        "pt_vs_ort_host_max_diff": round(max_diff, 7),
        "pt_out_sum": round(float(np.sum(y_pt, dtype=np.float64)), 6),
        "pt_first5": [round(float(v), 6) for v in y_pt.reshape(-1)[:5]],
    }
    print(json.dumps(meta))
    return meta


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else (Path(__file__).resolve().parent / "onnx_exports")
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    tiny = TinySleepEdgeNetInfer().eval()
    assert sum(p.numel() for p in tiny.parameters()) == 61797

    torch.manual_seed(42)
    nano = OfficialSomnoNetNanoONNX().eval()
    assert sum(p.numel() for p in nano.parameters()) == 49237

    results = {}
    results["tinysleepedgenet_epoch_30s"] = export_one(tiny, "tinysleepedgenet_epoch_30s", make_det_input(3840), out_dir)
    results["tinysleepedgenet_night_8h_960ep"] = export_one(tiny, "tinysleepedgenet_night_8h_960ep", make_det_input(960 * 3840), out_dir)

    # Symmetric chunked 40-epoch CNN encoder + full-night 5,760-step BiGRU decoder for
    # TinySleepEdgeNet (mathematically identical to monolithic 960-epoch inference, enabling
    # apples-to-apples memory-bounded comparison against chunked SomnoNet-Nano on 1 GB RAM).
    tiny_enc = TinySleepEdgeNetEncoder(tiny.net).eval()
    tiny_dec = TinySleepEdgeNetDecoder(tiny.net).eval()
    assert sum(p.numel() for p in tiny_enc.parameters()) + sum(p.numel() for p in tiny_dec.parameters()) == 61797
    results["tinysleepedgenet_enc_40ep"] = export_one(
        tiny_enc, "tinysleepedgenet_enc_40ep", make_det_input(40 * 3840), out_dir, in_name="eeg", out_name="feat"
    )
    h_tiny_dummy = np.zeros((1, 960 * 6, 48), dtype=np.float32)
    results["tinysleepedgenet_dec_960ep"] = export_one(
        tiny_dec, "tinysleepedgenet_dec_960ep", h_tiny_dummy, out_dir, in_name="feat", out_name="logits_30s"
    )

    # Verify full-night TinySleepEdgeNet exact mathematical parity (24x enc_40ep + dec_960ep vs monolithic)
    x_night = make_det_input(960 * 3840)
    s_t_enc = ort.InferenceSession(str(out_dir / "tinysleepedgenet_enc_40ep.onnx"), providers=["CPUExecutionProvider"])
    s_t_dec = ort.InferenceSession(str(out_dir / "tinysleepedgenet_dec_960ep.onnx"), providers=["CPUExecutionProvider"])
    t_chunks_ort = [s_t_enc.run(None, {"eeg": x_night[:, :, i * 40 * 3840 : (i + 1) * 40 * 3840]})[0] for i in range(24)]
    h_tiny_night_ort = np.concatenate(t_chunks_ort, axis=1)
    y_tiny_night_ort = s_t_dec.run(None, {"feat": h_tiny_night_ort})[0]
    with torch.no_grad():
        y_tiny_night_pt = tiny(torch.from_numpy(x_night)).numpy()

    results["tinysleepedgenet_night_8h_960ep_chunked_ref"] = {
        "n_params": 61797,
        "total_onnx_kb": round(results["tinysleepedgenet_enc_40ep"]["size_kb"] + results["tinysleepedgenet_dec_960ep"]["size_kb"], 2),
        "pt_vs_ort_host_max_diff": round(float(np.max(np.abs(y_tiny_night_pt - y_tiny_night_ort))), 7),
        "pt_vs_ort_host_argmax_agree": round(float(np.mean(np.argmax(y_tiny_night_pt, axis=1) == np.argmax(y_tiny_night_ort, axis=1))), 6),
        "pt_out_sum": round(float(np.sum(y_tiny_night_pt, dtype=np.float64)), 6),
        "pt_first5": [round(float(v), 6) for v in y_tiny_night_pt.reshape(-1)[:5]],
        "out_shape": list(y_tiny_night_pt.shape),
    }
    print(json.dumps({"tinysleepedgenet_night_8h_960ep_chunked_ref": results["tinysleepedgenet_night_8h_960ep_chunked_ref"]}))

    results["somnonet_nano_epoch_30s"] = export_one(nano, "somnonet_nano_epoch_30s", make_det_input(3840), out_dir)
    results["somnonet_nano_40ep"] = export_one(nano, "somnonet_nano_40ep", make_det_input(40 * 3840), out_dir)

    # Chunked 40-epoch CNN encoder + full-night 37,440-step BiGRU decoder (mathematically
    # identical to monolithic 960-epoch SomnoNet-Nano while keeping mobile RAM < 100 MB).
    enc = SomnoNetNanoEncoder(nano).eval()
    dec = SomnoNetNanoDecoder(nano).eval()
    results["somnonet_nano_enc_40ep"] = export_one(enc, "somnonet_nano_enc_40ep", make_det_input(40 * 3840), out_dir, in_name="eeg", out_name="feat")
    h_dummy = np.zeros((1, 960 * 39, 32), dtype=np.float32)
    results["somnonet_nano_dec_960ep"] = export_one(dec, "somnonet_nano_dec_960ep", h_dummy, out_dir, in_name="feat", out_name="logits_30s")

    # Verify full-night SomnoNet-Nano exact mathematical parity (24x enc_40ep + dec_960ep)
    s_enc = ort.InferenceSession(str(out_dir / "somnonet_nano_enc_40ep.onnx"), providers=["CPUExecutionProvider"])
    s_dec = ort.InferenceSession(str(out_dir / "somnonet_nano_dec_960ep.onnx"), providers=["CPUExecutionProvider"])
    chunks_ort = [s_enc.run(None, {"eeg": x_night[:, :, i * 40 * 3840 : (i + 1) * 40 * 3840]})[0] for i in range(24)]
    h_night_ort = np.concatenate(chunks_ort, axis=1)
    y_night_ort = s_dec.run(None, {"feat": h_night_ort})[0]
    with torch.no_grad():
        x_pt = torch.from_numpy(x_night)
        h_chunks_pt = [nano.encode_chunk(x_pt[:, :, i * 40 * 3840 : (i + 1) * 40 * 3840]) for i in range(24)]
        y_night_pt = nano.decode_seq(torch.cat(h_chunks_pt, dim=1)).numpy()

    results["somnonet_nano_night_8h_960ep_chunked_ref"] = {
        "n_params": 49237,
        "total_onnx_kb": round(results["somnonet_nano_enc_40ep"]["size_kb"] + results["somnonet_nano_dec_960ep"]["size_kb"], 2),
        "pt_vs_ort_host_max_diff": round(float(np.max(np.abs(y_night_pt - y_night_ort))), 7),
        "pt_vs_ort_host_argmax_agree": round(float(np.mean(np.argmax(y_night_pt, axis=1) == np.argmax(y_night_ort, axis=1))), 6),
        "pt_out_sum": round(float(np.sum(y_night_pt, dtype=np.float64)), 6),
        "pt_first5": [round(float(v), 6) for v in y_night_pt.reshape(-1)[:5]],
        "out_shape": list(y_night_pt.shape),
    }
    print(json.dumps({"somnonet_nano_night_8h_960ep_chunked_ref": results["somnonet_nano_night_8h_960ep_chunked_ref"]}))

    with open(out_dir / "export_manifest.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Exported all ONNX models cleanly to {out_dir}")


if __name__ == "__main__":
    main()
