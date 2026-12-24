"""Canonical neural architectures for single-channel edge sleep staging and source teachers.

Exact parameter counts (verified at import/test time):
  - TinySleepEdgeNet:     61,797 params (single-channel edge student)
  - SingleChTeacherNet:  680,517 params (DistillSleep-style 1-ch source teacher)
  - Local12chTeacherNet: 690,501 params (non-foundation 12-ch full-PSG source teacher)
"""

import torch
import torch.nn as nn


class DSConvBlock(nn.Module):
    """Depthwise-separable 1D convolution block with BatchNorm1d and GELU."""

    def __init__(self, in_ch: int, out_ch: int, k: int, s: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, in_ch, kernel_size=k, stride=s, padding=k // 2, groups=in_ch, bias=False),
            nn.BatchNorm1d(in_ch),
            nn.GELU(),
            nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TinySleepEdgeNet(nn.Module):
    """Lightweight single-channel EEG edge sleep stager (exact 61,797 params).

    Input:  (B, 1, n_ep * 3840) at 128 Hz (640 samples per 5 s patch; 6 patches per 30 s epoch).
    Output: (logits_5s [B, 5, n_ep * 6], logits_30s [B, 5, n_ep]).
    """

    def __init__(self, d_model: int = 48, gru_hidden: int = 40, n_classes: int = 5):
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
            nn.Dropout(0.10),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, x: torch.Tensor):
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
    """High-capacity single-channel EEG teacher (exact 680,517 params, DistillSleep-style control)."""

    def __init__(self, d_model: int = 128, gru_hidden: int = 128, n_classes: int = 5):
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
            nn.Dropout(0.20),
        )
        self.seq = nn.GRU(
            input_size=d_model,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.20,
        )
        self.head_5s = nn.Sequential(
            nn.Linear(gru_hidden * 2, d_model),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, x: torch.Tensor):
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


class Local12chTeacherNet(nn.Module):
    """Non-foundation 12-channel full-PSG teacher (exact 690,501 params)."""

    def __init__(self, in_chans: int = 12, d_model: int = 128, gru_hidden: int = 128, n_classes: int = 5):
        super().__init__()
        self.fine = nn.Sequential(
            nn.Conv1d(in_chans, 48, kernel_size=15, stride=4, padding=7, bias=False),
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
            nn.Conv1d(in_chans, 48, kernel_size=65, stride=8, padding=32, bias=False),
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
            nn.Dropout(0.20),
        )
        self.seq = nn.GRU(
            input_size=d_model,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.20,
        )
        self.head = nn.Linear(gru_hidden * 2, n_classes)

    def forward(self, x: torch.Tensor):
        B, C, T = x.shape
        n_ep = T // (30 * 128)
        n_p = n_ep * 6
        xp = x[:, :, : n_p * 640].contiguous().view(B, C, n_p, 640).permute(0, 2, 1, 3).reshape(B * n_p, C, 640)
        f1 = self.fine(xp).squeeze(-1)
        f2 = self.coarse(xp).squeeze(-1)
        h = self.patch_proj(torch.cat([f1, f2], dim=-1)).view(B, n_p, -1)
        h_seq, _ = self.seq(h)
        z5 = self.head(h_seq).transpose(1, 2)
        z30 = z5.view(B, 5, n_ep, 6).mean(dim=-1)
        return z5, z30
