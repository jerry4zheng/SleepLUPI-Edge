"""Shared canonical models, losses, preprocessing, and strict 5-class metrics for
Privileged Multimodal Foundation-to-Edge Sleep Staging Distillation (IEEE JBHI).
"""

from .losses import hard5s_ce_loss, kl_soft_loss
from .metrics import compute_ece, eval_preds, metrics_from_cm, summarize_rows
from .models import (
    DSConvBlock,
    Local12chTeacherNet,
    SingleChTeacherNet,
    TinySleepEdgeNet,
)
from .preprocessing import (
    CAP_EEG_PRIORITY,
    P18_EEG_ORDER,
    augment_1ch,
    bp_chan,
    parse_cap_txt_exact,
    pick_cap_eeg_ch,
    resample_to_128,
)

__all__ = [
    "CAP_EEG_PRIORITY",
    "DSConvBlock",
    "Local12chTeacherNet",
    "P18_EEG_ORDER",
    "SingleChTeacherNet",
    "TinySleepEdgeNet",
    "augment_1ch",
    "bp_chan",
    "compute_ece",
    "eval_preds",
    "hard5s_ce_loss",
    "kl_soft_loss",
    "metrics_from_cm",
    "parse_cap_txt_exact",
    "pick_cap_eeg_ch",
    "resample_to_128",
    "summarize_rows",
]
