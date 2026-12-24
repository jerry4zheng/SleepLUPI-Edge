"""Canonical distillation losses (always evaluated in float32 for numerical safety)."""

import torch
import torch.nn.functional as F


def kl_soft_loss(
    student_logits: torch.Tensor,
    teacher_probs: torch.Tensor,
    mask: torch.Tensor,
    temp: float = 2.0,
) -> torch.Tensor:
    """Forward KL divergence T^2 * KL(p_T || softmax(z / T)), where p_T = softmax((log p) / T).

    Args:
        student_logits: (B, C, T)
        teacher_probs:  (B, T, C)
        mask:           (B, T) binary float mask (1 for valid epochs, 0 for padded/unscored)
        temp:           distillation temperature (default 2.0)
    """
    log_p_s = F.log_softmax(student_logits.float().transpose(1, 2) / temp, dim=-1)
    t_logits = torch.log(teacher_probs.float().clamp(min=1e-6)) / temp
    p_t = F.softmax(t_logits, dim=-1)
    kl = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1) * (temp ** 2)
    return (kl * mask.float()).sum() / mask.float().sum().clamp(min=1.0)


def hard5s_ce_loss(
    student_logits_5s: torch.Tensor,
    teacher_probs_5s: torch.Tensor,
    mask_5s: torch.Tensor,
) -> torch.Tensor:
    """5-second hard-target cross-entropy against argmax(p^(5)).

    Args:
        student_logits_5s: (B, C, T_5s)
        teacher_probs_5s:  (B, T_5s, C)
        mask_5s:           (B, T_5s) binary float mask
    """
    y_hat = teacher_probs_5s.argmax(dim=-1)
    ce = F.cross_entropy(student_logits_5s.float(), y_hat, reduction="none")
    return (ce * mask_5s.float()).sum() / mask_5s.float().sum().clamp(min=1.0)
