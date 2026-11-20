# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Loss function for 2.5D SignalSeq models."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def seq_loss_parts(
    logits: torch.Tensor,
    mask_t: torch.Tensor,
    heat_t: torch.Tensor,
    valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute mask weighted BCE + Dice loss + center heatmap weighted BCE loss."""
    logits = logits.float()
    m_logit, c_logit = logits[:, 0], logits[:, 1]
    if valid is None:
        valid = torch.ones_like(mask_t)

    # Mask: weighted BCE + Dice
    bce = F.binary_cross_entropy_with_logits(m_logit, mask_t, reduction="none")
    w = (1.0 + 4.0 * mask_t) * valid
    l_mask = (bce * w).sum() / w.sum().clamp(min=1.0)
    p = torch.sigmoid(m_logit) * valid
    inter = (p * mask_t).sum(1)
    l_dice = (1.0 - (2.0 * inter + 1.0) / (p.sum(1) + (mask_t * valid).sum(1) + 1.0)).mean()

    # Center heatmap: soft target BCE with higher weight near layer centers
    bce_c = F.binary_cross_entropy_with_logits(c_logit, heat_t, reduction="none")
    wc = (1.0 + 9.0 * heat_t) * valid
    l_center = (bce_c * wc).sum() / wc.sum().clamp(min=1.0)

    total = l_mask + l_dice + l_center
    return total, {
        "mask_loss": l_mask.detach(),
        "dice_loss": l_dice.detach(),
        "center_loss": l_center.detach(),
    }


class SignalSeqLoss(nn.Module):
    """Criterion for SignalSeqModel."""

    def forward(self, preds: torch.Tensor, batch: dict) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute total loss and detached loss components from batch dictionary."""
        return seq_loss_parts(preds, batch["mask"], batch["heat"], batch.get("valid"))
