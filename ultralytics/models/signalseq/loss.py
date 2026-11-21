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
    attn_logits: torch.Tensor | None = None,
    roi_mask: torch.Tensor | None = None,
    roi_valid: torch.Tensor | None = None,
    roi_weight: float = 0.3,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute mask weighted BCE + Dice loss + center heatmap weighted BCE loss + optional spatial ROI attention loss."""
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

    # Box-supervised spatial attention loss (xianluquan ROI)
    l_roi = logits.new_zeros(())
    if attn_logits is not None and roi_mask is not None:
        rv = valid if roi_valid is None else (roi_valid * valid)
        if rv.sum() > 0:
            a_logit = attn_logits.float()  # (B, Z, H_a, W_a)
            t_roi = roi_mask.float()  # (B, Z, H_r, W_r)
            if a_logit.shape[-2:] != t_roi.shape[-2:]:
                b_sz, z_sz, h_r, w_r = t_roi.shape
                t_roi = F.interpolate(
                    t_roi.reshape(b_sz * z_sz, 1, h_r, w_r),
                    size=a_logit.shape[-2:],
                    mode="area",
                ).reshape(b_sz, z_sz, a_logit.shape[-2], a_logit.shape[-1])
            rv_4d = rv.unsqueeze(-1).unsqueeze(-1)
            bce_r = F.binary_cross_entropy_with_logits(a_logit, t_roi, reduction="none")
            wr = (1.0 + 4.0 * t_roi) * rv_4d
            l_roi_bce = (bce_r * wr).sum() / wr.sum().clamp(min=1.0)
            p_r = torch.sigmoid(a_logit) * rv_4d
            t_r = t_roi * rv_4d
            inter_r = (p_r * t_r).sum((1, 2, 3))
            l_roi_dice = (1.0 - (2.0 * inter_r + 1.0) / (p_r.sum((1, 2, 3)) + t_r.sum((1, 2, 3)) + 1.0)).mean()
            l_roi = l_roi_bce + l_roi_dice

    total = l_mask + l_dice + l_center + roi_weight * l_roi
    return total, {
        "mask_loss": l_mask.detach(),
        "dice_loss": l_dice.detach(),
        "center_loss": l_center.detach(),
        "roi_loss": l_roi.detach(),
    }


class SignalSeqLoss(nn.Module):
    """Criterion for SignalSeqModel."""

    def __init__(self, roi_weight: float = 0.3) -> None:
        """Initialize SignalSeqLoss with optional spatial ROI attention weight."""
        super().__init__()
        self.roi_weight = float(roi_weight)

    def forward(
        self,
        preds: torch.Tensor,
        batch: dict,
        attn_logits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute total loss and detached loss components from batch dictionary."""
        return seq_loss_parts(
            preds,
            batch["mask"],
            batch["heat"],
            batch.get("valid"),
            attn_logits=attn_logits,
            roi_mask=batch.get("roi_mask"),
            roi_valid=batch.get("roi_valid"),
            roi_weight=self.roi_weight,
        )
