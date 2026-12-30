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


def _aux_seq_loss(aux_logits: torch.Tensor, mask_t: torch.Tensor, heat_t: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Lightweight mask + center heatmap BCE loss for single-stream auxiliary regularization."""
    aux = aux_logits.float()
    bce_m = F.binary_cross_entropy_with_logits(aux[:, 0], mask_t, reduction="none")
    wm = (1.0 + 4.0 * mask_t) * valid
    lm = (bce_m * wm).sum() / wm.sum().clamp(min=1.0)
    bce_c = F.binary_cross_entropy_with_logits(aux[:, 1], heat_t, reduction="none")
    wc = (1.0 + 9.0 * heat_t) * valid
    lc = (bce_c * wc).sum() / wc.sum().clamp(min=1.0)
    return 0.5 * (lm + lc)


class SignalSeqPhysLoss(nn.Module):
    """Heteroscedastic physics-informed loss for SignalSeqPhysNet (4-ch output + dual-stream aux heads)."""

    def __init__(
        self,
        roi_weight: float = 0.3,
        off_weight: float = 0.15,
        hw_weight: float = 0.15,
        aux_weight: float = 0.25,
    ) -> None:
        """Initialize SignalSeqPhysLoss."""
        super().__init__()
        self.roi_weight = float(roi_weight)
        self.off_weight = float(off_weight)
        self.hw_weight = float(hw_weight)
        self.aux_weight = float(aux_weight)

    def forward(
        self,
        preds: torch.Tensor,
        batch: dict,
        attn_logits: torch.Tensor | None = None,
        aux_s: torch.Tensor | None = None,
        aux_p: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute mask(ignore-band) + dice + heteroscedastic heat + offset + half-width + ROI + aux losses."""
        logits = preds.float()
        m_logit, c_logit, off_raw, hw_raw = logits[:, 0], logits[:, 1], logits[:, 2], logits[:, 3]
        mask_t = batch["mask"]
        heat_t = batch["heat"]
        valid = batch.get("valid")
        if valid is None:
            valid = torch.ones_like(mask_t)
        mask_w = batch.get("mask_w")
        eff_mask_valid = valid if mask_w is None else (valid * mask_w)

        # 1. Mask: weighted BCE (respecting boundary ignore band) + Dice
        bce = F.binary_cross_entropy_with_logits(m_logit, mask_t, reduction="none")
        w = (1.0 + 4.0 * mask_t) * eff_mask_valid
        l_mask = (bce * w).sum() / w.sum().clamp(min=1.0)
        p = torch.sigmoid(m_logit) * eff_mask_valid
        t_m = mask_t * eff_mask_valid
        inter = (p * t_m).sum(1)
        l_dice = (1.0 - (2.0 * inter + 1.0) / (p.sum(1) + t_m.sum(1) + 1.0)).mean()

        # 2. Center heatmap: heteroscedastic target BCE
        bce_c = F.binary_cross_entropy_with_logits(c_logit, heat_t, reduction="none")
        wc = (1.0 + 9.0 * heat_t) * valid
        l_center = (bce_c * wc).sum() / wc.sum().clamp(min=1.0)

        # 3. Physical-unit-scaled linear wide-window voting offset regression + detached E2E center + low-q zero anchor
        off_t = batch.get("off_t")
        off_mask = batch.get("off_mask")
        res_um_t = batch.get("res_um")
        if res_um_t is not None:
            scale_6um = res_um_t.to(device=logits.device, dtype=logits.dtype).reshape(-1, 1).clamp(min=0.5) / 6.0
        else:
            scale_6um = logits.new_ones((logits.shape[0], 1))

        l_off = logits.new_zeros(())
        if off_t is not None and off_mask is not None:
            om = off_mask * valid
            denom = om.sum()
            if denom > 0:
                # Normalize slice errors by (res_um / 6.0) so 2um/4um/6um/10um mixed training shares identical physical um scale
                l_off_slice = (
                    F.smooth_l1_loss(off_raw * scale_6um, off_t * scale_6um, beta=0.25, reduction="none") * om
                ).sum() / denom.clamp(min=1.0)
                l_off_e2e = logits.new_zeros(())
                n_e2e = 0
                metas = batch.get("meta")
                if metas is not None:
                    h_prob = torch.sigmoid(c_logit)
                    for k, meta in enumerate(metas):
                        phys_cs = meta.get("phys_centers") or []
                        layers_k = meta.get("layers") or []
                        if not phys_cs:
                            continue
                        n_k = int(valid[k].sum().item())
                        r_um = max(0.5, float(meta.get("res_um", 6.0)))
                        s_k = r_um / 6.0
                        vote_r = max(2, int(round(24.0 / r_um)))
                        all_cs = [
                            float(pc) if pc is not None else 0.5 * (layers_k[li][0] + layers_k[li][1])
                            for li, pc in enumerate(phys_cs)
                        ]
                        for li, pc in enumerate(phys_cs):
                            if pc is None:
                                continue
                            c_val = float(pc)
                            c_int = int(round(c_val))
                            lo_b = int((all_cs[li - 1] + c_val) // 2) + 1 if li > 0 else 0
                            hi_b = int((c_val + all_cs[li + 1]) // 2) if li + 1 < len(all_cs) else (n_k - 1)
                            lo = max(lo_b, c_int - vote_r)
                            hi = min(hi_b, c_int + vote_r)
                            if hi < lo:
                                continue
                            zs = torch.arange(lo, hi + 1, device=logits.device, dtype=logits.dtype)
                            # Detach heat weights so E2E offset loss never pushes heat into bimodal twin peaks
                            w_v = h_prob[k, lo : hi + 1].detach().clamp(min=1e-4)
                            c_hat = (w_v * (zs + off_raw[k, lo : hi + 1])).sum() / w_v.sum()
                            l_off_e2e = l_off_e2e + F.smooth_l1_loss(
                                c_hat * s_k, logits.new_tensor(c_val * s_k), beta=0.25
                            )
                            n_e2e += 1
                if n_e2e > 0:
                    l_off = 0.5 * l_off_slice + 0.5 * (l_off_e2e / float(n_e2e))
                else:
                    l_off = l_off_slice
            # Gentle physical-unit zero anchor strictly on low-q layers (never touching thick high-q layer outer tails)
            lowq_mask = batch.get("lowq_mask")
            if lowq_mask is not None:
                lq_m = lowq_mask * valid
                denom_lq = lq_m.sum()
                if denom_lq > 0:
                    l_off = l_off + 0.05 * ((off_raw * scale_6um).pow(2) * lq_m).sum() / denom_lq.clamp(min=1.0)

        # 4. Physical half-width regression (softplus > 0, only on high-q physics layers)
        hw_t = batch.get("hw_t")
        hw_mask = batch.get("hw_mask")
        l_hw = logits.new_zeros(())
        if hw_t is not None and hw_mask is not None:
            hm = hw_mask * valid
            denom_h = hm.sum()
            if denom_h > 0:
                hw_pred = F.softplus(hw_raw)
                l_hw = (F.smooth_l1_loss(hw_pred, hw_t, beta=1.0, reduction="none") * hm).sum() / denom_h.clamp(min=1.0)

        # 5. Spatial ROI attention supervision
        l_roi = logits.new_zeros(())
        roi_mask = batch.get("roi_mask")
        roi_valid = batch.get("roi_valid")
        if attn_logits is not None and roi_mask is not None:
            rv = valid if roi_valid is None else (roi_valid * valid)
            if rv.sum() > 0:
                a_logit = attn_logits.float()
                t_roi = roi_mask.float()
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

        # 6. Single-stream auxiliary losses (prevent modality collapse)
        l_aux = logits.new_zeros(())
        if aux_s is not None:
            l_aux = l_aux + _aux_seq_loss(aux_s, mask_t, heat_t, valid)
        if aux_p is not None:
            l_aux = l_aux + _aux_seq_loss(aux_p, mask_t, heat_t, valid)

        total = (
            l_mask
            + l_dice
            + l_center
            + self.off_weight * l_off
            + self.hw_weight * l_hw
            + self.roi_weight * l_roi
            + self.aux_weight * l_aux
        )
        return total, {
            "mask_loss": l_mask.detach(),
            "center_loss": l_center.detach(),
            "off_loss": l_off.detach(),
            "aux_loss": l_aux.detach(),
            "roi_loss": l_roi.detach(),
        }
