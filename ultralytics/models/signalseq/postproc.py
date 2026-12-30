# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Pure-NumPy post-processing for multi-layer CT signal layer sequence decoding."""

from __future__ import annotations

import numpy as np


def _find_peaks(h: np.ndarray, thr: float, nms: int) -> list[int]:
    """Find local 1D heatmap peaks above threshold with NMS window."""
    z = len(h)
    peaks: list[int] = []
    for i in range(z):
        if h[i] < thr:
            continue
        lo, hi = max(0, i - nms), min(z, i + nms + 1)
        if h[i] < h[lo:hi].max():
            continue
        if peaks and i - peaks[-1] <= nms:
            if h[i] > h[peaks[-1]]:
                peaks[-1] = i
            continue
        peaks.append(i)
    return peaks


def decode_layers(
    mask_prob: np.ndarray,
    heat_prob: np.ndarray,
    thr_mask: float = 0.5,
    thr_peak: float = 0.3,
    nms: int = 2,
    win: int = 2,
) -> list[dict]:
    """Decode per-slice mask and center heatmap probability curves into sorted signal layers."""
    m = np.asarray(mask_prob, dtype=np.float64)
    h = np.asarray(heat_prob, dtype=np.float64)
    z = len(h)
    peaks = _find_peaks(h, thr_peak, nms)
    layers: list[dict] = []
    for j, p in enumerate(peaks):
        if m[p] <= thr_mask:
            continue
        lo_b = (peaks[j - 1] + p) // 2 + 1 if j > 0 else 0
        hi_b = (p + peaks[j + 1]) // 2 if j + 1 < len(peaks) else z - 1
        a = p
        while a > lo_b and m[a - 1] > thr_mask:
            a -= 1
        b = p
        while b < hi_b and m[b + 1] > thr_mask:
            b += 1
        lo, hi = max(0, p - win), min(z - 1, p + win)
        idx = np.arange(lo, hi + 1, dtype=np.float64)
        w = h[lo : hi + 1]
        layers.append(
            {
                "center": float((w * idx).sum() / max(w.sum(), 1e-9)),
                "first": int(a),
                "last": int(b),
                "score": float(h[p]),
                "mask_at_peak": float(m[p]),
            }
        )
    return layers


def match_layers(
    pred_centers: list[float],
    gt_centers: list[float],
    tol: float = 5.0,
) -> list[tuple[int, int, float]]:
    """Greedily match predicted layer centers to ground-truth centers within `tol` slices."""
    cand = sorted(
        (abs(p - g), pi, gi)
        for pi, p in enumerate(pred_centers)
        for gi, g in enumerate(gt_centers)
        if abs(p - g) <= tol
    )
    used_p, used_g, out = set(), set(), []
    for _, pi, gi in cand:
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        out.append((pi, gi, float(pred_centers[pi] - gt_centers[gi])))
    return out


def decode_phys_layers(
    mask_prob: np.ndarray,
    heat_prob: np.ndarray,
    off_raw: np.ndarray | None = None,
    hw_raw: np.ndarray | None = None,
    thr_mask: float = 0.5,
    thr_peak: float = 0.3,
    res_um: float = 6.0,
    nms_um: float = 12.0,
    vote_radius_um: float = 24.0,
) -> list[dict]:
    """Decode SignalSeqPhysNet 4-channel outputs with physical-unit NMS and wide-window linear center voting."""
    m = np.asarray(mask_prob, dtype=np.float64)
    h = np.asarray(heat_prob, dtype=np.float64)
    z = len(h)
    eff_res = max(0.5, float(res_um))
    nms = max(2, int(round(nms_um / eff_res)))
    vote_r = max(2, int(round(vote_radius_um / eff_res)))
    clamp_lim = float(vote_r) + 2.0
    peaks = _find_peaks(h, thr_peak, nms)

    off = np.clip(np.asarray(off_raw, dtype=np.float64), -clamp_lim, clamp_lim) if off_raw is not None else None
    hw = np.log1p(np.exp(np.clip(np.asarray(hw_raw, dtype=np.float64), -20.0, 20.0))) if hw_raw is not None else None

    layers: list[dict] = []
    for j, p in enumerate(peaks):
        if m[p] <= thr_mask:
            continue
        lo_b = (peaks[j - 1] + p) // 2 + 1 if j > 0 else 0
        hi_b = (p + peaks[j + 1]) // 2 if j + 1 < len(peaks) else z - 1
        a = p
        while a > lo_b and m[a - 1] > thr_mask:
            a -= 1
        b = p
        while b < hi_b and m[b + 1] > thr_mask:
            b += 1

        if off is not None:
            # Wide-window heat-weighted center voting: each slice votes for (z + clamped linear offset(z))
            lo, hi = max(lo_b, p - vote_r), min(hi_b, p + vote_r)
            idx = np.arange(lo, hi + 1, dtype=np.float64)
            w = np.maximum(h[lo : hi + 1], 1e-6)
            center = float((w * (idx + off[lo : hi + 1])).sum() / w.sum())
            center = float(np.clip(center, 0.0, max(0, z - 1)))
        else:
            lo, hi = max(0, p - 2), min(z - 1, p + 2)
            idx = np.arange(lo, hi + 1, dtype=np.float64)
            w = h[lo : hi + 1]
            center = float((w * idx).sum() / max(w.sum(), 1e-9))

        half_w = float(hw[p]) if hw is not None else 0.5 * float(b - a)
        layers.append(
            {
                "center": center,
                "first": int(a),
                "last": int(b),
                "half_width": half_w,
                "score": float(h[p]),
                "mask_at_peak": float(m[p]),
            }
        )
    return layers
