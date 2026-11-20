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
