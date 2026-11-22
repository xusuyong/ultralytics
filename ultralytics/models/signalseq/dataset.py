# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Dataset and volume preprocessing utilities for 2.5D SignalSeq models.

Standard Ultralytics directory layout:
    dataset_root/
      signalseq.yaml
      images/
        train/*.raw
        val/*.raw
        test/*.raw   (optional)
      labels/
        train/*.txt
        val/*.txt
        test/*.txt   (optional)

Each label `.txt` contains one signal layer per line:
    <class_id> <z_first> <z_last>
Empty or missing `.txt` files represent negative samples (0 signal layers).
"""

from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

DEFAULT_IMGSZ = 128
HEAT_SIGMA = 1.5
RAW_SHAPE_RE = re.compile(r"_ROI-(\d+)x(\d+)x(\d+)")


def parse_raw_shape(path: str | Path) -> tuple[int, int, int]:
    """Parse (W, H, D) from a `.raw` filename containing `_ROI-<W>x<H>x<D>`."""
    m = RAW_SHAPE_RE.search(os.path.basename(str(path)))
    if not m:
        raise ValueError(f"Filename missing _ROI-WxHxD pattern: {path}")
    w, h, d = (int(v) for v in m.groups())
    return w, h, d


def load_raw_volume(path: str | Path) -> np.ndarray:
    """Load a uint8 3D CT `.raw` volume as `(D, H, W)`."""
    w, h, d = parse_raw_shape(path)
    vol = np.fromfile(str(path), dtype=np.uint8)
    if vol.size != w * h * d:
        raise ValueError(f"Raw file size {vol.size} does not match {w}x{h}x{d}: {path}")
    return vol.reshape(d, h, w)


def compute_volume_percentiles(vol: np.ndarray) -> tuple[int, int]:
    """Compute 1%/99% histogram percentile bounds `(lo, hi)` for a uint8 volume."""
    hist = np.bincount(vol.ravel(), minlength=256).astype(np.float64)
    cdf = np.cumsum(hist) / max(hist.sum(), 1.0)
    lo = int(np.searchsorted(cdf, 0.01))
    hi = int(np.searchsorted(cdf, 0.99))
    if hi - lo < 8:
        hi = min(255, lo + 8)
    return lo, hi


def _build_norm_lut(lo: int, hi: int) -> np.ndarray:
    """Build a 256-entry float32 lookup table mapping uint8 [lo, hi] -> [0, 1]."""
    return np.clip((np.arange(256, dtype=np.float32) - lo) / float(max(1, hi - lo)), 0.0, 1.0)


def normalize_volume(vol: np.ndarray, lo: int | None = None, hi: int | None = None) -> np.ndarray:
    """Normalize a 3D uint8 volume to [0, 1] using 1%/99% histogram percentiles via a 256-entry LUT."""
    if lo is None or hi is None:
        lo, hi = compute_volume_percentiles(vol)
    return _build_norm_lut(lo, hi)[vol]


def resize_stack(x: np.ndarray, size: int = DEFAULT_IMGSZ) -> np.ndarray:
    """Resize every XY slice in `(D, H, W)` to `(size, size)` via bilinear interpolation."""
    d, h, w = x.shape
    if h == size and w == size:
        return x
    out = np.empty((d, size, size), x.dtype)
    for z in range(d):
        out[z] = cv2.resize(x[z], (size, size), interpolation=cv2.INTER_LINEAR)
    return out


def prepare_stack(
    vol: np.ndarray,
    size: int = DEFAULT_IMGSZ,
    lo: int | None = None,
    hi: int | None = None,
) -> np.ndarray:
    """Resize uint8 volume `(D, H, W)` to `(D, size, size)` and normalize via 256-entry LUT -> float32."""
    if lo is None or hi is None:
        lo, hi = compute_volume_percentiles(vol)
    vol_small = resize_stack(vol, size=size)
    return np.ascontiguousarray(_build_norm_lut(lo, hi)[vol_small], dtype=np.float32)


def raw2label_path(raw_path: str | Path) -> Path:
    """Map an image `.raw` path (`.../images/<split>/<name>.raw`) to its `.txt` label path (`.../labels/<split>/<name>.txt`)."""
    p = Path(raw_path)
    parts = list(p.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == "images":
            parts[idx] = "labels"
            return Path(*parts).with_suffix(".txt")
    return p.with_suffix(".txt")


NormBox = tuple[float, float, float, float]
LayerRoi = tuple[NormBox, NormBox] | None


def parse_txt_label_with_roi(txt_path: Path, depth: int) -> tuple[list[tuple[int, int]], list[LayerRoi]]:
    """Parse a YOLO-style `.txt` label file with optional normalized xianluquan start/end ROI boxes.

    Supported line formats:
      - 3 cols: `<cls> <z_first> <z_last>`
      - 11 cols: `<cls> <z_first> <z_last> <x1_f> <y1_f> <x2_f> <y2_f> <x1_l> <y1_l> <x2_l> <y2_l>`
    """
    if not txt_path.exists():
        return [], []
    entries: list[tuple[int, int, LayerRoi]] = []
    for line_no, raw_line in enumerate(txt_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 3:
            raise ValueError(f"{txt_path}:{line_no}: expected '<cls> <z_first> <z_last> [8 box coords]', got {line!r}")
        zf, zl = int(float(parts[1])), int(float(parts[2]))
        roi: LayerRoi = None
        if len(parts) >= 11:
            bf = tuple(max(0.0, min(1.0, float(v))) for v in parts[3:7])
            bl = tuple(max(0.0, min(1.0, float(v))) for v in parts[7:11])
            bf = (min(bf[0], bf[2]), min(bf[1], bf[3]), max(bf[0], bf[2]), max(bf[1], bf[3]))
            bl = (min(bl[0], bl[2]), min(bl[1], bl[3]), max(bl[0], bl[2]), max(bl[1], bl[3]))
            roi = (bf, bl)
        if zf > zl:
            zf, zl = zl, zf
            if roi is not None:
                roi = (roi[1], roi[0])
        if not (0 <= zf <= zl < depth):
            raise ValueError(f"{txt_path}:{line_no}: layer [{zf}, {zl}] out of bounds 0..{depth - 1}")
        entries.append((zf, zl, roi))
    entries.sort(key=lambda e: (e[0], e[1]))
    prev_end = -1
    for zf, zl, _ in entries:
        if zf <= prev_end:
            raise ValueError(f"{txt_path}: overlapping layer [{zf}, {zl}] after z={prev_end}")
        prev_end = zl
    return [(zf, zl) for zf, zl, _ in entries], [r for _, _, r in entries]


def parse_txt_label(txt_path: Path, depth: int) -> list[tuple[int, int]]:
    """Parse a YOLO-style `.txt` label file with lines `<cls> <z_first> <z_last> [box...]`."""
    layers, _ = parse_txt_label_with_roi(txt_path, depth)
    return layers


def scan_raw_dataset(img_dir: str | Path) -> list[dict]:
    """Scan an images directory (e.g. `images/train`) for `.raw` volumes and pair them with `labels/<split>/*.txt`."""
    p = Path(img_dir)
    if not p.exists():
        raise FileNotFoundError(f"SignalSeq dataset path does not exist: {p}")
    raw_files = [
        fp
        for fp in sorted(p.rglob("*.raw"))
        if "_result" not in fp.name and RAW_SHAPE_RE.search(fp.name)
    ]
    if not raw_files:
        raise FileNotFoundError(f"No valid `_ROI-WxHxD*.raw` files found under: {p}")

    items: list[dict] = []
    missing_labels = 0
    for rp in raw_files:
        _, _, d = parse_raw_shape(rp)
        lp = raw2label_path(rp)
        if not lp.exists():
            missing_labels += 1
        layers, rois = parse_txt_label_with_roi(lp, depth=d)
        items.append({"raw": str(rp), "label": str(lp), "layers": layers, "rois": rois, "depth": d})

    if missing_labels == len(raw_files):
        raise FileNotFoundError(
            f"Found {len(raw_files)} .raw volumes in {p}, but 0 corresponding .txt labels in "
            f"{raw2label_path(raw_files[0]).parent}. Please convert annotations to .txt format first."
        )
    return items


def _transform_norm_box(
    box: NormBox,
    rot_k: int,
    hflip: bool,
    dy: int,
    dx: int,
    h: int,
    w: int,
) -> NormBox:
    """Apply the exact same XY rot90 + hflip + shift augmentation to a normalized box (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = box
    k = rot_k % 4
    if k == 1:
        x1, y1, x2, y2 = y1, 1.0 - x2, y2, 1.0 - x1
    elif k == 2:
        x1, y1, x2, y2 = 1.0 - x2, 1.0 - y2, 1.0 - x1, 1.0 - y1
    elif k == 3:
        x1, y1, x2, y2 = 1.0 - y2, x1, 1.0 - y1, x2
    if hflip:
        x1, x2 = 1.0 - x2, 1.0 - x1
    if dy != 0 or dx != 0:
        sx, sy = dx / float(max(1, w)), dy / float(max(1, h))
        x1 = max(0.0, min(1.0, x1 + sx))
        x2 = max(0.0, min(1.0, x2 + sx))
        y1 = max(0.0, min(1.0, y1 + sy))
        y2 = max(0.0, min(1.0, y2 + sy))
    return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))


def _interp_box(bf: NormBox, bl: NormBox, t: float) -> NormBox:
    """Linearly interpolate two normalized boxes with t in [0, 1]."""
    t = max(0.0, min(1.0, float(t)))
    return tuple((1.0 - t) * a + t * b for a, b in zip(bf, bl))  # type: ignore[return-value]


class SignalSeqDataset(Dataset):
    """PyTorch Dataset for 3D CT `.raw` volumes with YOLO-style `.txt` Z-interval and optional ROI box labels."""

    def __init__(
        self,
        img_path: str | Path,
        train: bool = True,
        max_len: int = 512,
        zflip_p: float = 0.5,
        imgsz: int = DEFAULT_IMGSZ,
    ):
        """Initialize SignalSeqDataset from an `images/<split>` directory."""
        self.img_path = Path(img_path)
        self.items = scan_raw_dataset(self.img_path)
        self.train = train
        self.max_len = int(max_len)
        self.zflip_p = float(zflip_p)
        self.imgsz = int(imgsz)
        self._load_or_build_stats()

    def _load_or_build_stats(self) -> None:
        """Load cached 1%/99% percentile `(lo, hi)` stats per volume, computing and saving any missing entries."""
        cache_path = self.img_path / ".signalseq_stats.json"
        cache: dict[str, dict] = {}
        if cache_path.exists():
            try:
                cache = json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                cache = {}
        dirty = False
        for it in self.items:
            rp = Path(it["raw"])
            try:
                rel = rp.relative_to(self.img_path).as_posix()
            except ValueError:
                rel = rp.name
            fsize = rp.stat().st_size
            entry = cache.get(rel)
            if isinstance(entry, dict) and entry.get("size") == fsize and "lo" in entry and "hi" in entry:
                it["lo"], it["hi"] = int(entry["lo"]), int(entry["hi"])
            else:
                lo, hi = compute_volume_percentiles(load_raw_volume(rp))
                it["lo"], it["hi"] = lo, hi
                cache[rel] = {"size": fsize, "lo": lo, "hi": hi}
                dirty = True
        if dirty:
            try:
                cache_path.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")
            except OSError:
                pass

    def __len__(self) -> int:
        """Return total number of volumes."""
        return len(self.items)

    @staticmethod
    def _augment_xy(x: np.ndarray, rois: list[LayerRoi] | None = None, intensity_aug: bool = False):
        """Apply consistent XY geometric augmentations across all Z slices (intensity/noise runs on GPU in trainer)."""
        k = random.randint(0, 3)
        x = np.rot90(x, k, axes=(1, 2))
        hflip = random.random() < 0.5
        if hflip:
            x = x[:, :, ::-1]
        dy, dx = random.randint(-3, 3), random.randint(-3, 3)
        _, h, w = x.shape
        if dy != 0 or dx != 0:
            shifted = np.zeros_like(x)
            y_src = slice(max(0, -dy), min(h, h - dy))
            y_dst = slice(max(0, dy), min(h, h + dy))
            x_src = slice(max(0, -dx), min(w, w - dx))
            x_dst = slice(max(0, dx), min(w, w + dx))
            shifted[:, y_dst, x_dst] = x[:, y_src, x_src]
            x = shifted
        if intensity_aug:
            scale, bias = random.uniform(0.85, 1.15), random.uniform(-0.05, 0.05)
            x = np.clip(x * scale + bias, 0.0, 1.0)
            x = np.clip(x + np.random.normal(0.0, 0.02, x.shape).astype(np.float32), 0.0, 1.0)
        x = np.ascontiguousarray(x, dtype=np.float32)
        if rois is None:
            return x
        aug_rois: list[LayerRoi] = [
            None
            if r is None
            else (
                _transform_norm_box(r[0], k, hflip, dy, dx, h, w),
                _transform_norm_box(r[1], k, hflip, dy, dx, h, w),
            )
            for r in rois
        ]
        return x, aug_rois

    @staticmethod
    def _sample_crop_start(d: int, max_len: int, layers: list[tuple[int, int]]) -> int:
        """Sample a crop start index `w0` that preserves all labeled layers when they fit within `max_len`.

        - If all layers fit (`max_b - min_a + 1 <= max_len`), sample uniformly over all starts containing every layer.
        - If layers span more than `max_len` (e.g. dual-sided volumes), pick one layer at random and contain it intact.
        - If there are no layers (negative sample), sample uniformly from `[0, d - max_len]`.
        """
        max_w0 = d - max_len
        if not layers:
            return random.randint(0, max_w0)
        min_a, max_b = layers[0][0], layers[-1][1]
        if max_b - min_a + 1 <= max_len:
            lo = max(0, max_b - max_len + 1)
            hi = min(min_a, max_w0)
            return random.randint(lo, hi)
        # Span exceeds max_len: randomly anchor on one layer and keep it intact if possible
        a_k, b_k = random.choice(layers)
        lo = max(0, b_k - max_len + 1)
        hi = min(a_k, max_w0)
        if lo <= hi:
            return random.randint(lo, hi)
        return random.randint(0, max_w0)

    def __getitem__(self, i: int) -> dict:
        """Load and preprocess volume i with optional training augmentations."""
        it = self.items[i]
        vol = load_raw_volume(it["raw"])
        d = vol.shape[0]
        layers = list(it["layers"])
        rois = list(it.get("rois", [None] * len(layers)))
        x = prepare_stack(vol, size=self.imgsz, lo=it.get("lo"), hi=it.get("hi"))
        if self.train:
            x, rois = self._augment_xy(x, rois)
            if random.random() < self.zflip_p:
                x = np.ascontiguousarray(x[::-1])
                paired = sorted(
                    ((d - 1 - b, d - 1 - a, None if r is None else (r[1], r[0])) for (a, b), r in zip(layers, rois)),
                    key=lambda t: (t[0], t[1]),
                )
                layers = [(a, b) for a, b, _ in paired]
                rois = [r for _, _, r in paired]
            if d > self.max_len:
                w0 = self._sample_crop_start(d, self.max_len, layers)
                w1 = w0 + self.max_len - 1
                x = x[w0 : w0 + self.max_len]
                new_layers: list[tuple[int, int]] = []
                new_rois: list[LayerRoi] = []
                for (a, b), r in zip(layers, rois):
                    if b < w0 or a > w1:
                        continue
                    ca, cb = max(a, w0), min(b, w1)
                    if r is not None:
                        span = max(1, b - a)
                        bf = _interp_box(r[0], r[1], (ca - a) / span)
                        bl = _interp_box(r[0], r[1], (cb - a) / span)
                        new_rois.append((bf, bl))
                    else:
                        new_rois.append(None)
                    new_layers.append((ca - w0, cb - w0))
                layers, rois = new_layers, new_rois
        return {"x": torch.from_numpy(x), "layers": layers, "rois": rois, "d": d, "raw": it["raw"]}


def seq_collate_fn(batch: list[dict]) -> dict:
    """Collate variable-depth volumes into padded tensors `(B, Zmax, H, W)` with valid/mask/heat/roi targets."""
    b = len(batch)
    lmax = max(s["x"].shape[0] for s in batch)
    _, h, w = batch[0]["x"].shape
    hf, wf = max(1, h // 8), max(1, w // 8)
    img = torch.zeros(b, lmax, h, w)
    valid = torch.zeros(b, lmax)
    mask_t = torch.zeros(b, lmax)
    heat_t = torch.zeros(b, lmax)
    roi_mask = torch.zeros(b, lmax, hf, wf)
    roi_valid = torch.zeros(b, lmax)
    idx = torch.arange(lmax, dtype=torch.float32)
    meta = []
    for k, s in enumerate(batch):
        n = s["x"].shape[0]
        img[k, :n] = s["x"]
        valid[k, :n] = 1.0
        layers = s["layers"]
        rois = s.get("rois") or [None] * len(layers)
        has_roi = (len(layers) == 0) or all(r is not None for r in rois)
        if has_roi:
            roi_valid[k, :n] = 1.0
        for (a, bb), r in zip(layers, rois):
            mask_t[k, a : bb + 1] = 1.0
            c = 0.5 * (a + bb)
            heat_t[k] = torch.maximum(heat_t[k], torch.exp(-0.5 * ((idx - c) / HEAT_SIGMA) ** 2))
            if has_roi and r is not None:
                span = max(1, bb - a)
                for z in range(a, bb + 1):
                    bx1, by1, bx2, by2 = _interp_box(r[0], r[1], (z - a) / span)
                    ix1 = max(0, min(wf - 1, int(np.floor(bx1 * wf))))
                    iy1 = max(0, min(hf - 1, int(np.floor(by1 * hf))))
                    ix2 = max(ix1 + 1, min(wf, int(np.ceil(bx2 * wf))))
                    iy2 = max(iy1 + 1, min(hf, int(np.ceil(by2 * hf))))
                    roi_mask[k, z, iy1:iy2, ix1:ix2] = 1.0
        heat_t[k] *= valid[k]
        meta.append({"layers": layers, "d": s["d"], "raw": s["raw"]})
    return {
        "img": img,
        "valid": valid,
        "mask": mask_t,
        "heat": heat_t,
        "roi_mask": roi_mask,
        "roi_valid": roi_valid,
        "meta": meta,
    }
