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
import math
import os
import random
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

DEFAULT_IMGSZ = 128
DEFAULT_MAX_LEN = 1024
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
        max_len: int = DEFAULT_MAX_LEN,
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

    def _split_cache_path(self) -> Path:
        """Return single YOLO-style cache file path `<dataset_root>/labels/<split>.cache`."""
        parts = list(self.img_path.parts)
        for idx in range(len(parts) - 1, -1, -1):
            if parts[idx] == "images":
                parts[idx] = "labels"
                return Path(*parts).with_suffix(".cache")
        return self.img_path.with_suffix(".cache")

    def _item_cache_key(self, rp: Path) -> str:
        """Return stable relative path key for an item inside the split cache."""
        try:
            return rp.relative_to(self.img_path).as_posix()
        except ValueError:
            return rp.name

    @staticmethod
    def _read_split_cache(cache_path: Path) -> dict[str, dict]:
        """Read unified split cache entries (`version == 2`) from `<split>.cache`."""
        if not cache_path.is_file():
            return {}
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("version") == 2 and isinstance(raw.get("entries"), dict):
                return raw["entries"]
        except Exception:
            pass
        return {}

    @staticmethod
    def _write_split_cache(cache_path: Path, entries: dict[str, dict]) -> None:
        """Atomically write unified split cache to `<split>.cache`."""
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_suffix(f".cache.tmp.{os.getpid()}")
            tmp_path.write_text(
                json.dumps({"version": 2, "entries": entries}, indent=2, sort_keys=True, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(tmp_path, cache_path)
        except OSError:
            pass

    def _load_or_build_stats(self) -> None:
        """Load cached 1%/99% percentile `(lo, hi)` stats from `labels/<split>.cache`, updating any missing entries."""
        cache_path = self._split_cache_path()
        old_entries = self._read_split_cache(cache_path)
        new_entries: dict[str, dict] = {}
        dirty = False

        for it in self.items:
            rp = Path(it["raw"])
            key = self._item_cache_key(rp)
            st = rp.stat()
            entry = old_entries.get(key)
            if (
                isinstance(entry, dict)
                and entry.get("size") == st.st_size
                and entry.get("mtime_ns") == st.st_mtime_ns
                and "lo" in entry
                and "hi" in entry
            ):
                it["lo"], it["hi"] = int(entry["lo"]), int(entry["hi"])
                new_entries[key] = dict(entry)
            else:
                lo, hi = compute_volume_percentiles(load_raw_volume(rp))
                it["lo"], it["hi"] = lo, hi
                new_entry = dict(entry) if isinstance(entry, dict) else {}
                new_entry.update({"size": st.st_size, "mtime_ns": st.st_mtime_ns, "lo": lo, "hi": hi})
                new_entries[key] = new_entry
                dirty = True

        if new_entries and (dirty or set(new_entries.keys()) != set(old_entries.keys())):
            self._write_split_cache(cache_path, new_entries)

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


# ==================== SignalSeqPhysNet (Pure-Cartesian Physics-Supervised) Dataset ====================

RES_UM_RE = re.compile(r"-(\d+(?:\.\d+)?)um\b", re.IGNORECASE)


def parse_resolution_um(path: str | Path, default: float = 6.0) -> float:
    """Parse slice spacing in micrometers from volume filename (e.g. `...-6um.raw` -> 6.0)."""
    m = RES_UM_RE.search(Path(path).name)
    return float(m.group(1)) if m else float(default)


def _estimate_via_radius_from_vol(vol: np.ndarray) -> float:
    """Estimate copper via outer wall radius (px) directly from median CT volume slices."""
    d, h, w = vol.shape
    cx, cy = 0.5 * w, 0.5 * h
    z_idxs = np.linspace(max(0, int(0.2 * d)), min(d - 1, int(0.8 * d)), num=min(9, d), dtype=int)
    med = np.median(vol[z_idxs].astype(np.float32), axis=0)

    r_min = max(4, int(round(0.06 * min(w, h))))
    r_max_search = max(r_min + 4, int(round(0.28 * min(w, h))))
    r_max_prof = max(r_max_search + 6, int(round(0.42 * min(w, h))))
    thetas = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    cos_t, sin_t = np.cos(thetas), np.sin(thetas)

    rs = np.arange(r_min, r_max_prof + 1)
    vs = np.empty(len(rs), dtype=np.float32)
    for idx, r in enumerate(rs):
        xs = np.clip(np.round(cx + r * cos_t).astype(int), 0, w - 1)
        ys = np.clip(np.round(cy + r * sin_t).astype(int), 0, h - 1)
        vs[idx] = float(med[ys, xs].mean())

    in_wall = rs <= r_max_search
    pk_i = int(np.argmax(vs[in_wall]))
    r_pk, v_pk = int(rs[pk_i]), float(vs[pk_i])
    outer_vals = vs[rs > r_max_search]
    bg = float(np.percentile(outer_vals, 30)) if len(outer_vals) > 0 else float(np.percentile(vs, 30))
    thr_wall = bg + 0.35 * max(1.0, v_pk - bg)

    outer_r = r_pk
    for k in range(pk_i + 1, min(len(rs), pk_i + 10)):
        if vs[k] <= thr_wall:
            outer_r = int(rs[k])
            break
    return float(outer_r)


def _detect_valid_bbox(vol: np.ndarray, i0: int, i_mid: int, i1: int) -> tuple[int, int, int, int]:
    """Detect 128-padded border on reference slices and return Sobel-safe (x_lo, x_hi, y_lo, y_hi)."""
    h, w = vol.shape[1], vol.shape[2]
    refs = np.stack([vol[i0], vol[i_mid], vol[i1]], axis=0)
    col_128 = np.all(refs == 128, axis=(0, 1))
    row_128 = np.all(refs == 128, axis=(0, 2))
    x_lo, x_hi, y_lo, y_hi = 0, w - 1, 0, h - 1
    trim_l = trim_r = trim_t = trim_b = False
    while x_lo <= x_hi and col_128[x_lo]:
        x_lo += 1
        trim_l = True
    while x_hi >= x_lo and col_128[x_hi]:
        x_hi -= 1
        trim_r = True
    while y_lo <= y_hi and row_128[y_lo]:
        y_lo += 1
        trim_t = True
    while y_hi >= y_lo and row_128[y_hi]:
        y_hi -= 1
        trim_b = True

    x_lo = max(1, x_lo + (1 if trim_l else 0))
    x_hi = min(w - 2, x_hi - (1 if trim_r else 0))
    y_lo = max(1, y_lo + (1 if trim_t else 0))
    y_hi = min(h - 2, y_hi - (1 if trim_b else 0))
    return x_lo, x_hi, y_lo, y_hi


def _scale_valid_bbox(
    bbox: tuple[int, int, int, int], src_w: int, src_h: int, dst_size: int
) -> tuple[int, int, int, int]:
    """Map a raw-domain valid bbox into square preprocessed input domain, keeping a 1px Sobel margin.

    Uses the exact OpenCV INTER_LINEAR inverse mapping src_x = (dst_x + 0.5) / sx - 0.5 so that the
    3x3 Sobel neighborhood at ix_lo/ix_hi (ix-1 / ix+1) stays strictly inside the non-padding raw pixels
    even when downsampling.
    """
    x_lo, x_hi, y_lo, y_hi = bbox
    sx = float(dst_size) / max(1.0, float(src_w))
    sy = float(dst_size) / max(1.0, float(src_h))

    ix_lo = int(math.ceil((x_lo - 0.5) * sx + 0.5)) if x_lo > 1 else 1
    ix_hi = int(math.floor((x_hi + 1.5) * sx - 1.5)) if x_hi < src_w - 2 else dst_size - 2
    iy_lo = int(math.ceil((y_lo - 0.5) * sy + 0.5)) if y_lo > 1 else 1
    iy_hi = int(math.floor((y_hi + 1.5) * sy - 1.5)) if y_hi < src_h - 2 else dst_size - 2

    ix_lo = max(1, min(dst_size - 1, ix_lo))
    ix_hi = max(ix_lo, min(dst_size - 2, ix_hi))
    iy_lo = max(1, min(dst_size - 1, iy_lo))
    iy_hi = max(iy_lo, min(dst_size - 2, iy_hi))
    return ix_lo, ix_hi, iy_lo, iy_hi


def _compute_physical_peak_target(
    vol: np.ndarray,
    zf: int,
    zl: int,
    via_r: float,
    res_um: float = 6.0,
    sig_r: float = 0.0,
    max_shift_um: float = 40.0,
    valid_bbox: tuple[int, int, int, int] | None = None,
    xy_scale: tuple[float, float] = (1.0, 1.0),
) -> dict:
    """Compute C++-aligned XY Sobel physical focus peak target for a single layer [zf, zl] on the fly.

    Args:
        vol: uint8 raw volume or float normalized model-input volume (D, H, W).
        valid_bbox: optional Sobel-safe (x_lo, x_hi, y_lo, y_hi) in vol coordinates. When supplied,
            skips 128-padding auto-detection (needed for normalized input domain where 128 is lost).
        xy_scale: (sx, sy) raw-pixel to vol-pixel scale, preserving ring geometry when a non-square
            raw ROI is resized to square model input.
    """
    d, h, w = vol.shape
    z_ref = 0.5 * (zf + zl)
    out = {
        "applied": False,
        "z_refined": float(z_ref),
        "phys_first": int(zf),
        "phys_last": int(zl),
        "quality_q": 0.0,
    }
    sx, sy = float(xy_scale[0]), float(xy_scale[1])
    if not (math.isfinite(sx) and math.isfinite(sy) and sx > 0.0 and sy > 0.0):
        sx = sy = 1.0
    via_rx, via_ry = via_r * sx, via_r * sy
    if (
        not math.isfinite(via_rx)
        or not math.isfinite(via_ry)
        or via_rx <= 2.0
        or via_ry <= 2.0
        or w < 16
        or h < 16
    ):
        return out
    i0 = max(0, int(zf))
    i1 = min(d - 1, int(zl))
    n = i1 - i0 + 1
    if n < 3:
        return out

    cx_f, cy_f = 0.5 * w, 0.5 * h
    r_in_x = max(via_rx + 2.5 * sx, 1.25 * via_rx)
    r_in_y = max(via_ry + 2.5 * sy, 1.25 * via_ry)
    r_out_via_x, r_out_via_y = 2.25 * via_rx, 2.25 * via_ry
    if math.isfinite(sig_r) and sig_r > 0.0:
        sig_rx, sig_ry = sig_r * sx, sig_r * sy
        r_out_sig_x = min(1.15 * sig_rx + 3.0 * sx, 3.8 * via_rx)
        r_out_sig_y = min(1.15 * sig_ry + 3.0 * sy, 3.8 * via_ry)
    else:
        r_out_sig_x = r_out_sig_y = 0.0
    r_out_x = min(max(r_out_via_x, r_out_sig_x), 0.5 * w - 2.0)
    r_out_y = min(max(r_out_via_y, r_out_sig_y), 0.5 * h - 2.0)
    if r_out_x < r_in_x + 2.0 * sx or r_out_y < r_in_y + 2.0 * sy:
        return out

    i_mid = i0 + (i1 - i0) // 2
    if valid_bbox is None:
        x_lo, x_hi, y_lo, y_hi = _detect_valid_bbox(vol, i0, i_mid, i1)
    else:
        x_lo, x_hi, y_lo, y_hi = (int(v) for v in valid_bbox)
        x_lo = max(1, min(w - 1, x_lo))
        x_hi = min(w - 2, x_hi)
        y_lo = max(1, min(h - 1, y_lo))
        y_hi = min(h - 2, y_hi)
    if x_lo > x_hi or y_lo > y_hi:
        return out

    bx0 = max(x_lo, int(math.floor(cx_f - r_out_x)))
    bx1 = min(x_hi, int(math.ceil(cx_f + r_out_x)))
    by0 = max(y_lo, int(math.floor(cy_f - r_out_y)))
    by1 = min(y_hi, int(math.ceil(cy_f + r_out_y)))
    if bx0 > bx1 or by0 > by1:
        return out

    yy, xx = np.mgrid[by0 : by1 + 1, bx0 : bx1 + 1]
    dx = xx - cx_f
    dy = yy - cy_f
    in_ring = (dx / r_in_x) ** 2 + (dy / r_in_y) ** 2 >= 1.0
    in_outer = (dx / r_out_x) ** 2 + (dy / r_out_y) ** 2 <= 1.0
    mask = in_outer & in_ring
    if int(mask.sum()) < 32:
        return out

    eff_res = res_um if (math.isfinite(res_um) and res_um > 0.1) else 6.0
    sigma_slices = max(0.8, 6.0 / eff_res)
    pad_rad = 1 if sigma_slices <= 0.85 else max(1, int(math.ceil(2.5 * sigma_slices)))
    ext_lo = max(0, i0 - pad_rad)
    ext_hi = min(d - 1, i1 + pad_rad)
    ext_n = ext_hi - ext_lo + 1
    inner_off = i0 - ext_lo

    sub = vol[ext_lo : ext_hi + 1, by0 - 1 : by1 + 2, bx0 - 1 : bx1 + 2].astype(np.float64)
    gx = (
        -sub[:, :-2, :-2]
        + sub[:, :-2, 2:]
        - 2.0 * sub[:, 1:-1, :-2]
        + 2.0 * sub[:, 1:-1, 2:]
        - sub[:, 2:, :-2]
        + sub[:, 2:, 2:]
    )
    gy = (
        -sub[:, :-2, :-2]
        - 2.0 * sub[:, :-2, 1:-1]
        - sub[:, :-2, 2:]
        + sub[:, 2:, :-2]
        + 2.0 * sub[:, 2:, 1:-1]
        + sub[:, 2:, 2:]
    )
    ext_profile = np.hypot(gx, gy)[:, mask].mean(axis=1)

    sm = np.zeros(n, dtype=np.float64)
    if sigma_slices <= 0.85:
        for k in range(n):
            c = inner_off + k
            sm[k] = 0.25 * ext_profile[max(0, c - 1)] + 0.50 * ext_profile[c] + 0.25 * ext_profile[min(ext_n - 1, c + 1)]
    else:
        ds = np.arange(-pad_rad, pad_rad + 1, dtype=np.float64)
        kern = np.exp(-0.5 * (ds / sigma_slices) ** 2)
        kern /= kern.sum()
        for k in range(n):
            idxs = np.clip(inner_off + k + np.arange(-pad_rad, pad_rad + 1), 0, ext_n - 1)
            sm[k] = float(np.dot(ext_profile[idxs], kern))

    best_idx = int(np.argmax(sm))
    vmax = float(sm[best_idx])
    vmin = float(sm.min())
    end_max = float(max(sm[0], sm[-1]))
    rel_drop_both = ((vmax - end_max) / vmax) if vmax > 1e-9 else 0.0
    if vmax < 1e-6 or best_idx <= 0 or best_idx >= n - 1 or rel_drop_both < 0.03:
        return out

    y0, y1, y2 = sm[best_idx - 1], sm[best_idx], sm[best_idx + 1]
    denom = y0 - 2.0 * y1 + y2
    z_parab = float(i0 + best_idx)
    if abs(denom) > 1e-9:
        z_parab += max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))

    thr = max(end_max, vmin + 0.70 * (vmax - vmin))
    lo, hi = best_idx, best_idx
    while lo > 0 and sm[lo - 1] >= thr:
        lo -= 1
    while hi < n - 1 and sm[hi + 1] >= thr:
        hi += 1
    ks = np.arange(lo, hi + 1, dtype=np.float64)
    ex = np.maximum(0.0, sm[lo : hi + 1] - thr)
    ws = ex * ex
    sum_w = float(ws.sum())
    z_cand = float((ws * (i0 + ks)).sum() / sum_w) if sum_w > 1e-12 else z_parab

    half_thr = max(end_max, vmin + 0.50 * (vmax - vmin))
    a_p, b_p = best_idx, best_idx
    while a_p > 0 and sm[a_p - 1] >= half_thr:
        a_p -= 1
    while b_p < n - 1 and sm[b_p + 1] >= half_thr:
        b_p += 1
    out["phys_first"] = int(i0 + a_p)
    out["phys_last"] = int(i0 + b_p)

    max_shift_px = max(2.5, max_shift_um / eff_res)
    if abs(z_cand - z_ref) > max_shift_px:
        return out

    out["applied"] = True
    out["z_refined"] = round(z_cand, 4)
    out["quality_q"] = round(max(0.0, min(1.0, (rel_drop_both - 0.03) / 0.17)), 4)
    return out


def _estimate_via_radius_fallback(
    w: int, h: int, rois: list[LayerRoi], vol: np.ndarray | None = None
) -> float:
    """Estimate via outer wall radius (px) purely from the CT volume (or .txt ROI fallback), never reading .json."""
    if vol is not None:
        vr_auto = _estimate_via_radius_from_vol(vol)
        if vr_auto > 3.0:
            return vr_auto
    for r in rois:
        if r is not None:
            bf = r[0]
            sig_r = 0.5 * max((bf[2] - bf[0]) * w, (bf[3] - bf[1]) * h)
            if sig_r > 4.0:
                return 0.55 * sig_r
    return 0.14 * min(w, h)


class SignalSeqPhysDataset(SignalSeqDataset):
    """Pure-Cartesian Single-Channel Dataset with automatic Sobel physical-peak supervision cached in `<split>.cache`."""

    def __init__(
        self,
        img_path: str | Path,
        train: bool = True,
        max_len: int = DEFAULT_MAX_LEN,
        zflip_p: float = 0.5,
        imgsz: int = DEFAULT_IMGSZ,
        phys_target_domain: str = "input",
    ):
        """Initialize SignalSeqPhysDataset (zero external C++ binding or polar profile required).

        Args:
            phys_target_domain: Domain for auto-computed Sobel focus-peak teacher targets:
                - `"input"` (default): `imgsz x imgsz` preprocessed stack (`prepare_stack`), matching the model's
                  in-graph Cartesian Sobel stream (higher SNR & coverage on large pads, ~0.2 px from fullres).
                - `"fullres"`: original full-resolution volume (for ablation comparison against C++ post-processing).
        """
        dom = str(phys_target_domain or "input").lower()
        if dom not in {"input", "fullres"}:
            raise ValueError(f"Unsupported phys_target_domain={phys_target_domain!r}; expected 'input' or 'fullres'")
        self.phys_target_domain = dom
        super().__init__(img_path=img_path, train=train, max_len=max_len, zflip_p=zflip_p, imgsz=imgsz)
        self.split_name = self.img_path.name
        self._init_phys_metadata()

    def _load_or_build_stats(self) -> None:
        """Deferred to `_init_phys_metadata` so `(lo, hi)` percentiles and physics targets share one volume read & cache write."""
        pass

    def _init_phys_metadata(self) -> None:
        """Attach `(lo, hi)` percentiles, resolution_um, and heteroscedastic physical focus peak targets (cached in `<split>.cache`)."""
        cache_path = self._split_cache_path()
        old_entries = self._read_split_cache(cache_path)
        domain_key = f"input_{self.imgsz}" if self.phys_target_domain == "input" else "fullres"

        new_entries: dict[str, dict] = {}
        cache_dirty = False
        n_cached = 0
        n_computed = 0
        n_applied = 0
        n_layers_tot = 0

        for it in self.items:
            rp = Path(it["raw"])
            key = self._item_cache_key(rp)
            w, h, d = parse_raw_shape(rp)
            res_um = parse_resolution_um(rp, default=6.0)
            st_raw = rp.stat()
            sig_layers = [[int(a), int(b)] for a, b in it["layers"]]

            cached = old_entries.get(key)
            file_match = (
                isinstance(cached, dict)
                and cached.get("size") == st_raw.st_size
                and cached.get("mtime_ns") == st_raw.st_mtime_ns
            )

            phys_doc = None
            source = ""
            if file_match:
                cached_phys = cached.get("phys")
                if (
                    isinstance(cached_phys, dict)
                    and cached_phys.get("layers_key") == sig_layers
                    and cached_phys.get("domain") == domain_key
                ):
                    phys_doc = cached_phys
                    source = "cache"

            need_vol = not (file_match and "lo" in cached and "hi" in cached) or (phys_doc is None)
            vol = load_raw_volume(rp) if need_vol else None

            # 1) 1%/99% percentile stats (lo, hi)
            if file_match and "lo" in cached and "hi" in cached:
                lo, hi = int(cached["lo"]), int(cached["hi"])
            else:
                lo, hi = compute_volume_percentiles(vol)
                cache_dirty = True
            it["lo"], it["hi"] = lo, hi

            # 2) Physics focus targets (for heteroscedastic supervision only)
            if phys_doc is None:
                rois = it.get("rois", [])
                via_r = _estimate_via_radius_fallback(w, h, rois, vol=vol)
                if self.phys_target_domain == "input":
                    x_in = prepare_stack(vol, size=self.imgsz, lo=lo, hi=hi)
                    vol_eval = x_in.astype(np.float32, copy=False)
                    sx = float(self.imgsz) / max(1.0, float(w))
                    sy = float(self.imgsz) / max(1.0, float(h))
                    xy_scale = (sx, sy)
                    via_r_eval = via_r * 0.5 * (sx + sy)
                else:
                    vol_eval = vol
                    xy_scale = (1.0, 1.0)
                    via_r_eval = via_r

                auto_layers = []
                depth_eval = int(vol.shape[0])
                for li, (zf, zl) in enumerate(it["layers"]):
                    sig_r = 0.0
                    if li < len(rois) and rois[li] is not None:
                        bf = rois[li][0]
                        sig_r = 0.5 * max((bf[2] - bf[0]) * w, (bf[3] - bf[1]) * h)
                    valid_bbox = None
                    if self.phys_target_domain == "input":
                        # Detect 128-padding on raw volume before LUT normalization erases the literal 128 sentinel.
                        i0 = max(0, min(depth_eval - 1, int(zf)))
                        i1 = max(i0, min(depth_eval - 1, int(zl)))
                        i_mid = i0 + (i1 - i0) // 2
                        raw_box = _detect_valid_bbox(vol, i0, i_mid, i1)
                        valid_bbox = _scale_valid_bbox(raw_box, w, h, self.imgsz)
                    pt = _compute_physical_peak_target(
                        vol_eval,
                        zf,
                        zl,
                        via_r=via_r,
                        res_um=res_um,
                        sig_r=sig_r,
                        valid_bbox=valid_bbox,
                        xy_scale=xy_scale,
                    )
                    layer_meta = {"layer_idx": li, "via_radius_px": round(via_r_eval, 2), "strict": pt}
                    if valid_bbox is not None:
                        layer_meta["valid_bbox"] = list(valid_bbox)
                    auto_layers.append(layer_meta)
                phys_doc = {
                    "domain": domain_key,
                    "layers_key": sig_layers,
                    "xy_scale": [round(xy_scale[0], 6), round(xy_scale[1], 6)],
                    "layers": auto_layers,
                }
                source = "computed"
                cache_dirty = True

            new_entries[key] = {
                "size": st_raw.st_size,
                "mtime_ns": st_raw.st_mtime_ns,
                "lo": lo,
                "hi": hi,
                "phys": phys_doc,
            }

            if source == "cache":
                n_cached += 1
            else:
                n_computed += 1

            phys_targets = []
            doc_layers = phys_doc.get("layers", []) if phys_doc else []
            for li, (zf, zl) in enumerate(it["layers"]):
                n_layers_tot += 1
                if li < len(doc_layers):
                    st = doc_layers[li].get("strict", {})
                    applied = bool(st.get("applied", False))
                    if applied:
                        n_applied += 1
                    phys_targets.append(
                        {
                            "applied": applied,
                            "z_refined": float(st.get("z_refined", 0.5 * (zf + zl))),
                            "phys_first": int(st.get("phys_first", zf)),
                            "phys_last": int(st.get("phys_last", zl)),
                            "quality_q": float(st.get("quality_q", 0.0)),
                        }
                    )
                else:
                    phys_targets.append(
                        {
                            "applied": False,
                            "z_refined": 0.5 * (zf + zl),
                            "phys_first": int(zf),
                            "phys_last": int(zl),
                            "quality_q": 0.0,
                        }
                    )

            it["res_um"] = res_um
            it["phys_targets"] = phys_targets

        if new_entries and (cache_dirty or set(new_entries.keys()) != set(old_entries.keys())):
            self._write_split_cache(cache_path, new_entries)

        print(
            f"[SignalSeqPhysDataset:{self.split_name}] domain={domain_key} | {len(self.items)} vols "
            f"(cache={n_cached}, auto_computed={n_computed}) | "
            f"phys_peak applied={n_applied}/{n_layers_tot} layers -> {cache_path}"
        )

    def __getitem__(self, i: int) -> dict:
        """Load volume, prepare single-channel 128x128 Cartesian stack, and apply XY/Z augmentation."""
        it = self.items[i]
        vol = load_raw_volume(it["raw"])
        x = prepare_stack(vol, size=self.imgsz, lo=it.get("lo"), hi=it.get("hi"))
        d = x.shape[0]
        layers = list(it["layers"])
        rois = list(it.get("rois", [None] * len(layers)))
        phys_targets = [dict(pt) for pt in it["phys_targets"]]
        res_um = float(it["res_um"])

        if self.train:
            k = random.randint(0, 3)
            if k:
                x = np.ascontiguousarray(np.rot90(x, k, axes=(1, 2)))
            hflip = random.random() < 0.5
            if hflip:
                x = np.ascontiguousarray(x[:, :, ::-1])

            _, hs, ws = x.shape
            sy, sx = random.randint(-2, 2), random.randint(-2, 2)
            if sy or sx:
                sh = np.zeros_like(x)
                y_src = slice(max(0, -sy), min(hs, hs - sy))
                y_dst = slice(max(0, sy), min(hs, hs + sy))
                x_src = slice(max(0, -sx), min(ws, ws - sx))
                x_dst = slice(max(0, sx), min(ws, ws + sx))
                sh[:, y_dst, x_dst] = x[:, y_src, x_src]
                x = np.ascontiguousarray(sh, dtype=np.float32)

            rois = [
                None
                if r is None
                else (
                    _transform_norm_box(r[0], k, hflip, sy, sx, hs, ws),
                    _transform_norm_box(r[1], k, hflip, sy, sx, hs, ws),
                )
                for r in rois
            ]

            if random.random() < self.zflip_p:
                x = np.ascontiguousarray(x[::-1])
                paired = sorted(
                    (
                        (
                            d - 1 - b,
                            d - 1 - a,
                            None if r is None else (r[1], r[0]),
                            {
                                "applied": pt["applied"],
                                "z_refined": (d - 1.0) - pt["z_refined"],
                                "phys_first": d - 1 - pt["phys_last"],
                                "phys_last": d - 1 - pt["phys_first"],
                                "quality_q": pt["quality_q"],
                            },
                        )
                        for (a, b), r, pt in zip(layers, rois, phys_targets)
                    ),
                    key=lambda t: (t[0], t[1]),
                )
                layers = [(a, b) for a, b, _, _ in paired]
                rois = [r for _, _, r, _ in paired]
                phys_targets = [pt for _, _, _, pt in paired]

            if d > self.max_len:
                w0 = self._sample_crop_start(d, self.max_len, layers)
                w1 = w0 + self.max_len - 1
                x = x[w0 : w0 + self.max_len]
                new_layers, new_rois, new_pts = [], [], []
                for (a, b), r, pt in zip(layers, rois, phys_targets):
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
                    new_pts.append(
                        {
                            "applied": pt["applied"] and (w0 <= pt["z_refined"] <= w1),
                            "z_refined": float(np.clip(pt["z_refined"] - w0, 0.0, self.max_len - 1)),
                            "phys_first": int(np.clip(pt["phys_first"] - w0, 0, self.max_len - 1)),
                            "phys_last": int(np.clip(pt["phys_last"] - w0, 0, self.max_len - 1)),
                            "quality_q": pt["quality_q"],
                        }
                    )
                layers, rois, phys_targets = new_layers, new_rois, new_pts

        return {
            "x": torch.from_numpy(x),
            "res_um": res_um,
            "layers": layers,
            "rois": rois,
            "phys_targets": phys_targets,
            "d": d,
            "raw": it["raw"],
        }


def seq_phys_collate_fn(batch: list[dict]) -> dict:
    """Collate variable-depth single-channel volumes with heteroscedastic physics supervision targets."""
    b = len(batch)
    lmax = max(s["x"].shape[0] for s in batch)
    _, h, w = batch[0]["x"].shape
    hf, wf = max(1, h // 8), max(1, w // 8)

    img = torch.zeros(b, lmax, h, w)
    res_um = torch.zeros(b, 1)
    valid = torch.zeros(b, lmax)
    mask_t = torch.zeros(b, lmax)
    mask_w = torch.ones(b, lmax)
    heat_t = torch.zeros(b, lmax)
    off_t = torch.zeros(b, lmax)
    off_mask = torch.zeros(b, lmax)
    lowq_mask = torch.zeros(b, lmax)
    hw_t = torch.zeros(b, lmax)
    hw_mask = torch.zeros(b, lmax)
    roi_mask = torch.zeros(b, lmax, hf, wf)
    roi_valid = torch.zeros(b, lmax)

    idx = torch.arange(lmax, dtype=torch.float32)
    meta = []

    for k, s in enumerate(batch):
        n = s["x"].shape[0]
        r_um = float(s.get("res_um", 6.0))
        img[k, :n] = s["x"]
        res_um[k, 0] = r_um
        valid[k, :n] = 1.0

        layers = s["layers"]
        rois = s.get("rois") or [None] * len(layers)
        pts = s.get("phys_targets") or [None] * len(layers)
        has_roi = (len(layers) == 0) or all(r is not None for r in rois)
        if has_roi:
            roi_valid[k, :n] = 1.0

        # Physical-unit Gaussian widths & wide-window linear offset voting radius:
        # high-q = 4.8 um (0.8 slice @ 6um), low-q = 13.2 um (2.2 slice @ 6um), vote_r = 24 um (4 slices @ 6um)
        eff_res = max(0.5, r_um)
        sigma_hi = max(0.8, 4.8 / eff_res)
        sigma_lo = max(2.2, 13.2 / eff_res)
        ign_pad = max(2, int(round(12.0 / eff_res)))
        vote_r = max(2, int(round(24.0 / eff_res)))
        vote_clamp = float(vote_r) + 0.5

        layer_centers = [
            float(pt["z_refined"]) if (pt and pt.get("applied", False)) else 0.5 * (a + bb)
            for (a, bb), pt in zip(layers, pts)
        ]

        phys_centers = []
        for li, ((a, bb), r, pt) in enumerate(zip(layers, rois, pts)):
            mask_t[k, a : bb + 1] = 1.0
            high_q = bool(pt and pt.get("applied", False))
            c = layer_centers[li]
            if high_q:
                sig = sigma_hi
                phys_centers.append(c)
                c_int = int(round(c))
                lo_b = int(np.floor(0.5 * (layer_centers[li - 1] + c))) + 1 if li > 0 else 0
                hi_b = int(np.floor(0.5 * (c + layer_centers[li + 1]))) if li + 1 < len(layers) else (n - 1)
                lo_off = max(lo_b, c_int - vote_r)
                hi_off = min(hi_b, c_int + vote_r)
                for z in range(lo_off, hi_off + 1):
                    off_t[k, z] = float(np.clip(c - z, -vote_clamp, vote_clamp))
                    off_mask[k, z] = 1.0
                hw_val = max(1.0, 0.5 * float(pt["phys_last"] - pt["phys_first"]))
                for z in range(max(0, c_int - 2), min(n, c_int + 3)):
                    hw_t[k, z] = hw_val
                    hw_mask[k, z] = 1.0
            else:
                sig = sigma_lo
                phys_centers.append(None)
                lowq_mask[k, a : bb + 1] = 1.0
                # Down-weight noisy human boundary bands [a-ign, a+ign] and [b-ign, b+ign]
                mask_w[k, max(0, a - ign_pad) : min(n, a + ign_pad + 1)] = 0.3
                mask_w[k, max(0, bb - ign_pad) : min(n, bb + ign_pad + 1)] = 0.3

            heat_t[k] = torch.maximum(heat_t[k], torch.exp(-0.5 * ((idx - c) / sig) ** 2))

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
        mask_w[k] *= valid[k]
        meta.append({"layers": layers, "phys_centers": phys_centers, "res_um": r_um, "d": s["d"], "raw": s["raw"]})

    return {
        "img": img,
        "res_um": res_um,
        "valid": valid,
        "mask": mask_t,
        "mask_w": mask_w,
        "heat": heat_t,
        "off_t": off_t,
        "off_mask": off_mask,
        "lowq_mask": lowq_mask,
        "hw_t": hw_t,
        "hw_mask": hw_mask,
        "roi_mask": roi_mask,
        "roi_valid": roi_valid,
        "meta": meta,
    }
