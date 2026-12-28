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


# ==================== SignalSeqPhysNet (Physics-Informed Dual-Stream) Dataset ====================

RES_UM_RE = re.compile(r"-(\d+(?:\.\d+)?)um\b", re.IGNORECASE)


def parse_resolution_um(path: str | Path, default: float = 6.0) -> float:
    """Parse slice spacing in micrometers from volume filename (e.g. `...-6um.raw` -> 6.0)."""
    m = RES_UM_RE.search(Path(path).name)
    return float(m.group(1)) if m else float(default)


def _import_bd_phys():
    """Import C++ pybind11 module `bd_phys` (single source of truth for PhysicsProfile & EstimateViaAxis3D)."""
    import os
    import sys

    try:
        import bd_phys

        return bd_phys
    except ImportError:
        candidates = [
            os.environ.get("BD_PHYS_DIR", ""),
            "/home/xsy/cppcode/BackDrill/backdrill-ct/build/python",
        ]
        for c in candidates:
            if c and Path(c).is_dir() and c not in sys.path:
                sys.path.insert(0, c)
        import bd_phys

        return bd_phys


def _load_phys_sidecar(raw_path: Path, phys_dir: Path | None, split_name: str) -> dict | None:
    """Load optional P0 `*.phys.json` sidecar for heteroscedastic physics supervision."""
    candidates = []
    if phys_dir is not None:
        candidates.append(phys_dir / split_name / f"{raw_path.stem}.phys.json")
        candidates.append(phys_dir / f"{raw_path.stem}.phys.json")
    candidates.append(raw2label_path(raw_path).with_suffix(".phys.json"))
    candidates.append(raw_path.with_suffix(".phys.json"))
    for p in candidates:
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None
    return None


def _estimate_via_radius_fallback(raw_path: Path, w: int, h: int, rois: list[LayerRoi], phys_doc: dict | None) -> float:
    """Resolve via radius prior (px) from P0 phys sidecar, xanylabeling .json baiquan, or ROI box."""
    if phys_doc and phys_doc.get("layers"):
        vr = [float(l.get("via_radius_px", 0.0)) for l in phys_doc["layers"] if float(l.get("via_radius_px", 0.0)) > 2.0]
        if vr:
            return float(np.median(vr))
    json_path = raw_path.with_suffix(".json")
    if json_path.is_file():
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            bq = []
            for sh in data.get("shapes", []):
                if str(sh.get("label", "")).lower() == "baiquan" and len(sh.get("points", [])) >= 2:
                    xs = [float(p[0]) for p in sh["points"]]
                    ys = [float(p[1]) for p in sh["points"]]
                    bq.append(0.5 * max(max(xs) - min(xs), max(ys) - min(ys)))
            if bq:
                return float(np.median(bq))
        except Exception:
            pass
    for r in rois:
        if r is not None:
            bf = r[0]
            sig_r = 0.5 * max((bf[2] - bf[0]) * w, (bf[3] - bf[1]) * h)
            if sig_r > 4.0:
                return 0.55 * sig_r
    return 0.14 * min(w, h)


def _transform_centers_xy(
    cx_z: np.ndarray, cy_z: np.ndarray, rot_k: int, hflip: bool, h: int, w: int
) -> tuple[np.ndarray, np.ndarray]:
    """Apply exact same rot90 (counter-clockwise k times) + hflip to per-slice (cx, cy) coordinates."""
    cx = cx_z.astype(np.float64, copy=True)
    cy = cy_z.astype(np.float64, copy=True)
    k = rot_k % 4
    # np.rot90(vol, k, axes=(1, 2)) rotates (y, x) CCW:
    #   k=1: new_y = (W-1) - x, new_x = y
    #   k=2: new_y = (H-1) - y, new_x = (W-1) - x
    #   k=3: new_y = x,         new_x = (H-1) - y
    cur_h, cur_w = float(h), float(w)
    if k == 1:
        cx, cy = cy, (cur_w - 1.0) - cx
        cur_h, cur_w = cur_w, cur_h
    elif k == 2:
        cx, cy = (cur_w - 1.0) - cx, (cur_h - 1.0) - cy
    elif k == 3:
        cx, cy = (cur_h - 1.0) - cy, cx
        cur_h, cur_w = cur_w, cur_h
    if hflip:
        cx = (cur_w - 1.0) - cx
    return cx, cy


class SignalSeqPhysDataset(SignalSeqDataset):
    """Physics-Informed Dual-Stream Dataset using C++ `bd_phys` (single source of truth)."""

    def __init__(
        self,
        img_path: str | Path,
        train: bool = True,
        max_len: int = 512,
        zflip_p: float = 0.5,
        imgsz: int = DEFAULT_IMGSZ,
        phys_label_dir: str | Path | None = None,
        r_bins: int = 24,
        n_theta: int = 36,
        r_min_frac: float = 0.5,
        r_max_frac: float = 3.0,
    ):
        """Initialize SignalSeqPhysDataset and precompute C++ 3D via axes per volume."""
        super().__init__(img_path=img_path, train=train, max_len=max_len, zflip_p=zflip_p, imgsz=imgsz)
        self.phys_label_dir = Path(phys_label_dir) if phys_label_dir else None
        self.r_bins = int(r_bins)
        self.n_theta = int(n_theta)
        self.r_min_frac = float(r_min_frac)
        self.r_max_frac = float(r_max_frac)
        self.split_name = self.img_path.name
        self._init_phys_metadata()

    def _init_phys_metadata(self) -> None:
        """Attach resolution_um, via_radius_px, P0 physics labels, and C++ EstimateViaAxis3D per-Z centers."""
        bd_phys = _import_bd_phys()
        for it in self.items:
            rp = Path(it["raw"])
            w, h, d = parse_raw_shape(rp)
            res_um = parse_resolution_um(rp, default=6.0)
            phys_doc = _load_phys_sidecar(rp, self.phys_label_dir, self.split_name)
            via_r = _estimate_via_radius_fallback(rp, w, h, it.get("rois", []), phys_doc)

            # Parse per-layer P0 physics targets aligned with it["layers"]
            phys_targets = []
            doc_layers = phys_doc.get("layers", []) if phys_doc else []
            for li, (zf, zl) in enumerate(it["layers"]):
                if li < len(doc_layers):
                    st = doc_layers[li].get("strict", {})
                    phys_targets.append(
                        {
                            "applied": bool(st.get("applied", False)),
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

            # Precompute C++ 3D via axis once per volume (~3.8 ms/vol)
            vol = load_raw_volume(rp)
            ax = bd_phys.estimate_via_axis_3d(vol, cx_init=0.5 * w, cy_init=0.5 * h, pad_r=via_r, resolution_um=res_um)
            it["res_um"] = res_um
            it["via_r"] = via_r
            it["phys_targets"] = phys_targets
            it["cx_per_z"] = np.asarray(ax["cx_per_z"], dtype=np.float64)
            it["cy_per_z"] = np.asarray(ax["cy_per_z"], dtype=np.float64)

    def __getitem__(self, i: int) -> dict:
        """Load volume, apply synchronized XY/Z augmentation, extract full-res C++ PhysicsProfile & 128x128 stack."""
        bd_phys = _import_bd_phys()
        it = self.items[i]
        vol = load_raw_volume(it["raw"])  # (D, H, W) uint8
        d, h, w = vol.shape
        layers = list(it["layers"])
        rois = list(it.get("rois", [None] * len(layers)))
        phys_targets = [dict(pt) for pt in it["phys_targets"]]
        cx_z = it["cx_per_z"].copy()
        cy_z = it["cy_per_z"].copy()
        via_r = float(it["via_r"])
        res_um = float(it["res_um"])

        if self.train:
            k = random.randint(0, 3)
            hflip = random.random() < 0.5
            # Perturb hole center ±2 px to simulate real alignment jitter (full-res space)
            dx_jit = random.uniform(-2.0, 2.0)
            dy_jit = random.uniform(-2.0, 2.0)

            vol_aug = np.rot90(vol, k, axes=(1, 2)) if k > 0 else vol
            if hflip:
                vol_aug = vol_aug[:, :, ::-1]
            vol_aug = np.ascontiguousarray(vol_aug, dtype=np.uint8)
            cx_z, cy_z = _transform_centers_xy(cx_z, cy_z, k, hflip, h, w)
            cx_z = cx_z + dx_jit
            cy_z = cy_z + dy_jit

            # Extract full-resolution radial physics profile AFTER augmentation via C++ bd_phys
            phys = bd_phys.extract_physics_profile(
                vol_aug,
                via_radius_px=via_r,
                cx_per_z=cx_z,
                cy_per_z=cy_z,
                r_bins=self.r_bins,
                n_theta=self.n_theta,
                r_min_frac=self.r_min_frac,
                r_max_frac=self.r_max_frac,
                normalize=True,
            )  # (3*R, D) float32

            # Stream-S: downsample to imgsz and apply consistent small pixel shift
            x = prepare_stack(vol_aug, size=self.imgsz, lo=it.get("lo"), hi=it.get("hi"))
            sx = int(round(dx_jit * self.imgsz / max(1, w)))
            sy = int(round(dy_jit * self.imgsz / max(1, h)))
            if sx != 0 or sy != 0:
                sh = np.zeros_like(x)
                _, hs, ws = x.shape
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
                    _transform_norm_box(r[0], k, hflip, sy, sx, self.imgsz, self.imgsz),
                    _transform_norm_box(r[1], k, hflip, sy, sx, self.imgsz, self.imgsz),
                )
                for r in rois
            ]

            if random.random() < self.zflip_p:
                x = np.ascontiguousarray(x[::-1])
                phys = np.ascontiguousarray(phys[:, ::-1])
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
                phys = np.ascontiguousarray(phys[:, w0 : w0 + self.max_len])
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
        else:
            phys = bd_phys.extract_physics_profile(
                vol,
                via_radius_px=via_r,
                cx_per_z=cx_z,
                cy_per_z=cy_z,
                r_bins=self.r_bins,
                n_theta=self.n_theta,
                r_min_frac=self.r_min_frac,
                r_max_frac=self.r_max_frac,
                normalize=True,
            )
            x = prepare_stack(vol, size=self.imgsz, lo=it.get("lo"), hi=it.get("hi"))

        return {
            "x": torch.from_numpy(x),
            "phys": torch.from_numpy(phys),
            "res_um": res_um,
            "layers": layers,
            "rois": rois,
            "phys_targets": phys_targets,
            "d": d,
            "raw": it["raw"],
        }


def seq_phys_collate_fn(batch: list[dict]) -> dict:
    """Collate variable-depth dual-stream samples with heteroscedastic physics supervision targets."""
    b = len(batch)
    lmax = max(s["x"].shape[0] for s in batch)
    _, h, w = batch[0]["x"].shape
    c_phys = batch[0]["phys"].shape[0]
    hf, wf = max(1, h // 8), max(1, w // 8)

    img = torch.zeros(b, lmax, h, w)
    phys = torch.zeros(b, c_phys, lmax)
    res_um = torch.zeros(b, 1)
    valid = torch.zeros(b, lmax)
    mask_t = torch.zeros(b, lmax)
    mask_w = torch.ones(b, lmax)
    heat_t = torch.zeros(b, lmax)
    off_t = torch.zeros(b, lmax)
    off_mask = torch.zeros(b, lmax)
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
        phys[k, :, :n] = s["phys"]
        res_um[k, 0] = r_um
        valid[k, :n] = 1.0

        layers = s["layers"]
        rois = s.get("rois") or [None] * len(layers)
        pts = s.get("phys_targets") or [None] * len(layers)
        has_roi = (len(layers) == 0) or all(r is not None for r in rois)
        if has_roi:
            roi_valid[k, :n] = 1.0

        # Physical-unit Gaussian widths: high-q = 4.8 um (0.8 slice @ 6um), low-q = 13.2 um (2.2 slice @ 6um)
        sigma_hi = max(0.8, 4.8 / max(0.5, r_um))
        sigma_lo = max(2.2, 13.2 / max(0.5, r_um))
        ign_pad = max(2, int(round(12.0 / max(0.5, r_um))))

        phys_centers = []
        for (a, bb), r, pt in zip(layers, rois, pts):
            mask_t[k, a : bb + 1] = 1.0
            high_q = bool(pt and pt.get("applied", False))
            if high_q:
                c = float(pt["z_refined"])
                sig = sigma_hi
                phys_centers.append(c)
                c_int = int(round(c))
                for z in range(max(0, c_int - 1), min(n, c_int + 2)):
                    off_t[k, z] = float(np.clip(c - z, -1.5, 1.5))
                    off_mask[k, z] = 1.0
                hw_val = max(1.0, 0.5 * float(pt["phys_last"] - pt["phys_first"]))
                for z in range(max(0, c_int - 2), min(n, c_int + 3)):
                    hw_t[k, z] = hw_val
                    hw_mask[k, z] = 1.0
            else:
                c = 0.5 * (a + bb)
                sig = sigma_lo
                phys_centers.append(None)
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
        "phys": phys,
        "res_um": res_um,
        "valid": valid,
        "mask": mask_t,
        "mask_w": mask_w,
        "heat": heat_t,
        "off_t": off_t,
        "off_mask": off_mask,
        "hw_t": hw_t,
        "hw_mask": hw_mask,
        "roi_mask": roi_mask,
        "roi_valid": roi_valid,
        "meta": meta,
    }
