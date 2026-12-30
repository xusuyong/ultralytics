# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Predictor and Result objects for 2.5D SignalSeq models."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from ultralytics.cfg import get_cfg, get_save_dir
from ultralytics.nn.tasks import SignalSeqModel, load_checkpoint
from ultralytics.utils import DEFAULT_CFG, LOGGER, colorstr
from ultralytics.utils.torch_utils import select_device, smart_inference_mode

from .dataset import DEFAULT_IMGSZ, RAW_SHAPE_RE, load_raw_volume, parse_resolution_um, prepare_stack
from .postproc import decode_layers, decode_phys_layers


class SignalSeqResult:
    """Prediction result for a single 3D CT `.raw` volume (Ultralytics Results-like API)."""

    def __init__(
        self,
        path: str,
        vol: np.ndarray,
        mask_probs: np.ndarray,
        heat_probs: np.ndarray,
        layers: list[dict],
        thr_mask: float = 0.5,
        names: dict[int, str] | None = None,
    ) -> None:
        """Initialize SignalSeqResult."""
        self.path = str(path)
        self.name = Path(path).stem
        self.vol = vol  # (D, H, W) uint8
        self.orig_shape = vol.shape
        self.depth = int(vol.shape[0])
        self.mask_probs = mask_probs
        self.heat_probs = heat_probs
        self.layers = layers
        self.thr_mask = float(thr_mask)
        self.names = names or {0: "xianluquan"}
        self.found = len(layers) > 0
        self.save_dir: Path | None = None

    def __len__(self) -> int:
        """Return number of detected signal layers."""
        return len(self.layers)

    def to_dict(self, save_conf: bool = True) -> dict[str, Any]:
        """Serialize detected layers to a dictionary."""
        out_layers = []
        for lyr in self.layers:
            item: dict[str, Any] = {
                "center": round(float(lyr["center"]), 3),
                "z_first": int(lyr["first"]),
                "z_last": int(lyr["last"]),
            }
            if save_conf:
                item["score"] = round(float(lyr["score"]), 4)
                item["mask_at_peak"] = round(float(lyr["mask_at_peak"]), 4)
            out_layers.append(item)
        return {
            "raw": self.path,
            "depth": self.depth,
            "num_layers": len(out_layers),
            "layers": out_layers,
        }

    def plot(self) -> np.ndarray:
        """Render a 3-panel visualization: [XZ cross-section] | [Z probability curves] | [Center XY slice]."""
        d, h, w = self.vol.shape
        panel_h = max(d, 256)
        scale_z = panel_h / float(max(1, d))

        def z2y(z_val: float) -> int:
            return int(np.clip(round(z_val * scale_z), 0, panel_h - 1))

        # 1. XZ central cross-section
        xz_gray = self.vol[:, h // 2, :]
        xz_w = max(w, 160)
        xz_bgr = cv2.cvtColor(cv2.resize(xz_gray, (xz_w, panel_h), interpolation=cv2.INTER_LINEAR), cv2.COLOR_GRAY2BGR)
        for idx, lyr in enumerate(self.layers):
            cv2.line(xz_bgr, (0, z2y(lyr["first"])), (xz_w - 1, z2y(lyr["first"])), (0, 255, 0), 1)
            cv2.line(xz_bgr, (0, z2y(lyr["last"])), (xz_w - 1, z2y(lyr["last"])), (0, 255, 0), 1)
            yc = z2y(lyr["center"])
            cv2.line(xz_bgr, (0, yc), (xz_w - 1, yc), (0, 0, 255), 2)
            cv2.putText(
                xz_bgr,
                f"L{idx} {lyr['center']:.1f}",
                (4, max(12, yc - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # 2. Z probability curves (green=mask_prob, orange-red=heat_prob)
        curve_w = 140
        curve = np.full((panel_h, curve_w, 3), 24, dtype=np.uint8)
        thr_x = int(self.thr_mask * (curve_w - 20)) + 10
        cv2.line(curve, (thr_x, 0), (thr_x, panel_h - 1), (70, 70, 70), 1)
        pts_m, pts_h = [], []
        for z in range(d):
            yy = z2y(z)
            xm = int(self.mask_probs[z] * (curve_w - 20)) + 10
            xh = int(self.heat_probs[z] * (curve_w - 20)) + 10
            pts_m.append([xm, yy])
            pts_h.append([xh, yy])
        if len(pts_m) >= 2:
            cv2.polylines(curve, [np.array(pts_m, np.int32)], False, (0, 220, 0), 1, cv2.LINE_AA)
            cv2.polylines(curve, [np.array(pts_h, np.int32)], False, (0, 80, 255), 1, cv2.LINE_AA)
        for lyr in self.layers:
            yc = z2y(lyr["center"])
            cv2.line(curve, (0, yc), (curve_w - 1, yc), (0, 0, 255), 1)

        # 3. Center XY slice of highest-scoring layer
        if self.found:
            best_layer = max(self.layers, key=lambda lyr: lyr["score"])
            z_idx = int(np.clip(round(best_layer["center"]), 0, d - 1))
        else:
            z_idx = d // 2
        xy_bgr = cv2.cvtColor(
            cv2.resize(self.vol[z_idx], (panel_h, panel_h), interpolation=cv2.INTER_LINEAR), cv2.COLOR_GRAY2BGR
        )

        body = np.hstack([xz_bgr, curve, xy_bgr])
        header_h = 34
        canvas = np.zeros((panel_h + header_h, body.shape[1], 3), dtype=np.uint8)
        canvas[header_h:, :] = body
        summary = (
            ", ".join(f"{lyr['center']:.1f}[{lyr['first']}-{lyr['last']}]" for lyr in self.layers)
            if self.found
            else "NONE"
        )
        title = f"{self.name} | layers({len(self.layers)}): {summary}"
        cv2.putText(canvas, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1, cv2.LINE_AA)
        return canvas

    def save(self, filename: str | Path) -> str:
        """Save the 3-panel visualization image."""
        path = str(filename)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        cv2.imwrite(path, self.plot())
        return path

    def save_raw(self, filename: str | Path) -> str:
        """Save a 24-bit RGB annotated `.raw` volume (WxHxD, RGB interleaved for ImageJ)."""
        path = str(filename)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        d, h, w = self.vol.shape

        center_map = {}
        range_map = {}
        for idx, lyr in enumerate(self.layers):
            cz = int(np.clip(round(lyr["center"]), 0, d - 1))
            center_map[cz] = idx
            for z in range(max(0, lyr["first"]), min(d, lyr["last"] + 1)):
                range_map[z] = idx

        rgb_vol = np.empty((d, h, w, 3), dtype=np.uint8)
        for z in range(d):
            frame = cv2.cvtColor(self.vol[z], cv2.COLOR_GRAY2RGB)
            m_val, h_val = self.mask_probs[z], self.heat_probs[z]
            if z in center_map:
                cv2.rectangle(frame, (1, 1), (w - 2, h - 2), (255, 40, 40), 2)
                tag = f"z={z} m={m_val:.2f} h={h_val:.2f} CENTER(L{center_map[z]})"
                color = (255, 60, 60)
            elif z in range_map:
                cv2.rectangle(frame, (1, 1), (w - 2, h - 2), (0, 255, 0), 2)
                tag = f"z={z} m={m_val:.2f} h={h_val:.2f} HIT(L{range_map[z]})"
                color = (0, 255, 0)
            else:
                tag = f"z={z} m={m_val:.2f} h={h_val:.2f}"
                color = (180, 180, 180)
            cv2.putText(frame, tag, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA)
            rgb_vol[z] = frame
        rgb_vol.tofile(path)
        return path

    def save_txt(self, txt_file: str | Path, save_conf: bool = True) -> str:
        """Save predicted layers in YOLO-style `.txt` format: `0 <z_first> <z_last> [center score mask_at_peak]`."""
        path = str(txt_file)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for lyr in self.layers:
                line = f"0 {lyr['first']} {lyr['last']}"
                if save_conf:
                    line += f" {lyr['center']:.4f} {lyr['score']:.4f} {lyr['mask_at_peak']:.4f}"
                f.write(line + "\n")
        return path


def _collect_raw_sources(source: str | Path | np.ndarray | Sequence) -> list[tuple[str, np.ndarray | None]]:
    """Resolve input source into a list of `(path_label, optional_in_memory_volume)` pairs."""
    if isinstance(source, np.ndarray):
        if source.ndim != 3:
            raise ValueError(f"Expected 3D numpy volume (D, H, W), got shape {source.shape}")
        return [("volume_0.raw", source)]
    if isinstance(source, (list, tuple)):
        out: list[tuple[str, np.ndarray | None]] = []
        for idx, s in enumerate(source):
            if isinstance(s, np.ndarray):
                out.append((f"volume_{idx}.raw", s))
            else:
                out.extend(_collect_raw_sources(s))
        return out

    p = Path(str(source))
    if not p.exists():
        raise FileNotFoundError(f"Source path does not exist: {source}")
    if p.is_file():
        if p.suffix.lower() != ".raw":
            raise ValueError(f"Unsupported file type for SignalSeqPredictor: {p} (expected .raw or directory)")
        return [(str(p), None)]

    out = []
    for fp in sorted(p.rglob("*.raw")):
        if "_result" in fp.name or not RAW_SHAPE_RE.search(fp.name):
            continue
        out.append((str(fp), None))
    return out


class SignalSeqPredictor:
    """Predictor for 2.5D SignalSeq `.pt` and `.onnx` models."""

    _EXTRA_KEYS = ("thr_peak", "nms_win", "center_win", "save_raw")

    def __init__(
        self,
        cfg=DEFAULT_CFG,
        overrides: dict[str, Any] | None = None,
        _callbacks: dict | None = None,
    ) -> None:
        """Initialize SignalSeqPredictor."""
        overrides = dict(overrides or {})
        self.seq_opts = {k: overrides.pop(k) for k in self._EXTRA_KEYS if k in overrides}
        overrides.setdefault("mode", "predict")
        overrides.setdefault("task", "detect")
        overrides.setdefault("conf", 0.5)
        self.args = get_cfg(cfg, overrides)
        self.save_dir = get_save_dir(self.args)
        self.model: Any = None
        self.ort_session: Any = None
        self.device: torch.device | None = None
        self.imgsz: int = int(self.args.imgsz if isinstance(self.args.imgsz, int) else self.args.imgsz[0])
        self.callbacks = _callbacks or {}

    def setup_model(self, model: str | Path | torch.nn.Module, verbose: bool = True) -> None:
        """Load PyTorch SignalSeqModel or ONNXRuntime session."""
        if isinstance(model, (str, Path)) and str(model).lower().endswith(".onnx"):
            import onnxruntime as ort

            self.device = select_device(self.args.device, verbose=verbose)
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if self.device.type == "cuda"
                else ["CPUExecutionProvider"]
            )
            self.ort_session = ort.InferenceSession(str(model), providers=providers)
            inp_shape = self.ort_session.get_inputs()[0].shape
            if len(inp_shape) == 4 and isinstance(inp_shape[2], int):
                self.imgsz = int(inp_shape[2])
            self.model = None
            return

        self.ort_session = None
        self.device = select_device(self.args.device, verbose=verbose)
        if isinstance(model, (str, Path)):
            loaded, ckpt = load_checkpoint(model)
            train_imgsz = (ckpt.get("train_args") or {}).get("imgsz")
            if train_imgsz is not None:
                self.imgsz = int(train_imgsz if isinstance(train_imgsz, int) else train_imgsz[0])
            model = loaded
        if hasattr(model, "args") and isinstance(model.args, dict) and model.args.get("imgsz"):
            m_imgsz = model.args["imgsz"]
            self.imgsz = int(m_imgsz if isinstance(m_imgsz, int) else m_imgsz[0])
        self.model = model.to(self.device).float().eval()

    @smart_inference_mode()
    def stream_inference(
        self,
        source=None,
        model=None,
        cfg=None,
        seq_opts: dict[str, Any] | None = None,
    ) -> Iterator[SignalSeqResult]:
        """Run inference over `.raw` volumes and yield SignalSeqResult objects."""
        args = cfg or self.args
        opts = {**self.seq_opts, **(seq_opts or {})}
        if self.model is None and self.ort_session is None:
            self.setup_model(model or args.model, verbose=args.verbose)

        imgsz = int(args.imgsz if isinstance(args.imgsz, int) else args.imgsz[0]) if args.imgsz else self.imgsz
        if self.ort_session is not None:
            inp_shape = self.ort_session.get_inputs()[0].shape
            if len(inp_shape) == 4 and isinstance(inp_shape[2], int):
                imgsz = int(inp_shape[2])

        conf = float(args.conf if args.conf is not None else 0.5)
        thr_peak = float(opts.get("thr_peak", 0.3))
        nms_win = int(opts.get("nms_win", 2))
        center_win = int(opts.get("center_win", 2))
        do_save = bool(args.save)
        do_save_raw = bool(opts.get("save_raw", do_save))
        do_save_txt = bool(args.save_txt)
        save_conf = bool(args.save_conf)

        save_dir = get_save_dir(args)
        self.save_dir = save_dir
        if do_save or do_save_raw or do_save_txt:
            save_dir.mkdir(parents=True, exist_ok=True)
            if do_save_txt:
                (save_dir / "labels").mkdir(parents=True, exist_ok=True)
            if do_save_raw:
                (save_dir / "raw").mkdir(parents=True, exist_ok=True)

        items = _collect_raw_sources(source if source is not None else args.source)
        if not items:
            LOGGER.warning(f"No valid .raw volumes found for source={source}")
            return

        summary_records = []
        for idx, (raw_path, mem_vol) in enumerate(items, 1):
            vol = mem_vol if mem_vol is not None else load_raw_volume(raw_path)
            x_np = prepare_stack(vol, size=imgsz)[None]  # (1, Z, imgsz, imgsz)
            res_um_val = parse_resolution_um(raw_path, default=6.0)

            if self.ort_session is not None:
                ort_inputs = {inp.name: inp for inp in self.ort_session.get_inputs()}
                feed = {self.ort_session.get_inputs()[0].name: x_np.astype(np.float32)}
                if "res_um" in ort_inputs:
                    feed["res_um"] = np.array([[res_um_val]], dtype=np.float32)
                logits_np = self.ort_session.run(None, feed)[0][0]  # (2 or 4, Z)
                mask_p = 1.0 / (1.0 + np.exp(-np.clip(logits_np[0], -50.0, 50.0)))
                heat_p = 1.0 / (1.0 + np.exp(-np.clip(logits_np[1], -50.0, 50.0)))
                off_raw = logits_np[2] if logits_np.shape[0] >= 4 else None
                hw_raw = logits_np[3] if logits_np.shape[0] >= 4 else None
            else:
                x_t = torch.from_numpy(x_np).to(self.device)
                res_t = torch.tensor([[res_um_val]], device=self.device, dtype=torch.float32)
                use_amp = self.device is not None and self.device.type == "cuda"
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = self.model(x_t, res_um=res_t)[0]  # (2 or 4, Z)
                mask_p = torch.sigmoid(logits[0].float()).cpu().numpy()
                heat_p = torch.sigmoid(logits[1].float()).cpu().numpy()
                off_raw = logits[2].float().cpu().numpy() if logits.shape[0] >= 4 else None
                hw_raw = logits[3].float().cpu().numpy() if logits.shape[0] >= 4 else None

            if off_raw is not None:
                layers = decode_phys_layers(
                    mask_p, heat_p, off_raw, hw_raw, thr_mask=conf, thr_peak=thr_peak, res_um=res_um_val
                )
            else:
                layers = decode_layers(mask_p, heat_p, thr_mask=conf, thr_peak=thr_peak, nms=nms_win, win=center_win)
            res = SignalSeqResult(raw_path, vol, mask_p, heat_p, layers, thr_mask=conf)
            res.save_dir = save_dir
            summary_records.append(res.to_dict(save_conf=save_conf))

            if do_save:
                res.save(save_dir / f"{res.name}.jpg")
            if do_save_raw:
                res.save_raw(save_dir / "raw" / f"{res.name}_result_rgb.raw")
            if do_save_txt:
                res.save_txt(save_dir / "labels" / f"{res.name}.txt", save_conf=save_conf)

            if args.verbose:
                desc = (
                    ", ".join(f"{l['center']:.2f}[{l['first']},{l['last']}](s={l['score']:.2f})" for l in layers)
                    or "NONE"
                )
                LOGGER.info(f"[{idx}/{len(items)}] {res.name} (D={res.depth}): {len(layers)} layers -> {desc}")

            yield res

        if do_save_txt:
            with open(save_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
                for rec in summary_records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if args.verbose and (do_save or do_save_raw or do_save_txt):
            LOGGER.info(f"Results saved to {colorstr('bold', save_dir)}")

    def __call__(self, source=None, model=None, stream: bool = False, cfg=None, seq_opts=None):
        """Run prediction and return list of SignalSeqResult (or generator if stream=True)."""
        gen = self.stream_inference(source=source, model=model, cfg=cfg, seq_opts=seq_opts)
        return gen if stream else list(gen)

    def predict_cli(self, source=None, model=None, cfg=None) -> None:
        """Consume streaming predictions for CLI execution."""
        for _ in self.stream_inference(source=source, model=model, cfg=cfg):
            pass
