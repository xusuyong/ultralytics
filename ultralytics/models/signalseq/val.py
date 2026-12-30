# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Validator for 2.5D SignalSeq models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ultralytics.engine.validator import BaseValidator
from ultralytics.utils import LOGGER, YAML
from ultralytics.utils.checks import check_yaml

from .dataset import SignalSeqDataset, SignalSeqPhysDataset, seq_collate_fn, seq_phys_collate_fn
from .postproc import decode_layers, decode_phys_layers, match_layers


class SignalSeqMetrics:
    """Metrics container aligned with Ultralytics BaseValidator interface."""

    def __init__(self) -> None:
        """Initialize SignalSeq metrics dictionary."""
        self.results: dict[str, float] = {
            "metrics/precision": 0.0,
            "metrics/recall": 0.0,
            "metrics/within1": 0.0,
            "metrics/all_layers_ok": 0.0,
            "metrics/score": 0.0,
            "metrics/roi_iou": 0.0,
        }
        self.speed: dict[str, float] = {}
        self.save_dir: Path | None = None

    @property
    def keys(self) -> list[str]:
        """Return metric keys."""
        return list(self.results.keys())

    @property
    def results_dict(self) -> dict[str, float]:
        """Return metric dict including fitness."""
        return {**self.results, "fitness": self.fitness}

    @property
    def fitness(self) -> float:
        """Return primary fitness score (W1-F1 for v1; physical-um MAE-weighted score for PhysNet)."""
        score = float(self.results.get("metrics/score", 0.0))
        mae_um = self.results.get("metrics/mae_phys_um")
        mae_p = self.results.get("metrics/mae_phys")
        if mae_um is not None and np.isfinite(mae_um):
            p = float(self.results.get("metrics/precision", 0.0))
            r = float(self.results.get("metrics/recall", 0.0))
            f1_det = (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0
            return 0.6 * score + 0.4 * f1_det * float(np.exp(-float(mae_um) / 9.0))
        if mae_p is not None and np.isfinite(mae_p):
            p = float(self.results.get("metrics/precision", 0.0))
            r = float(self.results.get("metrics/recall", 0.0))
            f1_det = (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0
            return 0.6 * score + 0.4 * f1_det * float(np.exp(-float(mae_p) / 1.5))
        return score


def resolve_signalseq_data(data_src: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Resolve a standard Ultralytics data YAML (or dataset root dir) into a normalized dataset dict."""
    if isinstance(data_src, dict):
        d = dict(data_src)
        base = Path(d["path"]).resolve() if d.get("path") else None
    else:
        p = Path(str(data_src))
        if p.is_dir():
            yaml_candidates = list(p.glob("*.yaml")) + list(p.glob("*.yml"))
            if yaml_candidates:
                p = yaml_candidates[0]
            else:
                base = p.resolve()
                d = {
                    "path": str(base),
                    "train": str(base / "images" / "train"),
                    "val": str(base / "images" / "val"),
                    **({"test": str(base / "images" / "test")} if (base / "images" / "test").exists() else {}),
                    "nc": 2,
                    "names": {0: "mask", 1: "center"},
                }
                return d
        yaml_path = Path(check_yaml(str(p))).resolve()
        d = YAML.load(yaml_path)
        raw_path = d.get("path")
        base = Path(raw_path) if raw_path else yaml_path.parent
        if not base.is_absolute():
            base = (yaml_path.parent / base).resolve()

    out = dict(d)
    for split in ("train", "val", "test"):
        val = d.get(split)
        if val is None:
            continue
        sp = Path(str(val))
        if not sp.is_absolute() and base is not None:
            sp = (base / sp).resolve()
        out[split] = str(sp)
    out.setdefault("nc", 2)
    out.setdefault("names", {0: "mask", 1: "center"})
    return out


class SignalSeqValidator(BaseValidator):
    """Validator for 2.5D SignalSeq models."""

    def __init__(self, dataloader=None, save_dir=None, args=None, _callbacks: dict | None = None) -> None:
        """Initialize SignalSeqValidator."""
        super().__init__(dataloader, save_dir, args, _callbacks)
        self.args.task = "detect"
        self.metrics = SignalSeqMetrics()
        self._errs: list[float] = []
        self._n_gt = 0
        self._n_pred = 0
        self._n_tp1 = 0
        self._vol_ok = 0
        self._n_vol = 0
        self._roi_ious: list[float] = []
        self._model_ref: torch.nn.Module | None = None

    def get_desc(self) -> str:
        """Return formatted header string for progress bar."""
        return ("%22s" + "%11s" * 6) % ("Class", "Precision", "Recall", "Within1", "AllOk", "Score", "RoiIoU")

    def init_metrics(self, model: torch.nn.Module) -> None:
        """Reset per-epoch accumulators."""
        self.names = getattr(model, "names", {0: "mask", 1: "center"})
        self.nc = len(self.names)
        self._model_ref = model
        self._errs = []
        self._n_gt = 0
        self._n_pred = 0
        self._n_tp1 = 0
        self._vol_ok = 0
        self._n_vol = 0
        self._roi_ious = []
        self.metrics.results = {k: 0.0 for k in self.metrics.results}

    def preprocess(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Move validation batch tensors to target device."""
        nb = self.device.type not in {"cpu", "mps"}
        out = dict(batch)
        out["img"] = batch["img"].to(self.device, non_blocking=nb).float()
        for k in ("valid", "mask", "heat", "roi_mask", "roi_valid"):
            if k in batch:
                out[k] = batch[k].to(self.device, non_blocking=nb).float()
        return out

    def postprocess(self, preds: torch.Tensor) -> torch.Tensor:
        """Pass raw `(B, 2, Z)` logits directly to update_metrics."""
        return preds

    def update_metrics(self, preds: torch.Tensor, batch: dict[str, Any]) -> None:
        """Decode predicted signal layers and accumulate matching metrics."""
        bsz = preds.shape[0]
        metas = batch["meta"]
        valids = batch["valid"]
        conf = self.args.conf if self.args.conf is not None and self.args.conf > 0.01 else 0.5
        for k in range(bsz):
            n = int(valids[k].sum().item())
            lg = preds[k, :, :n].float()
            m_prob = torch.sigmoid(lg[0]).cpu().numpy()
            h_prob = torch.sigmoid(lg[1]).cpu().numpy()
            pred = decode_layers(m_prob, h_prob, thr_mask=conf)
            gt_c = [0.5 * (a + b) for a, b in metas[k]["layers"]]
            pairs = match_layers([p["center"] for p in pred], gt_c, tol=5.0)
            e = [pe for _, _, pe in pairs]
            self._errs.extend(e)
            tp1 = sum(abs(v) <= 1.0 for v in e)
            self._n_gt += len(gt_c)
            self._n_pred += len(pred)
            self._n_tp1 += tp1
            self._vol_ok += int(len(pred) == len(gt_c) and tp1 == len(gt_c))
            self._n_vol += 1

        # Evaluate spatial attention localization IoU on in-layer frames
        head = self._model_ref.model[-1] if (self._model_ref is not None and hasattr(self._model_ref, "model")) else None
        attn_prob = getattr(head, "_last_attn_prob", None)
        if attn_prob is not None and "roi_mask" in batch and "mask" in batch:
            roi_mask = batch["roi_mask"]
            roi_valid = batch.get("roi_valid", valids)
            in_layer = (batch["mask"] > 0.5) & (roi_valid > 0.5) & (valids > 0.5)
            if in_layer.any():
                if attn_prob.shape[-2:] != roi_mask.shape[-2:]:
                    b_sz, z_sz, h_r, w_r = roi_mask.shape
                    roi_mask = F.interpolate(
                        roi_mask.float().reshape(b_sz * z_sz, 1, h_r, w_r),
                        size=attn_prob.shape[-2:],
                        mode="area",
                    ).reshape(b_sz, z_sz, attn_prob.shape[-2], attn_prob.shape[-1])
                pred_bin = attn_prob[in_layer] > 0.5
                gt_bin = roi_mask[in_layer] > 0.5
                inter = (pred_bin & gt_bin).sum((1, 2)).float()
                union = (pred_bin | gt_bin).sum((1, 2)).float().clamp(min=1.0)
                self._roi_ious.extend((inter / union).cpu().tolist())
            if head is not None:
                head._last_attn_prob = None

    def get_stats(self) -> dict[str, float]:
        """Compute summary metrics for the completed validation pass."""
        ae = np.abs(self._errs) if self._errs else np.zeros(1)
        recall = (len(self._errs) / self._n_gt) if self._n_gt else 0.0
        precision = (len(self._errs) / self._n_pred) if self._n_pred else 0.0
        within1 = float((ae <= 1.0).mean()) if self._errs else 0.0
        all_ok = self._vol_ok / max(self._n_vol, 1)
        score = 2.0 * self._n_tp1 / max(self._n_gt + self._n_pred, 1)
        roi_iou = float(np.mean(self._roi_ious)) if self._roi_ious else float("nan")
        self.metrics.results = {
            "metrics/precision": precision,
            "metrics/recall": recall,
            "metrics/within1": within1,
            "metrics/all_layers_ok": all_ok,
            "metrics/score": score,
            "metrics/roi_iou": roi_iou,
        }
        return self.metrics.results_dict

    def finalize_metrics(self) -> None:
        """Record speed and save_dir on metrics."""
        self.metrics.speed = self.speed
        self.metrics.save_dir = self.save_dir

    def print_results(self) -> None:
        """Log formatted validation metrics."""
        r = self.metrics.results
        roi_iou = r["metrics/roi_iou"]
        roi_str = "N/A" if np.isnan(roi_iou) else f"{roi_iou:.3g}"
        LOGGER.info(
            ("%22s" + "%11.3g" * 5 + "%11s")
            % (
                "all",
                r["metrics/precision"],
                r["metrics/recall"],
                r["metrics/within1"],
                r["metrics/all_layers_ok"],
                r["metrics/score"],
                roi_str,
            )
        )

    def build_dataset(self, img_path: str | Path) -> SignalSeqDataset:
        """Build a validation SignalSeqDataset."""
        return SignalSeqDataset(img_path, train=False, imgsz=int(self.args.imgsz))

    def get_dataloader(self, dataset_path: str | Path, batch_size: int) -> DataLoader:
        """Create batch_size=1 validation DataLoader (avoids padding distortion in global Z context)."""
        ds = self.build_dataset(dataset_path)
        return DataLoader(
            ds,
            batch_size=1,
            shuffle=False,
            num_workers=min(getattr(self.args, "workers", 2), 2),
            collate_fn=seq_collate_fn,
        )

    def __call__(self, trainer=None, model=None, **kwargs):
        """Run validation, handling standalone `model.val(data=...)` cleanly for 3D `.raw` datasets."""
        if trainer is not None:
            return super().__call__(trainer=trainer, model=model, **kwargs)

        # Standalone validation: resolve data YAML directly without calling 2D check_det_dataset
        from ultralytics.utils.torch_utils import select_device

        self.training = False
        self.device = select_device(self.args.device, verbose=False)
        self.data = resolve_signalseq_data(self.args.data)
        split_path = self.data.get(self.args.split) or self.data.get("val")
        self.dataloader = self.dataloader or self.get_dataloader(split_path, batch_size=1)

        if isinstance(model, (str, Path)):
            from .model import SignalSeq

            model = SignalSeq(model).model
        model = model.to(self.device).float().eval()

        self.init_metrics(model)
        with torch.no_grad():
            for batch in self.dataloader:
                batch = self.preprocess(batch)
                preds = model(batch["img"])
                preds = self.postprocess(preds)
                self.update_metrics(preds, batch)
        stats = self.get_stats()
        self.finalize_metrics()
        self.print_results()
        return stats

    def plot_val_samples(self, batch, ni) -> None:
        """No-op for 2D image grid plotting."""

    def plot_predictions(self, batch, preds, ni) -> None:
        """No-op for 2D image grid plotting."""


class SignalSeqPhysValidator(SignalSeqValidator):
    """Validator for SignalSeqPhysNet (dual-stream 4-channel output, tracking both Phys and Human metrics)."""

    def __init__(
        self,
        dataloader=None,
        save_dir=None,
        args=None,
        _callbacks: dict | None = None,
        phys_target_domain: str = "input",
    ) -> None:
        """Initialize SignalSeqPhysValidator."""
        super().__init__(dataloader, save_dir, args, _callbacks)
        self.phys_target_domain = str(phys_target_domain or "input")
        self._phys_errs: list[float] = []
        self._phys_errs_um: list[float] = []
        self._human_errs: list[float] = []
        self._n_tp1_eval = 0

    def get_desc(self) -> str:
        """Return formatted header string for progress bar."""
        return ("%22s" + "%11s" * 7) % (
            "Class",
            "Precision",
            "Recall",
            "W1_Phys",
            "MAE_Phys",
            "W1_Hum",
            "Score",
            "RoiIoU",
        )

    def init_metrics(self, model: torch.nn.Module) -> None:
        """Reset per-epoch accumulators."""
        super().init_metrics(model)
        self._phys_errs = []
        self._phys_errs_um = []
        self._human_errs = []
        self._n_tp1_eval = 0
        self.metrics.results.update({"metrics/within1_phys": 0.0, "metrics/mae_phys": 0.0, "metrics/mae_phys_um": 0.0})

    def preprocess(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Move validation tensors to device and bind res_um to head for BaseValidator forward."""
        nb = self.device.type not in {"cpu", "mps"}
        out = dict(batch)
        out["img"] = batch["img"].to(self.device, non_blocking=nb).float()
        for k in ("res_um", "valid", "mask", "mask_w", "heat", "off_t", "off_mask", "lowq_mask", "hw_t", "hw_mask", "roi_mask", "roi_valid"):
            if k in batch:
                out[k] = batch[k].to(self.device, non_blocking=nb).float()
        if self._model_ref is not None and hasattr(self._model_ref, "model"):
            head = self._model_ref.model[-1]
            head._next_res_um = out.get("res_um")
        return out

    def update_metrics(self, preds: torch.Tensor, batch: dict[str, Any]) -> None:
        """Decode 4-channel SignalSeqPhysNet predictions and accumulate both physical and human metrics."""
        bsz = preds.shape[0]
        metas = batch["meta"]
        valids = batch["valid"]
        conf = self.args.conf if self.args.conf is not None and self.args.conf > 0.01 else 0.5
        for k in range(bsz):
            n = int(valids[k].sum().item())
            r_um = float(metas[k].get("res_um", 6.0))
            lg = preds[k, :, :n].float()
            m_prob = torch.sigmoid(lg[0]).cpu().numpy()
            h_prob = torch.sigmoid(lg[1]).cpu().numpy()
            off_raw = lg[2].cpu().numpy() if lg.shape[0] >= 3 else None
            hw_raw = lg[3].cpu().numpy() if lg.shape[0] >= 4 else None

            pred = decode_phys_layers(m_prob, h_prob, off_raw, hw_raw, thr_mask=conf, res_um=r_um)
            gt_h = [0.5 * (a + b) for a, b in metas[k]["layers"]]
            gt_p = metas[k].get("phys_centers") or [None] * len(gt_h)
            # Target center for primary evaluation: physical truth when available, else human midpoint
            gt_eval = [p if p is not None else h for p, h in zip(gt_p, gt_h)]

            pred_cs = [p["center"] for p in pred]
            pairs = match_layers(pred_cs, gt_eval, tol=5.0)
            eval_errs = [pe for _, _, pe in pairs]
            self._errs.extend(eval_errs)

            tp1_eval = 0
            for pi, gi, pe in pairs:
                self._human_errs.append(float(pred_cs[pi] - gt_h[gi]))
                if gt_p[gi] is not None:
                    err_p = float(pred_cs[pi] - gt_p[gi])
                    self._phys_errs.append(err_p)
                    self._phys_errs_um.append(err_p * r_um)
                if abs(pe) <= 1.0:
                    tp1_eval += 1

            self._n_gt += len(gt_eval)
            self._n_pred += len(pred)
            self._n_tp1 += tp1_eval
            self._n_tp1_eval += tp1_eval
            self._vol_ok += int(len(pred) == len(gt_eval) and tp1_eval == len(gt_eval))
            self._n_vol += 1

        # Spatial attention IoU
        head = self._model_ref.model[-1] if (self._model_ref is not None and hasattr(self._model_ref, "model")) else None
        attn_prob = getattr(head, "_last_attn_prob", None)
        if attn_prob is not None and "roi_mask" in batch and "mask" in batch:
            roi_mask = batch["roi_mask"]
            roi_valid = batch.get("roi_valid", valids)
            in_layer = (batch["mask"] > 0.5) & (roi_valid > 0.5) & (valids > 0.5)
            if in_layer.any():
                if attn_prob.shape[-2:] != roi_mask.shape[-2:]:
                    b_sz, z_sz, h_r, w_r = roi_mask.shape
                    roi_mask = F.interpolate(
                        roi_mask.float().reshape(b_sz * z_sz, 1, h_r, w_r),
                        size=attn_prob.shape[-2:],
                        mode="area",
                    ).reshape(b_sz, z_sz, attn_prob.shape[-2], attn_prob.shape[-1])
                pred_bin = attn_prob[in_layer] > 0.5
                gt_bin = roi_mask[in_layer] > 0.5
                inter = (pred_bin & gt_bin).sum((1, 2)).float()
                union = (pred_bin | gt_bin).sum((1, 2)).float().clamp(min=1.0)
                self._roi_ious.extend((inter / union).cpu().tolist())
            if head is not None:
                head._last_attn_prob = None

    def get_stats(self) -> dict[str, float]:
        """Compute summary metrics including both physical-truth MAE/Within1 and human-label Within1."""
        ae_eval = np.abs(self._errs) if self._errs else np.zeros(1)
        ae_phys = np.abs(self._phys_errs) if self._phys_errs else np.zeros(1)
        ae_phys_um = np.abs(self._phys_errs_um) if self._phys_errs_um else np.zeros(1)
        ae_hum = np.abs(self._human_errs) if self._human_errs else np.zeros(1)
        recall = (len(self._errs) / self._n_gt) if self._n_gt else 0.0
        precision = (len(self._errs) / self._n_pred) if self._n_pred else 0.0
        within1_phys = float((ae_phys <= 1.0).mean()) if self._phys_errs else 0.0
        mae_phys = float(ae_phys.mean()) if self._phys_errs else float("nan")
        mae_phys_um = float(ae_phys_um.mean()) if self._phys_errs_um else float("nan")
        within1_hum = float((ae_hum <= 1.0).mean()) if self._human_errs else 0.0
        all_ok = self._vol_ok / max(self._n_vol, 1)
        score = 2.0 * self._n_tp1 / max(self._n_gt + self._n_pred, 1)
        roi_iou = float(np.mean(self._roi_ious)) if self._roi_ious else float("nan")
        self.metrics.results = {
            "metrics/precision": precision,
            "metrics/recall": recall,
            "metrics/within1": float((ae_eval <= 1.0).mean()) if self._errs else 0.0,
            "metrics/within1_phys": within1_phys,
            "metrics/mae_phys": mae_phys,
            "metrics/mae_phys_um": mae_phys_um,
            "metrics/within1_human": within1_hum,
            "metrics/all_layers_ok": all_ok,
            "metrics/score": score,
            "metrics/roi_iou": roi_iou,
        }
        return self.metrics.results_dict

    def print_results(self) -> None:
        """Log formatted dual-stream validation metrics."""
        r = self.metrics.results
        roi_iou = r["metrics/roi_iou"]
        mae_p = r["metrics/mae_phys"]
        roi_str = "N/A" if np.isnan(roi_iou) else f"{roi_iou:.3g}"
        mae_str = "N/A" if np.isnan(mae_p) else f"{mae_p:.3f}"
        LOGGER.info(
            ("%22s" + "%11.3g" * 3 + "%11s" + "%11.3g" * 2 + "%11s")
            % (
                "all",
                r["metrics/precision"],
                r["metrics/recall"],
                r["metrics/within1_phys"],
                mae_str,
                r["metrics/within1_human"],
                r["metrics/score"],
                roi_str,
            )
        )

    def build_dataset(self, img_path: str | Path) -> SignalSeqPhysDataset:
        """Build a validation SignalSeqPhysDataset."""
        return SignalSeqPhysDataset(
            img_path,
            train=False,
            imgsz=int(self.args.imgsz),
            phys_target_domain=self.phys_target_domain,
        )

    def get_dataloader(self, dataset_path: str | Path, batch_size: int) -> DataLoader:
        """Create batch_size=1 dual-stream validation DataLoader."""
        ds = self.build_dataset(dataset_path)
        return DataLoader(
            ds,
            batch_size=1,
            shuffle=False,
            num_workers=min(getattr(self.args, "workers", 2), 2),
            collate_fn=seq_phys_collate_fn,
        )
