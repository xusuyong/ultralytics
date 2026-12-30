# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Trainer for 2.5D SignalSeq models."""

from __future__ import annotations

from typing import Any

import cv2
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ultralytics.engine.trainer import BaseTrainer
from ultralytics.nn.modules import SignalSeqHead, SignalSeqPhysHead
from ultralytics.nn.tasks import SignalSeqModel, load_checkpoint
from ultralytics.utils import DEFAULT_CFG, LOGGER, RANK
from ultralytics.utils.torch_utils import strip_optimizer, unwrap_model

from .dataset import DEFAULT_IMGSZ, DEFAULT_MAX_LEN, SignalSeqDataset, SignalSeqPhysDataset, seq_collate_fn, seq_phys_collate_fn
from .val import SignalSeqPhysValidator, SignalSeqValidator, resolve_signalseq_data


def _worker_init_fn(worker_id: int) -> None:
    """Prevent OpenCV / PyTorch thread oversubscription inside DataLoader worker processes."""
    cv2.setNumThreads(0)
    torch.set_num_threads(1)


class _SeqDataLoader(DataLoader):
    """DataLoader wrapper providing `.reset()` and `.close()` for BaseTrainer._do_train compatibility."""

    def reset(self) -> None:
        """No-op reset hook."""

    def close(self) -> None:
        """Shut down persistent dataloader workers cleanly so none hang at interpreter exit."""
        it = getattr(self, "_iterator", None)
        if it is not None:
            if hasattr(it, "_shutdown_workers"):
                it._shutdown_workers()
            self._iterator = None


class SignalSeqTrainer(BaseTrainer):
    """Trainer for 2.5D SignalSeq models inheriting Ultralytics BaseTrainer."""

    _EXTRA_KEYS = ("max_len", "enc_chunk", "no_zflip", "freeze_enc", "freeze_enc_bn", "phys_label_dir", "phys_mode")

    def __init__(
        self,
        cfg=DEFAULT_CFG,
        overrides: dict[str, Any] | None = None,
        _callbacks: dict | None = None,
    ) -> None:
        """Initialize SignalSeqTrainer."""
        overrides = dict(overrides or {})
        self.seq_opts = {k: overrides.pop(k) for k in self._EXTRA_KEYS if k in overrides}

        overrides.setdefault("task", "detect")
        overrides.setdefault("imgsz", DEFAULT_IMGSZ)
        overrides.setdefault("channels_last", False)
        overrides.setdefault("multi_scale", 0.0)
        overrides.setdefault("warmup_epochs", 1.0)
        overrides.setdefault("lr0", 1e-3)
        overrides.setdefault("model", "yolov8s-signalseq.yaml")

        super().__init__(cfg, overrides, _callbacks)
        # Keep accumulate=1 for small volume batch sizes (e.g. batch=2)
        self.args.nbs = self.args.batch

    def get_dataset(self) -> dict[str, Any]:
        """Parse standard Ultralytics data YAML (`images/train` + `labels/train`, `images/val` + `labels/val`)."""
        return resolve_signalseq_data(self.args.data)

    def set_model_attributes(self) -> None:
        """Attach class names, 2D encoder chunk size, and map `freeze_enc=True` onto native `args.freeze`."""
        m = unwrap_model(self.model)
        self.model.names = self.data.get("names", {0: "mask", 1: "center"})
        if "enc_chunk" in self.seq_opts:
            m.enc_chunk_size = int(self.seq_opts["enc_chunk"])
        if self.seq_opts.get("freeze_enc", False) and self.args.freeze is None:
            n_enc = len(m.model) - 1
            self.args.freeze = n_enc
            LOGGER.info(f"SignalSeqTrainer: freeze_enc=True -> setting args.freeze={n_enc} (freezing model[:{n_enc}]).")

    def _is_phys_mode(self) -> bool:
        """Return True if training SignalSeqPhysNet (dual-stream SignalSeqPhysHead)."""
        if self.seq_opts.get("phys_mode", False):
            return True
        if hasattr(self, "model") and self.model is not None and hasattr(unwrap_model(self.model), "model"):
            return isinstance(unwrap_model(self.model).model[-1], SignalSeqPhysHead)
        m_arg = str(getattr(self.args, "model", "") or "")
        return "signalseq-phys" in m_arg.lower()

    def get_model(
        self,
        cfg: str | dict | None = None,
        weights: torch.nn.Module | str | None = None,
        verbose: bool = True,
    ) -> SignalSeqModel:
        """Build a SignalSeqModel from YAML/dict config and optionally load pretrained weights."""
        freeze_enc_bn = bool(self.seq_opts.get("freeze_enc_bn", True))
        is_phys = self._is_phys_mode() or (isinstance(cfg, dict) and any("SignalSeqPhysHead" in str(h) for h in cfg.get("head", [])))
        default_cfg = "yolov8s-signalseq-phys.yaml" if is_phys else "yolov8s-signalseq.yaml"
        nc = 4 if is_phys else 2
        model = SignalSeqModel(
            cfg=cfg or default_cfg,
            ch=1,
            nc=nc,
            verbose=verbose and RANK in {-1, 0},
            freeze_enc_bn=freeze_enc_bn,
        )
        model.enc_chunk_size = int(self.seq_opts.get("enc_chunk", 512))
        if weights is not None:
            if isinstance(weights, (str,)):
                weights, _ = load_checkpoint(weights)
            model.load(weights, verbose=verbose and RANK in {-1, 0})
        return model

    def _setup_train(self) -> None:
        """Configure training and log effective batch/accumulation settings."""
        super()._setup_train()
        LOGGER.info(f"SignalSeqTrainer: batch={self.batch_size}, accumulate={self.accumulate}, nbs={self.args.nbs}")

    def build_optimizer(
        self,
        model: nn.Module,
        name: str = "auto",
        lr: float = 0.001,
        momentum: float = 0.9,
        decay: float = 1e-5,
        iterations: float = 1e5,
    ):
        """Build optimizer with differential learning rate (0.1x for 2D backbone with frozen BN, 1.0x for TCN head)."""
        m = unwrap_model(model)
        has_bn = any(isinstance(mod, nn.BatchNorm2d) for mod in m.model[:-1].modules())
        enc_mult = 0.1 if (has_bn and getattr(m, "freeze_enc_bn", True)) else 1.0

        enc_params = [p for p in m.model[:-1].parameters() if p.requires_grad]
        head_params = [p for p in m.model[-1].parameters() if p.requires_grad]

        groups = []
        if enc_params:
            groups.append({"params": enc_params, "lr": lr * enc_mult, "weight_decay": decay})
        if head_params:
            groups.append({"params": head_params, "lr": lr, "weight_decay": decay})

        opt_name = "AdamW" if name == "auto" else name
        if opt_name == "AdamW":
            opt = torch.optim.AdamW(groups, lr=lr, betas=(momentum, 0.999), weight_decay=decay)
        elif opt_name == "SGD":
            opt = torch.optim.SGD(groups, lr=lr, momentum=momentum, nesterov=True, weight_decay=decay)
        else:
            opt = torch.optim.AdamW(groups, lr=lr, weight_decay=decay)
        LOGGER.info(f"optimizer: {type(opt).__name__}(lr={lr}, enc_lr={lr * enc_mult:.6g}, weight_decay={decay})")
        return opt

    def build_dataset(self, img_path: str, mode: str = "train", batch=None) -> SignalSeqDataset:
        """Build SignalSeqDataset (v1) or SignalSeqPhysDataset (dual-stream PhysNet)."""
        is_train = mode == "train"
        max_len = int(self.seq_opts.get("max_len", DEFAULT_MAX_LEN))
        zflip_p = 0.0 if (not is_train or self.seq_opts.get("no_zflip", False)) else 0.5
        if self._is_phys_mode():
            return SignalSeqPhysDataset(
                img_path,
                train=is_train,
                max_len=max_len,
                zflip_p=zflip_p,
                imgsz=int(self.args.imgsz),
                phys_label_dir=self.seq_opts.get("phys_label_dir"),
            )
        return SignalSeqDataset(
            img_path,
            train=is_train,
            max_len=max_len,
            zflip_p=zflip_p,
            imgsz=int(self.args.imgsz),
        )

    def get_dataloader(self, dataset_path: str, batch_size: int = 2, rank: int = 0, mode: str = "train"):
        """Build train or val DataLoader for variable-depth 3D volumes."""
        ds = self.build_dataset(dataset_path, mode=mode, batch=batch_size)
        is_train = mode == "train"
        workers = self.args.workers if is_train else min(self.args.workers, 2)
        collate = seq_phys_collate_fn if self._is_phys_mode() else seq_collate_fn
        return _SeqDataLoader(
            ds,
            batch_size=batch_size if is_train else 1,
            shuffle=is_train,
            num_workers=workers,
            collate_fn=collate,
            drop_last=is_train and len(ds) >= batch_size,
            pin_memory=self.device.type == "cuda",
            persistent_workers=workers > 0,
            worker_init_fn=_worker_init_fn if workers > 0 else None,
        )

    def preprocess_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Move training batch tensors to device and apply per-volume intensity jitter + Gaussian noise on GPU."""
        nb = self.device.type not in {"cpu", "mps"}
        out = dict(batch)
        img = batch["img"].to(self.device, non_blocking=nb).float()
        for k in ("phys", "res_um", "valid", "mask", "mask_w", "heat", "off_t", "off_mask", "hw_t", "hw_mask", "roi_mask", "roi_valid"):
            if k in batch:
                out[k] = batch[k].to(self.device, non_blocking=nb).float()
        bsz = img.shape[0]
        scale = torch.empty((bsz, 1, 1, 1), device=img.device, dtype=img.dtype).uniform_(0.85, 1.15)
        bias = torch.empty((bsz, 1, 1, 1), device=img.device, dtype=img.dtype).uniform_(-0.05, 0.05)
        img = (img * scale + bias + torch.randn_like(img) * 0.02).clamp_(0.0, 1.0)
        if "valid" in out:
            img = img * out["valid"].unsqueeze(-1).unsqueeze(-1)
        out["img"] = img
        if "phys" in out:
            # Mild multiplicative jitter + tiny noise on physics channels to prevent overfitting
            ps = torch.empty((bsz, 1, 1), device=img.device, dtype=img.dtype).uniform_(0.95, 1.05)
            p_aug = (out["phys"] * ps + torch.randn_like(out["phys"]) * 0.01).clamp_(0.0, 1.0)
            if "valid" in out:
                p_aug = p_aug * out["valid"].unsqueeze(1)
            out["phys"] = p_aug
        return out

    def progress_string(self) -> str:
        """Return formatted table header for training progress bar."""
        return ("\n" + "%11s" * (4 + len(self.loss_names))) % (
            "Epoch",
            "GPU_mem",
            *self.loss_names,
            "Batch",
            "Size",
        )

    def get_validator(self) -> SignalSeqValidator:
        """Return SignalSeqValidator (v1) or SignalSeqPhysValidator (PhysNet) and set loss names."""
        if self._is_phys_mode():
            self.loss_names = ("mask_loss", "center_loss", "off_loss", "aux_loss", "roi_loss")
            return SignalSeqPhysValidator(
                self.test_loader,
                save_dir=self.save_dir,
                args=self.args,
                _callbacks=self.callbacks,
                phys_label_dir=self.seq_opts.get("phys_label_dir"),
            )
        self.loss_names = ("mask_loss", "dice_loss", "center_loss", "roi_loss")
        return SignalSeqValidator(self.test_loader, save_dir=self.save_dir, args=self.args, _callbacks=self.callbacks)

    def final_eval(self) -> None:
        """Run final evaluation on `best.pt` using SignalSeqValidator without 2D AutoBackend."""
        ckpt_path = self.best if self.best.exists() else None
        if RANK in {-1, 0}:
            ckpt = strip_optimizer(self.last) if self.last.exists() else {}
            if ckpt_path:
                strip_optimizer(self.best, updates={"train_results": ckpt.get("train_results")})
        if ckpt_path:
            LOGGER.info(f"\nValidating {ckpt_path}...")
            ck = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            eval_model = (ck.get("ema") or ck.get("model")).to(self.device).float()
            self.ema.ema.load_state_dict(eval_model.state_dict())
            self.validator.args.plots = self.args.plots
            self.validator.args.compile = False
            self.metrics = self.validator(trainer=self)
            self.metrics.pop("fitness", None)
            self.epoch += 1
            self.run_callbacks("on_fit_epoch_end")
            self.epoch -= 1
