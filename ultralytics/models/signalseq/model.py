# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Ultralytics Model interface for 2.5D SignalSeq CT Signal Layer Sequence Localization."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

from ultralytics.cfg import get_cfg
from ultralytics.engine.model import Model
from ultralytics.nn.tasks import BaseModel, SignalSeqModel, load_checkpoint
from ultralytics.utils import DEFAULT_CFG_DICT, LOGGER, RANK

from .dataset import DEFAULT_IMGSZ
from .predict import SignalSeqPredictor, SignalSeqResult
from .train import SignalSeqTrainer
from .val import SignalSeqValidator


def _build_seq_yaml_from_2d_model(
    det_model: BaseModel, taps: tuple[int, ...] = (4, 6, 9), phys: bool = False, c_phys: int = 72
) -> dict[str, Any]:
    """Construct a SignalSeq or SignalSeqPhysNet YAML dict from an existing 2D YOLO model's backbone configuration."""
    src_yaml = dict(getattr(det_model, "yaml", {}) or {})
    backbone = src_yaml.get("backbone")
    if not backbone:
        return {}
    max_tap = max(taps)
    if phys:
        return {
            "nc": 4,
            "channels": 1,
            "scales": src_yaml.get("scales"),
            "scale": src_yaml.get("scale"),
            "depth_multiple": src_yaml.get("depth_multiple", 1.0),
            "width_multiple": src_yaml.get("width_multiple", 1.0),
            "activation": src_yaml.get("activation"),
            "backbone": backbone[: max_tap + 1],
            "head": [[list(taps), 1, "SignalSeqPhysHead", [4, 128, 128, int(c_phys), 64]]],
        }
    return {
        "nc": 2,
        "channels": 1,
        "scales": src_yaml.get("scales"),
        "scale": src_yaml.get("scale"),
        "depth_multiple": src_yaml.get("depth_multiple", 1.0),
        "width_multiple": src_yaml.get("width_multiple", 1.0),
        "activation": src_yaml.get("activation"),
        "backbone": backbone[: max_tap + 1],
        "head": [[list(taps), 1, "SignalSeqHead", [2, 128, 128]]],
    }


class SignalSeq(Model):
    """Interface for 2.5D SignalSeq CT Signal Layer Sequence Localization models.

    Follows the same Ultralytics `Model` API as `RTDETR` and `YOLO`:
        - `SignalSeq("yolov8s-signalseq.yaml")` -> build from YAML
        - `SignalSeq("yolov8s.pt")` -> automatically build matching SignalSeq architecture and transfer 2D backbone
        - `SignalSeq("best.pt")` -> load trained SignalSeq checkpoint for val / predict / export / fine-tune
        - `SignalSeq("signal_seq.onnx")` -> load exported ONNX model for inference

    Examples:
        >>> from ultralytics import SignalSeq
        >>> model = SignalSeq("yolov8s.pt")
        >>> model.info()
        >>> model.train(data="signalseq.yaml", epochs=60, imgsz=128, batch=2)
        >>> results = model("path/to/VolumeRaw/images/val", save=True)
        >>> model.export(format="onnx")
    """

    def __init__(
        self,
        model: str | Path | Model = "yolov8s-signalseq.yaml",
        verbose: bool = False,
        phys: bool = False,
    ) -> None:
        """Initialize SignalSeq (or SignalSeqPhysNet when phys=True or *-signalseq-phys.yaml)."""
        self._phys_flag = bool(phys) or ("signalseq-phys" in str(model).lower())
        super().__init__(model=model, task="detect", verbose=verbose)

    def _new(self, cfg: str, task: str | None = None, model=None, verbose: bool = False) -> None:
        """Build a new SignalSeqModel from a YAML configuration."""
        super()._new(cfg, task="detect", verbose=verbose)
        self.overrides["imgsz"] = DEFAULT_IMGSZ

    def _load(self, weights: str, task: str | None = None) -> None:
        """Load a trained SignalSeq `.pt`, a 2D YOLO `.pt` (transfers backbone), or an exported `.onnx`."""
        w_str = str(weights)
        if w_str.lower().endswith(".onnx"):
            self.model = w_str
            self.ckpt = None
            self.ckpt_path = w_str
            self.task = "detect"
            self.overrides["model"] = w_str
            self.overrides["task"] = "detect"
            self.model_name = w_str
            return

        if w_str.lower().endswith(".pt"):
            loaded, ckpt = load_checkpoint(w_str)
            if isinstance(loaded, SignalSeqModel):
                self.model = loaded
                self.ckpt = ckpt
                self.task = "detect"
                self.overrides = self.model.args = self._reset_ckpt_args(self.model.args)
                self.overrides["model"] = w_str
                self.overrides["task"] = "detect"
                self.ckpt_path = self.model.pt_path
                self.model_name = w_str
                return

            # Loaded a 2D YOLO detection/segmentation checkpoint -> adapt its backbone to SignalSeqModel
            use_phys = getattr(self, "_phys_flag", False)
            seq_yaml = _build_seq_yaml_from_2d_model(loaded, phys=use_phys)
            if not seq_yaml:
                scale = getattr(loaded, "yaml", {}).get("scale") or "s"
                seq_yaml = f"yolov8{scale}-signalseq-phys.yaml" if use_phys else f"yolov8{scale}-signalseq.yaml"
            seq_model = SignalSeqModel(seq_yaml, ch=1, nc=(4 if use_phys else 2), verbose=False)
            seq_model.load(loaded, verbose=True)
            seq_model.args = {**DEFAULT_CFG_DICT, "model": w_str, "task": "detect", "imgsz": DEFAULT_IMGSZ}
            seq_model.task = "detect"
            seq_model.pt_path = w_str
            self.model = seq_model
            self.ckpt = {"model": seq_model}
            self.ckpt_path = w_str
            self.task = "detect"
            self.overrides["model"] = w_str
            self.overrides["task"] = "detect"
            self.overrides["imgsz"] = DEFAULT_IMGSZ
            self.model_name = w_str
            return

        super()._load(weights, task="detect")

    @property
    def task_map(self) -> dict[str, dict[str, Any]]:
        """Map tasks to SignalSeq model, trainer, validator, and predictor classes."""
        return {
            "detect": {
                "model": SignalSeqModel,
                "trainer": SignalSeqTrainer,
                "validator": SignalSeqValidator,
                "predictor": SignalSeqPredictor,
            }
        }

    def train(self, trainer=None, **kwargs: Any):
        """Train the SignalSeq model using SignalSeqTrainer."""
        self._check_is_pytorch_model()
        extra_opts = {k: kwargs.pop(k) for k in SignalSeqTrainer._EXTRA_KEYS if k in kwargs}
        args = {
            **self.overrides,
            "model": self.overrides.get("model", "yolov8s-signalseq.yaml"),
            "task": "detect",
            **kwargs,
            "mode": "train",
        }
        args.setdefault("imgsz", DEFAULT_IMGSZ)
        pretrained = args.setdefault("pretrained", self.overrides.get("pretrained", True))

        trainer_cls = trainer or SignalSeqTrainer
        self.trainer = trainer_cls(overrides={**args, **extra_opts}, _callbacks=self.callbacks)
        if not args.get("resume") and isinstance(self.model, SignalSeqModel):
            weights = None if pretrained is False else self.model
            if isinstance(pretrained, (str, Path)):
                weights, _ = load_checkpoint(pretrained)
            self.trainer.model = self.trainer.get_model(weights=weights, cfg=self.model.yaml)
            self.model = self.trainer.model
            self.predictor = None

        self.trainer.train()
        if RANK in {-1, 0}:
            ckpt = self.trainer.best if self.trainer.best.exists() else self.trainer.last
            if ckpt.exists():
                self.model, self.ckpt = load_checkpoint(ckpt)
                self.ckpt_path = str(ckpt)
                self.predictor = None
                self.overrides = self._reset_ckpt_args(self.model.args)
                self.overrides["model"] = str(ckpt)
                self.metrics = getattr(self.trainer.validator, "metrics", None)
        return self.metrics

    def predict(
        self,
        source=None,
        stream: bool = False,
        predictor=None,
        **kwargs: Any,
    ) -> list[SignalSeqResult] | Any:
        """Run inference on `.raw` files, directories, or 3D numpy volumes."""
        seq_opts = {k: kwargs.pop(k) for k in SignalSeqPredictor._EXTRA_KEYS if k in kwargs}
        custom = {"conf": 0.5, "batch": 1, "mode": "predict"}
        args = {**self.overrides, **custom, **kwargs}
        if self.predictor is None or (predictor and type(self.predictor) is not predictor):
            self.predictor = (predictor or SignalSeqPredictor)(
                overrides={**args, **seq_opts}, _callbacks=self.callbacks
            )
            self.predictor.setup_model(model=self.model, verbose=bool(args.get("verbose", True)))
        cfg = get_cfg(DEFAULT_CFG_DICT, args)
        return self.predictor(source=source, stream=stream, cfg=cfg, seq_opts=seq_opts)

    def export(
        self,
        format: str = "onnx",
        imgsz: int | None = None,
        z: int = 400,
        opset: int = 17,
        dynamic: bool = True,
        simplify: bool = False,
        **kwargs: Any,
    ) -> str:
        """Export SignalSeqModel to ONNX with dynamic Z-axis `(1, Z, H, W) -> (1, 2, Z)`."""
        self._check_is_pytorch_model()
        fmt = format.lower()
        if fmt != "onnx":
            raise ValueError(f"SignalSeq.export currently supports format='onnx', got {format!r}")

        if imgsz is None:
            m_imgsz = (getattr(self.model, "args", None) or {}).get("imgsz", DEFAULT_IMGSZ)
            imgsz = int(m_imgsz if isinstance(m_imgsz, int) else m_imgsz[0])

        src_path = Path(
            getattr(self.model, "pt_path", None)
            or self.ckpt_path
            or self.overrides.get("model")
            or "signalseq.pt"
        )
        onnx_path = Path(kwargs.get("output") or src_path.with_suffix(".onnx"))
        os.makedirs(onnx_path.parent, exist_ok=True)

        export_model = self.model.cpu().float().eval()
        head = export_model.model[-1]
        from ultralytics.nn.modules import SignalSeqPhysHead

        is_phys = isinstance(head, SignalSeqPhysHead)
        head.export = True
        try:
            if is_phys:
                c_phys = int(head.c_phys)
                dummy = (
                    torch.rand(1, int(z), int(imgsz), int(imgsz)),
                    torch.rand(1, c_phys, int(z)),
                    torch.tensor([[6.0]], dtype=torch.float32),
                )
                in_names = ["volume", "phys", "res_um"]
                dyn_axes = {"volume": {1: "Z"}, "phys": {2: "Z"}, "logits": {2: "Z"}} if dynamic else None
            else:
                dummy = torch.rand(1, int(z), int(imgsz), int(imgsz))
                in_names = ["volume"]
                dyn_axes = {"volume": {1: "Z"}, "logits": {2: "Z"}} if dynamic else None

            torch.onnx.export(
                export_model,
                dummy,
                str(onnx_path),
                input_names=in_names,
                output_names=["logits"],
                dynamic_axes=dyn_axes,
                opset_version=int(opset),
                dynamo=False,
            )
        finally:
            head.export = False

        # Embed metadata so inference adapters auto-detect head type & phys channel count
        try:
            import onnx

            m_onnx = onnx.load(str(onnx_path))
            if simplify:
                import onnxslim

                m_onnx = onnxslim.slim(m_onnx)
            meta_dict = {
                "head": "SignalSeqPhysHead" if is_phys else "SignalSeqHead",
                "task": "detect",
                "imgsz": str([int(imgsz), int(imgsz)]),
                "names": str(getattr(export_model, "names", {0: "mask", 1: "center"})),
            }
            if is_phys:
                meta_dict["c_phys"] = str(int(head.c_phys))
                meta_dict["r_bins"] = str(int(head.c_phys // 3))
            for k, v in meta_dict.items():
                meta = m_onnx.metadata_props.add()
                meta.key, meta.value = k, v
            onnx.save(m_onnx, str(onnx_path))
        except Exception as e:
            LOGGER.warning(f"SignalSeq ONNX metadata/simplify skipped: {e}")

        tag = f"SignalSeqPhysNet (c_phys={head.c_phys})" if is_phys else "SignalSeq"
        LOGGER.info(f"{tag} ONNX export success (imgsz={imgsz}, dynamic_Z={dynamic}) -> {onnx_path}")
        return str(onnx_path)
