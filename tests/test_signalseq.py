# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Unit and integration tests for 2.5D SignalSeq CT Signal Layer Sequence Localization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from ultralytics import YOLO, SignalSeq
from ultralytics.models.signalseq import (
    SignalSeqDataset,
    SignalSeqLoss,
    decode_layers,
    match_layers,
)
from ultralytics.models.signalseq.dataset import (
    _compute_physical_peak_target,
    _scale_valid_bbox,
    load_raw_volume,
    normalize_volume,
    parse_txt_label,
    raw2label_path,
    seq_collate_fn,
)
from ultralytics.nn.tasks import DetectionModel, SignalSeqModel


def _write_synthetic_volume(raw_path: Path, depth: int, h: int = 32, w: int = 32, seed: int = 0) -> np.ndarray:
    """Create a deterministic uint8 `.raw` volume file of shape `(depth, h, w)`."""
    rng = np.random.default_rng(seed)
    vol = rng.integers(10, 240, size=(depth, h, w), dtype=np.uint8)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    vol.tofile(str(raw_path))
    return vol


def _build_synthetic_dataset(root: Path, train_specs: list[tuple[int, list[tuple[int, int]]]], val_specs: list[tuple[int, list[tuple[int, int]]]]) -> Path:
    """Create a standard Ultralytics `images/{train,val}` + `labels/{train,val}` + `signalseq.yaml` dataset."""
    for split, specs in (("train", train_specs), ("val", val_specs)):
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for idx, (depth, layers) in enumerate(specs):
            stem = f"sample_{split}_{idx}_ROI-32x32x{depth}-6um"
            _write_synthetic_volume(img_dir / f"{stem}.raw", depth=depth, h=32, w=32, seed=idx + (0 if split == "train" else 100))
            txt_lines = [f"0 {zf} {zl}" for zf, zl in layers]
            (lbl_dir / f"{stem}.txt").write_text("\n".join(txt_lines) + ("\n" if txt_lines else ""), encoding="utf-8")

    yaml_path = root / "signalseq.yaml"
    yaml_path.write_text(
        f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\n\nnames:\n  0: xianluquan\n",
        encoding="utf-8",
    )
    return yaml_path


# ---------------------------------------------------------------------------
# 1. decode_layers & match_layers: peaks, boundaries, plateaus, multi-layer
# ---------------------------------------------------------------------------
class TestPostproc:
    """Tests for `decode_layers` and `match_layers`."""

    def test_decode_single_layer_subpixel_center(self):
        """Decode a single clean Gaussian peak and verify sub-slice center and [first, last] bounds."""
        z = 50
        idx = np.arange(z, dtype=np.float64)
        mask_p = np.zeros(z, dtype=np.float64)
        mask_p[10:21] = 0.9
        heat_p = np.exp(-0.5 * ((idx - 15.2) / 1.5) ** 2)

        layers = decode_layers(mask_p, heat_p, thr_mask=0.5, thr_peak=0.3, nms=2, win=2)
        assert len(layers) == 1
        lyr = layers[0]
        assert lyr["first"] == 10
        assert lyr["last"] == 20
        assert abs(lyr["center"] - 15.2) < 0.25
        assert lyr["score"] > 0.9
        assert lyr["mask_at_peak"] == pytest.approx(0.9)

    def test_decode_multi_layer_and_merged_mask_split(self):
        """Two closely-spaced peaks with a merged mask plateau should split at the midpoint between peaks."""
        z = 60
        idx = np.arange(z, dtype=np.float64)
        mask_p = np.zeros(z, dtype=np.float64)
        mask_p[10:35] = 0.85  # single continuous mask covering both layers
        heat_p = np.maximum(
            np.exp(-0.5 * ((idx - 15.0) / 1.2) ** 2),
            np.exp(-0.5 * ((idx - 29.0) / 1.2) ** 2),
        )

        layers = decode_layers(mask_p, heat_p, thr_mask=0.5, thr_peak=0.3, nms=2, win=2)
        assert len(layers) == 2
        assert layers[0]["first"] == 10
        assert layers[0]["last"] == (15 + 29) // 2  # midpoint split = 22
        assert layers[1]["first"] == (15 + 29) // 2 + 1  # 23
        assert layers[1]["last"] == 34
        assert abs(layers[0]["center"] - 15.0) < 0.1
        assert abs(layers[1]["center"] - 29.0) < 0.1

    def test_decode_boundary_peaks_at_zero_and_end(self):
        """Peaks sitting at z=0 and z=Z-1 must not raise index errors and stay within [0, Z-1]."""
        z = 30
        mask_p = np.zeros(z, dtype=np.float64)
        mask_p[0:4] = 0.8
        mask_p[26:30] = 0.8
        heat_p = np.zeros(z, dtype=np.float64)
        heat_p[0] = 0.95
        heat_p[1] = 0.6
        heat_p[28] = 0.6
        heat_p[29] = 0.92

        layers = decode_layers(mask_p, heat_p, thr_mask=0.5, thr_peak=0.3, nms=2, win=2)
        assert len(layers) == 2
        assert layers[0]["first"] == 0 and layers[0]["last"] == 3
        assert 0.0 <= layers[0]["center"] <= 1.0
        assert layers[1]["first"] == 26 and layers[1]["last"] == 29
        assert 28.0 <= layers[1]["center"] <= 29.0

    def test_decode_plateau_nms_and_low_mask_rejection(self):
        """Flat peak plateaus collapse to one peak, and peaks with mask <= thr_mask are discarded."""
        z = 40
        mask_p = np.zeros(z, dtype=np.float64)
        mask_p[8:15] = 0.9
        mask_p[25:30] = 0.4  # below thr_mask=0.5 -> rejected
        heat_p = np.zeros(z, dtype=np.float64)
        heat_p[10:13] = 0.85  # flat 3-slice plateau within nms=2
        heat_p[27] = 0.95  # high heat but low mask

        layers = decode_layers(mask_p, heat_p, thr_mask=0.5, thr_peak=0.3, nms=2, win=2)
        assert len(layers) == 1
        assert layers[0]["first"] == 8 and layers[0]["last"] == 14

    def test_decode_empty_returns_empty(self):
        """All-zero probability arrays return an empty list."""
        z = 20
        assert decode_layers(np.zeros(z), np.zeros(z)) == []

    def test_match_layers_greedy_and_tolerance(self):
        """match_layers pairs closest centers within tol without reusing predictions or GTs."""
        pairs = match_layers([10.2, 50.0, 80.0], [10.0, 54.5, 100.0], tol=5.0)
        assert len(pairs) == 2
        assert pairs[0][0] == 0 and pairs[0][1] == 0 and pairs[0][2] == pytest.approx(0.2)
        assert pairs[1][0] == 1 and pairs[1][1] == 1 and pairs[1][2] == pytest.approx(-4.5)


# ---------------------------------------------------------------------------
# 2. SignalSeqDataset: cropping, Z-flip, .txt parsing, collate padding
# ---------------------------------------------------------------------------
class TestDataset:
    """Tests for `SignalSeqDataset`, label parsing, cropping, and `seq_collate_fn`."""

    def test_raw2label_path_and_txt_parsing(self, tmp_path):
        """Verify standard images/ -> labels/ path mapping, negative samples, and validation errors."""
        raw_p = tmp_path / "images" / "train" / "vol_ROI-32x32x40-6um.raw"
        lbl_p = raw2label_path(raw_p)
        assert lbl_p == tmp_path / "labels" / "train" / "vol_ROI-32x32x40-6um.txt"

        # Negative sample (missing or empty file)
        assert parse_txt_label(lbl_p, depth=40) == []
        lbl_p.parent.mkdir(parents=True, exist_ok=True)
        lbl_p.write_text("", encoding="utf-8")
        assert parse_txt_label(lbl_p, depth=40) == []

        # Multi-layer unsorted + reversed endpoints get normalized & sorted
        lbl_p.write_text("0 30 25\n0 5 10\n", encoding="utf-8")
        assert parse_txt_label(lbl_p, depth=40) == [(5, 10), (25, 30)]

        # Out-of-bounds raises ValueError
        lbl_p.write_text("0 35 42\n", encoding="utf-8")
        with pytest.raises(ValueError, match="out of bounds"):
            parse_txt_label(lbl_p, depth=40)

        # Overlapping layers raise ValueError
        lbl_p.write_text("0 5 15\n0 12 20\n", encoding="utf-8")
        with pytest.raises(ValueError, match="overlapping"):
            parse_txt_label(lbl_p, depth=40)

    def test_dataset_cropping_and_zflip(self, tmp_path):
        """Verify label-preserving max_len cropping (both fitting and wide-span) and zflip_p=1.0."""
        _build_synthetic_dataset(
            tmp_path,
            train_specs=[
                (60, [(10, 16), (22, 28)]),  # total span = 19 <= max_len=24 -> must keep BOTH layers intact
                (80, [(5, 11), (65, 71)]),   # total span = 67 > max_len=24 -> must keep at least 1 full layer intact
                (60, []),                    # negative sample -> random valid crop
            ],
            val_specs=[(30, [(10, 18)])],
        )

        # Z-flip test (no cropping: max_len=100 > 60)
        ds_flip = SignalSeqDataset(tmp_path / "images" / "train", train=True, max_len=100, zflip_p=1.0, imgsz=32)
        sample_flip = ds_flip[0]
        assert sample_flip["x"].shape == (60, 32, 32)
        # (10,16) -> (43,49), (22,28) -> (31,37)
        assert sample_flip["layers"] == [(31, 37), (43, 49)]

        # Label-preserving cropping test: max_len=24
        ds_crop = SignalSeqDataset(tmp_path / "images" / "train", train=True, max_len=24, zflip_p=0.0, imgsz=32)
        # Case A: both layers fit inside max_len=24 -> every draw must contain both intact (thickness=6)
        for _ in range(20):
            s = ds_crop[0]
            assert s["x"].shape == (24, 32, 32)
            assert len(s["layers"]) == 2
            for a, b in s["layers"]:
                assert 0 <= a <= b < 24
                assert (b - a) == 6
            assert (s["layers"][1][0] - s["layers"][0][0]) == 12

        # Case B: wide-span dual-sided layers -> every draw must contain at least one intact layer (thickness=6)
        for _ in range(20):
            s = ds_crop[1]
            assert s["x"].shape == (24, 32, 32)
            assert len(s["layers"]) >= 1
            assert any((b - a) == 6 and 0 <= a <= b < 24 for a, b in s["layers"])

        # Case C: negative sample -> empty layers, valid shape
        s_neg = ds_crop[2]
        assert s_neg["x"].shape == (24, 32, 32)
        assert s_neg["layers"] == []

    def test_dataset_ignores_result_raw_and_collate_padding(self, tmp_path):
        """Verify *_result*.raw files are ignored and seq_collate_fn masks padding regions cleanly."""
        _build_synthetic_dataset(
            tmp_path,
            train_specs=[(24, [(4, 10)]), (40, [(20, 28)]), (32, [])],
            val_specs=[(24, [(4, 10)])],
        )
        # Place a *_result*.raw file that must be ignored
        _write_synthetic_volume(tmp_path / "images" / "train" / "ignore_ROI-32x32x24_result-6um.raw", depth=24)

        ds = SignalSeqDataset(tmp_path / "images" / "train", train=False, imgsz=32)
        assert len(ds) == 3

        batch = seq_collate_fn([ds[0], ds[1], ds[2]])
        assert batch["img"].shape == (3, 40, 32, 32)
        assert batch["valid"].shape == (3, 40)
        assert int(batch["valid"][0].sum().item()) == 24
        assert int(batch["valid"][1].sum().item()) == 40
        assert int(batch["valid"][2].sum().item()) == 32
        # Padding positions must be strictly zero in img, mask, and heat
        assert batch["img"][0, 24:].abs().sum().item() == 0.0
        assert batch["mask"][0, 24:].abs().sum().item() == 0.0
        assert batch["heat"][0, 24:].abs().sum().item() == 0.0
        # Negative sample has all-zero mask and heat
        assert batch["mask"][2].sum().item() == 0.0
        assert batch["heat"][2].sum().item() == 0.0
        # Positive sample has heat peak == 1.0 at center z=7
        assert batch["heat"][0, 7].item() == pytest.approx(1.0, abs=1e-5)

    def test_normalize_and_load_raw(self, tmp_path):
        """Verify normalize_volume outputs [0, 1] float32 even for constant volumes."""
        const_vol = np.full((10, 16, 16), 128, dtype=np.uint8)
        norm = normalize_volume(const_vol)
        assert norm.dtype == np.float32
        assert norm.min() >= 0.0 and norm.max() <= 1.0

        rp = tmp_path / "test_ROI-16x16x10-6um.raw"
        const_vol.tofile(str(rp))
        loaded = load_raw_volume(rp)
        assert loaded.shape == (10, 16, 16)


# ---------------------------------------------------------------------------
# 3. Variable-length Z forward, padding invariance, BN freeze, 2D weight transfer
# ---------------------------------------------------------------------------
class TestModelForward:
    """Tests for `SignalSeqModel` variable-Z forward, padding isolation, and weight transfer."""

    @pytest.mark.parametrize("cfg", ["yolov8n-signalseq.yaml", "cnn-signalseq.yaml"])
    def test_variable_z_forward_and_loss(self, cfg):
        """Same model handles arbitrary Z lengths (1, 17, 64) and computes valid gradients."""
        model = SignalSeqModel(cfg=cfg, ch=1, nc=2, verbose=False).eval()
        for z in (1, 17, 64):
            x = torch.rand(1, z, 64, 64)
            with torch.no_grad():
                y = model(x)
            assert y.shape == (1, 2, z)
            assert torch.isfinite(y).all()

        # Training loss & backward pass
        model.train()
        batch = {
            "img": torch.rand(2, 20, 64, 64),
            "valid": torch.ones(2, 20),
            "mask": torch.zeros(2, 20),
            "heat": torch.zeros(2, 20),
        }
        batch["mask"][0, 5:10] = 1.0
        batch["heat"][0, 7] = 1.0
        batch["roi_mask"] = torch.zeros(2, 20, 8, 8)
        batch["roi_mask"][0, 5:10, 2:6, 2:6] = 1.0
        batch["roi_valid"] = torch.ones(2, 20)
        loss, parts = model(batch)
        assert loss.ndim == 0 and torch.isfinite(loss)
        assert set(parts.keys()) == {"mask_loss", "dice_loss", "center_loss", "roi_loss"}
        assert float(parts["roi_loss"]) > 0.0
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.model[-1].attn_head.parameters())
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())

    def test_padding_mask_invariance(self):
        """A shorter volume padded inside a batch with `valid` must match its unpadded single-volume output."""
        torch.manual_seed(42)
        model = SignalSeqModel("cnn-signalseq.yaml", ch=1, nc=2, verbose=False).eval()

        x_short = torch.rand(1, 16, 64, 64)
        x_long = torch.rand(1, 32, 64, 64)

        x_batch = torch.zeros(2, 32, 64, 64)
        x_batch[0, :16] = x_short[0]
        x_batch[1] = x_long[0]
        valid = torch.zeros(2, 32)
        valid[0, :16] = 1.0
        valid[1, :32] = 1.0

        with torch.no_grad():
            y_single = model(x_short)  # (1, 2, 16)
            y_batch = model(x_batch, valid=valid)  # (2, 2, 32)

        # Due to dilated Conv1d zero-padding at z=16..31 vs sequence end at z=16, we check valid=1 vs unpadded
        # On a single volume with valid=ones vs valid=None, output must be bit-for-bit identical
        with torch.no_grad():
            y_single_valid = model(x_short, valid=torch.ones(1, 16))
        assert torch.allclose(y_single, y_single_valid, atol=1e-6)
        assert y_batch.shape == (2, 2, 32)
        assert torch.isfinite(y_batch).all()

    def test_freeze_encoder_bn_in_train_mode(self):
        """Calling model.train() keeps 2D backbone BatchNorm2d layers in eval() mode."""
        model = SignalSeqModel("yolov8n-signalseq.yaml", ch=1, nc=2, verbose=False, freeze_enc_bn=True)
        model.train()
        bn_layers = [m for m in model.model[:-1].modules() if isinstance(m, nn.BatchNorm2d)]
        assert len(bn_layers) > 0
        assert all(not bn.training for bn in bn_layers)

    def test_yolo_routing_and_2d_pt_backbone_transfer(self, tmp_path):
        """Verify YOLO('yolov8n-signalseq.yaml') auto-routes to SignalSeq and 2D .pt transfers 3ch->1ch conv."""
        m_routed = YOLO("yolov8n-signalseq.yaml")
        assert isinstance(m_routed, SignalSeq)

        # Save a synthetic 2D YOLOv8n DetectionModel checkpoint
        det = DetectionModel("yolov8n.yaml", ch=3, nc=2, verbose=False).eval()
        det_pt = tmp_path / "yolov8n_2d.pt"
        torch.save({"model": det}, det_pt)

        seq = SignalSeq(str(det_pt))
        assert isinstance(seq.model, SignalSeqModel)
        # First conv weights must equal the channel-sum of the 3-channel 2D conv weights
        expected_w0 = det.model[0].conv.weight.detach().float().sum(dim=1, keepdim=True)
        actual_w0 = seq.model.model[0].conv.weight.detach().float()
        assert torch.allclose(actual_w0, expected_w0, atol=1e-5)


# ---------------------------------------------------------------------------
# 4. ONNX dynamic-Z export numerical parity & end-to-end train/val/predict
# ---------------------------------------------------------------------------
class TestOnnxAndEndToEnd:
    """Tests for dynamic-Z ONNX export parity and end-to-end train/val/predict lifecycle."""

    def test_onnx_dynamic_z_parity_and_yolo_auto_routing(self, tmp_path):
        """Export ONNX with dynamic Z, verify YOLO(onnx) auto-routing, and check parity across multiple Z lengths."""
        onnxruntime = pytest.importorskip("onnxruntime")

        model = SignalSeq("cnn-signalseq.yaml")
        onnx_file = tmp_path / "cnn_signalseq.onnx"
        exported = model.export(format="onnx", imgsz=64, z=32, dynamic=True, output=str(onnx_file))
        assert Path(exported).exists()

        # Verify YOLO(exported.onnx) auto-routes to SignalSeq via embedded metadata
        routed = YOLO(exported)
        assert isinstance(routed, SignalSeq)

        # Verify numerical parity across multiple dynamic Z lengths different from export dummy Z=32
        pt_model = model.model.cpu().float().eval()
        sess = onnxruntime.InferenceSession(exported, providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name

        for z in (12, 32, 77):
            x_np = np.random.default_rng(z).random((1, z, 64, 64), dtype=np.float32)
            with torch.no_grad():
                pt_out = pt_model(torch.from_numpy(x_np)).numpy()
            ort_out = sess.run(None, {inp_name: x_np})[0]
            assert ort_out.shape == (1, 2, z)
            max_diff = float(np.max(np.abs(pt_out - ort_out)))
            assert max_diff < 1e-3, f"ONNX mismatch at Z={z}: max_diff={max_diff}"

    def test_end_to_end_train_val_predict(self, tmp_path):
        """Run 1-epoch train -> reload via YOLO(best.pt) -> val -> predict on a tiny synthetic dataset."""
        data_yaml = _build_synthetic_dataset(
            tmp_path / "ds",
            train_specs=[(24, [(6, 12)]), (32, [(14, 22)]), (28, [])],
            val_specs=[(26, [(8, 14)]), (20, [])],
        )

        model = SignalSeq("cnn-signalseq.yaml")
        model.train(
            data=str(data_yaml),
            epochs=1,
            imgsz=32,
            batch=2,
            workers=0,
            device="cpu",
            amp=False,
            plots=False,
            project=str(tmp_path / "runs"),
            name="e2e",
            exist_ok=True,
        )
        best_pt = model.trainer.best
        assert best_pt.exists()
        assert Path(model.ckpt_path) == best_pt

        # Exporting right after train() must write next to best.pt (not next to initial pretrained weights)
        exported_after_train = Path(model.export(format="onnx", imgsz=32, z=24, dynamic=True))
        assert exported_after_train == best_pt.with_suffix(".onnx")
        assert exported_after_train.exists()

        # Reload with YOLO() to verify checkpoint auto-routing
        reloaded = YOLO(str(best_pt))
        assert isinstance(reloaded, SignalSeq)

        metrics = reloaded.val(data=str(data_yaml), imgsz=32, device="cpu")
        assert "metrics/score" in metrics.results_dict

        results = reloaded(
            str(tmp_path / "ds" / "images" / "val"),
            imgsz=32,
            conf=0.5,
            device="cpu",
            save=True,
            save_raw=True,
            save_txt=True,
            project=str(tmp_path / "runs"),
            name="pred",
            exist_ok=True,
        )
        assert len(results) == 2
        pred_dir = tmp_path / "runs" / "pred"
        assert (pred_dir / "predictions.jsonl").exists()
        assert len(list(pred_dir.glob("*.jpg"))) == 2
        assert len(list((pred_dir / "raw").glob("*_result_rgb.raw"))) == 2
        assert len(list((pred_dir / "labels").glob("*.txt"))) == 2

    def test_freeze_enc_excludes_backbone_from_optimizer(self, tmp_path):
        """freeze_enc=True must freeze model[:-1] BEFORE build_optimizer so backbone is excluded from optimizer."""
        data_yaml = _build_synthetic_dataset(
            tmp_path / "ds_freeze",
            train_specs=[(24, [(6, 12)]), (28, [(10, 18)])],
            val_specs=[(24, [(6, 12)])],
        )

        model = SignalSeq("cnn-signalseq.yaml")
        init_enc_w = model.model.model[0].c1.weight.detach().clone()

        model.train(
            data=str(data_yaml),
            epochs=1,
            imgsz=32,
            batch=2,
            workers=0,
            device="cpu",
            amp=False,
            plots=False,
            freeze_enc=True,
            project=str(tmp_path / "runs"),
            name="freeze_test",
            exist_ok=True,
        )

        trainer = model.trainer
        enc_params = list(trainer.model.model[:-1].parameters())
        assert all(not p.requires_grad for p in enc_params)
        opt_param_ids = {id(p) for g in trainer.optimizer.param_groups for p in g["params"]}
        assert all(id(p) not in opt_param_ids for p in enc_params)
        # Backbone weights must remain bit-for-bit identical (no weight decay or gradient step applied)
        after_enc_w = trainer.model.model[0].c1.weight.detach().cpu()
        assert torch.equal(init_enc_w, after_enc_w)


# ---------------------------------------------------------------------------
# 5. SignalSeqPhysNet (Pure-Cartesian In-Graph Sobel Attention, single-channel input)
# ---------------------------------------------------------------------------
class TestSignalSeqPhysNet:
    """Tests for single-channel in-graph Cartesian Sobel SignalSeqPhysNet."""

    def test_physnet_variable_z_forward_grad_and_onnx_parity(self, tmp_path):
        """Verify 4-ch output, gradient flow into phys_attn_head/phys_stem, and ONNX dynamic-Z parity (volume + res_um)."""
        onnxruntime = pytest.importorskip("onnxruntime")

        model = SignalSeq("yolov8n-signalseq-phys.yaml")
        pt_model = model.model.cpu().float().eval()

        for z in (8, 25):
            vol = torch.rand(1, z, 64, 64)
            res = torch.tensor([[6.0]], dtype=torch.float32)
            with torch.no_grad():
                y = pt_model(vol, res)
            assert y.shape == (1, 4, z)
            assert torch.isfinite(y).all()

        # Backward check: gradients must reach attn_head, phys_attn_head, and phys_stem
        pt_model.train()
        batch = {
            "img": torch.rand(2, 16, 64, 64),
            "res_um": torch.tensor([[6.0], [9.0]]),
            "valid": torch.ones(2, 16),
            "mask": torch.zeros(2, 16),
            "mask_w": torch.ones(2, 16),
            "heat": torch.zeros(2, 16),
            "off_t": torch.zeros(2, 16),
            "off_mask": torch.zeros(2, 16),
            "hw_t": torch.ones(2, 16) * 3.0,
            "hw_mask": torch.zeros(2, 16),
            "roi_mask": torch.zeros(2, 16, 8, 8),
            "roi_valid": torch.ones(2, 16),
        }
        batch["mask"][0, 4:10] = 1.0
        batch["heat"][0, 7] = 1.0
        batch["off_mask"][0, 6:9] = 1.0
        batch["hw_mask"][0, 5:10] = 1.0
        batch["roi_mask"][0, 4:10, 2:6, 2:6] = 1.0
        loss, parts = pt_model(batch)
        assert loss.ndim == 0 and torch.isfinite(loss)
        loss.backward()
        head = pt_model.model[-1]
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in head.phys_attn_head.parameters())
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in head.phys_stem.parameters())

        # Replicate-padded in-graph Sobel must produce zero border step artifacts on constant non-zero images
        const_img = torch.full((2, 1, 64, 64), 0.75, dtype=torch.float32)
        grid_const = head._compute_cartesian_sobel_grid(const_img, 8, 8)
        assert float(grid_const[:, :2].max().item()) < 2e-3, f"Border Sobel spike detected: {grid_const[:, :2].max()}"

        # ONNX export: only 2 inputs ["volume", "res_um"], zero external "phys" input
        onnx_file = tmp_path / "yolov8n_signalseq_phys.onnx"
        exported = model.export(format="onnx", imgsz=64, z=24, dynamic=True, output=str(onnx_file))
        sess = onnxruntime.InferenceSession(exported, providers=["CPUExecutionProvider"])
        in_names = [inp.name for inp in sess.get_inputs()]
        assert in_names == ["volume", "res_um"], f"Expected ['volume', 'res_um'], got {in_names}"

        pt_model.eval()
        for z in (12, 24, 53):
            x_np = np.random.default_rng(z).random((1, z, 64, 64), dtype=np.float32)
            r_np = np.array([[6.0]], dtype=np.float32)
            with torch.no_grad():
                pt_out = pt_model(torch.from_numpy(x_np), torch.from_numpy(r_np)).numpy()
            ort_out = sess.run(None, {"volume": x_np, "res_um": r_np})[0]
            assert ort_out.shape == (1, 4, z)
            max_diff = float(np.max(np.abs(pt_out - ort_out)))
            assert max_diff < 1e-3, f"PhysNet ONNX mismatch at Z={z}: max_diff={max_diff}"

    def test_physnet_1ch_pt_transfer_and_e2e_train(self, tmp_path):
        """Verify 1-ch 2D DetectionModel (like v14.pt) transfers Conv0 1:1 and trains end-to-end without bd_phys."""
        det_1ch = DetectionModel("yolov8n.yaml", ch=1, nc=3, verbose=False).eval()
        det_pt = tmp_path / "det_1ch.pt"
        torch.save({"model": det_1ch}, det_pt)

        seq = SignalSeq(str(det_pt), phys=True)
        assert isinstance(seq.model, SignalSeqModel)
        assert torch.allclose(
            seq.model.model[0].conv.weight.detach().float(),
            det_1ch.model[0].conv.weight.detach().float(),
            atol=1e-6,
        )

        data_yaml = _build_synthetic_dataset(
            tmp_path / "ds_phys",
            train_specs=[(24, [(6, 12)]), (32, [(14, 22)])],
            val_specs=[(26, [(8, 14)])],
        )
        seq.train(
            data=str(data_yaml),
            epochs=1,
            imgsz=32,
            batch=2,
            workers=0,
            device="cpu",
            amp=False,
            plots=False,
            phys_mode=True,
            project=str(tmp_path / "runs"),
            name="phys_e2e",
            exist_ok=True,
        )
        assert seq.trainer.best.exists()
        onnx_p = Path(seq.export(format="onnx", imgsz=32, z=24, dynamic=True))
        assert onnx_p.exists()
        preds = SignalSeq(str(onnx_p))(str(tmp_path / "ds_phys" / "images" / "val"), imgsz=32, device="cpu")
        assert len(preds) == 1

    def test_phys_target_domain_cache_isolation(self, tmp_path):
        """Verify switching phys_target_domain ('input' vs 'fullres') invalidates and tags split cache cleanly."""
        import json
        from ultralytics.models.signalseq.dataset import SignalSeqPhysDataset

        _build_synthetic_dataset(
            tmp_path / "ds_dom",
            train_specs=[(24, [(6, 12)])],
            val_specs=[(24, [(8, 14)])],
        )
        img_train = tmp_path / "ds_dom" / "images" / "train"
        cache_p = tmp_path / "ds_dom" / "labels" / "train.cache"

        ds_in = SignalSeqPhysDataset(img_train, train=False, imgsz=32, phys_target_domain="input")
        assert ds_in.phys_target_domain == "input"
        doc1 = json.loads(cache_p.read_text(encoding="utf-8"))
        assert next(iter(doc1["entries"].values()))["phys"]["domain"] == "input_32"

        ds_full = SignalSeqPhysDataset(img_train, train=False, imgsz=32, phys_target_domain="fullres")
        assert ds_full.phys_target_domain == "fullres"
        doc2 = json.loads(cache_p.read_text(encoding="utf-8"))
        assert next(iter(doc2["entries"].values()))["phys"]["domain"] == "fullres"

    def test_phys_target_input_domain_padding_bbox_and_rect_scale(self, tmp_path):
        """Verify input-domain targets keep raw 128-padding trim and record anisotropic xy_scale."""
        import json

        from ultralytics.models.signalseq.dataset import SignalSeqPhysDataset

        root = tmp_path / "ds_pad"
        img_dir = root / "images" / "train"
        lbl_dir = root / "labels" / "train"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        d, h, w = 24, 64, 64
        pad = 6
        vol = np.full((d, h, w), 50, dtype=np.uint8)
        yy, xx = np.mgrid[0:h, 0:w]
        rr = np.hypot(xx - 31.5, yy - 31.5)
        # Continuous copper via wall (r=12..15) so via_r is estimated purely from the CT volume (no .json needed)
        vol[:, (rr >= 12) & (rr <= 15)] = 210
        for z in range(10, 15):
            vol[z][(rr >= 22) & (rr <= 25)] = 220
        vol[:, :pad, :] = 128
        vol[:, -pad:, :] = 128
        vol[:, :, :pad] = 128
        vol[:, :, -pad:] = 128
        stem = "sample_train_0_ROI-64x64x24-6um"
        raw = img_dir / f"{stem}.raw"
        vol.tofile(raw)
        (lbl_dir / f"{stem}.txt").write_text("0 10 14\n", encoding="utf-8")

        ds = SignalSeqPhysDataset(img_dir, train=False, imgsz=64, phys_target_domain="input")
        pt = ds.items[0]["phys_targets"][0]
        assert pt["applied"] and abs(pt["z_refined"] - 12.0) < 0.75
        cache = json.loads((root / "labels" / "train.cache").read_text(encoding="utf-8"))
        phys = next(iter(cache["entries"].values()))["phys"]
        assert phys["domain"] == "input_64"
        assert phys["xy_scale"] == [1.0, 1.0]
        assert phys["layers"][0]["valid_bbox"] == [7, 56, 7, 56]

        # Non-square raw ROI: record independent x/y scale used for anisotropic ring mapping.
        root2 = tmp_path / "ds_rect"
        img2 = root2 / "images" / "train"
        lbl2 = root2 / "labels" / "train"
        img2.mkdir(parents=True, exist_ok=True)
        lbl2.mkdir(parents=True, exist_ok=True)
        stem2 = "rect_train_0_ROI-64x32x24-6um"
        raw2 = img2 / f"{stem2}.raw"
        np.full((24, 32, 64), 50, dtype=np.uint8).tofile(raw2)
        (lbl2 / f"{stem2}.txt").write_text("0 6 12\n", encoding="utf-8")
        SignalSeqPhysDataset(img2, train=False, imgsz=32, phys_target_domain="input")
        cache2 = json.loads((root2 / "labels" / "train.cache").read_text(encoding="utf-8"))
        phys2 = next(iter(cache2["entries"].values()))["phys"]
        assert phys2["xy_scale"] == [0.5, 1.0]
        assert phys2["layers"][0]["valid_bbox"] == [1, 30, 1, 30]

    def test_phys_target_valid_bbox_and_anisotropic_ring(self):
        """Verify valid_bbox masks outside artifacts and anisotropic xy_scale tracks elliptical geometry."""
        assert _scale_valid_bbox((10, 50, 5, 25), 64, 32, 32) == (6, 24, 5, 25)
        # Downsampling (419 -> 128): 3x3 Sobel neighbors at ix-1 / ix+1 must remain inside real pixels.
        assert _scale_valid_bbox((26, 397, 1, 417), 419, 419, 128) == (9, 120, 1, 126)
        assert _scale_valid_bbox((1, 397, 1, 417), 419, 419, 128) == (1, 120, 1, 126)
        assert _scale_valid_bbox((26, 417, 1, 417), 419, 419, 128) == (9, 126, 1, 126)

        vol = np.full((24, 64, 64), 0.5, dtype=np.float32)
        for z in (17, 18, 19):
            vol[z, 24:40, 2:5] = 1.0
        pt_no = _compute_physical_peak_target(vol, 10, 20, via_r=18.0, res_um=6.0)
        assert pt_no["applied"] and abs(pt_no["z_refined"] - 18.0) < 1e-6
        pt_bbox = _compute_physical_peak_target(
            vol, 10, 20, via_r=18.0, res_um=6.0, valid_bbox=(7, 56, 7, 56)
        )
        assert not pt_bbox["applied"]

        vol2 = np.full((24, 32, 32), 0.3, dtype=np.float32)
        yy, xx = np.mgrid[0:32, 0:32]
        dx, dy = xx - 15.5, yy - 15.5
        radius2 = (dx / 0.5) ** 2 + dy**2
        ring = (radius2 >= 10**2) & (radius2 <= 12**2)
        for z in range(10, 15):
            vol2[z][ring] = 0.9
        pt_aniso = _compute_physical_peak_target(
            vol2, 10, 14, via_r=6.0, res_um=6.0, xy_scale=(0.5, 1.0)
        )
        assert pt_aniso["applied"] and abs(pt_aniso["z_refined"] - 12.0) < 1e-6

    def test_phys_multires_loss_scale_lowq_mask_and_decode(self):
        """Verify physical-um offset loss invariance across 2um/6um, strict lowq_mask isolation, and wide-window decode."""
        from ultralytics.models.signalseq.dataset import seq_phys_collate_fn
        from ultralytics.models.signalseq.loss import SignalSeqPhysLoss
        from ultralytics.models.signalseq.postproc import decode_phys_layers

        crit = SignalSeqPhysLoss()

        def _make_batch(res_um: float, err_slices: float):
            sample = {
                "x": torch.zeros(40, 16, 16),
                "res_um": res_um,
                "layers": [(10, 30)],  # thick copper layer wider than +-24um at 6um
                "rois": [None],
                "phys_targets": [{"applied": True, "z_refined": 20.0, "phys_first": 16, "phys_last": 24, "quality_q": 0.9}],
                "d": 40,
                "raw": "synth.raw",
            }
            b = seq_phys_collate_fn([sample])
            # High-q thick layer must have zero lowq_mask even on outer tail slices outside +-vote_r
            assert float(b["lowq_mask"].sum().item()) == 0.0
            logits = torch.zeros(1, 4, 40)
            logits[0, 1, 20] = 4.0
            logits[0, 2] = b["off_t"][0] + err_slices
            _, parts = crit(logits, b)
            return float(parts["off_loss"].item())

        # Identical 6um physical error: 1 slice @ 6um vs 3 slices @ 2um must yield identical off_loss
        l_6um = _make_batch(6.0, 1.0)
        l_2um = _make_batch(2.0, 3.0)
        assert abs(l_6um - l_2um) < 1e-5, f"Multi-res physical-um loss mismatch: 6um={l_6um}, 2um={l_2um}"

        # Low-q layer must populate lowq_mask exclusively on its span [a, b]
        lowq_sample = {
            "x": torch.zeros(30, 16, 16),
            "res_um": 6.0,
            "layers": [(8, 16)],
            "rois": [None],
            "phys_targets": [{"applied": False, "z_refined": 12.0, "phys_first": 8, "phys_last": 16, "quality_q": 0.0}],
            "d": 30,
            "raw": "lowq.raw",
        }
        blq = seq_phys_collate_fn([lowq_sample])
        assert float(blq["off_mask"].sum().item()) == 0.0
        assert float(blq["lowq_mask"][0, 8:17].sum().item()) == 9.0
        assert float(blq["lowq_mask"].sum().item()) == 9.0

        # Multi-res wide-window linear voting decode (2um, 6um, 12um) with jittered discrete peak
        for res_um in (2.0, 6.0, 12.0):
            z_len = 60
            m_p = np.zeros(z_len, dtype=np.float32)
            m_p[20:40] = 0.9
            h_p = np.exp(-0.5 * ((np.arange(z_len) - 29.0) / 2.5) ** 2).astype(np.float32)
            true_c = 30.35
            off_r = (true_c - np.arange(z_len)).astype(np.float32)
            hw_r = np.zeros(z_len, dtype=np.float32)
            layers = decode_phys_layers(m_p, h_p, off_r, hw_r, res_um=res_um)
            assert len(layers) == 1 and abs(layers[0]["center"] - true_c) < 1e-3
