"""Unit tests for YOLOv8 ONNX detector and ResNet-18 ONNX plate-mass regressor wrappers."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from ml.food_detection.yolo_onnx import YOLOv8ONNXDetector
from ml.portion_estimation.onnx_regressor import ONNXPlateMassRegressor


def test_yolo_onnx_nms_and_coord_scaling(tmp_path: Path) -> None:
    onnx_p = tmp_path / "det.onnx"
    onnx_p.write_bytes(b"fake")
    meta_p = tmp_path / "det.json"
    meta_p.write_text(json.dumps({"names": ["idli", "sambar"]}), encoding="utf-8")

    # Fake Ultralytics output shape (1, 4+2, 2): two anchors, one confident "idli", one confident "sambar"
    raw = np.zeros((1, 6, 2), dtype=np.float32)
    raw[0, :4, 0] = [320, 320, 120, 120]
    raw[0, 4, 0] = 0.90  # idli
    raw[0, :4, 1] = [160, 160, 100, 100]
    raw[0, 5, 1] = 0.80  # sambar

    mock_sess = MagicMock()
    mock_sess.get_inputs.return_value = [MagicMock(name="images")]
    mock_sess.get_inputs.return_value[0].name = "images"
    mock_sess.run.return_value = [raw]

    with patch("onnxruntime.InferenceSession", return_value=mock_sess):
        det = YOLOv8ONNXDetector(onnx_p, meta_p, img_size=640)
        boxes = det.detect(Image.new("RGB", (640, 640), (200, 200, 200)), conf_threshold=0.25)

    assert len(boxes) == 2
    assert boxes[0].label == "idli"
    assert boxes[0].score == 0.9
    assert boxes[1].label == "sambar"
    assert all(0.0 <= c <= 1.0 for b in boxes for c in b.bbox_xyxy_norm)


def test_onnx_plate_mass_regressor_rgb_and_rgbd(tmp_path: Path) -> None:
    for mode, ch, in_name in [("rgb_only", 3, "rgb"), ("rgb_plus_depth", 4, "rgbd")]:
        op = tmp_path / f"{mode}.onnx"
        op.write_bytes(b"fake")
        mp = tmp_path / f"{mode}.json"
        mp.write_text(json.dumps({
            "mode": mode, "channels": ch, "img_size": 224,
            "test_metrics": {"residual_std_g": 48.5},
        }), encoding="utf-8")

        mock_sess = MagicMock()
        mock_inp = MagicMock()
        mock_inp.name = in_name
        mock_sess.get_inputs.return_value = [mock_inp]
        mock_sess.run.return_value = [np.array([[185.4]], dtype=np.float32)]

        with patch("onnxruntime.InferenceSession", return_value=mock_sess):
            reg = ONNXPlateMassRegressor(op, mp)
            rgb = Image.new("RGB", (300, 200), (150, 120, 90))
            dep = Image.new("I;16", (300, 200), 5000) if ch == 4 else None
            pred = reg.predict(rgb, dep)

        assert pred.estimated_total_plate_grams == 185.4
        assert pred.uncertainty_std_grams == 48.5
        assert pred.mass_scope == "total_plate_mass_NOT_single_dish"
        assert pred.mode == mode
