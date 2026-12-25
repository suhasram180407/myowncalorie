"""Lightweight YOLOv8s ONNX multi-food detector using pure OpenCV + onnxruntime."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps


@dataclass(frozen=True)
class DetectedFoodBox:
    class_id: int
    label: str
    score: float
    bbox_xyxy_norm: list[float]  # [x1, y1, x2, y2] in [0, 1]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class YOLOv8ONNXDetector:
    """Zero-ultralytics YOLOv8 ONNX inference runtime for CPU/edge deployment."""

    def __init__(self, onnx_path: Path, metadata_path: Path | None = None, img_size: int = 640) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        self.img_size = img_size
        self.session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.names: list[str] = []
        meta_file = metadata_path or self.onnx_path.with_suffix(".json")
        if meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            self.names = [str(n) for n in meta.get("names", [])]

    def detect(
        self,
        image: Image.Image,
        *,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_detections: int = 20,
    ) -> list[DetectedFoodBox]:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.uint8)
        orig_h, orig_w = rgb.shape[:2]

        # Letterbox resize to preserve aspect ratio cleanly
        scale = min(self.img_size / orig_w, self.img_size / orig_h)
        new_w, new_h = int(round(orig_w * scale)), int(round(orig_h * scale))
        resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.img_size, self.img_size, 3), 114, dtype=np.uint8)
        pad_x = (self.img_size - new_w) // 2
        pad_y = (self.img_size - new_h) // 2
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

        blob = (canvas.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        raw = self.session.run(None, {self.input_name: blob})[0]
        preds = np.asarray(raw, dtype=np.float32)
        if preds.ndim == 3:
            preds = preds[0]
        # Ultralytics YOLOv8 ONNX output shape is (4 + num_classes, num_anchors)
        if self.names and preds.shape[0] == 4 + len(self.names):
            preds = preds.T
        elif preds.shape[0] < preds.shape[1]:
            preds = preds.T
        if preds.shape[1] < 5:
            return []

        boxes_xywh = preds[:, :4]
        cls_scores = preds[:, 4:]
        class_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(cls_scores.shape[0]), class_ids]
        keep = scores >= conf_threshold
        if not np.any(keep):
            return []

        boxes_xywh = boxes_xywh[keep]
        class_ids = class_ids[keep]
        scores = scores[keep]

        # Convert center-xywh in letterbox coords -> xywh top-left for OpenCV NMS
        cx, cy, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
        x1 = (cx - bw / 2.0 - pad_x) / scale
        y1 = (cy - bh / 2.0 - pad_y) / scale
        w_px = bw / scale
        h_px = bh / scale

        nms_boxes = np.stack([x1, y1, w_px, h_px], axis=1).tolist()
        idxs = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), conf_threshold, iou_threshold)
        if len(idxs) == 0:
            return []

        flat = [int(i[0]) if hasattr(i, "__len__") else int(i) for i in idxs]
        flat = sorted(flat, key=lambda idx: float(scores[idx]), reverse=True)[:max_detections]

        detections: list[DetectedFoodBox] = []
        for idx in flat:
            bx1 = float(np.clip(x1[idx] / orig_w, 0.0, 1.0))
            by1 = float(np.clip(y1[idx] / orig_h, 0.0, 1.0))
            bx2 = float(np.clip((x1[idx] + w_px[idx]) / orig_w, 0.0, 1.0))
            by2 = float(np.clip((y1[idx] + h_px[idx]) / orig_h, 0.0, 1.0))
            cid = int(class_ids[idx])
            lbl = self.names[cid] if 0 <= cid < len(self.names) else f"class_{cid}"
            detections.append(
                DetectedFoodBox(
                    class_id=cid,
                    label=lbl,
                    score=round(float(scores[idx]), 4),
                    bbox_xyxy_norm=[round(bx1, 4), round(by1, 4), round(bx2, 4), round(by2, 4)],
                )
            )
        return detections
