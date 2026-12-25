"""Lightweight ResNet-18 ONNX plate-mass regressor (Nutrition5k RGB-only and RGB+depth)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps


@dataclass(frozen=True)
class PlateMassPrediction:
    estimated_total_plate_grams: float
    uncertainty_std_grams: float | None
    mode: str  # "rgb_only" | "rgb_plus_depth"
    mass_scope: str = "total_plate_mass_NOT_single_dish"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ONNXPlateMassRegressor:
    """CPU/edge ONNX inference wrapper for Nutrition5k plate-mass regression models."""

    def __init__(self, onnx_path: Path, metadata_path: Path | None = None) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        self.session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        meta_file = metadata_path or self.onnx_path.with_suffix(".json")
        self.meta: dict[str, Any] = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        self.mode = str(self.meta.get("mode", "rgb_only"))
        self.img_size = int(self.meta.get("img_size", 224))
        self.channels = int(self.meta.get("channels", 3))
        norm = self.meta.get("normalization") or {}
        self.mean = np.array(norm.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
        self.std = np.array(norm.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)
        t_metrics = self.meta.get("test_metrics") or {}
        raw_std = t_metrics.get("residual_std_g")
        self.residual_std_g: float | None = float(raw_std) if isinstance(raw_std, (int, float)) else None

    def predict(self, rgb_image: Image.Image, depth_image: Image.Image | None = None) -> PlateMassPrediction:
        rgb = ImageOps.exif_transpose(rgb_image).convert("RGB").resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        arr = (np.asarray(rgb, dtype=np.float32) / 255.0 - self.mean) / self.std
        if self.channels == 4:
            if depth_image is None:
                raise ValueError("RGB+depth model requires depth_image input")
            d = depth_image.resize((self.img_size, self.img_size), Image.Resampling.NEAREST)
            d_arr = np.clip(np.asarray(d, dtype=np.float32) / 10000.0, 0.0, 1.0)[..., None]
            x = np.concatenate([arr, d_arr], axis=-1)
        else:
            x = arr
        blob = x.transpose(2, 0, 1)[None, ...].astype(np.float32)
        out = self.session.run(None, {self.input_name: blob})[0]
        grams = max(0.0, float(np.asarray(out).ravel()[0]))
        return PlateMassPrediction(
            estimated_total_plate_grams=round(grams, 1),
            uncertainty_std_grams=round(self.residual_std_g, 1) if self.residual_std_g is not None else None,
            mode=self.mode,
        )
