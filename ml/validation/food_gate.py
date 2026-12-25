"""Pre-recognition image quality and food-relevance rejection gate."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from ml.food_segmentation.segmenter import segment_food_regions

MSG_NO_FOOD = "No food detected. Please capture or upload a food photograph."
MSG_UNCLEAR = "This image is unclear. Try taking another photograph."

NON_FOOD_TERMS = {
    "empty plate", "plate", "bowl", "spoon", "fork", "cutlery", "person", "face",
    "human", "chair", "table", "furniture", "laptop", "phone", "smartphone",
    "electronics", "car", "vehicle", "street", "mountain", "sky", "tree", "scenery",
    "room", "wall", "floor", "hand",
}


@dataclass(frozen=True)
class GateResult:
    accepted: bool
    status: str  # "food_candidate" | "ambiguous_food" | "no_food_detected" | "unclear_image"
    user_message: str
    reasons: list[str]
    metrics: dict[str, Any]
    classifier_backend: str = "opencv_heuristic_fallback"
    food_probability: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_onnx_food_classifier(model_path: str | Path) -> Any | None:
    """Load a trained MobileNetV3/EfficientNet-B0 ONNX food-vs-nonfood classifier when present."""
    from pathlib import Path as _Path
    p = _Path(model_path)
    if not p.exists():
        return None
    try:
        import onnxruntime as ort
        return ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    except Exception:
        return None


def predict_food_probability_onnx(session: Any, rgb_image: Image.Image, input_size: int = 224) -> float:
    """Return calibrated food probability in [0, 1] from an ONNX binary food/non-food model."""
    resized = rgb_image.resize((input_size, input_size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    chw = ((arr - mean) / std).transpose(2, 0, 1)[None, ...]
    inp_name = session.get_inputs()[0].name
    out = session.run(None, {inp_name: chw})[0]
    logits = np.asarray(out, dtype=np.float64).reshape(-1)
    if logits.size == 1:
        prob = 1.0 / (1.0 + np.exp(-float(logits[0])))
    else:
        ex = np.exp(logits - np.max(logits))
        probs = ex / np.sum(ex)
        # Class index 0 = food or 1 = food depending on exported metadata; default index 0=food, 1=non_food or binary sigmoid
        prob = float(probs[1]) if probs.size == 2 else float(probs[0])
    return round(float(prob), 4)


def evaluate_food_image(
    image: Image.Image,
    *,
    visual_observation: dict[str, Any] | None = None,
    food_probability: float | None = None,
    food_threshold: float = 0.55,
    ambiguous_low_threshold: float = 0.35,
    onnx_session: Any | None = None,
    min_side: int = 100,
    min_blur_var: float = 18.0,
    min_brightness: float = 18.0,
    max_brightness: float = 248.0,
    min_contrast_std: float = 8.0,
) -> GateResult:
    """Validate image clarity and food presence before recognition or nutrition math."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    w, h = rgb.size
    small = np.asarray(rgb.resize((min(320, w), min(320, h))), dtype=np.uint8)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)

    mean_bright = float(gray.mean())
    std_contrast = float(gray.std())
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    hsv_sat_mean = float(cv2.cvtColor(small, cv2.COLOR_RGB2HSV)[:, :, 1].mean())

    metrics = {
        "width": w,
        "height": h,
        "mean_brightness": round(mean_bright, 2),
        "contrast_std": round(std_contrast, 2),
        "blur_laplacian_var": round(lap_var, 2),
        "saturation_mean": round(hsv_sat_mean, 2),
    }

    unclear_reasons = []
    if min(w, h) < min_side:
        unclear_reasons.append("resolution_too_low")
    if std_contrast < min_contrast_std:
        unclear_reasons.append("blank_or_low_contrast")
    if mean_bright < min_brightness:
        unclear_reasons.append("too_dark")
    if mean_bright > max_brightness:
        unclear_reasons.append("overexposed")
    if lap_var < min_blur_var and std_contrast >= min_contrast_std:
        unclear_reasons.append("excessive_blur")

    if unclear_reasons:
        return GateResult(False, "unclear_image", MSG_UNCLEAR, unclear_reasons, metrics, classifier_backend="image_quality_check")

    # 1. Trained ML food-vs-nonfood classifier (ONNX or precomputed calibrated probability)
    prob = food_probability
    if prob is None and onnx_session is not None:
        prob = predict_food_probability_onnx(onnx_session, rgb)
    if prob is not None:
        metrics["food_probability"] = prob
        if prob < ambiguous_low_threshold:
            return GateResult(False, "no_food_detected", MSG_NO_FOOD, ["ml_non_food_below_threshold"], metrics, classifier_backend="ml_classifier", food_probability=prob)
        if prob < food_threshold:
            return GateResult(True, "ambiguous_food", "Food may be present, but confidence is low. Please retake or confirm.", ["ml_ambiguous_food_probability"], metrics, classifier_backend="ml_classifier", food_probability=prob)
        if visual_observation is None:
            return GateResult(True, "food_candidate", "Food candidate detected.", [], metrics, classifier_backend="ml_classifier", food_probability=prob)

    # 2. Check explicit VLM observation if available
    if visual_observation is not None:
        foods = visual_observation.get("foods") or []
        unknown_flag = bool(visual_observation.get("unknown_food", False))
        names = [str(f.get("name", "")).strip().lower() for f in foods if isinstance(f, dict)]
        if (not foods and unknown_flag) or (names and all(n in NON_FOOD_TERMS for n in names)):
            return GateResult(False, "no_food_detected", MSG_NO_FOOD, ["non_food_observation"], metrics, classifier_backend="vlm_observation", food_probability=prob)
        if foods and any(f.get("status") == "uncertain" for f in foods if isinstance(f, dict)):
            return GateResult(True, "ambiguous_food", "Food appears present, but exact identity is uncertain. Please confirm.", ["uncertain_visual_identity"], metrics, classifier_backend="vlm_observation", food_probability=prob)
        if foods:
            return GateResult(True, "food_candidate", "Food candidate detected.", [], metrics, classifier_backend="vlm_observation", food_probability=prob)

    # 3. Heuristic fallback via plate-aware segmentation when no ML classifier or VLM observation is loaded.
    # NOTE: Cannot reliably reject portraits/objects; replace with trained MobileNetV3/EfficientNet-B0 ONNX model.
    seg = segment_food_regions(rgb, max_dim=320, min_area_fraction=0.015)
    metrics["segmented_regions"] = len(seg.regions)
    metrics["plate_detected"] = seg.plate_circle_xyr is not None

    if len(seg.regions) == 0:
        return GateResult(False, "no_food_detected", MSG_NO_FOOD, ["no_segmented_food_regions"], metrics, classifier_backend="opencv_heuristic_fallback")

    return GateResult(
        True,
        "food_candidate",
        "Food candidate detected.",
        ["heuristic_fallback_only_ml_classifier_not_loaded"],
        metrics,
        classifier_backend="opencv_heuristic_fallback",
    )
