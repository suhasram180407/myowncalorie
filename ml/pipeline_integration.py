"""Unified model-integration interface chaining all MyOwnCal AI stages cleanly.

Pipeline stages:
  1. Image quality & food-vs-nonfood ML gate (`ml.validation.food_gate`)
  2. Multi-food detection & segmentation (`ml.food_segmentation.segmenter` / trained YOLO)
  3. VLM recognition (Qwen3-VL-2B pretrained or promoted LoRA adapter)
  4. Visible ingredient intelligence (`ml.ingredient_recognition.analyzer`)
  5. Portion & weight estimation (piece count / plate geometry / learned regressor)
  6. Regional catalog & recipe matching (`nutrition.matching`)
  7. Deterministic nutrition calculation hook (never VLM-invented numbers)
  8. Model version tracking, promotion gate, and safe rollback metadata
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from ml.food_segmentation.segmenter import segment_food_regions
from ml.ingredient_recognition.analyzer import analyze_ingredients
from ml.portion_estimation.estimator import estimate_portion
from ml.validation.food_gate import evaluate_food_image, load_onnx_food_classifier
from nutrition.matching import match_food_candidates


@dataclass(frozen=True)
class ModelVersions:
    food_gate: str = "untrained_opencv_fallback"
    detector: str = "opencv_watershed_baseline"
    segmenter: str = "opencv_watershed_baseline"
    vlm: str = "Qwen/Qwen3-VL-2B-Instruct@89644892"
    portion_regressor: str = "heuristic_piece_and_area_prior"
    nutrition_engine: str = "deterministic_usda_v2"


@dataclass
class PipelineConfig:
    food_gate_onnx_path: Path | None = None
    yolo_onnx_path: Path | None = None
    segformer_dir: Path | None = None
    portion_rgb_onnx_path: Path | None = None
    portion_rgbd_onnx_path: Path | None = None
    food_threshold: float = 0.68
    ambiguous_low_threshold: float = 0.48
    plate_diameter_cm: float | None = None
    versions: ModelVersions = field(default_factory=ModelVersions)


class MyOwnCalPipeline:
    """Clean orchestration interface decoupled from HTTP handlers and specific checkpoints."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()
        self._food_gate_sess = (
            load_onnx_food_classifier(self.config.food_gate_onnx_path)
            if self.config.food_gate_onnx_path
            else None
        )
        self._yolo_detector = None
        if self.config.yolo_onnx_path and self.config.yolo_onnx_path.exists():
            from ml.food_detection.yolo_onnx import YOLOv8ONNXDetector
            self._yolo_detector = YOLOv8ONNXDetector(self.config.yolo_onnx_path)
        self._segformer = None
        if self.config.segformer_dir and (self.config.segformer_dir / "config.json").exists():
            from ml.food_segmentation.segformer_runner import SegFormerIngredientSegmenter
            self._segformer = SegFormerIngredientSegmenter(self.config.segformer_dir)
        self._portion_reg = None
        if self.config.portion_rgb_onnx_path and self.config.portion_rgb_onnx_path.exists():
            from ml.portion_estimation.onnx_regressor import ONNXPlateMassRegressor
            self._portion_reg = ONNXPlateMassRegressor(self.config.portion_rgb_onnx_path)
        self._portion_rgbd_reg = None
        if self.config.portion_rgbd_onnx_path and self.config.portion_rgbd_onnx_path.exists():
            from ml.portion_estimation.onnx_regressor import ONNXPlateMassRegressor
            self._portion_rgbd_reg = ONNXPlateMassRegressor(self.config.portion_rgbd_onnx_path)

    def active_versions(self) -> dict[str, str]:
        v = asdict(self.config.versions)
        if self._food_gate_sess is not None and self.config.food_gate_onnx_path:
            v["food_gate"] = f"onnx:{self.config.food_gate_onnx_path.name}"
        if self._yolo_detector is not None and self.config.yolo_onnx_path:
            v["detector"] = f"onnx:{self.config.yolo_onnx_path.name}"
        if self._segformer is not None and self.config.segformer_dir:
            v["segmenter"] = f"segformer:{self.config.segformer_dir.name}"
        if self._portion_reg is not None and self.config.portion_rgb_onnx_path:
            v["portion_regressor"] = f"onnx:{self.config.portion_rgb_onnx_path.name}"
        elif self._portion_rgbd_reg is not None and self.config.portion_rgbd_onnx_path:
            v["portion_regressor"] = f"onnx:{self.config.portion_rgbd_onnx_path.name}"
        return v

    def analyze_meal_photo(
        self,
        image: Image.Image,
        catalog: list[dict[str, Any]],
        *,
        depth_image: Image.Image | None = None,
        vlm_observer: Callable[[Image.Image], dict[str, Any]] | None = None,
        visual_observation: dict[str, Any] | None = None,
        food_probability: float | None = None,
        nutrition_calculator: Callable[[list[dict[str, Any]]], dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run the full gated meal-analysis pipeline with explicit uncertainty and provenance."""
        # Stage 1: Image clarity + ML food-vs-nonfood gate (pre-VLM short-circuit on clear rejections)
        gate = evaluate_food_image(
            image,
            food_probability=food_probability,
            food_threshold=self.config.food_threshold,
            ambiguous_low_threshold=self.config.ambiguous_low_threshold,
            onnx_session=self._food_gate_sess,
        )
        if not gate.accepted:
            return {
                "status": gate.status,
                "user_message": gate.user_message,
                "gate": gate.to_dict(),
                "recognized_items": [],
                "nutrition_totals": None,
                "requires_user_confirmation": True,
                "model_versions": self.active_versions(),
            }

        # Stage 2: Food-region localization (YOLOv8s ONNX), semantic ingredient seg (SegFormer-B0), and plate mass
        yolo_detections = [d.to_dict() for d in self._yolo_detector.detect(image)] if self._yolo_detector is not None else []
        ingredient_segmentation = self._segformer.predict(image).to_dict() if self._segformer is not None else None
        if depth_image is not None and self._portion_rgbd_reg is not None:
            plate_mass_estimate = self._portion_rgbd_reg.predict(image, depth_image=depth_image).to_dict()
        elif self._portion_reg is not None:
            plate_mass_estimate = self._portion_reg.predict(image).to_dict()
        else:
            plate_mass_estimate = None
        seg = segment_food_regions(image)

        # Stage 3: VLM recognition (explicitly passed or observer callable)
        obs = visual_observation
        if obs is None and vlm_observer is not None:
            obs = vlm_observer(image)
        if obs is None:
            return {
                "status": "awaiting_vlm_recognition",
                "user_message": "Food photo passed quality checks. Run recognition or search foods manually.",
                "gate": gate.to_dict(),
                "yolo_detections": yolo_detections,
                "ingredient_segmentation": ingredient_segmentation,
                "plate_mass_estimate": plate_mass_estimate,
                "segmentation": seg.to_summary_dict(),
                "recognized_items": [],
                "nutrition_totals": None,
                "requires_user_confirmation": True,
                "model_versions": self.active_versions(),
            }

        # Re-run food gate with VLM observation when ML classifier isn't loaded
        if gate.classifier_backend != "ml_classifier":
            gate = evaluate_food_image(image, visual_observation=obs)
            if not gate.accepted:
                return {
                    "status": gate.status,
                    "user_message": gate.user_message,
                    "gate": gate.to_dict(),
                    "segmentation": seg.to_summary_dict(),
                    "recognized_items": [],
                    "nutrition_totals": None,
                    "requires_user_confirmation": True,
                    "model_versions": self.active_versions(),
                }

        # Stages 4–6: Ingredient intelligence, portion estimation, catalog matching
        sorted_regions = sorted(seg.regions, key=lambda r: r.area_px, reverse=True)
        recognized_items: list[dict[str, Any]] = []
        calc_inputs: list[dict[str, Any]] = []

        for idx, food in enumerate(obs.get("foods") or []):
            raw_name = str(food.get("name", "")).strip()
            vis_ings = list(food.get("visible_ingredients") or [])
            pieces = food.get("pieces_visible")

            intel = analyze_ingredients(raw_name, vis_ings)
            refined = intel.refined_dish_name
            region = sorted_regions[idx] if idx < len(sorted_regions) else None
            portion = estimate_portion(
                refined,
                piece_count=pieces,
                plate_area_fraction=(region.plate_area_fraction or region.area_fraction) if region else None,
                plate_diameter_cm=self.config.plate_diameter_cm,
            )
            match = match_food_candidates(refined.replace("_", " "), catalog)
            item = {
                "raw_name": raw_name,
                "refined_name": refined,
                "catalog_match": match["matched"],
                "alternatives": match["alternatives"],
                "supported_in_catalog": match["supported"],
                "ingredient_intelligence": intel.to_dict(),
                "portion_estimate": portion.to_dict(),
                "region_bbox_norm": region.bbox_norm if region else None,
                "requires_user_confirmation": (not match["supported"]) or food.get("status") != "observed",
            }
            recognized_items.append(item)
            if match["supported"] and match["matched"] and portion.estimated_grams is not None:
                calc_inputs.append({
                    "food_id": match["matched"]["food_id"],
                    "grams": portion.estimated_grams,
                })

        # Stage 7: Deterministic nutrition calculation (missing nutrients stay null)
        nutrition_totals = (
            nutrition_calculator(calc_inputs)
            if (nutrition_calculator is not None and calc_inputs)
            else None
        )

        return {
            "status": "candidates_ready" if recognized_items else "no_food_detected",
            "user_message": (
                "Review recognized dishes and estimated portions before saving."
                if recognized_items
                else "No food detected. Please capture or upload a food photograph."
            ),
            "gate": gate.to_dict(),
            "yolo_detections": yolo_detections,
            "ingredient_segmentation": ingredient_segmentation,
            "plate_mass_estimate": plate_mass_estimate,
            "segmentation": seg.to_summary_dict(),
            "recognized_items": recognized_items,
            "nutrition_totals": nutrition_totals,
            "requires_user_confirmation": True,
            "model_versions": self.active_versions(),
        }
