"""Unit tests for unified MyOwnCalPipeline and upgraded ML-capable food_gate."""
from __future__ import annotations

import numpy as np
from PIL import Image

from ml.pipeline_integration import MyOwnCalPipeline, PipelineConfig
from ml.validation.food_gate import evaluate_food_image


def _make_sample_plate_image() -> Image.Image:
    arr = np.full((320, 320, 3), 235, dtype=np.uint8)
    # Draw crisp non-blank circles mimicking textured food items
    y, x = np.ogrid[:320, :320]
    mask1 = (x - 120) ** 2 + (y - 160) ** 2 <= 45 ** 2
    mask2 = (x - 210) ** 2 + (y - 160) ** 2 <= 38 ** 2
    arr[mask1] = [210, 120, 40]
    arr[mask2] = [240, 235, 220]
    # Add fine noise so contrast & blur variance pass quality checks
    rng = np.random.default_rng(7)
    arr = np.clip(arr.astype(np.int16) + rng.integers(-12, 13, size=arr.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def test_food_gate_ml_probability_rejection_and_ambiguity() -> None:
    im = _make_sample_plate_image()
    non_food = evaluate_food_image(im, food_probability=0.12)
    assert non_food.accepted is False
    assert non_food.status == "no_food_detected"
    assert non_food.classifier_backend == "ml_classifier"

    ambig = evaluate_food_image(im, food_probability=0.45)
    assert ambig.accepted is True
    assert ambig.status == "ambiguous_food"
    assert ambig.classifier_backend == "ml_classifier"

    food = evaluate_food_image(im, food_probability=0.92)
    assert food.accepted is True
    assert food.status == "food_candidate"
    assert food.classifier_backend == "ml_classifier"


def test_pipeline_short_circuits_non_food_before_vlm() -> None:
    called = {"vlm": False}

    def fake_vlm(_im: Image.Image) -> dict:
        called["vlm"] = True
        return {"foods": []}

    pipe = MyOwnCalPipeline(PipelineConfig())
    out = pipe.analyze_meal_photo(_make_sample_plate_image(), [], vlm_observer=fake_vlm, food_probability=0.05)
    assert out["status"] == "no_food_detected"
    assert called["vlm"] is False
    assert out["nutrition_totals"] is None
    assert out["requires_user_confirmation"] is True


def test_pipeline_full_flow_with_deterministic_nutrition() -> None:
    catalog = [
        {"id": "food_005", "name": "Idli"},
        {"id": "food_055", "name": "Carrot Poriyal"},
    ]
    obs = {
        "foods": [
            {"name": "idli", "pieces_visible": 2, "visible_ingredients": ["rice cake"], "status": "observed"},
            {"name": "poriyal", "pieces_visible": None, "visible_ingredients": ["carrot", "coconut"], "status": "observed"},
        ],
        "unknown_food": False,
    }

    def fake_calc(items: list[dict]) -> dict:
        return {"item_count": len(items), "energy_kcal": 180.0, "vitamin_c_mg": None}

    pipe = MyOwnCalPipeline()
    out = pipe.analyze_meal_photo(
        _make_sample_plate_image(),
        catalog,
        visual_observation=obs,
        food_probability=0.95,
        nutrition_calculator=fake_calc,
    )
    assert out["status"] == "candidates_ready"
    assert len(out["recognized_items"]) == 2
    assert out["recognized_items"][1]["refined_name"] == "carrot_poriyal"
    assert out["nutrition_totals"]["energy_kcal"] == 180.0
    assert out["nutrition_totals"]["vitamin_c_mg"] is None
    assert out["requires_user_confirmation"] is True
    assert "model_versions" in out
