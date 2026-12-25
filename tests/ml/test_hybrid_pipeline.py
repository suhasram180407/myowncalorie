"""Tests for the hybrid photo-to-nutrition orchestrator."""
from __future__ import annotations

from PIL import Image, ImageDraw

from ml.vlm.hybrid_pipeline import run_hybrid_meal_analysis


def test_hybrid_pipeline_combines_segmentation_ingredients_portion_and_matching():
    img = Image.new("RGB", (320, 320), (235, 235, 235))
    draw = ImageDraw.Draw(img)
    draw.ellipse((30, 30, 290, 290), fill=(245, 245, 245), outline=(190, 190, 190), width=3)
    draw.ellipse((80, 90, 150, 160), fill=(230, 230, 220))
    draw.ellipse((175, 100, 245, 170), fill=(210, 100, 30))

    obs = {
        "foods": [
            {"name": "idli", "visible_ingredients": ["steamed batter"], "pieces_visible": 2, "status": "observed"},
            {"name": "poriyal", "visible_ingredients": ["grated carrot", "mustard seeds"], "status": "observed"},
        ],
        "unknown_food": False,
    }
    catalog = [
        {"id": "food_005", "name": "Idli (steamed rice-lentil cake)"},
        {"id": "food_055", "name": "Carrot Poriyal"},
    ]
    res = run_hybrid_meal_analysis(img, obs, catalog, plate_diameter_cm=26.0)
    assert res["status"] == "candidates_ready"
    assert len(res["recognized_items"]) == 2
    assert res["recognized_items"][0]["catalog_match"]["food_id"] == "food_005"
    assert res["recognized_items"][0]["portion_estimate"]["estimated_grams"] == 110.0
    assert res["recognized_items"][1]["refined_name"] == "carrot_poriyal"
    assert res["recognized_items"][1]["catalog_match"]["food_id"] == "food_055"


def test_hybrid_pipeline_handles_empty_plate():
    img = Image.new("RGB", (200, 200), (240, 240, 240))
    res = run_hybrid_meal_analysis(img, {"foods": [], "unknown_food": True}, [])
    assert res["status"] == "no_food_detected"
    assert res["recognized_items"] == []
