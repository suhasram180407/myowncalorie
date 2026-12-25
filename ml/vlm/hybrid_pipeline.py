"""End-to-end hybrid photo-to-nutrition pipeline orchestrator.

Combines:
1. OpenCV plate-aware multi-food segmentation (regions, masks, plate circle)
2. VLM structured food & visible-ingredient observations (or supplied observations)
3. Ingredient intelligence (poriyal disambiguation, visible vs inferred vs hidden)
4. Portion & weight estimation with explicit uncertainty bounds
5. Regional food-to-catalogue matching
"""
from __future__ import annotations

from typing import Any
from PIL import Image

from ml.food_segmentation.segmenter import segment_food_regions
from ml.ingredient_recognition.analyzer import analyze_ingredients
from ml.portion_estimation.estimator import estimate_portion
from nutrition.matching import match_food_candidates


def run_hybrid_meal_analysis(
    image: Image.Image,
    visual_observation: dict[str, Any],
    catalog: list[dict[str, Any]],
    *,
    plate_diameter_cm: float | None = None,
) -> dict[str, Any]:
    """Combine segmentation, VLM observation, ingredient analysis, portion, and catalog match."""
    seg = segment_food_regions(image)
    foods_raw = visual_observation.get("foods", [])
    unknown_food = bool(visual_observation.get("unknown_food", False))

    if unknown_food or not foods_raw:
        return {
            "status": "no_food_detected",
            "segmentation": seg.to_summary_dict(),
            "recognized_items": [],
            "requires_user_confirmation": True,
            "uncertainty_note": "No edible food confidently detected; verify manually.",
        }

    recognized_items: list[dict[str, Any]] = []
    # Pair detected regions by order/area as heuristic localization when per-box VLM isn't available
    sorted_regions = sorted(seg.regions, key=lambda r: r.area_px, reverse=True)

    for idx, food in enumerate(foods_raw):
        raw_name = str(food.get("name", "")).strip()
        vis_ings = list(food.get("visible_ingredients") or [])
        pieces = food.get("pieces_visible")

        intel = analyze_ingredients(raw_name, vis_ings)
        refined_name = intel.refined_dish_name
        region = sorted_regions[idx] if idx < len(sorted_regions) else None

        portion = estimate_portion(
            refined_name,
            piece_count=pieces,
            plate_area_fraction=(region.plate_area_fraction or region.area_fraction) if region else None,
            plate_diameter_cm=plate_diameter_cm,
        )
        match = match_food_candidates(refined_name.replace("_", " "), catalog)

        recognized_items.append({
            "raw_name": raw_name,
            "refined_name": refined_name,
            "catalog_match": match["matched"],
            "alternatives": match["alternatives"],
            "supported_in_catalog": match["supported"],
            "ingredient_intelligence": intel.to_dict(),
            "portion_estimate": portion.to_dict(),
            "region_bbox_norm": region.bbox_norm if region else None,
            "requires_user_confirmation": not match["supported"] or food.get("status") != "observed",
        })

    return {
        "status": "candidates_ready",
        "segmentation": seg.to_summary_dict(),
        "recognized_items": recognized_items,
        "requires_user_confirmation": True,
        "uncertainty_note": (
            "Visual recognition and portion weights are uncalibrated estimates; "
            "confirm food identities and quantities before calculating or saving nutrition."
        ),
    }
