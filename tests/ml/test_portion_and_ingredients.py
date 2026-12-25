"""Tests for portion estimation and visible ingredient intelligence."""
from __future__ import annotations

from ml.ingredient_recognition.analyzer import analyze_ingredients, disambiguate_poriyal
from ml.portion_estimation.estimator import estimate_portion, evaluate_portion_predictions


def test_countable_and_continuous_portion_estimation():
    idli = estimate_portion("idli", piece_count=3)
    assert idli.estimated_grams == 165.0
    assert idli.suggested_unit == "piece"
    assert idli.suggested_quantity == 3.0
    assert idli.uncertainty_low_g < idli.estimated_grams < idli.uncertainty_high_g

    rice_geom = estimate_portion("plain_white_rice", plate_area_fraction=0.30, plate_diameter_cm=26.0)
    assert rice_geom.scale_calibrated is True
    assert rice_geom.estimation_method == "segmentation_plate_geometry"
    assert 80.0 < rice_geom.estimated_grams < 200.0

    rice_prior = estimate_portion("plain_white_rice")
    assert rice_prior.scale_calibrated is False
    assert rice_prior.estimated_grams == 158.0


def test_portion_metrics():
    metrics = evaluate_portion_predictions([100.0, 200.0], [110.0, 180.0])
    assert metrics["count"] == 2
    assert metrics["mae_g"] == 15.0
    assert metrics["rmse_g"] > 15.0


def test_poriyal_disambiguation_and_hidden_ingredient_separation():
    assert disambiguate_poriyal("poriyal", ["grated carrot", "mustard seeds"]) == "carrot_poriyal"
    assert disambiguate_poriyal("poriyal", ["carrot", "green beans"]) == "mixed_vegetable_poriyal"

    intel = analyze_ingredients(
        "poriyal",
        ["chopped green beans", "grated coconut", "oil", "salt"],
        recipe_ingredients=["green beans", "grated coconut", "mustard seeds", "oil", "salt"],
    )
    assert intel.refined_dish_name == "beans_poriyal"
    assert "oil" not in [x.lower() for x in intel.visually_observed]
    assert "salt" not in [x.lower() for x in intel.visually_observed]
    assert "mustard seeds" in intel.inferred_from_recipe
    assert len(intel.unknown_or_inaccessible) >= 2
