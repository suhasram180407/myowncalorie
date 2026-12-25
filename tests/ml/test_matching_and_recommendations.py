"""Tests for regional food-to-catalogue matching and allergy-safe recommendations."""
from __future__ import annotations

from nutrition.matching import match_food_candidates
from nutrition.recommendations import generate_food_recommendations


def test_regional_alias_matching_and_unknown_rejection():
    catalog = [
        {"id": "food_005", "name": "Idli (steamed rice-lentil cake)"},
        {"id": "food_007", "name": "Sambar (lentil vegetable stew)"},
        {"id": "food_055", "name": "Carrot Poriyal"},
        {"id": "food_079", "name": "Medu Vada"},
    ]
    m1 = match_food_candidates("uzhunnu vada", catalog)
    assert m1["supported"] is True
    assert m1["matched"]["food_id"] == "food_079"

    m2 = match_food_candidates("sambhar", catalog)
    assert m2["supported"] is True
    assert m2["matched"]["food_id"] == "food_007"

    m3 = match_food_candidates("chocolate lava cake", catalog)
    assert m3["supported"] is False
    assert m3["matched"] is None


def test_recommendations_respect_allergies_and_history_gate():
    catalog = [
        {"id": "food_032", "name": "Hard-boiled egg", "ingredients": ["egg"], "nutrients": {"protein_g": 6.3, "fiber_g": 0.0}},
        {"id": "food_007", "name": "Sambar", "ingredients": ["toor dal", "carrot"], "nutrients": {"protein_g": 4.2, "fiber_g": 3.5}},
    ]
    early = generate_food_recommendations(
        daily_averages={"protein_g": 30.0},
        goals={"protein_g": 60.0},
        logged_days=2,
        catalog_items=catalog,
    )
    assert early["status"] == "insufficient_history"
    assert early["recommendations"] == []

    safe = generate_food_recommendations(
        daily_averages={"protein_g": 35.0, "fiber_g": 12.0},
        goals={"protein_g": 60.0, "fiber_g": 25.0},
        logged_days=4,
        catalog_items=catalog,
        allergies=["egg"],
    )
    assert len(safe["recommendations"]) >= 1
    assert all(r["food_id"] != "food_032" for r in safe["recommendations"])
