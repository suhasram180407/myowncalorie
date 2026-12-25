"""Tests for voice transcript parsing, nutrition label parsing, and barcode validation."""
from __future__ import annotations

import pytest

from backend.app.logging_methods import (
    lookup_barcode_openfoodfacts,
    parse_meal_transcript,
    parse_nutrition_label_text,
)


def test_parse_meal_transcript_matches_catalog():
    catalog = [
        {"id": "food_031", "name": "Plain white rice, cooked"},
        {"id": "food_032", "name": "Hard-boiled egg"},
        {"id": "food_033", "name": "Whole milk"},
    ]
    res = parse_meal_transcript("I had 2 boiled eggs, a cup of white rice and 1 cup milk", catalog)
    assert len(res["matched_items"]) == 3
    assert res["matched_items"][0]["food_id"] == "food_032"
    assert res["matched_items"][0]["quantity"] == 2.0
    assert res["matched_items"][1]["food_id"] == "food_031"
    assert res["matched_items"][1]["unit"] == "cup"
    assert res["matched_items"][2]["food_id"] == "food_033"


def test_parse_nutrition_label_text_preserves_missing_as_null():
    text = "Nutrition Facts\nServing size 30 g\nCalories 140 kcal\nProtein 4.5 g\nTotal Fat 5.0 g\nSodium 180 mg"
    parsed = parse_nutrition_label_text(text)
    assert parsed["basis"] == "per_serving"
    assert parsed["serving_size_g"] == 30.0
    assert parsed["nutrients"]["energy_kcal"] == 140.0
    assert parsed["nutrients"]["protein_g"] == 4.5
    assert parsed["nutrients"]["sodium_mg"] == 180.0
    assert parsed["nutrients"]["fiber_g"] is None


def test_barcode_validation_rejects_invalid_codes():
    with pytest.raises(ValueError, match="8 to 14"):
        lookup_barcode_openfoodfacts("abc123")
