"""Tests for Phase 8 non-food/clarity gate, Phase 9 multilingual voice & edit commands, and Phase 10 OCR/ASR."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from backend.app.logging_methods import parse_meal_transcript
from ml.validation.food_gate import MSG_NO_FOOD, MSG_UNCLEAR, evaluate_food_image


def test_food_gate_rejects_blank_and_empty_plate_and_accepts_food():
    blank = Image.new("RGB", (200, 200), (128, 128, 128))
    res_blank = evaluate_food_image(blank)
    assert res_blank.accepted is False
    assert res_blank.status == "unclear_image"
    assert res_blank.user_message == MSG_UNCLEAR

    empty_plate = Image.new("RGB", (320, 320), (190, 190, 190))
    draw = ImageDraw.Draw(empty_plate)
    draw.ellipse((30, 30, 290, 290), fill=(245, 245, 245), outline=(140, 140, 140), width=3)
    res_empty = evaluate_food_image(empty_plate)
    assert res_empty.accepted is False
    assert res_empty.status == "no_food_detected"
    assert res_empty.user_message == MSG_NO_FOOD

    # Uncertain food must NOT be rejected
    res_amb = evaluate_food_image(empty_plate, visual_observation={"foods": [{"name": "curry", "status": "uncertain"}], "unknown_food": False})
    assert res_amb.accepted is True
    assert res_amb.status == "ambiguous_food"

    # Real Commons photo check if present
    idli_candidates = list(Path("D:/myowncalorie/datasets/raw/commons_sharealike_research/idli").rglob("*.jpg"))
    if idli_candidates:
        with Image.open(idli_candidates[0]) as im:
            res_real = evaluate_food_image(im)
        assert res_real.accepted is True


def test_multilingual_voice_parsing_and_edit_commands():
    catalog = [
        {"id": "food_005", "name": "Idli (steamed rice-lentil cake)"},
        {"id": "food_035", "name": "Plain Dosa"},
        {"id": "food_007", "name": "Sambar (lentil vegetable stew)"},
        {"id": "food_079", "name": "Medu Vada"},
    ]
    en = parse_meal_transcript("I had three idlis and one vada for breakfast", catalog)
    assert en["meal_type"] == "breakfast"
    assert len(en["matched_items"]) == 2
    assert en["matched_items"][0]["quantity"] == 3.0
    assert en["matched_items"][0]["food_id"] == "food_005"

    ta = parse_meal_transcript("மூன்று இட்லி, ஒரு வடை", catalog)
    assert len(ta["matched_items"]) == 2
    assert ta["matched_items"][0]["quantity"] == 3.0

    ml = parse_meal_transcript("രണ്ട് ദോശ and സാമ്പാർ", catalog)
    assert len(ml["matched_items"]) == 2
    assert ml["matched_items"][0]["food_id"] == "food_035"
    assert ml["matched_items"][1]["food_id"] == "food_007"

    rem = parse_meal_transcript("remove one idli", catalog)
    assert rem["edit_command"]["action"] == "remove"
    assert rem["edit_command"]["quantity"] == 1.0

    chg = parse_meal_transcript("change the quantity of idli to 2 pieces", catalog)
    assert chg["edit_command"]["action"] == "update_quantity"
    assert chg["edit_command"]["quantity"] == 2.0
    assert chg["edit_command"]["unit"] == "piece"
