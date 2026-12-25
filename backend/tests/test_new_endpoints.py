"""Tests for logging methods API, opt-in recognition preview, and South Indian recipes."""
from __future__ import annotations

import io
import os
from pathlib import Path
import sys

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
import pytest

os.environ.setdefault("DATABASE_URL", "sqlite:///D:/myowncalorie/myowncal.dev.db")
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.db import session
from backend.app.main import app
from backend.app.models import (
    Food,
    FoodCategory,
    Ingredient,
    IngredientNutrient,
    NutrientDefinition,
    Recipe,
    RecipeIngredient,
    ServingSize,
)


def _ensure_south_indian_seed():
    gen = app.dependency_overrides.get(session, session)()
    db = next(gen)
    try:
        if db.get(Food, "food_005") is None:
            if db.get(FoodCategory, "breakfast") is None:
                db.add(FoodCategory(id="breakfast", name="Breakfast"))
            if db.get(FoodCategory, "gravies") is None:
                db.add(FoodCategory(id="gravies", name="Gravies"))
            if db.get(NutrientDefinition, "energy_kcal") is None:
                db.add(NutrientDefinition(id="energy_kcal", unit="kcal"))
            if db.get(NutrientDefinition, "vitamin_c_mg") is None:
                db.add(NutrientDefinition(id="vitamin_c_mg", unit="mg"))
            if db.get(Ingredient, "usda-169756") is None:
                db.add(Ingredient(id="usda-169756", name="Rice, white, raw", source="https://api.nal.usda.gov/fdc/v1/food/169756"))
                db.flush()
                db.add(IngredientNutrient(ingredient_id="usda-169756", nutrient_id="energy_kcal", amount_per_100g=365.0))
                db.add(IngredientNutrient(ingredient_id="usda-169756", nutrient_id="vitamin_c_mg", amount_per_100g=0.0))
            if db.get(Ingredient, "usda-172436") is None:
                db.add(Ingredient(id="usda-172436", name="Pigeon peas, raw", source="https://api.nal.usda.gov/fdc/v1/food/172436"))
                db.flush()
                db.add(IngredientNutrient(ingredient_id="usda-172436", nutrient_id="energy_kcal", amount_per_100g=343.0))
                db.add(IngredientNutrient(ingredient_id="usda-172436", nutrient_id="vitamin_c_mg", amount_per_100g=0.0))
            db.flush()
            db.add(Food(id="food_005", name="Idli (steamed rice-lentil cake)", category_id="breakfast", status="reference_recipe"))
            db.add(Food(id="food_007", name="Sambar (lentil vegetable stew)", category_id="gravies", status="reference_recipe"))
            db.flush()
            db.add(ServingSize(food_id="food_005", unit="piece", grams=55.0, source="test"))
            db.add(ServingSize(food_id="food_007", unit="bowl", grams=150.0, source="test"))
            r1 = Recipe(food_id="food_005", preparation="homemade", version="v1", cooked_yield_g=100.0, source="USDA", method="steamed", uncertainty={})
            r2 = Recipe(food_id="food_007", preparation="homemade", version="v1", cooked_yield_g=100.0, source="USDA", method="boiled", uncertainty={})
            db.add_all([r1, r2])
            db.flush()
            db.add(RecipeIngredient(recipe_id=r1.id, ingredient_id="usda-169756", weight_g=50.0, retention={"energy_kcal": 1.0}))
            db.add(RecipeIngredient(recipe_id=r2.id, ingredient_id="usda-172436", weight_g=50.0, retention={"energy_kcal": 1.0}))
            db.commit()
    finally:
        try:
            next(gen)
        except StopIteration:
            pass


@pytest.fixture()
def auth_headers():
    _ensure_south_indian_seed()
    with TestClient(app) as client:
        email = "new_endpoints_test@example.com"
        pwd = "StrongPassword123!"
        reg = client.post("/api/v1/auth/register", json={"email": email, "password": pwd})
        if reg.status_code == 201:
            token = reg.json()["access_token"]
        else:
            login = client.post("/api/v1/auth/login", json={"email": email, "password": pwd})
            assert login.status_code == 200
            token = login.json()["access_token"]
        return {"Authorization": f"Bearer {token}"}


def test_voice_and_label_endpoints(auth_headers):
    with TestClient(app) as client:
        v = client.post(
            "/api/v1/logging/voice/parse",
            json={"transcript": "I had 2 idlis and 1 bowl of sambar"},
            headers=auth_headers,
        )
        assert v.status_code == 200
        body = v.json()
        assert len(body["matched_items"]) == 2
        assert body["matched_items"][0]["food_id"] == "food_005"
        assert body["matched_items"][1]["food_id"] == "food_007"

        lbl = client.post(
            "/api/v1/logging/label/parse",
            json={"ocr_text": "Per 100 g: Energy 250 kcal, Protein 8 g, Fat 4 g"},
            headers=auth_headers,
        )
        assert lbl.status_code == 200
        assert lbl.json()["basis"] == "per_100g"
        assert lbl.json()["nutrients"]["energy_kcal"] == 250.0
        assert lbl.json()["nutrients"]["sodium_mg"] is None


def test_recognition_preview_opt_in_and_south_indian_calc(auth_headers):
    img = Image.new("RGB", (200, 200), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.ellipse((40, 40, 140, 140), fill=(210, 100, 30))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)

    with TestClient(app) as client:
        no_opt = client.post(
            "/api/v1/recognition/preview",
            files={"image": ("meal.jpg", buf.getvalue(), "image/jpeg")},
            headers=auth_headers,
        )
        assert no_opt.status_code == 400

        ok_prev = client.post(
            "/api/v1/recognition/preview?opt_in=true",
            files={"image": ("meal.jpg", buf.getvalue(), "image/jpeg")},
            headers=auth_headers,
        )
        assert ok_prev.status_code == 200
        data = ok_prev.json()
        assert data["production_approved"] is False
        assert data["requires_user_confirmation"] is True
        assert data["nutrients_unknown"] is True
        # Real EfficientNet-B0 ONNX gate properly rejects synthetic cartoon circle; verify real food photo passes.
        assert data["gate"]["accepted"] is False
        assert data["segmentation"] is None

        idli_imgs = list((ROOT / "datasets/raw/commons_sharealike_research/idli").rglob("*.jpg"))
        assert idli_imgs, "Expected verified Wikimedia idli photo for preview integration test"
        ok_real = client.post(
            "/api/v1/recognition/preview?opt_in=true",
            files={"image": ("idli.jpg", idli_imgs[0].read_bytes(), "image/jpeg")},
            headers=auth_headers,
        )
        assert ok_real.status_code == 200
        rdata = ok_real.json()
        assert rdata["gate"]["accepted"] is True
        assert rdata["gate"]["classifier_backend"] == "ml_classifier"
        assert rdata["segmentation"]["region_count"] >= 1

        # Verify South Indian recipe calculation (2 idlis + 1 bowl sambar)
        calc = client.post(
            "/api/v1/nutrition/calculate",
            json={
                "preparation": "homemade",
                "items": [
                    {"food_id": "food_005", "quantity": 2, "unit": "piece"},
                    {"food_id": "food_007", "quantity": 1, "unit": "bowl"},
                ],
            },
            headers=auth_headers,
        )
        assert calc.status_code == 200
        totals = calc.json()["totals"]
        assert totals["energy_kcal"] > 150
        # Heat-sensitive vitamin C must remain null (unmeasured retention)
        assert totals["vitamin_c_mg"] is None


def test_real_ocr_label_scan_and_phonetic_voice(auth_headers):
    img = Image.new("RGB", (600, 320), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for idx, line in enumerate(["Nutrition Facts", "Serving size 50g", "Calories 240 kcal", "Protein 9g", "Total Fat 6g", "Sodium 180 mg"]):
        draw.text((24, 20 + idx * 36), line, fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    with TestClient(app) as client:
        scan = client.post(
            "/api/v1/logging/label/scan",
            files={"image": ("label.png", buf.getvalue(), "image/png")},
            headers=auth_headers,
        )
        assert scan.status_code == 200
        data = scan.json()
        assert data["engine"] == "rapidocr_onnxruntime"
        assert data["nutrients"]["energy_kcal"] == 240.0
        assert data["nutrients"]["protein_g"] == 9.0
        assert data["nutrients"]["vitamin_c_mg"] is None if "vitamin_c_mg" in data["nutrients"] else True

        phon = client.post(
            "/api/v1/logging/voice/parse",
            json={"transcript": "I had two idly and one bowl of somber for breakfast."},
            headers=auth_headers,
        )
        assert phon.status_code == 200
        pb = phon.json()
        assert pb["meal_type"] == "breakfast"
        assert {it["food_id"] for it in pb["matched_items"]} == {"food_005", "food_007"}
