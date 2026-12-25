"""Idempotently import USDA-backed South Indian reference recipes into SQLite.

Reads verified local USDA SR Legacy JSON files from datasets/external/usda/api/
and creates Food, ServingSize, Ingredient, IngredientNutrient, Recipe, and
RecipeIngredient rows for core South Indian dishes without modifying existing
USDA reference records or historical meal snapshots.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sqlalchemy import select, text
from backend.app.db import SessionLocal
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

# Mapping from our DB nutrient_id -> (USDA FDC nutrient id, unit)
USDA_NUTRIENT_MAP: dict[str, tuple[int, str]] = {
    "energy_kcal": (1008, "kcal"),
    "protein_g": (1003, "g"),
    "fat_g": (1004, "g"),
    "carbohydrate_g": (1005, "g"),
    "fiber_g": (1079, "g"),
    "calcium_mg": (1087, "mg"),
    "iron_mg": (1089, "mg"),
    "magnesium_mg": (1090, "mg"),
    "potassium_mg": (1092, "mg"),
    "sodium_mg": (1093, "mg"),
    "zinc_mg": (1095, "mg"),
    "vitamin_c_mg": (1162, "mg"),
    "thiamin_mg": (1165, "mg"),
    "riboflavin_mg": (1166, "mg"),
    "niacin_mg": (1167, "mg"),
    "vitamin_b6_mg": (1175, "mg"),
}

# Heat-stable macros/minerals retain mass across steaming/boiling (accounted via cooked_yield_g);
# heat-sensitive vitamins are omitted (None -> unknown) without a specific cooking retention study.
STABLE_RETENTION = {
    "energy_kcal": 1.0,
    "protein_g": 1.0,
    "fat_g": 1.0,
    "carbohydrate_g": 1.0,
    "fiber_g": 1.0,
    "calcium_mg": 1.0,
    "iron_mg": 1.0,
    "magnesium_mg": 1.0,
    "potassium_mg": 1.0,
    "sodium_mg": 1.0,
    "zinc_mg": 1.0,
}

INDIAN_RECIPES = [
    {
        "food_id": "food_005",
        "name": "Idli (steamed rice-lentil cake)",
        "category": "breakfast",
        "servings": [("piece", 55.0), ("plate (2 pieces)", 110.0)],
        "version": "south-indian-usda-v1",
        "cooked_yield_g": 360.0,
        "method": "Fermented parboiled/white rice and urad dal batter steamed into cakes; cooking oil/salt excluded",
        "ingredients": [
            {"fdc_id": "169756", "weight_g": 120.0},  # white rice raw
            {"fdc_id": "174259", "weight_g": 45.0},   # urad dal raw
        ],
    },
    {
        "food_id": "food_035",
        "name": "Plain Dosa",
        "category": "breakfast",
        "servings": [("piece", 95.0)],
        "version": "south-indian-usda-v1",
        "cooked_yield_g": 280.0,
        "method": "Fermented rice and urad dal crepe; pan oil not estimated from recipe prior",
        "ingredients": [
            {"fdc_id": "169756", "weight_g": 120.0},
            {"fdc_id": "174259", "weight_g": 40.0},
        ],
    },
    {
        "food_id": "food_007",
        "name": "Sambar (lentil vegetable stew)",
        "category": "gravies",
        "servings": [("bowl", 150.0), ("cup", 200.0)],
        "version": "south-indian-usda-v1",
        "cooked_yield_g": 450.0,
        "method": "Boiled toor dal (pigeon peas) simmered with carrot; tamarind/tempering oil excluded",
        "ingredients": [
            {"fdc_id": "172436", "weight_g": 75.0},   # toor dal raw
            {"fdc_id": "170393", "weight_g": 80.0},   # carrots raw
        ],
    },
    {
        "food_id": "food_055",
        "name": "Carrot Poriyal",
        "category": "poriyal",
        "servings": [("serving", 85.0), ("cup", 120.0)],
        "version": "south-indian-usda-v1",
        "cooked_yield_g": 180.0,
        "method": "Steamed/stir-cooked shredded carrots with urad dal tempering; added oil/coconut optional",
        "ingredients": [
            {"fdc_id": "170393", "weight_g": 180.0},  # carrots raw
            {"fdc_id": "174259", "weight_g": 8.0},    # urad dal tempering
        ],
    },
    {
        "food_id": "food_079",
        "name": "Medu Vada",
        "category": "fried",
        "servings": [("piece", 45.0)],
        "version": "south-indian-usda-v1",
        "cooked_yield_g": 180.0,
        "method": "Ground urad dal batter savoury fritter; absorbed frying oil varies and is not estimated",
        "ingredients": [
            {"fdc_id": "174259", "weight_g": 100.0},  # urad dal raw
        ],
    },
]


def _load_usda_nutrients(fdc_id: str) -> tuple[str, str, dict[str, float | None]]:
    rec_path = ROOT / f"datasets/external/usda/api/{fdc_id}/record.json"
    if not rec_path.exists():
        raise FileNotFoundError(f"Missing verified USDA record: {rec_path}")
    data = json.loads(rec_path.read_text(encoding="utf-8"))
    by_id: dict[int, float] = {}
    for item in data.get("foodNutrients", []):
        nid = item.get("nutrient", {}).get("id")
        amt = item.get("amount")
        if isinstance(nid, int) and isinstance(amt, (int, float)):
            by_id[nid] = float(amt)
    nutrients: dict[str, float | None] = {}
    for key, (usda_id, _) in USDA_NUTRIENT_MAP.items():
        nutrients[key] = by_id.get(usda_id)
    desc = str(data.get("description") or f"USDA FDC {fdc_id}")
    source_url = f"https://api.nal.usda.gov/fdc/v1/food/{fdc_id}?api_key=DEMO_KEY"
    return desc, source_url, nutrients


def import_indian_recipes() -> dict:
    created_foods = 0
    created_recipes = 0
    with SessionLocal() as db:
        rev = db.execute(text("SELECT version_num FROM alembic_version")).scalar_one_or_none()
        if rev != "0002_auth_rate_events":
            raise RuntimeError("Run alembic upgrade head before importing Indian recipes")

        for key, (_, unit) in USDA_NUTRIENT_MAP.items():
            if db.get(NutrientDefinition, key) is None:
                db.add(NutrientDefinition(id=key, unit=unit))
        db.flush()

        # Ensure all referenced USDA ingredients are loaded
        needed_fdc = {ing["fdc_id"] for r in INDIAN_RECIPES for ing in r["ingredients"]}
        for fdc_id in sorted(needed_fdc):
            ing_id = f"usda-{fdc_id}"
            desc, src_url, nutr_map = _load_usda_nutrients(fdc_id)
            if db.get(Ingredient, ing_id) is None:
                db.add(Ingredient(id=ing_id, name=desc, source=src_url))
                db.flush()
            for nkey, val in nutr_map.items():
                if val is None:
                    continue
                existing_n = db.scalar(
                    select(IngredientNutrient).where(
                        IngredientNutrient.ingredient_id == ing_id,
                        IngredientNutrient.nutrient_id == nkey,
                    )
                )
                if existing_n is None:
                    db.add(IngredientNutrient(ingredient_id=ing_id, nutrient_id=nkey, amount_per_100g=val))
            db.flush()

        for spec in INDIAN_RECIPES:
            cat_id = spec["category"]
            if db.get(FoodCategory, cat_id) is None:
                db.add(FoodCategory(id=cat_id, name=cat_id.replace("_", " ").title()))
                db.flush()
            fid = spec["food_id"]
            if db.get(Food, fid) is None:
                db.add(Food(id=fid, name=spec["name"], category_id=cat_id, status="reference_recipe"))
                db.flush()
                created_foods += 1

            for unit, grams in spec["servings"]:
                existing_s = db.scalar(
                    select(ServingSize).where(ServingSize.food_id == fid, ServingSize.unit == unit)
                )
                if existing_s is None:
                    db.add(ServingSize(food_id=fid, unit=unit, grams=grams, source="Standard Indian household serving reference"))
            db.flush()

            src = "USDA SR Legacy ingredient composition (FDC: " + ", ".join(i["fdc_id"] for i in spec["ingredients"]) + ")"
            for prep in ("homemade", "restaurant"):
                existing_r = db.scalar(
                    select(Recipe).where(
                        Recipe.food_id == fid,
                        Recipe.preparation == prep,
                        Recipe.version == spec["version"],
                    )
                )
                if existing_r is None:
                    rec = Recipe(
                        food_id=fid,
                        preparation=prep,
                        version=spec["version"],
                        cooked_yield_g=spec["cooked_yield_g"],
                        source=src,
                        method=spec["method"],
                        uncertainty={
                            "type": "usda_ingredient_sum",
                            "retention_policy": "heat_stable_macros_minerals_only",
                            "note": "Heat-sensitive vitamins remain null without cooking retention data; frying/tempering oil excluded.",
                        },
                    )
                    db.add(rec)
                    db.flush()
                    for ing in spec["ingredients"]:
                        db.add(
                            RecipeIngredient(
                                recipe_id=rec.id,
                                ingredient_id=f"usda-{ing['fdc_id']}",
                                weight_g=ing["weight_g"],
                                retention=STABLE_RETENTION,
                            )
                        )
                    created_recipes += 1
        db.commit()
    return {"created_foods": created_foods, "created_recipes": created_recipes}


if __name__ == "__main__":
    print(json.dumps(import_indian_recipes(), indent=2))
