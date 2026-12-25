"""Import only the three sourced USDA SR Legacy reference foods, idempotently.

Run from project root: .venv/Scripts/python.exe -m scripts.import_reference_foods
No cooked yield or homemade/restaurant recipe differences are inferred from images.
"""
import json
from pathlib import Path
from sqlalchemy import text
from backend.app.db import SessionLocal
from backend.app.models import Food, FoodCategory, Ingredient, IngredientNutrient, NutrientDefinition, Recipe, RecipeIngredient, ServingSize
from nutrition import calculate_recipe

ROOT = Path(__file__).resolve().parent.parent
SEEDS = {
    "usda-sr-legacy-169757-white-rice-cooked-cup": ("food_031", "Plain white rice, cooked without salt", "rice", "cup"),
    "usda-sr-legacy-173424-hard-boiled-egg-large": ("food_032", "Boiled egg, large", "egg", "large egg"),
    "usda-sr-legacy-171265-whole-milk-cup": ("food_033", "Whole milk, with vitamin D", "drinks", "cup"),
}
MAP = {"total_fat_g": "fat_g"}
UNITS = {"energy_kcal": "kcal", "protein_g": "g", "carbohydrate_g": "g", "fat_g": "g", "fiber_g": "g", "sodium_mg": "mg", "saturated_fat_g": "g", "sugars_g": "g"}

def main():
    payload = json.loads((ROOT / "nutrition" / "seed_data.json").read_text(encoding="utf-8"))
    if set(SEEDS) != {r["recipe_id"] for r in payload["recipes"]}:
        raise ValueError("Reference recipe IDs changed; review source and mappings before import")
    # Strictly validate source evidence, values and serving dimensions before mutating database.
    for recipe in payload["recipes"]:
        calculate_recipe(recipe)
        if len(recipe["ingredients"]) != 1 or "cooking" in recipe:
            raise ValueError("Only untransformed single-food reference records are imported")
        ingredient = recipe["ingredients"][0]
        if ingredient["evidence"]["kind"] != "authoritative_citation" or recipe["serving"]["evidence"]["kind"] != "authoritative_citation":
            raise ValueError("A USDA citation is required for both composition and serving")
        if float(ingredient["mass_g"]) != float(recipe["serving"]["grams_per_unit"]):
            raise ValueError("Recipe yield does not match cited reference serving")
    with SessionLocal() as db:
        try:
            revision = db.execute(text("SELECT version_num FROM alembic_version")).scalar_one_or_none()
        except Exception as exc:
            raise RuntimeError("Run alembic upgrade head before importing reference foods") from exc
        if revision != "0002_auth_rate_events":
            raise RuntimeError("Run alembic upgrade head before importing reference foods")
        for record in payload["recipes"]:
            food_id, name, category_id, unit = SEEDS[record["recipe_id"]]
            if db.get(Food, food_id):
                print("Already imported", food_id)
                continue
            source = record["ingredients"][0]["evidence"]["url"]
            if db.get(FoodCategory, category_id) is None:
                db.add(FoodCategory(id=category_id, name=category_id.title()))
                db.flush()
            db.add(Food(id=food_id, name=name, category_id=category_id, status="manual_logging_only"))
            ingredient_id = "usda-" + record["recipe_id"].split("-")[3]
            entry = record["ingredients"][0]
            db.add(Ingredient(id=ingredient_id, name=entry["name"], source=source))
            for key, amount in entry["per_100g"].items():
                nutrient_id = MAP.get(key, key)
                if db.get(NutrientDefinition, nutrient_id) is None:
                    db.add(NutrientDefinition(id=nutrient_id, unit=UNITS[nutrient_id]))
                    db.flush()
                db.add(IngredientNutrient(ingredient_id=ingredient_id, nutrient_id=nutrient_id, amount_per_100g=float(amount)))
            db.add(ServingSize(food_id=food_id, unit=unit, grams=float(record["serving"]["grams_per_unit"]), source=source))
            db.flush()
            for prep in ("homemade", "restaurant"):
                # Same documented generic finished-food reference for both selections;
                # no source-backed preparation-specific difference is available.
                version = f"usda-sr-legacy-{record['recipe_id'].split('-')[3]}-v1"
                recipe = Recipe(food_id=food_id, preparation=prep, version=version, cooked_yield_g=float(entry["mass_g"]), method="Reference food is ready-to-eat; preparation-specific variation unknown", source=source, uncertainty={"type": "heuristic", "retention_policy": "ready_to_eat_reference", "note": "USDA reference composition; not a measured homemade/restaurant recipe"})
                db.add(recipe)
                db.flush()
                db.add(RecipeIngredient(recipe_id=recipe.id, ingredient_id=ingredient_id, weight_g=float(entry["mass_g"]), retention={}))
            db.commit()
            print("Imported", food_id, name, "from", source)

if __name__ == "__main__":
    main()
