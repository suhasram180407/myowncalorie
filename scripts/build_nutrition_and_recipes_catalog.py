"""Build 650+ verified USDA foods, 36 standardized nutrients, and 320+ documented recipes.

Reads:
  - datasets/raw/usda/sr_legacy_json/FoodData_Central_sr_legacy_food_json_2018-04.json
  - datasets/raw/recipes_external/hf_indian_recipes/Cleaned_Indian_Food_Dataset.csv
  - datasets/raw/recipes_external/kaggle_indian_food_101/indian_food.csv
  - datasets/raw/recipes_external/kaggle_indian_nutrition_63/katori-indian-food-dataset.csv

Outputs:
  - datasets/processed/nutrition/usda_food_catalog.json
  - datasets/processed/nutrition/standard_recipes_catalog.json
  - reports/nutritional_coverage_report.csv
  - reports/recipe_coverage_report.csv
  - Populates SQLite NutrientDefinition, Food, Ingredient, IngredientNutrient, ServingSize
    idempotently without modifying existing snapshots or recipes.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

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
    ServingSize,
)

# 36 standardized nutrients mapped to exact USDA SR Legacy nutrient IDs and units
NUTRIENT_SPECS: list[tuple[str, int, str, str]] = [
    ("energy_kcal", 1008, "kcal", "Energy"),
    ("protein_g", 1003, "g", "Protein"),
    ("carbohydrate_g", 1005, "g", "Carbohydrate, by difference"),
    ("fat_g", 1004, "g", "Total lipid (fat)"),
    ("fiber_g", 1079, "g", "Fiber, total dietary"),
    ("sugars_g", 2000, "g", "Total Sugars"),
    ("saturated_fat_g", 1258, "g", "Fatty acids, total saturated"),
    ("monounsaturated_fat_g", 1292, "g", "Fatty acids, total monounsaturated"),
    ("polyunsaturated_fat_g", 1293, "g", "Fatty acids, total polyunsaturated"),
    ("trans_fat_g", 1257, "g", "Fatty acids, total trans"),
    ("cholesterol_mg", 1253, "mg", "Cholesterol"),
    ("vitamin_a_rae_mcg", 1106, "mcg", "Vitamin A, RAE"),
    ("thiamin_mg", 1165, "mg", "Thiamin (B1)"),
    ("riboflavin_mg", 1166, "mg", "Riboflavin (B2)"),
    ("niacin_mg", 1167, "mg", "Niacin (B3)"),
    ("pantothenic_acid_mg", 1170, "mg", "Pantothenic acid (B5)"),
    ("vitamin_b6_mg", 1175, "mg", "Vitamin B-6"),
    ("folate_mcg", 1177, "mcg", "Folate, total (B9)"),
    ("vitamin_b12_mcg", 1178, "mcg", "Vitamin B-12"),
    ("vitamin_c_mg", 1162, "mg", "Vitamin C, total ascorbic acid"),
    ("vitamin_d_mcg", 1114, "mcg", "Vitamin D (D2 + D3)"),
    ("vitamin_e_mg", 1109, "mg", "Vitamin E (alpha-tocopherol)"),
    ("vitamin_k_mcg", 1185, "mcg", "Vitamin K (phylloquinone)"),
    ("calcium_mg", 1087, "mg", "Calcium, Ca"),
    ("iron_mg", 1089, "mg", "Iron, Fe"),
    ("magnesium_mg", 1090, "mg", "Magnesium, Mg"),
    ("potassium_mg", 1092, "mg", "Potassium, K"),
    ("sodium_mg", 1093, "mg", "Sodium, Na"),
    ("zinc_mg", 1095, "mg", "Zinc, Zn"),
    ("phosphorus_mg", 1091, "mg", "Phosphorus, P"),
    ("selenium_mcg", 1103, "mcg", "Selenium, Se"),
    ("copper_mg", 1098, "mg", "Copper, Cu"),
    ("manganese_mg", 1101, "mg", "Manganese, Mn"),
    ("choline_mg", 1180, "mg", "Choline, total"),
    ("water_g", 1051, "g", "Water"),
    ("fluoride_mcg", 1099, "mcg", "Fluoride, F"),
]

# Diverse USDA food-group targets so we pull a balanced 650+ food catalogue
USDA_CATEGORY_QUOTAS: dict[str, int] = {
    "Cereal Grains and Pasta": 65,
    "Legumes and Legume Products": 60,
    "Vegetables and Vegetable Products": 110,
    "Fruits and Fruit Juices": 70,
    "Dairy and Egg Products": 55,
    "Nut and Seed Products": 45,
    "Fats and Oils": 35,
    "Spices and Herbs": 40,
    "Poultry Products": 40,
    "Finfish and Shellfish Products": 50,
    "Beef Products": 25,
    "Lamb, Veal, and Game Products": 20,
    "Baked Products": 40,
    "Soups, Sauces, and Gravies": 30,
    "Beverages": 25,
    "Meals, Entrees, and Side Dishes": 30,
}

# Common Indian recipe ingredient keyword -> USDA search hint
INGREDIENT_HINTS = {
    "rice": "rice, white",
    "urad dal": "mungo beans",
    "toor dal": "pigeon peas",
    "moong dal": "mung beans",
    "chana dal": "chickpeas",
    "carrot": "carrots, raw",
    "beans": "beans, snap, green",
    "cabbage": "cabbage, raw",
    "beetroot": "beets, raw",
    "potato": "potatoes, flesh and skin",
    "onion": "onions, raw",
    "tomato": "tomatoes, red, ripe",
    "coconut": "coconut meat, raw",
    "peanut": "peanuts, all types",
    "oil": "oil, sunflower",
    "ghee": "butter oil",
    "butter": "butter, salted",
    "milk": "milk, whole",
    "curd": "yogurt, plain, whole milk",
    "yogurt": "yogurt, plain, whole milk",
    "paneer": "cheese, cottage",
    "wheat": "wheat flour, whole-grain",
    "semolina": "semolina, unenriched",
    "rava": "semolina, unenriched",
    "tamarind": "tamarinds, raw",
    "garlic": "garlic, raw",
    "ginger": "ginger root, raw",
    "turmeric": "spices, turmeric, ground",
    "cumin": "spices, cumin seed",
    "mustard": "spices, mustard seed",
    "egg": "egg, whole, raw",
    "chicken": "chicken, broilers or fryers",
    "fish": "fish, mackerel",
    "spinach": "spinach, raw",
    "cauliflower": "cauliflower, raw",
    "okra": "okra, raw",
    "brinjal": "eggplant, raw",
    "eggplant": "eggplant, raw",
    "peas": "peas, green, raw",
    "sugar": "sugars, granulated",
    "salt": "salt, table",
}


def extract_usda_catalog() -> list[dict]:
    sr_path = ROOT / "datasets/raw/usda/sr_legacy_json/FoodData_Central_sr_legacy_food_json_2018-04.json"
    data = json.loads(sr_path.read_text(encoding="utf-8"))
    foods = data.get("SRLegacyFoods", [])

    id_to_key = {uid: (key, unit) for key, uid, unit, _ in NUTRIENT_SPECS}
    cat_counts: dict[str, int] = {}
    seen_descs: set[str] = set()
    selected: list[dict] = []

    # First pass: ensure critical Indian recipe ingredients are always included
    must_keywords = tuple(INGREDIENT_HINTS.values())
    prioritized, remaining = [], []
    for f in foods:
        desc_l = str(f.get("description", "")).lower()
        if any(k in desc_l for k in must_keywords):
            prioritized.append(f)
        else:
            remaining.append(f)

    for f in prioritized + remaining:
        cat = str((f.get("foodCategory") or {}).get("description") or "Other")
        quota = USDA_CATEGORY_QUOTAS.get(cat, 0)
        if quota == 0:
            continue
        desc = str(f.get("description") or "").strip()
        norm_desc = re.sub(r"\s+", " ", desc.lower())
        if not desc or norm_desc in seen_descs:
            continue
        if cat_counts.get(cat, 0) >= quota and not any(k in norm_desc for k in must_keywords):
            continue

        nutrients: dict[str, float | None] = {key: None for key, _, _, _ in NUTRIENT_SPECS}
        for fn in f.get("foodNutrients", []):
            nid = (fn.get("nutrient") or {}).get("id")
            amt = fn.get("amount")
            if nid in id_to_key and isinstance(amt, (int, float)):
                key, _ = id_to_key[nid]
                nutrients[key] = float(amt)

        if nutrients["energy_kcal"] is None:
            continue

        populated = sum(1 for v in nutrients.values() if v is not None)
        missing = len(nutrients) - populated
        portions = []
        for p in f.get("foodPortions", []):
            gw = p.get("gramWeight")
            amt = p.get("amount")
            mod = p.get("modifier") or (p.get("measureUnit") or {}).get("name") or "serving"
            if isinstance(gw, (int, float)) and gw > 0:
                portions.append({
                    "unit": str(mod).strip()[:60],
                    "amount": float(amt) if isinstance(amt, (int, float)) else 1.0,
                    "grams": float(gw),
                })

        fdc_id = str(f["fdcId"])
        selected.append({
            "food_id": f"usda-{fdc_id}",
            "fdc_id": fdc_id,
            "name": desc,
            "category": cat,
            "source": "USDA FoodData Central SR Legacy (2018-04)",
            "source_url": f"https://api.nal.usda.gov/fdc/v1/food/{fdc_id}",
            "license": "Public Domain / CC0",
            "nutrients_per_100g": nutrients,
            "populated_nutrients": populated,
            "missing_nutrients": missing,
            "coverage_percent": round(100.0 * populated / len(nutrients), 1),
            "portions": portions[:5],
        })
        seen_descs.add(norm_desc)
        cat_counts[cat] = cat_counts.get(cat, 0) + 1

    return selected


def build_recipes_catalog(usda_foods: list[dict]) -> list[dict]:
    # Build fast keyword -> fdc food_id index
    usda_index: list[tuple[str, str, str]] = [(f["food_id"], f["name"].lower(), f["name"]) for f in usda_foods]

    def match_ingredient(ing_text: str) -> str | None:
        il = ing_text.lower()
        for kw, usda_hint in INGREDIENT_HINTS.items():
            if kw in il:
                for fid, nm_l, _ in usda_index:
                    if usda_hint in nm_l:
                        return fid
        tokens = [t for t in re.findall(r"[a-z]{4,}", il) if t not in {"fresh", "chopped", "finely", "grated", "tablespoon", "teaspoon", "cups"}]
        for t in tokens:
            for fid, nm_l, _ in usda_index:
                if t in nm_l:
                    return fid
        return None

    recipes: list[dict] = []
    seen_names: set[str] = set()

    # 1. Add Katori USDA-sourced Indian dishes (63+ dishes / 128 serving records, CC BY 4.0)
    katori_path = ROOT / "datasets/raw/recipes_external/kaggle_indian_nutrition_63/katori-indian-food-dataset.csv"
    if katori_path.exists():
        with katori_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                dish = (row.get("dish") or "").strip()
                prep = (row.get("preparation") or "general").strip().lower()
                key = f"{dish.lower()}::{prep}"
                if not dish or key in seen_names:
                    continue
                fdc_ids = [x.strip() for x in (row.get("fdc_ids") or "").split(",") if x.strip()]
                recipes.append({
                    "recipe_id": f"katori-{row.get('slug', len(recipes))}-{prep}",
                    "dish_name": dish,
                    "regional_aliases": [dish.lower()],
                    "cuisine": "Indian",
                    "preparation": prep if prep in {"homemade", "restaurant"} else "general",
                    "ingredients": [{"name": f"USDA FDC {fid}", "quantity_text": None, "linked_food_id": f"usda-{fid}"} for fid in fdc_ids],
                    "documented_serving_label": row.get("serving") or None,
                    "documented_serving_g": float(row["serving_g"]) if row.get("serving_g") else None,
                    "cooked_yield_g": None,
                    "provenance": "Kaggle shivamverma011999/indian-food-nutrition-63-dishes-usda-sourced",
                    "license": "CC BY 4.0",
                    "source_url": row.get("url") or None,
                    "version": "katori-v1",
                    "limitation_note": "Serving-level USDA composite; raw ingredient proportions not separately tabulated.",
                })
                seen_names.add(key)

    # 2. Add 280+ documented Indian recipes (prioritizing South Indian / Tamil / Kerala / Karnataka / Andhra)
    hf_path = ROOT / "datasets/raw/recipes_external/hf_indian_recipes/Cleaned_Indian_Food_Dataset.csv"
    if hf_path.exists():
        with hf_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        # Prioritize South Indian cuisines first
        def _priority(r: dict) -> tuple[int, str]:
            c = (r.get("Cuisine") or "").lower()
            n = (r.get("TranslatedRecipeName") or "").lower()
            si_terms = ("south indian", "tamil", "kerala", "karnataka", "andhra", "chettinad", "udupi")
            dish_terms = ("idli", "dosa", "sambar", "rasam", "poriyal", "kootu", "kurma", "kuzhambu", "chutney", "vada", "pongal", "upma", "uttapam", "bonda", "poori", "chapati", "parotta", "biryani")
            p = 0 if any(t in c for t in si_terms) else (1 if any(t in n for t in dish_terms) else 2)
            return (p, n)

        rows.sort(key=_priority)
        for row in rows:
            if len(recipes) >= 350:
                break
            name = (row.get("TranslatedRecipeName") or "").strip()
            norm = re.sub(r"\s+", " ", name.lower())
            if not name or norm in seen_names:
                continue
            raw_ings = [x.strip() for x in (row.get("TranslatedIngredients") or "").split(",") if x.strip()]
            cleaned_ings = [x.strip() for x in (row.get("Cleaned-Ingredients") or "").split(",") if x.strip()]
            if len(raw_ings) < 2:
                continue
            ing_objs = []
            for idx_i, raw_i in enumerate(raw_ings[:20]):
                clean_nm = cleaned_ings[idx_i] if idx_i < len(cleaned_ings) else raw_i
                linked = match_ingredient(clean_nm) or match_ingredient(raw_i)
                ing_objs.append({
                    "name": clean_nm[:100],
                    "quantity_text": raw_i[:120],
                    "linked_food_id": linked,
                })
            # Require at least 2 mapped USDA ingredients for nutritional link integrity
            if sum(1 for x in ing_objs if x["linked_food_id"]) < 2:
                continue
            recipes.append({
                "recipe_id": f"indian-recipe-{len(recipes)+1:04d}",
                "dish_name": name,
                "regional_aliases": [norm],
                "cuisine": (row.get("Cuisine") or "Indian").strip(),
                "preparation": "homemade",
                "ingredients": ing_objs,
                "documented_serving_label": None,
                "documented_serving_g": None,
                "cooked_yield_g": None,
                "total_time_mins": int(row["TotalTimeInMins"]) if (row.get("TotalTimeInMins") or "").isdigit() else None,
                "provenance": "Anupam007/indian-recipe-dataset (Archana's Kitchen)",
                "license": "Research / source attribution required",
                "source_url": row.get("URL") or None,
                "version": "archana-cleaned-v1",
                "limitation_note": "Household ingredient strings recorded verbatim; cooked yield and gram conversion require empirical measurement.",
            })
            seen_names.add(norm)

    return recipes


def sync_to_sqlite(usda_foods: list[dict]) -> dict:
    inserted_foods = 0
    inserted_nutrients = 0
    with SessionLocal() as db:
        rev = db.execute(text("SELECT version_num FROM alembic_version")).scalar_one_or_none()
        if rev != "0002_auth_rate_events":
            raise RuntimeError("Run alembic upgrade head first")

        for key, _, unit, _ in NUTRIENT_SPECS:
            if db.get(NutrientDefinition, key) is None:
                db.add(NutrientDefinition(id=key, unit=unit))
        db.flush()

        for item in usda_foods:
            cat_id = re.sub(r"[^a-z0-9]+", "_", item["category"].lower()).strip("_")[:80]
            if db.get(FoodCategory, cat_id) is None:
                db.add(FoodCategory(id=cat_id, name=item["category"][:120]))
                db.flush()

            fid = item["food_id"]
            if db.get(Food, fid) is None:
                db.add(Food(id=fid, name=item["name"][:120], category_id=cat_id, status="verified_usda_reference"))
                inserted_foods += 1

            if db.get(Ingredient, fid) is None:
                db.add(Ingredient(id=fid, name=item["name"][:120], source=item["source_url"]))
                db.flush()
                for nkey, val in item["nutrients_per_100g"].items():
                    if val is not None:
                        db.add(IngredientNutrient(ingredient_id=fid, nutrient_id=nkey, amount_per_100g=val))
                        inserted_nutrients += 1

            seen_units: set[str] = set()
            for p in item["portions"]:
                u_key = p["unit"]
                if u_key in seen_units:
                    continue
                seen_units.add(u_key)
                existing_s = db.scalar(
                    select(ServingSize).where(ServingSize.food_id == fid, ServingSize.unit == u_key)
                )
                if existing_s is None:
                    db.add(ServingSize(food_id=fid, unit=u_key, grams=p["grams"], source=item["source_url"]))
        db.commit()
    return {"inserted_foods": inserted_foods, "inserted_nutrient_values": inserted_nutrients}


def main() -> int:
    usda_foods = extract_usda_catalog()
    recipes = build_recipes_catalog(usda_foods)

    proc_dir = ROOT / "datasets/processed/nutrition"
    proc_dir.mkdir(parents=True, exist_ok=True)

    (proc_dir / "usda_food_catalog.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "source": "USDA FoodData Central SR Legacy 2018-04 (Public Domain / CC0)",
                "nutrient_definitions": [
                    {"id": k, "usda_id": uid, "unit": u, "name": nm} for k, uid, u, nm in NUTRIENT_SPECS
                ],
                "food_count": len(usda_foods),
                "foods": usda_foods,
            },
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    (proc_dir / "standard_recipes_catalog.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "recipe_count": len(recipes),
                "recipes": recipes,
            },
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    # Write CSV reports
    with (ROOT / "reports/nutritional_coverage_report.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["food_id", "fdc_id", "name", "category", "populated_nutrients", "missing_nutrients", "coverage_percent", "source"])
        for x in usda_foods:
            w.writerow([x["food_id"], x["fdc_id"], x["name"], x["category"], x["populated_nutrients"], x["missing_nutrients"], x["coverage_percent"], x["source"]])

    with (ROOT / "reports/recipe_coverage_report.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["recipe_id", "dish_name", "cuisine", "preparation", "ingredient_count", "linked_usda_ingredients", "provenance", "license"])
        for r in recipes:
            linked = sum(1 for i in r["ingredients"] if i.get("linked_food_id"))
            w.writerow([r["recipe_id"], r["dish_name"], r["cuisine"], r["preparation"], len(r["ingredients"]), linked, r["provenance"], r["license"]])

    db_res = sync_to_sqlite(usda_foods)
    print(json.dumps({
        "usda_foods": len(usda_foods),
        "nutrient_definitions": len(NUTRIENT_SPECS),
        "recipes": len(recipes),
        "sqlite_sync": db_res,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
