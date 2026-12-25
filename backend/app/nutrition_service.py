"""Nutrient computation from documented recipe ingredients; absent data is never zero."""
from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session
from .models import Food, IngredientNutrient, Recipe, RecipeIngredient, ServingSize

NUTRIENTS = ("energy_kcal", "protein_g", "carbohydrate_g", "fat_g", "fiber_g", "calcium_mg", "iron_mg", "sodium_mg", "potassium_mg", "magnesium_mg", "zinc_mg", "vitamin_c_mg", "thiamin_mg", "riboflavin_mg", "niacin_mg", "vitamin_b6_mg")

def calculate_item(db: Session, food_id: str, quantity: float, unit: str, preparation: str):
    food = db.get(Food, food_id)
    if not food:
        raise HTTPException(404, f"Food not found: {food_id}")
    serving = db.scalar(select(ServingSize).where(ServingSize.food_id == food_id, ServingSize.unit == unit))
    if unit == "grams":
        grams = quantity
    elif serving:
        grams = serving.grams * quantity
    else:
        raise HTTPException(422, f"No validated {unit} conversion for {food.name}; enter grams or select a supported unit")
    recipe = db.scalar(select(Recipe).where(Recipe.food_id == food_id, Recipe.preparation == preparation).order_by(Recipe.id.desc()))
    if not recipe:
        raise HTTPException(422, f"No sourced {preparation} recipe for {food.name}; nutrition cannot be calculated")
    ingredients = db.scalars(select(RecipeIngredient).where(RecipeIngredient.recipe_id == recipe.id)).all()
    if not ingredients:
        raise HTTPException(422, f"Recipe {recipe.id} lacks verified ingredients")
    # Only an already-cooked, directly measured reference food can use an
    # identity retention factor without a separate cooking experiment.
    ready_reference = (recipe.uncertainty or {}).get("retention_policy") == "ready_to_eat_reference"
    # Backward compatibility for the three USDA reference recipes imported
    # before this explicit marker existed; not a generic USDA/raw-food rule.
    if not ready_reference and recipe.food_id in {"food_031", "food_032", "food_033"}:
        ready_reference = (recipe.version.startswith("usda-sr-legacy-")
                           and recipe.source.startswith("https://api.nal.usda.gov/fdc/v1/food/")
                           and recipe.method == "Reference food is ready-to-eat; preparation-specific variation unknown")
    amounts: dict[str, float | None] = {}
    for nutrient in NUTRIENTS:
        value = 0.0
        complete = True
        for ingredient in ingredients:
            record = db.scalar(select(IngredientNutrient).where(IngredientNutrient.ingredient_id == ingredient.ingredient_id, IngredientNutrient.nutrient_id == nutrient))
            if record is None or record.amount_per_100g is None:
                complete = False
                continue
            retention = (ingredient.retention or {}).get(nutrient)
            if retention is None:
                if not ready_reference:
                    complete = False
                    continue
                retention = 1.0
            if not isinstance(retention, (float, int)) or not 0 <= retention <= 1:
                raise HTTPException(500, "Invalid recipe retention factor")
            value += ingredient.weight_g * record.amount_per_100g / 100 * retention
        amounts[nutrient] = round(value * grams / recipe.cooked_yield_g, 3) if complete else None
    return {"food_id": food_id, "name": food.name, "quantity": quantity, "unit": unit, "estimated_grams": round(grams, 2), "nutrients": amounts, "recipe_version": recipe.version, "source": recipe.source}

def calculate(db: Session, items, preparation: str):
    computed = [calculate_item(db, i.food_id, i.quantity, i.unit, preparation) for i in items]
    totals = {n: round(sum(i["nutrients"][n] for i in computed), 3) if all(i["nutrients"][n] is not None for i in computed) else None for n in NUTRIENTS}
    return {"items": computed, "totals": totals, "uncertainty_note": "Recipe and serving variations are not empirically calibrated; missing nutrient values remain null."}
