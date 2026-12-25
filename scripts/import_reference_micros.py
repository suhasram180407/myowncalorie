"""Idempotently add cited USDA micronutrients as v2 recipes; keep snapshots.

After `alembic upgrade head` and `scripts.import_reference_foods`, run:
  .venv/Scripts/python.exe -I scripts/import_reference_micros.py
"""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # trusted project source only; never downloaded-data dirs
from sqlalchemy import select, text
from backend.app.db import SessionLocal
from backend.app.models import Ingredient, IngredientNutrient, NutrientDefinition, Recipe, RecipeIngredient, Food
from nutrition import calculate_recipe

FDC = {'169757': 'food_031', '173424': 'food_032', '171265': 'food_033'}
MICRO = {'calcium_mg': 1087, 'iron_mg': 1089, 'magnesium_mg': 1090, 'potassium_mg': 1092,
         'zinc_mg': 1095, 'vitamin_c_mg': 1162, 'thiamin_mg': 1165, 'riboflavin_mg': 1166,
         'niacin_mg': 1167, 'vitamin_b6_mg': 1175}


def main():
    payload = json.loads((ROOT / 'nutrition/seed_data_v2.json').read_text(encoding='utf-8'))
    if payload.get('schema_version') != 2 or len(payload['recipes']) != 3:
        raise ValueError('Review unexpected USDA reference version before import')
    with SessionLocal() as db:
        revision = db.execute(text('SELECT version_num FROM alembic_version')).scalar_one_or_none()
        if revision != '0002_auth_rate_events':
            raise RuntimeError('Run alembic upgrade head before importing recipes')
        for seed in payload['recipes']:
            calculate_recipe(seed)  # strict units, values and provenance fields
            fdc_id = seed['recipe_id'].split('-')[3]
            food_id = FDC.get(fdc_id)
            ingredient_id = 'usda-' + fdc_id
            if not food_id or not db.get(Food, food_id) or not db.get(Ingredient, ingredient_id):
                raise ValueError(f'Reference ingredient/food missing for FDC {fdc_id}; run first importer')
            info = seed['ingredients'][0]
            source = info['evidence']['url']
            if db.get(Ingredient, ingredient_id).source != source:
                raise ValueError('USDA original source differs; do not silently overwrite')
            for name, nutrient_id in MICRO.items():
                value = float(info['per_100g'][name])
                definition = db.get(NutrientDefinition, name)
                if definition is None:
                    definition = NutrientDefinition(id=name, unit='mg')
                    db.add(definition)
                    db.flush()
                elif definition.unit != 'mg':
                    raise ValueError('Unexpected micronutrient unit in database')
                existing = db.scalar(select(IngredientNutrient).where(IngredientNutrient.ingredient_id == ingredient_id,
                                                                       IngredientNutrient.nutrient_id == name))
                if existing is None:
                    db.add(IngredientNutrient(ingredient_id=ingredient_id, nutrient_id=name, amount_per_100g=value))
                elif existing.amount_per_100g != value:
                    raise ValueError('Existing authoritative nutrient differs; review instead of overwriting')
            db.flush()
            version = f'usda-sr-legacy-{fdc_id}-v2'
            provenance = {'type': 'heuristic', 'retention_policy': 'ready_to_eat_reference',
                          'source_version': 'USDA SR Legacy 2019-04-01', 'source_record_id': fdc_id,
                          'nutrient_ids_mg': MICRO, 'composition_url': source,
                          'note': 'Ready-to-eat generic reference; no homemade/restaurant distinction measured'}
            for prep in ('homemade', 'restaurant'):
                existing_recipe = db.scalar(select(Recipe).where(Recipe.food_id == food_id,
                    Recipe.preparation == prep, Recipe.version == version))
                if existing_recipe is None:
                    old = db.scalar(select(Recipe).where(Recipe.food_id == food_id, Recipe.preparation == prep).order_by(Recipe.id.desc()))
                    if old is None or old.source != source:
                        raise ValueError('Old cited reference recipe missing/mismatched')
                    new = Recipe(food_id=food_id, preparation=prep, version=version,
                        cooked_yield_g=float(info['mass_g']), source=source, method=old.method,
                        uncertainty=provenance)
                    db.add(new)
                    db.flush()
                    db.add(RecipeIngredient(recipe_id=new.id, ingredient_id=ingredient_id,
                                            weight_g=float(info['mass_g']), retention={}))
                elif existing_recipe.uncertainty.get('source_version') != provenance['source_version']:
                    raise ValueError('Existing recipe version lacks expected release provenance')
            db.commit()
            print('Verified mg micronutrients and reference v2:', food_id, version, source)

if __name__ == '__main__':
    main()
