"""Add only verified USDA mg micronutrients to three sourced ready-to-eat records.

Runs with Python -I from project root. API JSON is untrusted data, not executable.
Never overwrites the original seed; records a new source-backed recipe version.
"""
import copy
import json
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OLD = ROOT / 'nutrition/seed_data.json'
NEW = ROOT / 'nutrition/seed_data_v2.json'
API = ROOT / 'datasets/external/usda/api'
BASE = {'energy_kcal': (1008, 'kcal'), 'protein_g': (1003, 'g'), 'total_fat_g': (1004, 'g'),
        'saturated_fat_g': (1258, 'g'), 'carbohydrate_g': (1005, 'g'),
        'fiber_g': (1079, 'g'), 'sugars_g': (2000, 'g'), 'sodium_mg': (1093, 'mg')}
MICRO = {'calcium_mg': 1087, 'iron_mg': 1089, 'magnesium_mg': 1090, 'potassium_mg': 1092,
         'zinc_mg': 1095, 'vitamin_c_mg': 1162, 'thiamin_mg': 1165, 'riboflavin_mg': 1166,
         'niacin_mg': 1167, 'vitamin_b6_mg': 1175}


def amount(nutrients, key, unit):
    matches = [n for n in nutrients if n.get('nutrient', {}).get('id') == key]
    if len(matches) != 1 or matches[0]['nutrient']['unitName'].lower() != unit.lower():
        raise ValueError(f'Missing/ambiguous nutrient ID {key} or unexpected {unit} units')
    value = matches[0].get('amount')
    if value is None:
        raise ValueError(f'Missing nutrient amount: {key}')
    result = Decimal(str(value))
    if not result.is_finite() or result < 0:
        raise ValueError(f'Invalid nutrient amount: {key}')
    return str(result)


def main():
    if NEW.exists():
        raise FileExistsError(f'Inspect existing v2 data before rebuilding: {NEW}')
    seed = json.loads(OLD.read_text(encoding='utf-8'))
    result = copy.deepcopy(seed)
    result['schema_version'] = 2
    result['description'] = 'Three USDA SR Legacy 2019 ready-to-eat reference foods; 10 additional validated mg micronutrients per 100 g. Not Indian mixed recipes.'
    result['source_authority'] = 'USDA FoodData Central SR Legacy, publication 2019-04-01; official API foodNutrients per 100 g and cited foodPortions. Additional mg micronutrients revalidated against direct API JSON on 2026-12-15.'
    for recipe in result['recipes']:
        ingredient = recipe['ingredients'][0]
        fdc_id = recipe['recipe_id'].split('-')[3]
        record = json.loads((API / fdc_id / 'record.json').read_text(encoding='utf-8'))
        if record.get('fdcId') != int(fdc_id) or record.get('dataType') != 'SR Legacy' or record.get('publicationDate') != '4/1/2019':
            raise ValueError(f'Unexpected USDA source release/identity for {fdc_id}')
        if record['description'] != ingredient['name']:
            raise ValueError(f'Food name differs from authoritative source for {fdc_id}')
        nutrients = record['foodNutrients']
        for name, (nutrient_id, unit) in BASE.items():
            source_value = amount(nutrients, nutrient_id, unit)
            if Decimal(source_value) != Decimal(ingredient['per_100g'][name]):
                raise ValueError(f'Existing {name} differs from official USDA source for {fdc_id}')
        for name, nutrient_id in MICRO.items():
            ingredient['per_100g'][name] = amount(nutrients, nutrient_id, 'mg')
        ingredient['evidence']['citation'] = ('FDC ID ' + fdc_id + ', SR Legacy publication 2019-04-01; '
            'foodNutrients per 100 g, baseline IDs ' + ','.join(str(i) for i, _ in BASE.values()) +
            '; additional mg nutrient IDs ' + ','.join(str(i) for i in MICRO.values()))
        recipe['recipe_id'] += '-micronutrients-v2'
    NEW.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('Wrote', NEW, 'records', len(result['recipes']), 'additional mg nutrient fields', len(MICRO))


if __name__ == '__main__':
    main()
