"""Explain only complete, database-calculated nutrient values; never invent them."""
from collections import defaultdict

REPORTED = {
    'energy_kcal': ('energy', 'kcal'), 'protein_g': ('protein', 'g'),
    'carbohydrate_g': ('carbohydrates', 'g'), 'fat_g': ('fat', 'g'), 'fiber_g': ('fibre', 'g'),
    'calcium_mg': ('calcium', 'mg'), 'iron_mg': ('iron', 'mg'),
    'potassium_mg': ('potassium', 'mg'), 'magnesium_mg': ('magnesium', 'mg'),
    'zinc_mg': ('zinc', 'mg'),
}

def explain_meal(items: list[dict], totals: dict) -> dict:
    """Derived from stored nutrition, not visual guesses or external text models."""
    if not items:
        raise ValueError('Cannot explain an empty meal')
    if any('nutrients' not in item or 'source' not in item for item in items):
        raise ValueError('Versioned recipe source and nutrients required for each item')
    contributions = []
    for item in items:
        contributions.append({
            'food_id': item['food_id'], 'food_name': item['name'],
            'recipe_version': item.get('recipe_version'), 'nutrient_source': item['source'],
            'known_nutrients': {name: item['nutrients'].get(name) for name in REPORTED},
        })
    highlights, missing = [], []
    for key, (name, unit) in REPORTED.items():
        amount = totals.get(key)
        if amount is None or any(item['nutrients'].get(key) is None for item in items):
            missing.append(name)
            continue
        if amount <= 0:
            # Zero is a real measured/recorded value, not a missing value.
            highlights.append({'nutrient': key, 'total': amount, 'unit': unit, 'top_food': None,
                               'note': f'Known {name} total is {amount:g} {unit}.'})
            continue
        top = max(items, key=lambda item: item['nutrients'][key])
        portion = top['nutrients'][key]
        highlights.append({'nutrient': key, 'total': amount, 'unit': unit,
                           'top_food': top['name'], 'top_food_amount': portion,
                           'share_of_known_total_percent': round(100 * portion / amount, 1),
                           'note': f'{top["name"]} contributes {portion:g} {unit} of the known {amount:g} {unit} {name} total.'})
    return {'contributions': contributions, 'highlights': highlights,
            'missing_nutrients': missing,
            'uncertainty': 'Meal nutrients are documented recipe/serving estimates; actual preparation and portion may vary. Missing nutrients are not zero.',
            'medical_notice': 'For information only; not a medical diagnosis or personalised treatment.'}


def goal_context(periods: list[dict], goals: dict, *, min_days=3) -> dict:
    """Give neutral context only after enough logged days; never prescribe food or restrictions."""
    days = [period for period in periods if period.get('totals')]
    if len(days) < min_days:
        return {'status': 'insufficient_history', 'logged_days': len(days),
                'suggestions': [], 'note': 'Log at least three separate days before comparing patterns with your own goals.'}
    suggestions = []
    for nutrient, (label, unit) in REPORTED.items():
        target = goals.get(nutrient)
        if target is None:
            continue
        if not isinstance(target, (float, int)) or target <= 0:
            continue
        observed = [period['totals'].get(nutrient) for period in days]
        if any(value is None for value in observed):
            continue
        average = sum(observed) / len(observed)
        suggestions.append({'nutrient': nutrient, 'logged_days': len(observed),
                            'observed_daily_average': round(average, 2), 'user_goal': target,
                            'unit': unit, 'message': f'Your logged {label} averaged {average:.1f} {unit}/day across {len(observed)} logged days, compared with your own {target:g} {unit}/day goal. Review your log and goal if useful; no dietary restriction or deficiency is inferred.'})
    return {'status': 'informational_only', 'logged_days': len(days), 'suggestions': suggestions,
            'note': 'Unlogged meals, missing nutrients, allergies and variable portions can change this comparison; ask a qualified professional for individual advice.'}
