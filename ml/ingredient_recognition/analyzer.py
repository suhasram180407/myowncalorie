"""Visible ingredient intelligence with strict separation of observed vs inferred."""
from __future__ import annotations

from dataclasses import asdict, dataclass

HIDDEN_COOKING_ADDITIONS = ("oil", "ghee", "salt", "sugar", "cooking oil", "olive oil")

PORIYAL_VARIETY_CUES: dict[str, tuple[str, ...]] = {
    "carrot_poriyal": ("carrot", "carrots", "grated carrot"),
    "beans_poriyal": ("bean", "beans", "green beans", "french beans"),
    "cabbage_poriyal": ("cabbage", "shredded cabbage"),
    "beetroot_poriyal": ("beetroot", "beet"),
    "potato_poriyal": ("potato", "potatoes"),
    "cauliflower_poriyal": ("cauliflower", "gobi"),
}


@dataclass(frozen=True)
class IngredientIntelligence:
    dish_name: str
    refined_dish_name: str
    visually_observed: list[str]
    inferred_from_recipe: list[str]
    unknown_or_inaccessible: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def disambiguate_poriyal(dish_name: str, visible_ingredients: list[str]) -> str:
    """Refine generic 'poriyal' into a specific vegetable poriyal from visible cues."""
    norm = dish_name.strip().lower().replace(" ", "_")
    if "poriyal" not in norm:
        return norm
    # If already a specific variety, keep it
    if norm in PORIYAL_VARIETY_CUES or norm == "mixed_vegetable_poriyal":
        return norm

    vis_lower = " ".join(v.lower() for v in visible_ingredients)
    matched = [variety for variety, cues in PORIYAL_VARIETY_CUES.items() if any(c in vis_lower for c in cues)]
    if len(matched) == 1:
        return matched[0]
    if len(matched) > 1:
        return "mixed_vegetable_poriyal"
    return norm


def analyze_ingredients(
    dish_name: str,
    visible_ingredients: list[str],
    *,
    recipe_ingredients: list[str] | None = None,
) -> IngredientIntelligence:
    """Separate visually observed ingredients from recipe-inferred and hidden ones."""
    observed = [
        ing.strip()
        for ing in visible_ingredients
        if ing and ing.strip() and ing.strip().casefold() not in HIDDEN_COOKING_ADDITIONS
    ]
    refined = disambiguate_poriyal(dish_name, observed)

    obs_lower = {o.casefold() for o in observed}
    inferred: list[str] = []
    if recipe_ingredients:
        for r in recipe_ingredients:
            rc = r.strip()
            if rc and rc.casefold() not in obs_lower and rc.casefold() not in HIDDEN_COOKING_ADDITIONS:
                inferred.append(rc)

    unknown = [
        "cooking oil / ghee quantity (not measurable from pixels)",
        "salt / sugar / spice amounts (visually inaccessible)",
    ]
    return IngredientIntelligence(
        dish_name=dish_name,
        refined_dish_name=refined,
        visually_observed=observed,
        inferred_from_recipe=inferred,
        unknown_or_inaccessible=unknown,
    )
