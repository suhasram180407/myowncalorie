"""Pure, deterministic recipe accounting. No nutrient database or inferred nutrient values.

Public JSON interface: calculate_recipe(payload) -> JSON-compatible dict. Decimal
quantities are serialized as strings so consumers never lose precision at JSON edges.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, localcontext
from typing import Any, Mapping


NUTRIENT_UNITS: dict[str, str] = {
    "energy_kcal": "kcal",
    "protein_g": "g",
    "total_fat_g": "g",
    "saturated_fat_g": "g",
    "carbohydrate_g": "g",
    "fiber_g": "g",
    "sugars_g": "g",
    "sodium_mg": "mg",
    "calcium_mg": "mg",
    "iron_mg": "mg",
    "potassium_mg": "mg",
    "magnesium_mg": "mg",
    "zinc_mg": "mg",
    "vitamin_c_mg": "mg",
    "thiamin_mg": "mg",
    "riboflavin_mg": "mg",
    "niacin_mg": "mg",
    "vitamin_b6_mg": "mg",
}


class NutritionInputError(ValueError):
    """A malformed input; does not describe incomplete nutrient coverage."""


def _object(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
        raise NutritionInputError(f"{path} must be an object with string keys")
    return value


def _fields(value: Mapping[str, Any], path: str, required: set[str], optional: set[str] = frozenset()) -> None:
    missing, extra = required - value.keys(), value.keys() - required - optional
    if missing or extra:
        raise NutritionInputError(f"{path}: missing {sorted(missing)}; unknown {sorted(extra)}")


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise NutritionInputError(f"{path} must be a nonempty string")
    return value.strip()


def _decimal(value: Any, path: str, *, positive: bool = False) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise NutritionInputError(f"{path} must be a decimal number")
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise NutritionInputError(f"{path} must be a decimal number") from exc
    if not number.is_finite() or number < 0 or (positive and number == 0):
        raise NutritionInputError(f"{path} must be finite and {'positive' if positive else 'nonnegative'}")
    if number and not -100 <= number.adjusted() <= 100:
        raise NutritionInputError(f"{path} magnitude must be between 1e-100 and 1e100")
    return number


def _string(value: Decimal) -> str:
    return format(value, "f")


@dataclass(frozen=True)
class Evidence:
    kind: str
    label: str

    @classmethod
    def parse(cls, value: Any, path: str) -> Evidence:
        data = _object(value, path)
        kind = data.get("kind")
        if kind == "authoritative_citation":
            _fields(data, path, {"kind", "organization", "citation", "url"})
            organization = _text(data["organization"], f"{path}.organization")
            citation = _text(data["citation"], f"{path}.citation")
            url = _text(data["url"], f"{path}.url")
            if not url.startswith("https://"):
                raise NutritionInputError(f"{path}.url must be an HTTPS citation")
            # A citation is supplied by the caller; this does not independently verify it.
            return cls(kind, f"{organization}: {citation} ({url})")
        if kind == "heuristic":
            _fields(data, path, {"kind", "reason"})
            return cls(kind, _text(data["reason"], f"{path}.reason"))
        raise NutritionInputError(f"{path}.kind must be authoritative_citation or heuristic")


@dataclass(frozen=True)
class Ingredient:
    name: str
    mass_g: Decimal
    per_100g: Mapping[str, Decimal]
    evidence: Evidence
    household_conversion: bool

    @classmethod
    def parse(cls, value: Any, path: str) -> Ingredient:
        data = _object(value, path)
        _fields(data, path, {"name", "per_100g", "evidence"}, {"mass_g", "household"})
        name = _text(data["name"], f"{path}.name")
        if ("mass_g" in data) == ("household" in data):
            raise NutritionInputError(f"{path}: specify exactly one of mass_g or household")
        if "mass_g" in data:
            mass = _decimal(data["mass_g"], f"{path}.mass_g", positive=True)
        else:
            household = _object(data["household"], f"{path}.household")
            _fields(household, f"{path}.household", {"unit", "quantity", "grams_per_unit"})
            _text(household["unit"], f"{path}.household.unit")
            mass = _decimal(household["quantity"], f"{path}.household.quantity", positive=True) * _decimal(
                household["grams_per_unit"], f"{path}.household.grams_per_unit", positive=True
            )
        nutrients = _object(data["per_100g"], f"{path}.per_100g")
        unknown = nutrients.keys() - NUTRIENT_UNITS.keys()
        if unknown:
            raise NutritionInputError(f"{path}.per_100g: unknown nutrients {sorted(unknown)}")
        parsed = {key: _decimal(amount, f"{path}.per_100g.{key}") for key, amount in nutrients.items()}
        return cls(name, mass, parsed, Evidence.parse(data["evidence"], f"{path}.evidence"),
                   "household" in data)


@dataclass(frozen=True)
class Cooking:
    yield_ratio: Decimal
    retention: Mapping[str, Decimal]
    evidence: Evidence

    @classmethod
    def parse(cls, value: Any) -> Cooking:
        data = _object(value, "cooking")
        _fields(data, "cooking", {"yield_ratio", "retention", "evidence"})
        retention = _object(data["retention"], "cooking.retention")
        unknown = retention.keys() - NUTRIENT_UNITS.keys()
        if unknown:
            raise NutritionInputError(f"cooking.retention: unknown nutrients {sorted(unknown)}")
        parsed = {key: _decimal(v, f"cooking.retention.{key}") for key, v in retention.items()}
        if any(v > 1 for v in parsed.values()):
            raise NutritionInputError("cooking.retention factors must be between 0 and 1")
        return cls(_decimal(data["yield_ratio"], "cooking.yield_ratio", positive=True), parsed,
                   Evidence.parse(data["evidence"], "cooking.evidence"))


@dataclass(frozen=True)
class Serving:
    name: str
    quantity: Decimal
    grams_per_unit: Decimal
    evidence: Evidence | None

    @classmethod
    def parse(cls, value: Any) -> Serving:
        data = _object(value, "serving")
        _fields(data, "serving", {"name", "quantity", "grams_per_unit"}, {"evidence"})
        return cls(_text(data["name"], "serving.name"),
                   _decimal(data["quantity"], "serving.quantity", positive=True),
                   _decimal(data["grams_per_unit"], "serving.grams_per_unit", positive=True),
                   Evidence.parse(data["evidence"], "serving.evidence") if "evidence" in data else None)

    @property
    def mass_g(self) -> Decimal:
        return self.quantity * self.grams_per_unit


@dataclass(frozen=True)
class Recipe:
    recipe_id: str
    ingredients: tuple[Ingredient, ...]
    cooking: Cooking | None
    serving: Serving | None

    @classmethod
    def parse(cls, value: Any) -> Recipe:
        data = _object(value, "recipe")
        _fields(data, "recipe", {"recipe_id", "ingredients"}, {"cooking", "serving"})
        ingredients = data["ingredients"]
        if not isinstance(ingredients, list) or not ingredients:
            raise NutritionInputError("ingredients must be a nonempty array")
        parsed = tuple(Ingredient.parse(item, f"ingredients[{index}]") for index, item in enumerate(ingredients))
        if len({item.name for item in parsed}) != len(parsed):
            raise NutritionInputError("ingredient names must be unique (missing-data references use names)")
        return cls(_text(data["recipe_id"], "recipe_id"), parsed,
                   Cooking.parse(data["cooking"]) if "cooking" in data else None,
                   Serving.parse(data["serving"]) if "serving" in data else None)


def calculate_recipe(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Calculate from a typed JSON payload using a fixed decimal arithmetic context."""
    with localcontext() as context:
        context.prec = 28
        context.rounding = ROUND_HALF_EVEN
        return _calculate_recipe(payload)


def _calculate_recipe(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Compute totals from explicitly supplied data; missing inputs produce null values.

    Per-100g inputs use the nutrient unit specified in NUTRIENT_UNITS; e.g.
    sodium_mg is milligrams per 100 grams of edible ingredient. Masses are edible
    grams. Cooking yield scales cooked mass; retention scales nutrient amount,
    never concentration. Missing retention is NOT interpreted as 100% retained.
    """
    recipe = Recipe.parse(payload)
    raw_mass = sum((item.mass_g for item in recipe.ingredients), Decimal(0))
    cooked_mass = raw_mass * (recipe.cooking.yield_ratio if recipe.cooking else 1)
    serving = recipe.serving
    # Serving units are recipe-specific measured or estimated grams, not a universal cup conversion.
    warnings: list[str] = []
    if serving and serving.mass_g > cooked_mass:
        warnings.append("Serving mass exceeds cooked recipe mass; per-serving values exceed batch totals.")

    uncertainty: list[dict[str, str]] = []
    for item in recipe.ingredients:
        uncertainty.append({"scope": f"ingredient:{item.name}", "kind": item.evidence.kind,
                            "label": item.evidence.label})
        if item.household_conversion:
            uncertainty.append({"scope": f"ingredient:{item.name}:household", "kind": "heuristic",
                                "label": "Ingredient-specific household grams_per_unit supplied by caller; measurement not verified."})
    if recipe.cooking:
        uncertainty.append({"scope": "cooking", "kind": recipe.cooking.evidence.kind,
                            "label": recipe.cooking.evidence.label})
    if serving:
        # Serving evidence describes the recipe-specific conversion, not every cup or egg.
        uncertainty.append({"scope": "serving", "kind": serving.evidence.kind if serving.evidence else "heuristic",
                            "label": serving.evidence.label if serving.evidence else
                            "Recipe-specific household grams_per_unit supplied by caller; measurement not verified."})

    output: dict[str, Any] = {}
    for key, unit in NUTRIENT_UNITS.items():
        known = Decimal(0)
        missing: list[str] = []
        for ingredient in recipe.ingredients:
            if key not in ingredient.per_100g:
                missing.append(f"ingredient:{ingredient.name}:per_100g")
            elif recipe.cooking and key not in recipe.cooking.retention:
                missing.append(f"ingredient:{ingredient.name}:cooking_retention")
            else:
                retention = recipe.cooking.retention[key] if recipe.cooking else Decimal(1)
                known += ingredient.per_100g[key] * ingredient.mass_g / 100 * retention
        complete = not missing
        factor = serving.mass_g / cooked_mass if serving else None
        output[key] = {
            "unit": unit,
            "total": _string(known) if complete else None,
            "per_100g_cooked": _string(known * 100 / cooked_mass) if complete else None,
            "per_serving": _string(known * factor) if complete and factor is not None else None,
            "known_subtotal": _string(known),
            "missing": missing,
        }

    return {
        "recipe_id": recipe.recipe_id,
        "raw_mass_g": _string(raw_mass),
        "cooked_mass_g": _string(cooked_mass),
        "serving": None if serving is None else {
            "name": serving.name,
            "quantity": _string(serving.quantity),
            "grams_per_unit": _string(serving.grams_per_unit),
            "mass_g": _string(serving.mass_g),
            "servings_per_batch": _string(cooked_mass / serving.mass_g),
        },
        "nutrients": output,
        "uncertainty": {
            "label": "heuristic" if any(entry["kind"] == "heuristic" for entry in uncertainty) else "caller_cited_unverified",
            "evidence": uncertainty,
        },
        "warnings": warnings,
    }
