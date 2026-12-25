"""Recipe nutrient calculations with an explicit JSON-friendly boundary."""

from .calculator import NUTRIENT_UNITS, NutritionInputError, calculate_recipe

__all__ = ["NUTRIENT_UNITS", "NutritionInputError", "calculate_recipe"]
