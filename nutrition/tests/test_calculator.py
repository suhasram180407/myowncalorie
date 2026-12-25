"""Synthetic arithmetic fixtures only: numbers below are NOT food nutrient claims."""

import json
import unittest
from decimal import Decimal, localcontext
from pathlib import Path

from nutrition import NUTRIENT_UNITS, NutritionInputError, calculate_recipe


EVIDENCE = {"kind": "heuristic", "reason": "Synthetic unit-test fixture; not food data"}


def sample():
    return {
        "recipe_id": "synthetic-test-only",
        "ingredients": [
            {"name": "synthetic A", "mass_g": "200", "per_100g": {
                "energy_kcal": "100", "protein_g": "10", "sodium_mg": "0",
            }, "evidence": EVIDENCE},
            {"name": "synthetic B", "mass_g": "100", "per_100g": {
                "energy_kcal": "300", "protein_g": "20", "sodium_mg": "30",
            }, "evidence": EVIDENCE},
        ],
    }


class CalculatorTests(unittest.TestCase):
    def test_raw_arithmetic_and_per_100g(self):
        output = calculate_recipe(sample())
        self.assertEqual(output["raw_mass_g"], "300")
        self.assertEqual(output["cooked_mass_g"], "300")
        self.assertEqual(output["nutrients"]["energy_kcal"]["total"], "500")
        self.assertEqual(output["nutrients"]["energy_kcal"]["per_100g_cooked"], "166.6666666666666666666666667")
        self.assertEqual(output["nutrients"]["protein_g"]["total"], "40")
        self.assertEqual(output["nutrients"]["sodium_mg"]["total"], "30")
        self.assertIsNone(output["nutrients"]["energy_kcal"]["per_serving"])
        self.assertEqual(output["nutrients"]["total_fat_g"]["known_subtotal"], "0")
        self.assertIsNone(output["nutrients"]["total_fat_g"]["total"])
        self.assertEqual(output["nutrients"]["total_fat_g"]["unit"], "g")
        self.assertEqual(set(output["nutrients"]), set(NUTRIENT_UNITS))

    def test_cooking_retention_and_household_serving(self):
        recipe = sample()
        recipe["cooking"] = {"yield_ratio": "0.8", "retention": {
            "energy_kcal": "0.9", "protein_g": "0.5", "sodium_mg": "1",
        }, "evidence": EVIDENCE}
        recipe["serving"] = {"name": "cup", "quantity": "0.5", "grams_per_unit": "120"}
        result = calculate_recipe(recipe)
        self.assertEqual(result["cooked_mass_g"], "240.0")
        self.assertEqual(result["nutrients"]["energy_kcal"]["total"], "450.0")
        self.assertEqual(result["nutrients"]["energy_kcal"]["per_100g_cooked"], "187.5")
        self.assertEqual(result["nutrients"]["energy_kcal"]["per_serving"], "112.500")
        self.assertEqual(result["nutrients"]["protein_g"]["total"], "20.0")
        self.assertEqual(result["serving"]["servings_per_batch"], "4")
        self.assertEqual(result["uncertainty"]["label"], "heuristic")

    def test_household_input_conversion(self):
        recipe = sample()
        recipe["ingredients"][0].pop("mass_g")
        recipe["ingredients"][0]["household"] = {
            "unit": "tablespoon", "quantity": "2", "grams_per_unit": "100"
        }
        result = calculate_recipe(recipe)
        self.assertEqual(result["nutrients"]["energy_kcal"]["total"], "500")
        self.assertTrue(any(e["scope"] == "ingredient:synthetic A:household"
                            for e in result["uncertainty"]["evidence"]))

    def test_missing_ingredient_data_never_becomes_zero(self):
        recipe = sample()
        del recipe["ingredients"][1]["per_100g"]["protein_g"]
        result = calculate_recipe(recipe)["nutrients"]["protein_g"]
        self.assertIsNone(result["total"])
        self.assertIsNone(result["per_100g_cooked"])
        self.assertEqual(result["known_subtotal"], "20")
        self.assertEqual(result["missing"], ["ingredient:synthetic B:per_100g"])

    def test_missing_retention_never_assumes_full_retention(self):
        recipe = sample()
        recipe["cooking"] = {"yield_ratio": "1.2", "retention": {"energy_kcal": "1"}, "evidence": EVIDENCE}
        result = calculate_recipe(recipe)
        self.assertEqual(result["cooked_mass_g"], "360.0")
        self.assertEqual(result["nutrients"]["energy_kcal"]["total"], "500")
        self.assertIsNone(result["nutrients"]["protein_g"]["total"])
        self.assertEqual(len(result["nutrients"]["protein_g"]["missing"]), 2)

    def test_partial_retention_and_ingredient_missing(self):
        recipe = sample()
        del recipe["ingredients"][1]["per_100g"]["protein_g"]
        recipe["cooking"] = {"yield_ratio": "1", "retention": {"protein_g": "0.5"}, "evidence": EVIDENCE}
        protein = calculate_recipe(recipe)["nutrients"]["protein_g"]
        self.assertEqual(protein["known_subtotal"], "10.0")
        self.assertEqual(protein["missing"], ["ingredient:synthetic B:per_100g"])

    def test_repeatable_json(self):
        recipe = sample()
        reference = json.dumps(calculate_recipe(recipe), sort_keys=True)
        with localcontext() as context:
            context.prec = 5
            self.assertEqual(reference, json.dumps(calculate_recipe(recipe), sort_keys=True))

    def test_zero_retention_is_known_zero(self):
        recipe = sample()
        recipe["cooking"] = {"yield_ratio": "1", "retention": {"energy_kcal": "0"}, "evidence": EVIDENCE}
        energy = calculate_recipe(recipe)["nutrients"]["energy_kcal"]
        self.assertEqual(energy["total"], "0")
        self.assertEqual(energy["missing"], [])

    def test_reject_invalid_inputs(self):
        cases = [
            (lambda r: r["ingredients"][0].update(mass_g="-1")),
            (lambda r: r["ingredients"][0].update(mass_g="NaN")),
            (lambda r: r["ingredients"][0].update(mass_g=True)),
            (lambda r: r["ingredients"][0]["per_100g"].update(energy_kcal="Infinity")),
            (lambda r: r["ingredients"][0]["per_100g"].update(protein_g="-1")),
            (lambda r: r["ingredients"][0]["per_100g"].update(unrecognized_g="1")),
            (lambda r: r["ingredients"][0].update(household={"unit": "cup", "quantity": 1, "grams_per_unit": 50})),
            (lambda r: r["ingredients"].append(r["ingredients"][0].copy())),
            (lambda r: r["ingredients"][0].update(evidence={"kind": "heuristic"})),
            (lambda r: r["ingredients"][0].update(evidence={"kind": "authoritative_citation",
                         "organization": "Example", "citation": "Example", "url": "http://invalid"})),
            (lambda r: r.update(cooking={"yield_ratio": "0", "retention": {}, "evidence": EVIDENCE})),
            (lambda r: r.update(cooking={"yield_ratio": "1", "retention": {"energy_kcal": "1.01"}, "evidence": EVIDENCE})),
            (lambda r: r.update(serving={"name": "cup", "quantity": 0, "grams_per_unit": 100})),
            (lambda r: r.update(extra="ignored?")),
        ]
        for change in cases:
            with self.subTest(change=change):
                recipe = sample()
                change(recipe)
                with self.assertRaises(NutritionInputError):
                    calculate_recipe(recipe)

    def test_citations_are_caller_supplied_not_independently_verified(self):
        recipe = sample()
        citation = {"kind": "authoritative_citation", "organization": "Example institution",
                    "citation": "Illustrative citation only", "url": "https://example.org/test"}
        for ingredient in recipe["ingredients"]:
            ingredient["evidence"] = citation
        result = calculate_recipe(recipe)
        self.assertEqual(result["uncertainty"]["label"], "caller_cited_unverified")
        self.assertIn("Example institution", result["uncertainty"]["evidence"][0]["label"])

    def test_source_backed_reference_portions(self):
        # Values/portions verified against direct USDA FoodData Central records;
        # no live network needed for repeatable unit tests.
        seed_path = Path(__file__).resolve().parents[1] / "seed_data.json"
        with seed_path.open(encoding="utf-8") as stream:
            seeds = json.load(stream)
        expected = {
            "usda-sr-legacy-169757-white-rice-cooked-cup": ("158", "205.4", "0.05", "1"),
            "usda-sr-legacy-173424-hard-boiled-egg-large": ("50", "77.5", "1.12", "124"),
            "usda-sr-legacy-171265-whole-milk-cup": ("244", "148.84", "5.05", "43"),
        }
        self.assertEqual(len(seeds["recipes"]), 3)
        for recipe in seeds["recipes"]:
            with self.subTest(recipe=recipe["recipe_id"]):
                mass, energy, sugars, sodium = expected[recipe["recipe_id"]]
                result = calculate_recipe(recipe)
                self.assertEqual(result["cooked_mass_g"], mass)
                self.assertEqual(result["serving"]["servings_per_batch"], "1")
                self.assertEqual(result["nutrients"]["energy_kcal"]["per_serving"], energy)
                self.assertEqual(Decimal(result["nutrients"]["sugars_g"]["per_100g_cooked"]), Decimal(sugars))
                self.assertEqual(Decimal(result["nutrients"]["sodium_mg"]["per_100g_cooked"]), Decimal(sodium))
                self.assertTrue(all(not result["nutrients"][name]["missing"] for name in (
                    "energy_kcal", "protein_g", "total_fat_g", "saturated_fat_g",
                    "carbohydrate_g", "fiber_g", "sugars_g", "sodium_mg")))
                self.assertIsNone(result["nutrients"]["calcium_mg"]["total"])
                self.assertEqual(result["uncertainty"]["label"], "caller_cited_unverified")
                self.assertEqual([entry["kind"] for entry in result["uncertainty"]["evidence"]],
                                 ["authoritative_citation", "authoritative_citation"])


    def test_verified_v2_micronutrients_are_separate_source_version(self):
        source = Path(__file__).resolve().parents[1] / "seed_data_v2.json"
        seeds = json.loads(source.read_text(encoding="utf-8"))
        expected = {"169757": ("10.0", "0.2", "35.0"),
                    "173424": ("50.0", "1.19", "126.0"),
                    "171265": ("113.0", "0.03", "132.0")}
        self.assertEqual(seeds["schema_version"], 2)
        self.assertEqual(len(seeds["recipes"]), 3)
        for recipe in seeds["recipes"]:
            result = calculate_recipe(recipe)
            fdc_id = recipe["recipe_id"].split("-")[3]
            per100 = result["nutrients"]
            for field, truth in zip(("calcium_mg", "iron_mg", "potassium_mg"), expected[fdc_id]):
                self.assertEqual(Decimal(per100[field]["per_100g_cooked"]), Decimal(truth))
                self.assertEqual(per100[field]["unit"], "mg")
            self.assertTrue(all(not nutrient["missing"] for nutrient in per100.values()))


if __name__ == "__main__":
    unittest.main()
