# Nutrition validation report

## Scope and data provenance

Implemented a deterministic, typed (frozen dataclasses, `Decimal`) recipe calculator in `nutrition/calculator.py`. **Three USDA SR Legacy, single-food reference portions** are included in `nutrition/seed_data.json`: already-cooked white rice, already-hard-boiled egg, and ready-to-consume whole milk. For every seed, eight per-100g nutrients and its exact listed household portion weight were checked directly against the official USDA FoodData Central API response, including each nutrient's ID and unit. They are **not** recipes for preparing raw foods, cannot establish method-specific cooking retention, and make no homemade-versus-restaurant claim. Other actual food values must not be added without independently verified authoritative records. All calculator test-fixture numbers outside `seed_data.json` are explicitly synthetic arithmetic fixtures, not measured food values. A caller-supplied citation is preserved but labeled `caller_cited_unverified`; a URL supplied in arbitrary user input is not independently verified by the calculator. The three checked seeds have independent provenance documented below; the runtime output uses the same cautious label because it cannot itself authenticate citations.

## Direct USDA source validation (2026-12-14)

All values below came from the **official USDA FoodData Central API raw JSON**, `foodNutrients[].nutrient.id`, `.unitName`, `.amount` (per 100 g for SR Legacy foods), and `foodPortions[].amount`, `.modifier`, `.gramWeight`. Queried the individual official endpoint for each FDC ID and inspected the response with isolated (`python -I`) JSON parsing, without executing downloaded content. Nutrient IDs: energy 1008 (kcal), protein 1003 (g), total lipid 1004 (g), saturated fat 1258 (g), carbohydrate by difference 1005 (g), total dietary fiber 1079 (g), total sugars 2000 (g), sodium 1093 (mg). The API also contains energy ID 1062 in kJ; **that was not used**. Similarly, carbohydrate ID 2039 has null amounts, so carbohydrate ID 1005 was used. A true zero (e.g. fiber in milk) is distinct from a missing/null amount.

| FDC food and direct authoritative source | Energy kcal | Protein g | Total fat g | Saturated fat g | Carbohydrate g | Fiber g | Total sugars g | Sodium mg | Documented household portion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [169757 — Rice, white, long-grain, regular, unenriched, cooked without salt](https://api.nal.usda.gov/fdc/v1/food/169757?api_key=DEMO_KEY) | 130 | 2.69 | 0.28 | 0.077 | 28.17 | 0.4 | 0.05 | 1 | 1 cup = 158 g |
| [173424 — Egg, whole, cooked, hard-boiled](https://api.nal.usda.gov/fdc/v1/food/173424?api_key=DEMO_KEY) | 155 | 12.58 | 10.61 | 3.267 | 1.12 | 0 | 1.12 | 124 | 1 large egg = 50 g |
| [171265 — Milk, whole, 3.25% milkfat, with added vitamin D](https://api.nal.usda.gov/fdc/v1/food/171265?api_key=DEMO_KEY) | 61 | 3.15 | 3.25 | 1.865 | 4.8 | 0 | 5.05 | 43 | 1 cup = 244 g |

All nutrient columns are **per 100 g**, not per portion; portion masses are independent fields in the same USDA records. For example, calculated energy of the USDA-described serving equals 205.4 kcal per 158 g rice cup, 77.5 kcal per 50 g large hard-boiled egg, and 148.84 kcal per 244 g milk cup. These are exact products of the displayed per-100g values and masses, not separately sourced rounded USDA serving estimates. The USDA data do not verify a homemade or restaurant provenance. API `DEMO_KEY` is USDA's public example access token, not a private credential; requests may be rate-limited. No USDA Foundation ZIP values were used: the inspected Foundation ZIP lacked the nutrient rows necessary to map a food to per-100g quantities.


## Backend JSON contract (version 1)

Import `from nutrition import calculate_recipe, NutritionInputError, NUTRIENT_UNITS` from the project root. Call `calculate_recipe(payload)` with a Python dictionary decoded from JSON. On invalid input catch `NutritionInputError` and return a client validation error. Inputs are JSON numbers or decimal strings; **outputs are decimal strings** for precision, never floating-point JSON numbers. `null` means unavailable, never zero.

```json
{
  "recipe_id": "synthetic-example-only",
  "ingredients": [
    {
      "name": "synthetic ingredient A",
      "mass_g": "200",
      "per_100g": {"energy_kcal": "100", "protein_g": "10"},
      "evidence": {"kind": "heuristic", "reason": "Illustrative arithmetic only; not food data"}
    },
    {
      "name": "synthetic ingredient B",
      "household": {"unit": "cup", "quantity": "1", "grams_per_unit": "100"},
      "per_100g": {"energy_kcal": "300"},
      "evidence": {"kind": "heuristic", "reason": "Illustrative arithmetic only; not food data"}
    }
  ],
  "cooking": {
    "yield_ratio": "0.8",
    "retention": {"energy_kcal": "0.9", "protein_g": "0.5"},
    "evidence": {"kind": "heuristic", "reason": "Illustrative cooking factors, not validated"}
  },
  "serving": {"name": "cup", "quantity": "0.5", "grams_per_unit": "120"}
}
```

Ingredient edible input mass is **exactly one** of `mass_g` or `household` (`quantity * grams_per_unit`). Every available `per_100g` value uses units in its nutrient key and represents the listed amount in **100 g of edible ingredient**, not the amount for the whole ingredient. Supported keys and units now include `energy_kcal` (kcal), `protein_g`, `total_fat_g`, `saturated_fat_g`, `carbohydrate_g`, `fiber_g`, `sugars_g` (g), and `sodium_mg`, `calcium_mg`, `iron_mg`, `potassium_mg`, `magnesium_mg`, `zinc_mg`, `vitamin_c_mg`, `thiamin_mg`, `riboflavin_mg`, `niacin_mg`, `vitamin_b6_mg` (mg). Nutrients omitted from an ingredient are unknown; zero must be explicitly specified. Distinct ingredient names are required. Each ingredient needs `evidence`: `{ "kind": "heuristic", "reason": "..." }` or `{ "kind": "authoritative_citation", "organization": "...", "citation": "...", "url": "https://..." }`. Only use the latter after independently verifying the underlying entry; the software cannot do that for you.

Without `cooking`, the recipe is raw/unadjusted (`yield_ratio = 1`, retention 1) and the output's `cooked_mass_g` is simply input mass. With `cooking`, positive `yield_ratio = final edible mass / initial edible mass` (can exceed 1 for water uptake); `retention` maps nutrient keys to **explicit** fractions from 0 to 1. Missing retention produces an unknown output for that nutrient instead of silently assuming no nutrient loss. Total retained amount is sum of `per_100g * mass_g / 100 * retention`; cooked mass is sum of ingredient mass times yield ratio; cooked concentration uses retained nutrient total divided by cooked mass. These global cooking factors are approximations: actual ingredient- and method-specific factors can vary. A cooking `evidence` object is mandatory when cooking is supplied.

Optional `serving` gives a **recipe-specific** household conversion: `name` (e.g. `cup`), positive `quantity` (e.g. `0.5`), positive `grams_per_unit` (grams of cooked recipe per one unit). The household serving mass is `quantity * grams_per_unit`, serving count is `cooked_mass_g / serving_mass_g`, per-serving nutrient is retained batch total times `serving_mass_g / cooked_mass_g`. Unit weights are caller-provided and explicitly marked as unverified heuristic, **not** universal cup or spoon equivalents, unless optional `serving.evidence` cites a specifically verified serving weight (as with the three USDA reference seeds). An ingredient `household` conversion is always labeled heuristic; supply `mass_g` when the ingredient mass is sourced directly, as in the seeds. Serving mass larger than the batch raises a warning, not a false clamp.

Output top-level keys: `recipe_id`, `raw_mass_g`, `cooked_mass_g`, `serving` (object or null; includes `name`, `quantity`, `grams_per_unit`, `mass_g`, `servings_per_batch`), `nutrients`, `uncertainty`, `warnings`. For **every** supported nutrient, `nutrients[key]` contains `unit`, `total`, `per_100g_cooked`, `per_serving`, `known_subtotal`, and `missing` (ordered list of `ingredient:<name>:per_100g` or `ingredient:<name>:cooking_retention`). If any ingredient lacks a nutrient or required cooking retention, all derived values for that nutrient are null; `known_subtotal` still reports the computable arithmetic contribution as a lower-bound subtotal, never a full recipe value or a verified nutrient claim. `per_serving` is null when no serving is provided, even if a batch total is known. `uncertainty.label` is `heuristic` if any input or conversion is heuristic, otherwise `caller_cited_unverified`; `uncertainty.evidence` preserves labels and scopes. Downstream interfaces must display missing-data and uncertainty labels, not advertise incomplete subtotals as full recipe values. Authoritative citation assertions are not verified by this code.

Validation rejects unexpected input fields, unsupported nutrients, duplicate ingredient names, absent/invalid evidence, zero/negative ingredient mass or serving conversions, out-of-range retention, and nonfinite numbers. Fixed 28-digit half-even decimal context makes arithmetic reproducible independently of caller decimal context. This is nutrient bookkeeping, **not** medical advice or dietary validation, and it does not infer nutrients, moisture, density, absorption, or actual ingredient-specific cooking changes.

## Test execution

Run using the project's Python 3.11 environment from project root:

```bash
.venv/Scripts/python.exe -m unittest discover -s nutrition/tests -v
```

Tests cover raw and cooked totals, yield >1 and <1, fractional household servings and ingredient weights, explicit zero retention, missing nutrient/retention propagation, partial known subtotals, source labeling, units, invalid inputs, JSON serialization, and decimal-context-independent repeatability. Offline seed tests cover the original three USDA servings and the later versioned micronutrient extension; all other fixtures use synthetic values.

## Version 2 micronutrient extension — 2026-12-16

Three official USDA FDC SR Legacy (publication 2019-04-01) JSON records were downloaded individually to isolated folders: FDC 169757 cooked rice, 173424 hard-boiled egg, 171265 whole milk. Each record's description, release type, original 8 nutrient ID/unit/amount pairs and serving identity were compared against `nutrition/seed_data.json` before adding any values. `scripts/build_usda_micros.py` (run with Python 3.11 `-I`) validated **ten additional per-100g mg nutrient IDs** (calcium 1087, iron 1089, magnesium 1090, potassium 1092, zinc 1095, vitamin C 1162, thiamin 1165, riboflavin 1166, niacin 1167, vitamin B6 1175) and wrote `nutrition/seed_data_v2.json` without overwriting the original data. True zero vitamin C values are preserved; missing values stay null. Vitamin A/D/B12 microgram records were **not imported** because the downloaded API payload rendered those unit strings ambiguously (`�g`); independent unit verification is needed.

A fresh SQLite Alembic database successfully ran both importers. With 1 cited 158-g rice cup and 2 cited 50-g eggs, the actual `/api/v1/nutrition/calculate` response returned **360.4 kcal, calcium 65.8 mg, iron 1.506 mg, potassium 181.3 mg, magnesium 28.96 mg and zinc 1.824 mg** using `usda-sr-legacy-169757-v2` / `...173424-v2` recipe versions. `scripts/import_reference_micros.py` was rerun idempotently. In the existing local SQLite DB, 6 historical nutrition snapshots retained the identical SHA-256 (`12ac3996c2f880328a3565f71299d987e5073ddc79238292c294dc96d06db2b2`) before and after v2 import. This does **not** validate a homemade South Indian recipe or infer unseen nutrients.

