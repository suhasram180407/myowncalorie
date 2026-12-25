# Initial Large-Scale Dataset Acquisition and Preparation Report — 2026-12-17

**Phase:** Dataset Acquisition, Validation, Deduplication, Database Population, and Split Preparation (no training executed).

---

## 1. Targets vs. Actual Observed Acquisition

| Target | Minimum Goal | Actual Acquired & Verified | Status | Notes |
|---|---:|---:|---|---|
| Unique original food images | 5,000 (stretch 15,000) | **18,720** (19,127 total files) | **PASS** | Cross-dataset SHA-256 duplicates (157) & Roboflow `.rf.*` augmentations (250) excluded from unique original count. |
| Annotated multi-food plate images | 1,000 | **7,245** unique plates (`FoodSeg103`: 7,070 unique SHA / 7,118 files + `Sohl Multi-Dish YOLO`: 127 unique base plates / 377 files + `Nutrition5k`: 1,200 multi-ingredient plates) | **PASS** | Indian Thali (ICVGIP 2025) host `cvit.iiit.ac.in` failed DNS resolution; RASOI requires noncommercial NC-SA terms & unverified access. |
| Measured-weight food images | 1,000 | **1,200** paired plates | **PASS** | Nutrition5k (`CC BY 4.0`) plates with measured total mass (g), calories, macros, and ingredient masses. |
| Paired RGB + Depth images | Available paired data | **1,200** RGB + **1,200** `depth_raw.png` | **PASS** | Verified against official GCS MD5 checksums. |
| Verified nutritional food entries | 500 | **817** unique USDA SR Legacy entries (+ 5 South Indian DB entries) | **PASS** | Extracted from official USDA SR Legacy 2018-04 JSON (`Public Domain / CC0`) across 16 food categories; synced to SQLite. |
| Standardized nutrient definitions | 30 | **36** | **PASS** | Covers energy, macros, fats (sat/MUFA/PUFA/trans), cholesterol, vitamins (A, B1, B2, B3, B5, B6, B9, B12, C, D, E, K), minerals (Ca, Fe, Mg, K, Na, Zn, P, Se, Cu, Mn), choline, water, fluoride. Missing values kept strictly `null`. |
| Documented standard recipes | 300 | **350** | **PASS** | 63+ USDA-sourced Katori Indian dishes (`CC BY 4.0`) + 287 documented Indian recipes (`Anupam007/indian-recipe-dataset`, prioritizing South Indian cuisines) linked to verified USDA FDC ingredient IDs. |
| Segmentation masks & boxes | Where available | **7,118** pixel masks (`FoodSeg103`) + **1,579** YOLO boxes (`Sohl Multi-Dish`) | **PASS** | Separate semantic ingredient masks (`FoodSeg103`) vs. dish bounding boxes (`Sohl YOLO`). |

---

## 2. Dataset-Wise Storage & Image Inventory

*(Excludes pretrained model weights, `.venv`, `node_modules`, and training checkpoints.)*

| Dataset Source | Total Files | Valid | Corrupt | Unique SHA-256 | Unique Originals | Size (MB) | License / Provenance |
|---|---:|---:|---:|---:|---:|---:|---|
| `foodseg103` (`fontainenathan/foodseg103`) | 7,118 | 7,118 | 0 | 7,070 | 7,070 | 1,155.53 | Apache 2.0 (annotations/code); Recipe1M+ image provenance |
| `indian_food_20_mit` (`l33tc0d3r/indian-food-classification`) | 6,269 | 6,269 | 0 | 6,184 | 6,184 | 1,532.74 | MIT (Kaggle card; upstream web collection) |
| `indian_food_images_80` (`iamsouravbanerjee/indian-food-images-dataset`) | 4,000 | 4,000 | 0 | 3,976 | 3,976 | 359.26 | Kaggle dataset (`Other` — research evaluation only) |
| `nutrition5k_paired` (Google Research GCS) | 1,200 | 1,200 | 0 | 1,200 | 1,200 | 526.67 | **CC BY 4.0** (verified official GCS MD5) |
| `sohl_multidish_yolo` (`SohlHealth/sohl-multidish-yolo-dataset`) | 377 | 377 | 0 | 377 | 127 | 48.33 | MIT card (Roboflow 3x augmented plates grouped by base ID) |
| `commons_sharealike_research` | 81 | 81 | 0 | 81 | 81 | 124.28 | **CC BY-SA 3.0/4.0** (per-file verified) |
| `commons_food_research` | 41 | 41 | 0 | 41 | 41 | 75.65 | **CC BY / CC0** (per-file verified) |
| `commons_indian_expanded` | 22 | 22 | 0 | 22 | 22 | 42.18 | **CC BY / CC BY-SA 3.0/4.0** (per-file verified) |
| `vlm_south_indian_eval` | 11 | 11 | 0 | 11 | 11 | 28.46 | **CC BY / CC BY-SA 4.0** (held-out eval only) |
| `vlm_benchmark_commons` | 8 | 8 | 0 | 8 | 8 | 14.48 | **CC BY-SA 3.0/4.0** (held-out eval only) |
| **TOTAL RAW IMAGE DIR** | **19,127** | **19,127** | **0** | **18,970** | **18,720** | **7,460.21 MB (7.285 GB)** | Includes `depth_raw.png`, masks, archives & raw files |
| **TOTAL PROCESSED DIR** | — | — | — | — | — | **8.93 MB** | Grouped split manifests & processed catalogs |
| **NUTRITION DATA (USDA + Recipes)** | — | — | — | — | — | **228.32 MB** | USDA SR Legacy JSON + CSVs + processed catalogs |

Detailed CSV audits:
- [dataset_storage_audit.csv](file:///d:/myowncalorie/reports/dataset_storage_audit.csv)
- [food_class_distribution.csv](file:///d:/myowncalorie/reports/food_class_distribution.csv)
- [nutritional_coverage_report.csv](file:///d:/myowncalorie/reports/nutritional_coverage_report.csv)
- [recipe_coverage_report.csv](file:///d:/myowncalorie/reports/recipe_coverage_report.csv)

---

## 3. Nutritional & Recipe Coverage Summary

- **USDA SR Legacy foods extracted:** **817** unique food entries across 16 USDA food categories (Grains, Legumes, Vegetables, Fruits, Dairy & Eggs, Nuts & Seeds, Fats & Oils, Spices, Poultry, Finfish & Shellfish, Beef, Lamb/Game, Baked Products, Soups/Sauces, Beverages, Meals/Entrees).
- **Nutrient coverage across 36 standardized definitions:** **26,008 populated values**, **3,404 `null` (missing) values**, **88.42% average coverage** per food. Missing values are preserved strictly as `null`, never zero.
- **SQLite database population:** All 36 `NutrientDefinition` rows, 817 USDA `Food`/`Ingredient` rows, and **25,808** new `IngredientNutrient` rows synced idempotently alongside the 5 previously imported South Indian reference dishes (`Idli`, `Plain Dosa`, `Sambar`, `Carrot Poriyal`, `Medu Vada`).
- **Standard recipes:** **350** documented recipes (`katori` 63+ USDA-sourced Indian dishes + 287 `Archana's Kitchen` Indian recipes prioritizing South Indian cuisines), with every recipe linked to ≥ 2 verified USDA FDC ingredient IDs. Undocumented cooked yields remain `null`.

---

## 4. Processed Training-Ready Splits (No Training Initiated)

- **Classification (`datasets/processed/classification/manifest.json`):** **10,304** unique deduplicated images (`train`: 9,707, `val`: 597).
- **Detection (`datasets/processed/detection/manifest.json`):** **377** multi-dish plates (**127** unique base plates, **1,579** YOLO bounding boxes, grouped strictly by base plate ID across `train`/`val`/`test`).
- **Segmentation & Ingredients (`datasets/processed/segmentation/manifest.json`):** **7,118** images paired with 104-class semantic ingredient masks (`train`: 4,983, `test`: 2,135).
- **Portion & Depth (`datasets/processed/portion/manifest.json`):** **1,200** paired RGB + `depth_raw.png` plates with measured mass (g) and calories (`train`: 849, `val`: 174, `test`: 177).
- **Held-out Evaluation Isolation:** `vlm_benchmark_commons_20261216` and `vlm_south_indian_eval_20261217` remain strictly excluded from training/validation splits.

---

## 5. Visual Contact Sheets

- [south_indian_classes_sheet.png](file:///d:/myowncalorie/reports/contact_sheets/south_indian_classes_sheet.png)
- [multifood_yolo_boxes_sheet.png](file:///d:/myowncalorie/reports/contact_sheets/multifood_yolo_boxes_sheet.png)
- [foodseg103_masks_sheet.png](file:///d:/myowncalorie/reports/contact_sheets/foodseg103_masks_sheet.png)
- [nutrition5k_rgb_depth_weight_sheet.png](file:///d:/myowncalorie/reports/contact_sheets/nutrition5k_rgb_depth_weight_sheet.png)

---

## 6. Remaining Blockers & Gaps

1. **Fine-grained South Indian sub-classes below 300 originals/class:** `idli` (**339**), `masala_dosa` (**305**), `chapati` (**459**), `samosa` (**271**) have strong coverage, whereas `medu_vada`, `carrot_poriyal`, `beans_poriyal`, `cabbage_poriyal`, `beetroot_poriyal`, `sambar`, `rasam`, `ven_pongal`, `rava_upma`, and `coconut_chutney` remain under 50 unique originals each and require targeted real-meal collection (`docs/data_collection_guide.md` + `scripts/import_real_meals.py`).
2. **External access/license blockers:**
   - **Indian Thali Dataset (ICVGIP 2025):** Project host `cvit.iiit.ac.in` failed DNS resolution (`Errno 11001`).
   - **ICMR-NIN IFCT 2017:** Electronic product redistribution requires written NIN permission; USDA SR Legacy (`Public Domain / CC0`) used instead.
   - **Commercial provenance review:** `indian_food_20_mit` (MIT card), `indian_food_images_80`, and `foodseg103` (Apache 2.0 annotations) are acquired for research/development; commercial redistribution requires separate upstream photographer clearance, whereas **Nutrition5k (`CC BY 4.0`)**, **USDA SR Legacy (`CC0`)**, and **Wikimedia Commons (`CC BY / CC BY-SA / CC0`)** carry verified open licenses.
