# Dataset Quality and Validation Report — Updated 2026-12-17

## 1. Large-Scale Acquisition Validation (`scripts/validate_and_audit_datasets.py`)

- **Total scanned image files:** **19,127** across 10 dataset sources.
- **Full decode & integrity verification (`PIL.Image.verify()` + dimensions + SHA-256):** **19,127 / 19,127 valid (0 corrupt files)**.
- **Cross-dataset & exact byte deduplication:** **157 exact SHA-256 duplicates** identified and excluded from unique processed classification totals (**18,970** unique SHA-256 files).
- **Roboflow augmentation detection (`sohl_multidish_yolo`):** Identified **377** image files representing **127** unique base plates (3× augmented copies per plate sharing `.rf.<hash>` suffixes). Grouped all augmented variants by `base_plate` ID in `datasets/processed/detection/manifest.json` so no augmented plate leaks across `train`/`val`/`test`, and counted only **127** toward `unique_original_images` (**18,720** total unique originals).
- **Annotation alignment checks:**
  - `FoodSeg103`: **7,118 / 7,118** images paired with matching PNG segmentation masks across 104 semantic classes.
  - `Sohl Multi-Dish YOLO`: **377 / 377** images paired with `.txt` YOLO label files (**1,579** validated bounding boxes).
  - `Nutrition5k`: **1,200 / 1,200** overhead `rgb.png` plates verified against GCS Base64 MD5 checksums, paired with `depth_raw.png`, and joined to `dish_metadata_cafe1/2.csv` (`total_mass_g > 0`).
- **Nutritional & recipe integrity:** **817** USDA SR Legacy entries checked for non-null `energy_kcal`, standardized units across **36** nutrient definitions, and `null` preservation for 3,404 missing nutrient cells.

## 2. Prior Focused Nutrition5k 24-Plate dHash Audit (2026-12-15)

Scope: **24 initially acquired Nutrition5k overhead RGB plate images** (`data_pipeline/preprocessing/nutrition5k_manifest.json`, seed 42, dHash Hamming threshold 4). All 24 decoded at 640×480 with 0 exact duplicates and 18 dHash candidate pairs grouped cleanly; all 24 are included without double-counting in the expanded dataset inventory.
