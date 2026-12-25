# MyOwnCal Real-Meal Data Collection Guide

This guide defines how to photograph, measure, and annotate real-world Indian and South Indian meals for **MyOwnCal** so that data can be imported incrementally into `datasets/manifests/real_meals_manifest.json` while keeping independent evaluation data strictly separate from training and validation data.

---

## 1. Required Food Varieties

### Priority South Indian & Tamil Dishes
- **Breakfast:** `idli`, `rava_idli`, `plain_dosa`, `masala_dosa`, `rava_dosa`, `uttapam`, `onion_uttapam`, `ven_pongal`, `rava_upma`, `semiya_upma`, `idiyappam`, `appam`, `medu_vada`, `masala_vada`, `bonda`, `poori`, `chapati`, `parotta`
- **Rice varieties:** `plain_white_rice`, `brown_rice`, `curd_rice`, `lemon_rice`, `tomato_rice`, `tamarind_rice`, `coconut_rice`, `sambar_rice`, `vegetable_biryani`, `egg_biryani`, `chicken_biryani`
- **Gravies & stews:** `sambar`, `rasam`, `vegetable_kootu`, `vegetable_kurma`, `puli_kuzhambu`, `vatha_kuzhambu`, `kara_kuzhambu`, `dal`, `egg_curry`, `fish_curry`, `chicken_curry`, `paneer_curry`
- **Poriyal & vegetable sides:** `carrot_poriyal`, `beans_poriyal`, `cabbage_poriyal`, `beetroot_poriyal`, `potato_poriyal`, `cauliflower_poriyal`, `mixed_vegetable_poriyal`, `spinach_preparation`
- **Chutneys & accompaniments:** `coconut_chutney`, `tomato_chutney`, `onion_chutney`, `mint_chutney`, `coriander_chutney`, `peanut_chutney`, `pickle`, `appalam`
- **Negative / edge-case samples:** Empty plates, cutlery-only tables, non-food objects, and regional dishes outside the core taxonomy (`unknown_food`).

### Target Sample Counts
- **Independent held-out evaluation pilot:** **30–50 complete real meals** (covering isolated dishes, multi-food plates, breakfast combos, South Indian thalis, homemade and restaurant meals, plus 5+ empty plates / non-food / unknown-food negatives).
- **Training/validation expansion (per difficult class):** **300–1,000 original photographs** per poorly recognized class across multiple households, restaurants, plates, and lighting conditions.
- **Rule:** Never count augmented or cropped copies of the same photo as independent originals.

---

## 2. Photography Protocol

- **Camera angles:**
  - `top_down` (~90° overhead) — best for plate area and multi-food separation.
  - `oblique_45` (~45° dining angle) — best for depth, stacked idlis/pooris, and bowl contents.
  - `side` (~15–30° optional) — helpful for height/thickness of dosas, vadas, and rice mounds.
- **Lighting conditions:** Capture across `daylight`, `indoor_warm`, `indoor_bright`, and `low_light` / `mixed` conditions. Avoid severe motion blur or heavy flash glare.
- **Plate & scale:** Where available, measure plate outer diameter in cm (`plate_diameter_cm`) or include a standard spoon/coin/known plate size for portion calibration.
- **Privacy:** Avoid capturing faces, personal documents, phone screens, or identifiable kitchen backgrounds.

---

## 3. Measurement & Annotation Rules

1. **Food identity (`food_name`):** Use the canonical name from `configs/food_taxonomy.yaml` where applicable (e.g., `carrot_poriyal`, `medu_vada`, `sambar`). Use `empty_plate` or `non_food` for negatives.
2. **Visible ingredients (`visible_ingredients`):** Record **only** ingredients directly visible in the photograph (e.g., `grated carrot`, `mustard seeds`, `curry leaves`, `rice`).
   - **Never** list hidden cooking additions (`oil`, `ghee`, `salt`, `sugar`) as `visible_ingredients`.
3. **Known recipe ingredients (`known_recipe_ingredients`):** For homemade meals where you know the recipe, record the actual recipe ingredients separately here (including oil/ghee/spices).
4. **Piece counts (`piece_count`):** Record exact integer count for countable items (`idli`, `medu_vada`, `poori`, `chapati`, `dosa`, `boiled_egg`, `bonda`). Leave `null` for continuous foods (`rice`, `sambar`, `poriyal`, `chutney`).
5. **Actual serving weight (`measured_weight_g`):** Weigh each plated item in grams using a kitchen scale (tare the plate between additions). Leave `null` if unweighed — never guess or fabricate a weight.
6. **Preparation type (`preparation_type`):** `homemade`, `restaurant`, `packaged`, or `unknown`.
7. **Consent & grouping (`group_id`, `consent_for_evaluation`, `consent_for_training`):**
   - Assign a consistent `group_id` per meal session / household / restaurant visit so photos of the same meal are never split across `train` and `independent_eval`.
   - Set `split_designation` to `independent_eval` for held-out evaluation meals, or `train` / `val` for development data.

---

## 4. Annotation Templates & Incremental Import

Templates are provided at:
- `datasets/annotations/real_meal_template.json`
- `datasets/annotations/real_meal_template.csv`

To validate and incrementally import your annotated photos into `datasets/manifests/real_meals_manifest.json`:

```powershell
.venv\Scripts\python.exe -I scripts/import_real_meals.py --input path\to\your_meals.json
```

Or dry-run validation without modifying the manifest:

```powershell
.venv\Scripts\python.exe -I scripts/import_real_meals.py --input path\to\your_meals.csv --dry-run
```

The importer validates image decoding/dimensions, checks permissions and consent flags, rejects hidden-ingredient leakage in `visible_ingredients`, normalizes taxonomy names, detects exact SHA-256 duplicates and perceptual dHash near-duplicates, and enforces strict separation between `independent_eval` and `train`/`val`.
