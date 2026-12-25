# MyOwnCal — Project Status

**Updated:** 2026-12-19  
**Workspace:** `D:\myowncalorie`  
**Stage:** System Correction, Dataset Expansion, 10 Task Datasets, 5 Resumable Colab Notebooks + Verified ZIP Bundles, Real ASR/OCR, Mobile Foundation Complete (**Stopped cleanly before free Google Colab GPU training**)

---

## 1. Summary of Completed Work

| Area | Status | Verified Evidence |
|---|---|---|
| **Regional Food Taxonomy v2** (`configs/regional_food_taxonomy_v2.yaml`) | **VERIFIED** | 134 canonical IDs (`food_001`–`food_090` base + `food_091`–`food_134` TN/Kerala/Puducherry/KA/AP/TS/Pan-India), 57 multilingual alias sets (TA/ML/KN/TE/HI/EN), recipe links verified (`0` broken refs), `visually_distinguishable` flags. |
| **Dataset Quality & Dedup Audit** (`datasets/manifests/quarantine_manifest.json`) | **VERIFIED** | **30,533** raw RGB scanned, **0** corrupt, **29,855** unique SHA-256 (**29,478** non-Roboflow unique SHA-256 + **127** Sohl base plates = **29,605** unique originals), **690** hard-excluded non-destructively, **541** dHash near-dup flags. Masks (`7,118`) and depth PNGs (`3,474`) counted separately. |
| **10 Task-Specific Grouped Datasets** (`datasets/processed/`) | **VERIFIED** | `food_vs_nonfood` (**7,834**: 3,980 food / **3,854** non-food), `classification` (**10,773** / 214 classes), `regional_fine_grained` (**1,391**), `vlm_finetune` (**1,629 train + 607 val = 2,236** incl. 300 negative rejections), `detection` (**577** images / **327** groups / **2,081** YOLO boxes), `segmentation` (**7,070** FoodSeg103 semantic *ingredient* pairs), `ingredients` (**104** classes), `piece_counting` (**1,418** candidates), `portion` (**3,473** Nutrition5k paired RGB+depth plates), `independent_eval` (**268** untouched images incl. held-out negatives). |
| **5 Free Google Colab Notebooks + Verified ZIP Bundles** (`notebooks/cloud_training/`, `exports/colab_bundles/`) | **READY FOR COLAB** | All 5 notebooks generated with Drive persistence, resume-from-checkpoint, metrics, and ONNX/adapter SHA-256 export. All 5 ZIP bundles built and clean-extract verified (**`missing_after_extract: 0`** on every bundle, **4.82 GB total**). |
| **Real Local Voice ASR** (`faster-whisper` 1.2.1) | **WORKING (EN verified)** | Live `POST /api/v1/logging/voice/transcribe` returned HTTP 200 (`faster_whisper:base`), transcribed synthesized English WAV `"I had two idly and one bowl of somber for breakfast."`, caught and fixed phonetic aliases (`idly`, `somber`), matched `food_005` & `food_007`, `meal_type=breakfast`, `unmatched_clauses=[]`. Corrupt WAV returns HTTP 422. |
| **Real Local Label OCR** (`rapidocr-onnxruntime` 1.4.4) | **WORKING** | Live `POST /api/v1/logging/label/scan` returned HTTP 200 (`rapidocr_onnxruntime`), accurately extracted `serving_size_g`, `basis`, `energy_kcal`, `protein_g`, `fat_g`, `saturated_fat_g`, `fiber_g`, `sugars_g`, `sodium_mg`; missing nutrients stay `null`. |
| **Unified Pipeline & ML Food Gate** (`ml/pipeline_integration.py`, `ml/validation/food_gate.py`) | **INTEGRATED (awaiting ONNX weights)** | Supports trained ONNX MobileNetV3/EfficientNet-B0 food-vs-nonfood classifier with calibrated thresholds, VLM observation fallback, short-circuit rejection before VLM, deterministic nutrition hook, and version tracking. Unit-tested (`tests/ml/test_pipeline_integration.py`). |
| **Mobile App (`mobile/`, Expo React Native)** | **TYPECHECK PASSED** | `npm install` completed (879 packages). Implemented all 5 tabs (`Home`, `Diary`, `Add Meal`, `Charts`, `Profile`) with Photo/Barcode/Label/Voice/Manual Search, meal review/edit/save, auth, friendly errors. `npx tsc --noEmit` passed with 0 errors. |
| **Nutrition DB & Recipes** | **VERIFIED** | 817 USDA SR Legacy foods + 5 South Indian reference dishes, 36 standardized nutrient definitions (missing = `null`), 350 documented recipes synced to SQLite. |
| **Automated & E2E Tests** | **PASSED** | `scripts/run_tests.ps1`: **76 Python passed, 1 skipped**, frontend `tsc -b && vite build` passed, **10/10 Vitest passed**. `scripts/full_system_check.py`: **27/27 passed**. Playwright Chrome E2E: **passed** (`page_errors: []`). |

---

## 2. Honestly Documented Remaining / Deferred Items

1. **Substantive Model Training (Colab GPU — Stopped Here by Request):**
   - Public `POST /api/v1/recognition/analyze` intentionally remains **HTTP 503** until Colab-trained `food_nonfood_gate.onnx` and `qwen3_vl_2b_lora_colab_v2` beat baselines on `independent_eval`.
   - Current OpenCV fallback inside `food_gate.py` still falsely accepts portrait photos when no ONNX model is loaded.
   - Local Qwen3-VL-2B LoRA baseline (`models/candidates/qwen3_vl_2b_lora/`, 56.52% recall on 24-image benchmark) is preserved untouched.
2. **MIT South Indian YOLO remaining `.txt` labels:**
   - All **1,748** images downloaded; **200** paired `.txt` labels completed before Hugging Face returned HTTP 429. Remaining **1,548** `.txt` label files can be resumed after cooldown / with `HF_TOKEN`.
3. **Physical Hardware & Native Speech Validation:**
   - Mobile live camera, microphone, and barcode scanning have **not** been tested on a physical Android device yet.
   - Voice ASR tested end-to-end with English synthesized WAV; real native human **Tamil & Malayalam** audio testing remains pending.
4. **External Dataset / License Blockers:**
   - Indian Thali Dataset (`cvit.iiit.ac.in`): DNS failure.
   - ICMR-NIN IFCT 2017: written NIN permission required (public-domain USDA SR Legacy used instead).
   - ETH Food-101 & Khana: noncommercial/unverified origin rights (excluded).
5. **PostgreSQL & Docker:** Dev runs on SQLite (`0002_auth_rate_events`); PostgreSQL/Docker deployment verification deferred.

---

## 3. Running Services & Exact Next Steps

See [docs/colab_training_guide.md](file:///d:/myowncalorie/docs/colab_training_guide.md) for exact Google Drive upload paths, Colab notebook run order, disconnect-resume instructions, and local import verification.
