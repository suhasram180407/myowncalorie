# MyOwnCal — Final Acceptance Report (System Correction & Pre-Colab Milestone)

**Date:** 2026-12-19  
**Workspace:** `D:\myowncalorie`  
**Milestone Decision:** **READY FOR FREE GOOGLE COLAB GPU TRAINING** (NOT approved for production public photo recognition until Colab-trained models pass `independent_eval` gates).

---

## 1. Feature Classification Matrix

| Subsystem | Classification | Evidence |
|---|---|---|
| FastAPI Auth, Meals CRUD, Snapshots, Analytics, Explanations | **Implemented & functionally verified** | Live HTTP 200/201/204; `76 passed, 1 skipped` pytest; `27/27` live check. |
| USDA SR Legacy DB (817 foods, 36 nutrients, 350 recipes) | **Implemented & functionally verified** | Missing nutrients preserved as `null`; deterministic calculation verified live. |
| Regional Food Taxonomy v2 (134 classes, 57 multilingual aliases) | **Implemented & functionally verified** | Validated YAML, 0 dup IDs, 0 broken recipe refs. |
| Voice ASR (`POST /api/v1/logging/voice/transcribe` — `faster-whisper:base`) | **Implemented & functionally verified (EN); real TA/ML human audio pending** | Live HTTP 200 on real WAV (`idly`/`somber` phonetic fixes verified); corrupt audio returns 422. |
| Nutrition Label OCR (`POST /api/v1/logging/label/scan` — `rapidocr-onnxruntime`) | **Implemented & functionally verified** | Live HTTP 200 extracting exact kcal/protein/fat/sodium/basis; missing fields `null`. |
| Barcode Lookup & Decode (`OpenCV` + Open Food Facts) | **Implemented & partially functional** | Backend validated & unit-tested; live camera scan requires physical Android device. |
| Web Frontend (React + Vite + TypeScript) | **Implemented & functionally verified** | `tsc -b && vite build` passed; 10/10 Vitest; Playwright Chrome E2E passed (desktop + 390px mobile). |
| Mobile App (`mobile/` Expo React Native, 5 tabs) | **Implemented, typechecked; physical Android test pending** | `npm install` (879 pkgs); `npx tsc --noEmit` 0 errors; no physical Android device connected. |
| Unified AI Orchestrator (`ml/pipeline_integration.py`) | **Implemented & unit-tested** | 3/3 pytest cases in `tests/ml/test_pipeline_integration.py`. |
| Food vs. Non-Food Gate (`ml/validation/food_gate.py`) | **ML interface implemented; ONNX model pending Colab NB 01** | OpenCV fallback still accepts portrait photos until Colab-trained ONNX model is imported. |
| Public Recognition (`POST /api/v1/recognition/analyze`) | **Intentionally gated (HTTP 503)** | Not marked working; awaiting promoted Colab models passing `independent_eval`. |
| 5 Free Google Colab Training Notebooks & 5 ZIP Bundles | **Implemented & clean-extract verified (`0` missing files)** | See Section 2 below. |

---

## 2. Verified Colab Training Bundles (`exports/colab_bundles/`)

| Bundle File | Size (MB) | Contents | Missing After Clean Extract |
|---|---:|---|---:|
| `food_nonfood_bundle.zip` | 1,178.03 | 7,834 files (3,980 food / 3,854 non-food) | 0 |
| `vlm_finetune_bundle.zip` | 356.21 | 1,629 train + 607 val (2,236 multi-task JSONL + images) | 0 |
| `detection_bundle.zip` | 58.45 | 481 train + 48 val (+ test) = 577 grouped YOLO images/labels | 0 |
| `segmentation_bundle.zip` | 1,202.35 | 7,070 FoodSeg103 semantic *ingredient* image-mask pairs | 0 |
| `portion_nutrition5k_bundle.zip` | 2,027.68 | 3,473 Nutrition5k paired RGB + `depth_raw.png` plates | 0 |

---

## 3. Target Progress (Honest Audited Counts)

| Target | Goal | Actual Verified | Status |
|---|---:|---:|---|
| Unique original RGB images (excl. masks, depth, Roboflow augs) | 25k–35k | **29,605** (30,533 files scanned; 29,478 non-RF unique SHA + 127 Sohl base plates) | **IN RANGE** (includes 3,854 non-food negatives + 3,473 N5k plates) |
| Food/non-food negatives | 3,000–5,000 | **3,854** | **MET** |
| Measured-weight RGB+depth plates (Nutrition5k CC BY 4.0) | 3,000–5,000 | **3,473** | **MET** |
| Segmentation image-mask pairs (FoodSeg103 *ingredient* masks) | 7,000–10,000 | **7,070** | **MET** (semantic ingredient masks, NOT dish instances) |
| Annotated multi-food YOLO images / unique groups | 3,000–5,000 | **577 / 327 groups** (2,081 boxes) | **PARTIAL** (1,548 MIT SI YOLO `.txt` labels queued after HF 429) |
| Independent evaluation photographs | 500–1,000 | **268** | **PARTIAL** (expanded from 19; more real South Indian meals welcomed) |
| Verified nutritional foods / nutrients / recipes | 500 / 30 / 300 | **817 / 36 / 350** | **EXCEEDED** |
| Automated tests (`run_tests.ps1`, `full_system_check.py`, Playwright E2E) | Pass | **76 pass / 1 skip**, **10/10 Vitest**, **27/27 live**, **E2E pass** | **MET** |
