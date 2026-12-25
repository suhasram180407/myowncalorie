# MyOwnCal — Kaggle Training & Project Audit Report

**Audit date:** 2026-12-25  
**Workspace:** `D:\myowncalorie`  
**Compute policy:** Free Kaggle `NvidiaTeslaT4` GPU only (`isPayToScaleEnabled: false`; no paid compute or quota circumvention).

---

## 1. Connectivity & Account Audit

| Check | Status | Verified Detail |
|---|---|---|
| DNS + TLS 1.3 (`daily-cloudcode-pa.googleapis.com`) | OK | `172.217.117.4` (259 ms), direct access, no proxy |
| DNS + TLS 1.3 (`www.kaggle.com` / `api.kaggle.com`) | OK | `35.244.233.98` (533 ms) / `34.54.168.202` (629 ms) |
| DNS + TLS 1.3 (`www.googleapis.com` / `storage.googleapis.com`) | OK | `172.217.112.4` (292 ms) / `142.251.222.123` (384 ms) |
| DNS + TLS 1.3 (`github.com`) | OK | `4.186.157.192` (591 ms) |
| Windows Proxy | Direct | `ProxyEnable=0`, WinHTTP direct access |
| Kaggle CLI Auth (`suhasramm`) | Authenticated | Bearer token verified; `quota_view()` shows `108,000s` (30h) free GPU, `timeUsed: 0s`, `hasEverRun: false` |
| Kaggle Phone Verification / GPU Eligibility | **BLOCKED** | Pushed kernels with `enable_gpu: true`, `machine_shape: "NvidiaTeslaT4"`, `enable_internet: true` still received CPU-only offline containers (`No CUDA GPU available` on Model 04; `Failed to resolve 'pypi.org'` on Model 05) |
| Google Drive Plugin (`gdrive`) | **Account Mismatch** | Connected as `dragnor52yt@gmail.com`; Model 02 export is in `suhasram04@gmail.com` |
| Git / GitHub | **Not Initialized** | `D:\myowncalorie` has no `.git` directory; `gh` CLI is not installed |

---

## 2. Existing Notebooks Inventory

Preserved untouched under `notebooks/cloud_training/`:
1. `01_food_nonfood_classifier_colab.ipynb` (15,028 B) — Model 01 completed on Colab T4.
2. `02_qwen3_vl_2b_lora_colab.ipynb` (14,215 B) — Model 02 completed on Colab T4.
3. `03_multifood_detection_colab.ipynb` (6,220 B) — Model 03 completed locally (RTX 3050, 99 epochs).
4. `04_food_segmentation_colab.ipynb` (9,482 B, 7 cells) — SegFormer-B0 (`nvidia/mit-b0`), `img_size=384`, `batch=8`, `lr=6e-5`, `AdamW`, `CosineAnnealingLR`, ImageNet norm, FoodSeg103 104-class semantic *ingredient* masks. *(Colab draft used `EPOCHS=12`; Kaggle adaptation expands to `max_epochs=100`, `early_stop_patience=20`, adds validation loss + pixel acc + per-class IoU + RNG resume + ONNX export.)*
5. `05_portion_weight_regression_colab.ipynb` (11,354 B, 7 cells) — ResNet-18 RGB & RGB+D, `img_size=224`, `batch=32`, `lr=3e-4`, `SmoothL1Loss`, `AdamW`, `CosineAnnealingLR`, Nutrition5k `total_plate_mass_NOT_single_dish`. *(Colab draft used `EPOCHS=20`; Kaggle adaptation expands to `max_epochs=150`, `early_stop_patience=30`, adds `R²` + validation loss + latency + RNG resume.)*

*(Unrelated raw dataset notebook `datasets/raw/indian_sweets_savouries_mit/extracted/Configuration_of_Custum_DataSet.ipynb` left untouched.)*

---

## 3. Model-by-Model Verified Status & SHA-256

| Model | Architecture | Local Status | SHA-256 Verification | Action |
|---|---|---|---|---|
| **01** | EfficientNet-B0 | Trained, evaluated (`acc=0.9813`, n=268), live in FastAPI | **OK** `533262d72576b379f7c6b3d269be82a30f1e93ecee90f377ac0b574a64057b5b` (`16,025,317 B`) | Preserve — do not retrain |
| **02** | Qwen3-VL-2B-Instruct + 4-bit QLoRA v2 | Trained on Colab T4; **NOT yet local** (older `3.69 MB` adapter exists at `models/candidates/qwen3_vl_2b_lora/`) | **MISSING** `qwen3_vl_2b_lora_colab_v2.zip` (expected `c5290fce3adbdaba76df9e42a86afc22fb8951d4927828b2b98de392318ca864`) | Retrieve from `suhasram04@gmail.com` Drive & evaluate |
| **03** | YOLOv8s (36 classes) | Trained locally (99 ep), ONNX parity **10/10 exact class-aware NMS match** (`max_raw_diff=0.008545`) | **OK** PT `aeb8ea755a4288815f6c965fbc5912e3584368bc5fbe8ee819a03f5f3207da61` (`22,538,851 B`), ONNX `8ae077b6ca466d29e920aa64486bf3cd5a61e4027733a00cb329ed88e949439d` (`44,774,089 B`) | Preserve — do not retrain |
| **04** | SegFormer-B0 (FoodSeg103, 104 classes) | Local epoch-4 checkpoint verified (`45,151,098 B`, `best_mIoU=0.1995`, `dice=0.2627`, `pixel_acc=0.7046`, `train_loss=1.1594`) | Seed dataset `suhasramm/myowncal-seed-manifests-ckpt` verified `ready` | Resume on Kaggle T4 after phone verification |
| **05** | ResNet-18 RGB & RGB+D (Nutrition5k) | Not started; `portion_manifest.json` (`2,776 train / 339 val / 358 test` = 3,473 paired plates) uploaded | Seed manifest verified `ready` | Train sequentially on Kaggle T4 after Model 04 |

---

## 4. Dataset Manifests Verified

- `datasets/processed/segmentation/manifest.json`: **7,070** pairs (`4,941 train / 2,129 test`), 104 semantic ingredient classes (NOT dish instances).
- `datasets/processed/portion/manifest.json`: **3,473** paired RGB + depth plates (`2,776 train / 339 val / 358 test`), CC BY 4.0, `mass_scope: total_plate_mass_NOT_single_dish`.
- `datasets/processed/detection/yolo_unified/manifest.json`: **1,643** images (`1,441 train / 154 val / 48 test`), 36 classes.
- `datasets/processed/food_vs_nonfood/manifest.json`: **7,834** images.
- `datasets/processed/independent_eval/manifest.json`: **268** images.
- `datasets/processed/classification/manifest.json`: **12,355** images.
- `datasets/processed/regional_fine_grained/manifest.json`: **2,396** images.

---

## 5. Fixes & Artifacts Added During Audit

- Restored empty (0-byte) `scripts/kaggle_training/kaggle_cli_helper.py` with working `quota|push|status|output|ds_status|ds_files` commands.
- Built clean `kaggle_training/` workspace (`common/`, `model_02_qwen3_vl/`, `model_04_segmentation/`, `model_05_portion/`, `README.md`) without modifying `notebooks/cloud_training/`.
- Added validation loss, RNG state capture/restore, `global_step`, `manifest_sha256`, optional Kaggle Secrets Google Drive backup, latency benchmarking, and ONNX export verification to both Model 04 and Model 05 Kaggle scripts/notebooks.

---

## 6. Scientific Limitations Preserved

- **Model 04 (FoodSeg103):** Semantic *ingredient* segmentation masks, NOT individual dish instance masks.
- **Model 05 (Nutrition5k):** Supervision is **total plate mass (g)**, NOT validated individual-dish weight.
- **Model 03 (YOLOv8s):** Domain gap on crowded grouped Sohl test plates (`mAP50=0.2498`, `n=48`) vs val (`mAP50=0.5642`, `n=154`).
- **Model 01 (EfficientNet-B0):** Known hard-negative failure on floral-rimmed empty ceramic plate (`159656798`, `prob=0.9915`).
