# MyOwnCal — Free Kaggle GPU Training Workspace

This directory provides **Kaggle-compatible**, independently executable training scripts and notebooks adapted from the preserved Colab notebooks under [`notebooks/cloud_training/`](../notebooks/cloud_training/).

## Layout

- `common/` — reusable environment, atomic checkpointing (with RNG states + optional Kaggle Secrets Drive upload), dataset discovery/disjointness checks, and SHA-256/ONNX parity helpers.
- `model_02_qwen3_vl/evaluation.ipynb` — SHA-256 verification and independent evaluation wrapper for the already-trained Colab v2 QLoRA adapter (`qwen3_vl_2b_lora_colab_v2.zip`).
- `model_04_segmentation/` — SegFormer-B0 (`nvidia/mit-b0`) on **FoodSeg103** (104-class semantic *ingredient* masks — NOT dish instances), resuming from local epoch 4 (`last_full.pt`, `best_mIoU=0.1995`).
- `model_05_portion/` — ResNet-18 RGB-only and RGB+D on **Nutrition5k** (3,473 paired RGB + `depth_raw.png` plates from official Google Research GCS). **Limitation:** labels are `total_plate_mass_NOT_single_dish`.

## Required One-Time Account Setup (Free Tier Only)

1. Sign in as **`suhasramm`** at <https://www.kaggle.com/settings> and complete **Phone Verification** (required by Kaggle to enable free `NvidiaTeslaT4` GPU + Internet on CLI-pushed kernels).
2. *(Optional Drive auto-backup)* Add these Kaggle Secrets inside your kernel settings — never hardcode secrets in code:
   - `GDRIVE_CLIENT_ID`, `GDRIVE_CLIENT_SECRET`, `GDRIVE_REFRESH_TOKEN`
   - `GDRIVE_SEG_FOLDER_ID`, `GDRIVE_SEG_EXPORT_FOLDER_ID`, `GDRIVE_PORTION_EXPORT_FOLDER_ID`
   - If not configured, checkpoints persist safely inside `/kaggle/working/` and are retrieved via `kaggle kernels output`.

## Sequential Execution Commands (One GPU Job at a Time)

```powershell
# Check free quota (30 hrs/week, isPayToScaleEnabled: false)
D:\myowncalorie\.venv\Scripts\python.exe scripts\kaggle_training\kaggle_cli_helper.py quota

# 1. Model 04 — SegFormer-B0 (resume from epoch 4)
D:\myowncalorie\.venv\Scripts\python.exe scripts\kaggle_training\kaggle_cli_helper.py push "D:\myowncalorie\kaggle_training\model_04_segmentation"
D:\myowncalorie\.venv\Scripts\python.exe scripts\kaggle_training\kaggle_cli_helper.py status "suhasramm/myowncal-model-04-segformer-b0-foodseg103"
D:\myowncalorie\.venv\Scripts\python.exe scripts\kaggle_training\kaggle_cli_helper.py output "suhasramm/myowncal-model-04-segformer-b0-foodseg103" "D:\myowncalorie\retrieved_models\model_04"

# 2. Model 05 — ResNet-18 Portion RGB & RGB+D (run after Model 04 finishes)
D:\myowncalorie\.venv\Scripts\python.exe scripts\kaggle_training\kaggle_cli_helper.py push "D:\myowncalorie\kaggle_training\model_05_portion"
D:\myowncalorie\.venv\Scripts\python.exe scripts\kaggle_training\kaggle_cli_helper.py status "suhasramm/myowncal-model-05-portion-nutrition5k-rgb-and-rgbd"
D:\myowncalorie\.venv\Scripts\python.exe scripts\kaggle_training\kaggle_cli_helper.py output "suhasramm/myowncal-model-05-portion-nutrition5k-rgb-and-rgbd" "D:\myowncalorie\retrieved_models\model_05"
```

## Compute & Integrity Policy

- Free Kaggle `NvidiaTeslaT4` GPU only — never enable paid compute or bypass quotas.
- Do not overwrite `notebooks/cloud_training/`.
- Never claim Nutrition5k total-plate-mass predictions are single-dish weights.
- Never claim FoodSeg103 semantic ingredient masks are individual dish instance masks.
