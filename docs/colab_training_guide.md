# Google Colab Free GPU Training & Import Guide — MyOwnCal

This guide explains how to run substantive training on **free Google Colab GPU sessions** (T4 15 GiB when available) with **Google Drive persistence and full disconnect-resume support**.

No paid GPU services are required. No large-scale training has been run locally.

---

## 1. Upload Verified ZIP Bundles to Google Drive

Create folder `MyDrive/MyOwnCal/bundles/` in Google Drive and upload the pre-built, clean-extract-verified ZIP bundles from `D:\myowncalorie\exports\colab_bundles\`:

| Bundle ZIP (`exports/colab_bundles/`) | Contents | Notebook |
|---|---|---|
| `food_nonfood_bundle.zip` | Food-5K CC0 + indoor non-food objects + Wikimedia negatives + Indian food positives + grouped `manifest.json` | `01_food_nonfood_classifier_colab.ipynb` |
| `vlm_finetune_bundle.zip` | Multi-task `train.jsonl`, `val.jsonl` + all referenced images (food/non-food, regional, Pan-India) | `02_qwen3_vl_2b_lora_colab.ipynb` |
| `detection_bundle.zip` | Unified YOLO dataset (`sohl_multidish_yolo` grouped by base plate + MIT South Indian YOLO) + `dataset.yaml` | `03_multifood_detection_colab.ipynb` |
| `segmentation_bundle.zip` | FoodSeg103 104-class semantic **ingredient** masks (NOT dish instances) + `category_id.txt` + `manifest.json` | `04_food_segmentation_colab.ipynb` |
| `portion_nutrition5k_bundle.zip` | Nutrition5k paired RGB + `depth_raw.png` plates with measured total plate mass (g) + `manifest.json` | `05_portion_weight_regression_colab.ipynb` |

---

## 2. Notebook Execution Order (`Runtime → Change runtime type → T4 GPU`)

1. **[01_food_nonfood_classifier_colab.ipynb](file:///d:/myowncalorie/notebooks/cloud_training/01_food_nonfood_classifier_colab.ipynb)** (Run FIRST — fastest, unlocks real ML non-food rejection!)
   - Benchmarks **MobileNetV3-Small** vs **EfficientNet-B0**, calibrates threshold, reports AUC, F1, **FAR** (non-food accepted), **FRR** (food rejected).
   - Resumes from `MyDrive/MyOwnCal/checkpoints/food_nonfood/<arch>/last.pt` & `state.json`.
   - Exports `MyDrive/MyOwnCal/exports/food_nonfood_gate.onnx` + `.json` (SHA-256 + recommended threshold).

2. **[02_qwen3_vl_2b_lora_colab.ipynb](file:///d:/myowncalorie/notebooks/cloud_training/02_qwen3_vl_2b_lora_colab.ipynb)**
   - Loads `Qwen/Qwen3-VL-2B-Instruct` (pinned revision `89644892e4d85e24eaac8bacfd4f463576704203`) in 4-bit QLoRA NF4.
   - Verifies chat-template token alignment and assistant-only loss masking via assertion before training.
   - Saves epoch checkpoints + `best_adapter` to `MyDrive/MyOwnCal/checkpoints/qwen3_vl_2b_lora_v2/` with early stopping.
   - Exports `MyDrive/MyOwnCal/exports/qwen3_vl_2b_lora_colab_v2.zip` + SHA-256.

3. **[03_multifood_detection_colab.ipynb](file:///d:/myowncalorie/notebooks/cloud_training/03_multifood_detection_colab.ipynb)**
   - Trains **YOLOv8s** with `resume=True` support from `last.pt` on Drive.
   - Reports `mAP50` and `mAP50-95`, exports `food_detector_yolov8s.onnx` & `.pt` + SHA-256.

4. **[04_food_segmentation_colab.ipynb](file:///d:/myowncalorie/notebooks/cloud_training/04_food_segmentation_colab.ipynb)**
   - Trains **SegFormer-B0** (`nvidia/mit-b0`) on FoodSeg103 104-class semantic ingredient masks.
   - Tracks `val_miou`, resumes from `last.pt`, saves `best_model/`.

5. **[05_portion_weight_regression_colab.ipynb](file:///d:/myowncalorie/notebooks/cloud_training/05_portion_weight_regression_colab.ipynb)**
   - Compares **train-mean baseline** vs **RGB-only ResNet-18** vs **RGB+depth 4-channel ResNet-18** on total plate mass (g).
   - Exports `portion_rgb_resnet18.onnx` + `.json` (SHA-256 + MAE/RMSE/MAPE summary).

---

## 3. Resuming After a Colab Disconnect

If your free Colab session disconnects mid-run:
1. Reconnect to a GPU runtime.
2. Re-run Cells 1 → training cell in the same notebook.
3. Every notebook checks `state.json` / `last.pt` inside `MyDrive/MyOwnCal/checkpoints/<task>/` and automatically resumes from the next epoch.

---

## 4. Importing Trained Artifacts into Local MyOwnCal

1. Download exported artifacts from `MyDrive/MyOwnCal/exports/`.
2. Verify SHA-256 checksums match the notebook output.
3. Place them under **new candidate directories** (never overwrite `models/candidates/qwen3_vl_2b_lora/`):
   - `D:\myowncalorie\models\candidates\food_nonfood_gate\`
   - `D:\myowncalorie\models\candidates\qwen3_vl_2b_lora_colab_v2\`
   - `D:\myowncalorie\models\candidates\yolo_detector\`
   - `D:\myowncalorie\models\candidates\foodseg103_segformer\`
   - `D:\myowncalorie\models\candidates\portion_n5k\`
4. Evaluate each candidate on untouched `datasets/processed/independent_eval/manifest.json`.
5. Promote only when primary metrics beat the baseline using `ml/retraining/lifecycle.py`.
