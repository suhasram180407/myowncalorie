# Food classifier experiments — 2026-12-15

**A real three-class classifier candidate was trained, but it failed the recognition acceptance gate and is not deployed.** It must not be described as supporting idli, dosa or samosa recognition. The 90-class taxonomy still has **zero supported-and-evaluated recognition classes**. The small source set is AI-inspected rather than independently annotated; source/licensing and crop limitations are in `reports/commons_research_dataset.md` and `datasets/manifests/commons_food_research.csv`.

## Hardware and source data

Python 3.11.9, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124, RTX 3050 6GB. GPU CUDA matrix multiplication passed. 32 original, individually CC BY/CC0-attributed Commons photos were acquired; 24 provisional single-dish crops retained: 5 idli / 9 dosa / 10 samosa. Stable label IDs: `food_005`, `food_006`, `food_015`. Group by original photographer, verify full image decode/hash, reject exact duplicates and cross-split dHash candidates. Reproducible splits: 16 training / 3 validation / **5 held-out test** (one idli, two dosa, two samosa). There are far too few independent images per class for reliable evaluation; no fine-grained dosa/idli subtype or homemade/restaurant support is claimed.

## Actual executed training and error analysis

First candidate command (exit 0):

```text
.venv/Scripts/python.exe -I ml/train.py --config configs/commons_smoke.yaml --data-root datasets/interim --metadata datasets/splits/commons_3class_provisional_v3.csv --registry models/registry
```

Model `20261215T152923Z-3e441147`: randomly initialized MobileNetV3-small, four CUDA mixed-precision epochs, batch 4, input 128px, epoch chosen on validation macro F1. Best validation accuracy **1/3**, macro F1 **0.1667**. One held-out test evaluation: accuracy **2/5 = 0.4**, macro F1 **0.1905**; idli recall **0/1**, dosa **0/2**, samosa **2/2**. All test samples predicted samosa. Top-3 accuracy **1.0 is vacuous for exactly three classes**, not evidence of robustness. Checkpoint SHA-256 `26990a150ff84229f82849bb46912534fd414b268f81fc6186a5ca9f65f5b2d5`, history and confusion matrix: `models/registry/runs/20261215T152923Z-3e441147/manifest.json`. The first run accidentally used the fine-tuning LR 0.0001 despite random initialization; source-level root cause was a phase-selection bug in `ml/train.py`. Fixed LR selection for from-scratch training, then retrained without inspecting final test labels:

```text
.venv/Scripts/python.exe -I ml/train.py --config configs/commons_smoke.yaml --data-root datasets/interim --metadata datasets/splits/commons_3class_provisional_v3.csv --registry models/registry --validation-only
```

Second candidate `20261215T153246Z-30719fbf`: LR 0.001, four epochs, peak allocated GPU memory **97.63 MiB** (training framework's measured allocation, not total GPU process memory). Validation accuracy **1/3**, macro F1 **0.1667**, unchanged; validation predictions collapsed to dosa instead of samosa. **Test metrics intentionally null** to avoid repeatedly tuning against the tiny held-out set. Its validation crop `food_015` (a samosa) was incorrectly ranked as `food_006`, with near-uniform **uncalibrated softmax scores** 0.338/0.336/0.325. This is actual research candidate inference, not an API/production food prediction. The candidate was rejected: no demonstrated improvement, insufficient data, no independent human annotation or calibration. Run artifact: `models/registry/runs/20261215T153246Z-30719fbf/manifest.json`. Both registry entries remain `candidate`; no `latest` production model exists.

## CPU export and authorized transfer-learning experiment

The second candidate exported to ONNX with parity on five real held-out crop *inputs* (labels not used): maximum absolute logit difference **1.862645149230957e-09**, **0/5** class disagreements. CPU single-thread, preprocessed batch 1, 30 calls after five warmups: PyTorch median **8.367 ms**, ONNX Runtime **1.648 ms**; file reading, image preprocessing and full meal pipeline were **not** timed. Artifact: `models/registry/runs/20261215T153246Z-30719fbf/export.json`, ONNX SHA-256 `c7f91aaa12708dd65393e1926905c672cc3807011d464f4f635858ea0e87a88e`.

Official TorchVision MobileNetV3 weights were separately downloaded from `https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth` to an isolated directory and verified against the publisher's `047dcff4` SHA-256 filename prefix (full local SHA-256 `047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f`; `models/registry/pretrained_mobilenetv3_small.json`). Checkpoint loading was initially blocked by the permission classifier; **the user then explicitly authorized loading this official source** via the decision dialog. Loading with `torch.load(..., weights_only=True)` and GPU forward shape (2,3) succeeded. No other blocked package install was retried.

Actual transfer-learning command (exit 0, **validation-only**, no test-label evaluation):

```text
.venv/Scripts/python.exe -I ml/train.py --config configs/training.yaml --data-root datasets/interim --metadata datasets/splits/commons_3class_provisional_v3.csv --registry models/registry --validation-only
```

Candidate `20261215T161717Z-b31937cd`: official pretrained backbone, frozen head stage 2 epochs, fine-tuning 4 epochs before early stopping, mixed-precision CUDA, batch 8, input160. Peak allocated GPU memory **121.10 MiB** (not total process VRAM). Best validation result **2/3 accuracy, macro F1 0.5556** at epoch 1, versus 1/3 and 0.1667 in each random-init candidate; this three-image comparison is descriptive, **not statistically reliable improvement**. The candidate correctly ranked the validation idli and dosa but misclassified a samosa as dosa, with uncalibrated scores 0.446/0.293/... . No held-out test metrics were recorded for this run; the tiny five-image set was exposed by the earlier random-init experiment and is not an independent final test for model selection. The model remains **candidate**, unpromoted. Saved manifest and checkpoint SHA-256 `a6d9a1ea0d7e6177904e671a382e3dadee2ea863f6c5e301e13d28dc869ca907`: `models/registry/runs/20261215T161717Z-b31937cd/manifest.json`. Official weight source and full checksum are embedded in that manifest.

Its ONNX export executed successfully on five real crop *inputs* without test labels: maximum logit difference **1.6242265701293945e-06**, zero class disagreements. CPU single-thread (batch1 preprocessed, no image I/O) PyTorch median **8.989 ms**, ONNX Runtime **2.179 ms**. Export artifact `models/registry/runs/20261215T161717Z-b31937cd/export.json`, ONNX SHA-256 `0a9c5a6d0d2d5f16356886a7781a432db305be0655ea29b8b89577cb214077ec`.

## Remaining acceptance gaps

The class count is three (not the 10–15 pilot target), the 5-image test is not representative, fine-grained labels are absent, source variations are uncontrolled, annotation review is provisional, macro F1 falls far below 0.85, and no instance segmentation/ingredients/portion or recipe coverage accompanies these classes. No model is promoted or served. Acquire substantially more independently licensed, human-reviewed labeled photos and a separate final test set before another meaningful classifier evaluation.

The older *different task* Nutrition5k calorie-regression pilot is recorded in `models/registry/pilots/nutrition5k_20261214/manifest.json`: 24 mixed plates, 17/4/3 split, test MAE **80.10 kcal** vs train-mean **22.79 kcal**, rejected. It is not a food classifier or portion estimator.
