# CPU inference benchmarks — research candidates only

This is **not a dish classifier or production calorie estimator**. The 24-image CC BY 4.0 Nutrition5k pilot predicts kcal from overhead images; model parity used distinct held-out dish IDs.

ONNX/PyTorch parity on 3 held-out real images: max absolute output difference 0.000002 kcal (threshold 0.01 kcal). ONNX SHA-256 `d327d88aa56b3e3ae2f1c4668f324e938134620e65f2b029add455ed97f15418`.

CPU-only, single thread, batch 1; 5 warmups then 30 calls on a real held-out image; each call includes image file read, RGB conversion and resizing/normalization; results are local latencies, not production throughput.

| Runtime | Median ms | p95 ms |
|---|---:|---:|
| PyTorch | 14.387 | 15.011 |
| ONNX Runtime | 10.711 | 11.472 |

Artifacts: `D:\myowncalorie\models\registry\pilots\nutrition5k_20261214\model.onnx` and `D:\myowncalorie\models\registry\pilots\nutrition5k_20261214\export.json`. This regression is not a food classifier.

## 2026-12-15 provisional 3-class Commons classifier candidate

A separately trained, randomly initialized MobileNetV3-small candidate `20261215T153246Z-30719fbf` was exported to ONNX; it is **not promoted and not reliable**. Five real held-out food-crop inputs (labels not accessed for parity) gave a maximum absolute PyTorch/ONNX logit difference of **1.862645149230957e-09** and **0** class disagreements. CPU single-thread, 30 measured calls after five warmups on a *preprocessed* crop (no file I/O/resizing): median PyTorch **8.367 ms**, p95 10.627 ms; ONNX Runtime median **1.648 ms**, p95 2.833 ms. Actual export JSON `models/registry/runs/20261215T153246Z-30719fbf/export.json`; ONNX SHA-256 `c7f91aaa12708dd65393e1926905c672cc3807011d464f4f635858ea0e87a88e`. **No complete plate-to-nutrition CPU benchmark exists.**

Reproduce the older pilot `.venv/Scripts/python.exe -I ml/export_pilot.py --pilot-dir D:/myowncalorie/models/registry/pilots/nutrition5k_20261214 --report D:/myowncalorie/reports/cpu_benchmark_report.md`. Local CPU timings vary between machines/runs.
