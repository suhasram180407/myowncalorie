"""Verify SHA-256, load, and run local CPU/GPU smoke inference on downloaded Colab model candidates (Models 1-5)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
CANDS = ROOT / "models/candidates"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_model_1() -> dict:
    d = CANDS / "food_nonfood_gate"
    onnx_p = d / "food_nonfood_gate.onnx"
    meta_p = d / "food_nonfood_gate.json"
    if not onnx_p.exists() or not meta_p.exists():
        return {"status": "missing"}
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    actual = sha256_file(onnx_p)
    assert actual == meta["sha256"], f"Model 1 SHA mismatch: {actual} != {meta['sha256']}"
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
    x = np.zeros((1, 3, 224, 224), dtype=np.float32)
    t0 = time.perf_counter()
    y = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    ms = (time.perf_counter() - t0) * 1000.0
    return {"status": "ok", "sha256_match": True, "cpu_ms": round(ms, 2), "out_shape": list(y.shape)}


def verify_model_2() -> dict:
    z = CANDS / "qwen3_vl_2b_lora_colab_v2.zip"
    ext = CANDS / "qwen3_vl_2b_lora_colab_v2"
    if z.exists() and not (ext / "adapter_config.json").exists():
        ext.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(ext)
    if not (ext / "adapter_config.json").exists():
        return {"status": "missing_pending_drive_download"}
    cfg = json.loads((ext / "adapter_config.json").read_text(encoding="utf-8"))
    files = sorted(p.name for p in ext.iterdir())
    return {"status": "extracted_ok", "base_model": cfg.get("base_model_name_or_path"), "r": cfg.get("r"), "files": files}


def verify_model_3() -> dict:
    d = CANDS / "yolo_detector"
    onnx_p = d / "food_detector_yolov8s.onnx"
    meta_p = d / "food_detector_yolov8s.json"
    if not onnx_p.exists() or not meta_p.exists():
        return {"status": "missing_pending_colab_training"}
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    actual = sha256_file(onnx_p)
    assert actual == meta["sha256_onnx"], "Model 3 SHA mismatch"
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
    x = np.zeros((1, 3, 640, 640), dtype=np.float32)
    t0 = time.perf_counter()
    y = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    ms = (time.perf_counter() - t0) * 1000.0
    return {"status": "ok", "sha256_match": True, "classes": len(meta.get("names", [])), "cpu_ms": round(ms, 2), "out_shape": list(y.shape)}


def verify_model_4() -> dict:
    d = CANDS / "foodseg103_segformer"
    z = CANDS / "foodseg103_segformer_b0.zip"
    if z.exists() and not (d / "config.json").exists():
        d.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(d)
    if not (d / "config.json").exists():
        return {"status": "missing_pending_colab_training"}
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    return {"status": "extracted_ok", "num_labels": cfg.get("num_labels"), "arch": cfg.get("architectures")}


def verify_model_5() -> dict:
    d = CANDS / "portion_n5k"
    out = {}
    for name, ch, in_name in [("portion_rgb_resnet18", 3, "rgb"), ("portion_rgbd_resnet18", 4, "rgbd")]:
        op = d / f"{name}.onnx"
        mp = d / f"{name}.json"
        if not op.exists() or not mp.exists():
            out[name] = {"status": "missing_pending_colab_training"}
            continue
        meta = json.loads(mp.read_text(encoding="utf-8"))
        assert sha256_file(op) == meta["sha256"], f"{name} SHA mismatch"
        import onnxruntime as ort
        sess = ort.InferenceSession(str(op), providers=["CPUExecutionProvider"])
        x = np.zeros((1, ch, 224, 224), dtype=np.float32)
        t0 = time.perf_counter()
        y = sess.run(None, {in_name: x})[0]
        ms = (time.perf_counter() - t0) * 1000.0
        out[name] = {"status": "ok", "sha256_match": True, "cpu_ms": round(ms, 2), "pred_dummy_g": round(float(y.ravel()[0]), 2), "test_metrics": meta.get("test_metrics")}
    return out


def main() -> int:
    report = {
        "model_1_food_nonfood_gate": verify_model_1(),
        "model_2_qwen3_vl_2b_lora_v2": verify_model_2(),
        "model_3_yolov8s_detector": verify_model_3(),
        "model_4_segformer_foodseg103": verify_model_4(),
        "model_5_portion_nutrition5k": verify_model_5(),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
