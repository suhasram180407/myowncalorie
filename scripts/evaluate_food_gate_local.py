"""Evaluate locally imported food_nonfood_gate.onnx on untouched independent_eval + portraits/empty plates."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
import time

from PIL import Image, ImageDraw
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml.validation.food_gate import evaluate_food_image, load_onnx_food_classifier


def main() -> int:
    onnx_path = ROOT / "models/candidates/food_nonfood_gate/food_nonfood_gate.onnx"
    meta = json.loads((ROOT / "models/candidates/food_nonfood_gate/food_nonfood_gate.json").read_text(encoding="utf-8"))
    thr = float(meta["recommended_food_threshold"])
    low_thr = float(meta["ambiguous_low_threshold"])
    sess = load_onnx_food_classifier(onnx_path)
    assert sess is not None, "Failed to load ONNX session!"

    indep = json.loads((ROOT / "datasets/processed/independent_eval/manifest.json").read_text(encoding="utf-8"))
    samples = indep["samples"]

    tp = tn = fp = fn = 0
    latencies = []
    errors = []
    by_src: dict[str, list[bool]] = {}

    for s in samples:
        p = ROOT / s["image_path"]
        is_food_gt = s["kind"] == "food"
        with Image.open(p) as im:
            t0 = time.perf_counter()
            res = evaluate_food_image(im, onnx_session=sess, food_threshold=thr, ambiguous_low_threshold=low_thr)
            latencies.append((time.perf_counter() - t0) * 1000.0)
        pred_food = res.accepted
        ok = (pred_food == is_food_gt)
        by_src.setdefault(s.get("source", "unknown"), []).append(ok)
        if is_food_gt and pred_food:
            tp += 1
        elif (not is_food_gt) and (not pred_food):
            tn += 1
        elif (not is_food_gt) and pred_food:
            fp += 1
            errors.append({"kind": "FP_nonfood_accepted", "path": s["image_path"], "prob": res.food_probability, "status": res.status})
        else:
            fn += 1
            errors.append({"kind": "FN_food_rejected", "path": s["image_path"], "prob": res.food_probability, "status": res.status})

    # Explicitly test ALL Wikimedia negatives (portraits, electronics, utensils, scenery)
    neg_dir = ROOT / "datasets/raw/negatives_controlled"
    neg_checks = []
    for p in sorted(neg_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            with Image.open(p) as im:
                res = evaluate_food_image(im, onnx_session=sess, food_threshold=thr, ambiguous_low_threshold=low_thr)
            neg_checks.append({"cat": p.parent.name, "file": p.name, "accepted": res.accepted, "status": res.status, "prob": res.food_probability})

    # Explicitly test synthetic empty plate
    plate = Image.new("RGB", (320, 320), (220, 220, 220))
    pd = ImageDraw.Draw(plate)
    pd.ellipse((40, 40, 280, 280), fill=(245, 245, 245), outline=(170, 170, 170), width=4)
    plate_res = evaluate_food_image(plate, onnx_session=sess, food_threshold=thr, ambiguous_low_threshold=low_thr)

    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    far = fp / max(1, fp + tn)
    frr = fn / max(1, fn + tp)
    out = {
        "model": meta["architecture"],
        "sha256": meta["sha256"],
        "thresholds": {"food": thr, "ambiguous_low": low_thr},
        "independent_eval_n": len(samples),
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "accuracy": round(acc, 4),
        "far_nonfood_accepted": round(far, 4),
        "frr_food_rejected": round(frr, 4),
        "median_cpu_ms": round(float(np.median(latencies)), 2),
        "by_source": {k: {"n": len(v), "acc": round(sum(v) / len(v), 4)} for k, v in sorted(by_src.items())},
        "synthetic_empty_plate": {"accepted": plate_res.accepted, "status": plate_res.status, "prob": plate_res.food_probability},
        "all_commons_negatives": neg_checks,
        "errors_sample": errors[:10],
    }
    (ROOT / "reports/01_food_nonfood_local_independent_eval.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
