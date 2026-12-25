"""Probe accessible dataset sources, packages, sizes, and licenses."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
UA = "MyOwnCalorie-DatasetAudit/0.1"


def fetch_text(url: str, max_bytes: int = 500_000) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read(max_bytes).decode("utf-8", errors="replace")


def main() -> int:
    for pkg in ("datasets", "huggingface_hub", "kaggle", "gdown", "requests", "tqdm"):
        print("PKG", pkg, importlib.util.find_spec(pkg) is not None)
    print("KAGGLE_JSON", (Path.home() / ".kaggle/kaggle.json").exists())

    # 1. USDA bulk ZIPs
    try:
        html = fetch_text("https://fdc.nal.usda.gov/download-datasets/")
        zips = sorted(set(re.findall(r"/fdc-datasets/[^\s\"'<>]+\.zip", html)))
        print("USDA_ZIPS", zips)
    except Exception as exc:
        print("USDA_ERR", exc)

    # 2. Nutrition5k GCS sample
    try:
        n5k = json.loads(fetch_text("https://storage.googleapis.com/storage/v1/b/nutrition5k_dataset/o?prefix=imagery/realsense_overhead/&maxResults=12"))
        print("N5K_SAMPLE", [(x["name"], int(x["size"])) for x in n5k.get("items", [])[:8]])
    except Exception as exc:
        print("N5K_ERR", exc)

    # 3. GitHub / HuggingFace dataset metadata checks
    checks = [
        ("Indian_Thali_ICVGIP2025_README", "https://raw.githubusercontent.com/yasharora102/Indian_Thali_ICVGIP2025/main/README.md"),
        ("FoodSeg103_README", "https://raw.githubusercontent.com/LARC-CMU-SMU/FoodSeg103-Benchmark-v1/main/README.md"),
        ("HF_IndianFoodNet30", "https://huggingface.co/api/datasets?search=indianfoodnet&limit=5"),
        ("HF_FoodSeg103", "https://huggingface.co/api/datasets/EduardoPacheco/FoodSeg103"),
        ("HF_SohlMultiDish", "https://huggingface.co/api/datasets/SohlHealth/sohl-multidish-yolo-dataset"),
        ("OpenImages_V7_ClassDesc", "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv"),
    ]
    for name, url in checks:
        try:
            txt = fetch_text(url, 80_000)
            print("PROBE_OK", name, len(txt), repr(txt[:220]))
        except Exception as exc:
            print("PROBE_ERR", name, exc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
