"""Politely resume downloading remaining missing .txt labels for siddharthhf1709/indian_food_dataset.

Single-threaded with respectful delay and immediate stop on persistent HTTP 429.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import requests

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
DS_DIR = ROOT / "datasets/raw/indian_food_yolo_si_mit"
BASE_URL = "https://huggingface.co/datasets/siddharthhf1709/indian_food_dataset/resolve/main"


def main() -> int:
    missing: list[tuple[str, Path]] = []
    for sp in ("train", "valid"):
        img_d = DS_DIR / "images" / sp
        lbl_d = DS_DIR / "labels" / sp
        lbl_d.mkdir(parents=True, exist_ok=True)
        if not img_d.exists():
            continue
        for im in sorted(img_d.iterdir()):
            if im.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            dst = lbl_d / f"{im.stem}.txt"
            if not dst.exists():
                missing.append((f"labels/{sp}/{im.stem}.txt", dst))

    print(f"Missing YOLO label files: {len(missing)}", flush=True)
    if not missing:
        return 0

    sess = requests.Session()
    sess.headers["User-Agent"] = "MyOwnCalorie-LabelResume/0.1"
    fetched = 0
    errors = 0
    consec_429 = 0

    for idx, (rel_url, dst) in enumerate(missing, 1):
        url = f"{BASE_URL}/{rel_url}"
        try:
            r = sess.get(url, timeout=20)
            if r.status_code == 429:
                consec_429 += 1
                print(f"RATE_LIMITED (429) at {idx}/{len(missing)} fetched={fetched} consec={consec_429}", flush=True)
                if consec_429 >= 2:
                    print("Stopping politely to respect Hugging Face rate limit.", flush=True)
                    break
                time.sleep(15)
                continue
            consec_429 = 0
            if r.status_code == 200:
                dst.write_text(r.text, encoding="utf-8")
                fetched += 1
            else:
                errors += 1
            if fetched % 100 == 0 and fetched > 0:
                print(f"PROGRESS fetched={fetched}/{len(missing)} errors={errors}", flush=True)
            time.sleep(0.35)
        except Exception as exc:
            errors += 1
            if errors >= 10:
                print(f"Too many errors ({exc}); stopping.", flush=True)
                break
            time.sleep(2.0)

    total_present = sum(1 for sp in ("train", "valid") for _ in (DS_DIR / "labels" / sp).glob("*.txt"))
    print(f"DONE fetched_new={fetched}, errors={errors}, total_labels_present={total_present}, still_missing={len(missing)-fetched}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
