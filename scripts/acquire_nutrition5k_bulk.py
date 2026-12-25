"""Resumable, MD5-verified bulk download of Nutrition5k overhead RGB + depth_raw PNGs.

Selects up to --target-plates (default 1250) dishes that appear in the official
dish_metadata_cafe1/2.csv files with measured mass_g > 0, and downloads both
rgb.png and depth_raw.png into datasets/raw/nutrition5k/imagery/{dish_id}/.
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import urllib.parse
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
N5K_DIR = ROOT / "datasets/raw/nutrition5k"
GCS_API = "https://storage.googleapis.com/storage/v1/b/nutrition5k_dataset/o"
GCS_MEDIA = "https://storage.googleapis.com/nutrition5k_dataset/"
UA = "MyOwnCalorie-DatasetAcquisition/0.3"


def load_measured_dishes() -> dict[str, dict]:
    dishes: dict[str, dict] = {}
    for fname in ("dish_metadata_cafe1.csv", "dish_metadata_cafe2.csv"):
        matches = list(N5K_DIR.rglob(fname))
        if not matches:
            continue
        p = matches[0]
        with p.open("r", encoding="utf-8", newline="") as f:
            for row in csv.reader(f):
                if len(row) < 6:
                    continue
                dish_id = row[0].strip()
                try:
                    cal = float(row[1])
                    mass = float(row[2])
                    fat = float(row[3])
                    carb = float(row[4])
                    prot = float(row[5])
                except ValueError:
                    continue
                if mass > 0:
                    dishes[dish_id] = {
                        "dish_id": dish_id,
                        "total_calories": cal,
                        "total_mass_g": mass,
                        "total_fat_g": fat,
                        "total_carb_g": carb,
                        "total_protein_g": prot,
                        "metadata_file": fname,
                    }
    return dishes


def list_overhead_objects(needed_dishes: set[str], max_plates: int) -> dict[str, dict[str, dict]]:
    """List rgb.png and depth_raw.png objects from GCS bucket."""
    by_dish: dict[str, dict[str, dict]] = {}
    page_token = None
    while True:
        params = {
            "prefix": "nutrition5k_dataset/imagery/realsense_overhead/",
            "maxResults": "1000",
        }
        if page_token:
            params["pageToken"] = page_token
        url = GCS_API + "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.load(r)
        for item in data.get("items", []):
            name = item["name"]
            parts = name.split("/")
            if len(parts) != 5:
                continue
            dish_id = parts[3]
            fname = parts[4]
            if dish_id not in needed_dishes or fname not in ("rgb.png", "depth_raw.png"):
                continue
            by_dish.setdefault(dish_id, {})[fname] = {
                "name": name,
                "size": int(item["size"]),
                "md5Hash": item["md5Hash"],
            }
        complete_count = sum(1 for v in by_dish.values() if "rgb.png" in v and "depth_raw.png" in v)
        page_token = data.get("nextPageToken")
        if complete_count >= max_plates or not page_token:
            break
    return {
        k: v
        for k, v in sorted(by_dish.items())
        if "rgb.png" in v and "depth_raw.png" in v
    }


def download_one(dish_id: str, fname: str, meta: dict) -> dict:
    # Preserve existing verified 24 RGB paths or place under imagery/{dish_id}/{fname}
    dest = N5K_DIR / "imagery" / "realsense_overhead" / dish_id / fname
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected_md5 = meta["md5Hash"]

    if dest.exists() and dest.stat().st_size == meta["size"]:
        actual_md5 = base64.b64encode(hashlib.md5(dest.read_bytes()).digest()).decode()
        if actual_md5 == expected_md5:
            return {"dish_id": dish_id, "file": fname, "path": str(dest), "bytes": meta["size"], "status": "cached"}

    url = GCS_MEDIA + meta["name"]
    tmp = dest.with_suffix(".part")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = resp.read()
    if len(data) != meta["size"]:
        raise ValueError(f"Size mismatch for {dish_id}/{fname}: {len(data)} != {meta['size']}")
    actual_md5 = base64.b64encode(hashlib.md5(data).digest()).decode()
    if actual_md5 != expected_md5:
        raise ValueError(f"MD5 mismatch for {dish_id}/{fname}")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return {"dish_id": dish_id, "file": fname, "path": str(dest), "bytes": len(data), "status": "downloaded"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-plates", type=int, default=1200)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    dishes = load_measured_dishes()
    print(f"Loaded {len(dishes)} measured dishes from Nutrition5k CSVs.", flush=True)
    paired = list_overhead_objects(set(dishes.keys()), args.target_plates)
    selected = list(paired.items())[: args.target_plates]
    print(f"Found {len(paired)} paired RGB+depth plates; downloading {len(selected)}.", flush=True)

    tasks = []
    for dish_id, files in selected:
        for fname in ("rgb.png", "depth_raw.png"):
            tasks.append((dish_id, fname, files[fname]))

    completed = 0
    errors = 0
    manifest_records: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(download_one, d, fn, m): (d, fn) for d, fn, m in tasks}
        for fut in as_completed(futs):
            d, fn = futs[fut]
            try:
                res = fut.result()
                rec = manifest_records.setdefault(d, {**dishes[d], "files": {}})
                rec["files"][fn] = {
                    "path": str(Path(res["path"]).relative_to(ROOT)).replace("\\", "/"),
                    "bytes": res["bytes"],
                }
                completed += 1
                if completed % 200 == 0:
                    print(f"PROGRESS {completed}/{len(tasks)} files (errors={errors})", flush=True)
            except Exception as exc:
                errors += 1
                print(f"ERR {d}/{fn}: {exc}", flush=True)

    complete_plates = [v for v in manifest_records.values() if "rgb.png" in v["files"] and "depth_raw.png" in v["files"]]
    out_manifest = ROOT / "datasets/manifests/nutrition5k_paired_manifest.json"
    out_manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset": "Nutrition5k",
                "license": "CC BY 4.0",
                "updated_utc": datetime.now(timezone.utc).isoformat(),
                "plate_count": len(complete_plates),
                "plates": sorted(complete_plates, key=lambda x: x["dish_id"]),
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"DONE: {len(complete_plates)} paired RGB+depth plates -> {out_manifest} (errors={errors})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
