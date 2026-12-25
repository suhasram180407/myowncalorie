"""Probe Kaggle and Hugging Face datasets for non-food negatives, South Indian foods, and multi-dish detection."""
from __future__ import annotations

import base64
import csv
import json
from pathlib import Path
import sys
import urllib.parse
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent


def probe_nutrition5k() -> None:
    n5k_dir = ROOT / "datasets/raw/nutrition5k"
    dishes = set()
    for fname in ("dish_metadata_cafe1.csv", "dish_metadata_cafe2.csv"):
        for p in n5k_dir.rglob(fname):
            with p.open("r", encoding="utf-8", newline="") as f:
                for row in csv.reader(f):
                    if len(row) >= 6 and row[0].startswith("dish_"):
                        try:
                            if float(row[2]) > 0:
                                dishes.add(row[0].strip())
                        except ValueError:
                            pass
    by_dish: dict[str, set[str]] = {}
    token = None
    pages = 0
    while True:
        params = {"prefix": "nutrition5k_dataset/imagery/realsense_overhead/", "maxResults": "1000"}
        if token:
            params["pageToken"] = token
        url = "https://storage.googleapis.com/storage/v1/b/nutrition5k_dataset/o?" + urllib.parse.urlencode(params)
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "MyOwnCal/0.4"}), timeout=30) as r:
            data = json.load(r)
        for item in data.get("items", []):
            parts = item["name"].split("/")
            if len(parts) == 5 and parts[3] in dishes and parts[4] in ("rgb.png", "depth_raw.png"):
                by_dish.setdefault(parts[3], set()).add(parts[4])
        pages += 1
        token = data.get("nextPageToken")
        if not token or pages >= 20:
            break
    paired = sum(1 for v in by_dish.values() if {"rgb.png", "depth_raw.png"} <= v)
    rgb_only = sum(1 for v in by_dish.values() if "rgb.png" in v)
    print(f"NUTRITION5K_GCS: csv_mass_gt0={len(dishes)} pages={pages} rgb_available={rgb_only} paired_rgb_depth={paired}", flush=True)


def kaggle_search(query: str, max_items: int = 8) -> None:
    cred = json.loads((Path.home() / ".kaggle/kaggle.json").read_text(encoding="utf-8"))
    auth = base64.b64encode(f"{cred['username']}:{cred['key']}".encode()).decode()
    url = "https://www.kaggle.com/api/v1/datasets/list?" + urllib.parse.urlencode({"search": query, "sortBy": "hottest", "maxSize": 4_000_000_000})
    req = urllib.request.Request(url, headers={"Authorization": f"Basic {auth}", "User-Agent": "MyOwnCal/0.4"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            items = json.load(r)
        print(f"KAGGLE[{query}]:", flush=True)
        for it in items[:max_items]:
            sz_mb = round((it.get("totalBytes") or 0) / (1024 * 1024), 1)
            print(f"  - {it.get('ref')} | {sz_mb} MB | lic={it.get('licenseName')} | dl={it.get('downloadCount')} | {str(it.get('title'))[:60]}", flush=True)
    except Exception as exc:
        print(f"KAGGLE_ERR[{query}]: {exc}", flush=True)


def hf_search(query: str, limit: int = 6) -> None:
    url = "https://huggingface.co/api/datasets?" + urllib.parse.urlencode({"search": query, "sort": "downloads", "direction": "-1", "limit": limit})
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "MyOwnCal/0.4"}), timeout=20) as r:
            items = json.load(r)
        print(f"HF[{query}]:", flush=True)
        for it in items:
            print(f"  - {it.get('id')} | dl={it.get('downloads')} | likes={it.get('likes')}", flush=True)
    except Exception as exc:
        print(f"HF_ERR[{query}]: {exc}", flush=True)


def main() -> int:
    probe_nutrition5k()
    for q in ["food non food", "south indian food", "indian food detection yolo", "indian thali", "indoor objects", "non food images"]:
        kaggle_search(q, max_items=6)
    for q in ["south indian food", "food non food", "food detection yolo", "indian food"]:
        hf_search(q, limit=5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
