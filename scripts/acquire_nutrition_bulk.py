"""Download USDA FoodData Central SR Legacy JSON and Kaggle Indian food/recipe CSVs."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import sys
import urllib.request
import zipfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
USDA_DIR = ROOT / "datasets/raw/usda"
RECIPES_DIR = ROOT / "datasets/raw/recipes_external"
UA = "MyOwnCalorie-DatasetAcquisition/0.3"


def download_resumable(url: str, dest: Path, headers: dict[str, str] | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"EXISTS {dest.name} ({dest.stat().st_size} bytes)", flush=True)
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        total = 0
        while True:
            chunk = resp.read(1024 * 512)
            if not chunk:
                break
            out.write(chunk)
            total += len(chunk)
    tmp.replace(dest)
    print(f"DOWNLOADED {dest.name} ({total} bytes)", flush=True)
    return dest


def main() -> int:
    # 1. Official USDA SR Legacy JSON (Public Domain / CC0)
    sr_zip = USDA_DIR / "FoodData_Central_sr_legacy_food_json_2018-04.zip"
    download_resumable(
        "https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_sr_legacy_food_json_2018-04.zip",
        sr_zip,
    )
    with zipfile.ZipFile(sr_zip) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt ZIP entry in {sr_zip}: {bad}")
        print("USDA_SR_ZIP_OK entries:", zf.namelist(), flush=True)
        extracted = USDA_DIR / "sr_legacy_json"
        extracted.mkdir(parents=True, exist_ok=True)
        for name in zf.namelist():
            if name.endswith(".json") and "/" not in name and "\\" not in name:
                target = extracted / name
                if not target.exists():
                    zf.extract(name, extracted)

    # 2. Kaggle recipe & USDA-linked Indian datasets
    kcfg = json.loads((Path.home() / ".kaggle/kaggle.json").read_text(encoding="utf-8"))
    tok = base64.b64encode(f"{kcfg['username']}:{kcfg['key']}".encode()).decode()
    k_headers = {"Authorization": f"Basic {tok}"}

    kaggle_items = [
        ("shivamverma011999/indian-food-nutrition-63-dishes-usda-sourced", RECIPES_DIR / "kaggle_indian_nutrition_63.zip", RECIPES_DIR / "kaggle_indian_nutrition_63"),
        ("nehaprabhavalkar/indian-food-101", RECIPES_DIR / "kaggle_indian_food_101.zip", RECIPES_DIR / "kaggle_indian_food_101"),
    ]
    for ref, zpath, ext_dir in kaggle_items:
        url = f"https://www.kaggle.com/api/v1/datasets/download/{ref}"
        download_resumable(url, zpath, headers=k_headers)
        with zipfile.ZipFile(zpath) as zf:
            if zf.testzip() is not None:
                raise RuntimeError(f"Corrupt Kaggle ZIP: {zpath}")
            ext_dir.mkdir(parents=True, exist_ok=True)
            for member in zf.infolist():
                if member.filename.endswith("/") or ".." in member.filename:
                    continue
                target = (ext_dir / Path(member.filename).name)
                if not target.exists():
                    target.write_bytes(zf.read(member.filename))
            print(f"KAGGLE_OK {ref} -> {list(p.name for p in ext_dir.iterdir())}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
