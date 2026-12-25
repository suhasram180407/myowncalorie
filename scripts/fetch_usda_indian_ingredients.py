"""Fetch verified USDA SR Legacy JSON records for South Indian recipe ingredients."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "datasets/external/usda/api"

QUERIES = [
    ("toor_dal", "Pigeon peas (red gram), mature seeds, raw"),
    ("urad_dal", "Mungo beans, mature seeds, raw"),
    ("white_rice_raw", "Rice, white, long-grain, regular, raw, unenriched"),
    ("carrots_raw", "Carrots, raw"),
    ("green_beans_raw", "Beans, snap, green, raw"),
    ("cabbage_raw", "Cabbage, raw"),
    ("beets_raw", "Beets, raw"),
    ("potatoes_raw", "Potatoes, flesh and skin, raw"),
    ("onions_raw", "Onions, raw"),
    ("tomatoes_raw", "Tomatoes, red, ripe, raw, year round average"),
    ("coconut_meat_raw", "Nuts, coconut meat, raw"),
    ("peanuts_raw", "Peanuts, all types, raw"),
    ("semolina_raw", "Semolina, unenriched"),
    ("whole_wheat_flour", "Wheat flour, whole-grain"),
    ("vegetable_oil", "Oil, vegetable, sunflower, linoleic"),
    ("tamarind_raw", "Tamarinds, raw"),
    ("bengal_gram_raw", "Chickpeas (garbanzo beans, bengal gram), mature seeds, raw"),
]


def _get(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "MyOwnCalorie/0.2"})
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.load(r)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    index: dict[str, dict] = {}
    for key, q in QUERIES:
        time.sleep(0.6)
        search_url = (
            "https://api.nal.usda.gov/fdc/v1/foods/search?api_key=DEMO_KEY&dataType=SR%20Legacy&pageSize=3&query="
            + urllib.parse.quote(q)
        )
        res = _get(search_url)
        foods = res.get("foods", [])
        if not foods:
            print(f"MISSING {key}: {q}", flush=True)
            continue
        fdc_id = str(foods[0]["fdcId"])
        desc = foods[0]["description"]
        rec_dir = OUT_DIR / fdc_id
        rec_file = rec_dir / "record.json"
        if not rec_file.exists():
            time.sleep(0.6)
            rec_dir.mkdir(parents=True, exist_ok=True)
            rec = _get(f"https://api.nal.usda.gov/fdc/v1/food/{fdc_id}?api_key=DEMO_KEY")
            rec_file.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        index[key] = {"fdc_id": fdc_id, "description": desc, "record_path": str(rec_file.relative_to(ROOT)).replace("\\", "/")}
        print(f"OK {key}: FDC {fdc_id} -> {desc}", flush=True)

    (OUT_DIR / "indian_ingredients_index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
