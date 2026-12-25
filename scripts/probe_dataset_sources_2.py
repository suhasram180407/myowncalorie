"""Inspect Indian Thali & FoodSeg103 READMEs, HuggingFace datasets, and Kaggle API."""
from __future__ import annotations

import base64
import json
from pathlib import Path
import sys
import urllib.parse
import urllib.request

from huggingface_hub import HfApi

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
UA = "MyOwnCalorie-DatasetAudit/0.2"


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read().decode("utf-8", errors="replace")


def main() -> int:
    for name, url in [
        ("INDIAN_THALI_README", "https://raw.githubusercontent.com/yasharora102/Indian_Thali_ICVGIP2025/main/README.md"),
        ("FOODSEG103_README", "https://raw.githubusercontent.com/LARC-CMU-SMU/FoodSeg103-Benchmark-v1/main/README.md"),
    ]:
        print("===", name, "===")
        print(fetch(url)[:3500])

    api = HfApi()
    for q in ["indian food", "indian thali", "FoodSeg103", "indian recipe", "indianfoodnet"]:
        ds = list(api.list_datasets(search=q, limit=6))
        print("HF_SEARCH", q, [(d.id, d.downloads) for d in ds])

    kcfg = json.loads((Path.home() / ".kaggle/kaggle.json").read_text(encoding="utf-8"))
    tok = base64.b64encode(f"{kcfg['username']}:{kcfg['key']}".encode()).decode()
    for q in ["indian food", "indian thali", "rasoi", "indianfoodnet", "foodseg103"]:
        url = f"https://www.kaggle.com/api/v1/datasets/list?search={urllib.parse.quote(q)}&page=1"
        req = urllib.request.Request(url, headers={"Authorization": f"Basic {tok}", "User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                items = json.load(r)
            print("KAGGLE", q, [(x["ref"], x.get("totalBytes"), x.get("licenseName")) for x in items[:5]])
        except Exception as exc:
            print("KAGGLE_ERR", q, exc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
