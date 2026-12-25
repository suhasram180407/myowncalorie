"""Inspect Kaggle dataset file listings and licenses via Kaggle REST API."""
from __future__ import annotations

import base64
import json
from pathlib import Path
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATASETS = [
    "fontainenathan/foodseg103",
    "iamsouravbanerjee/indian-food-images-dataset",
    "nehaprabhavalkar/indian-food-101",
    "shivamverma011999/indian-food-nutrition-63-dishes-usda-sourced",
    "anshulmehtakaggl/themassiveindianfooddataset",
]


def main() -> int:
    kcfg = json.loads((Path.home() / ".kaggle/kaggle.json").read_text(encoding="utf-8"))
    tok = base64.b64encode(f"{kcfg['username']}:{kcfg['key']}".encode()).decode()
    headers = {"Authorization": f"Basic {tok}", "User-Agent": "MyOwnCalorie/0.3"}

    for ref in DATASETS:
        url = f"https://www.kaggle.com/api/v1/datasets/list/{ref}"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as r:
                meta = json.load(r)
            files_url = f"https://www.kaggle.com/api/v1/datasets/files/{ref}"
            req2 = urllib.request.Request(files_url, headers=headers)
            with urllib.request.urlopen(req2, timeout=20) as r2:
                files = json.load(r2)
            flist = files.get("datasetFiles", [])
            print(f"KAGGLE_OK {ref}: files={len(flist)}, sample={[(f.get('name'), f.get('totalBytes')) for f in flist[:6]]}")
        except Exception as exc:
            print(f"KAGGLE_ERR {ref}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
