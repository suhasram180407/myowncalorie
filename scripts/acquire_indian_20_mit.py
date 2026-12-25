"""Download l33tc0d3r/indian-food-classification (MIT, 20 Indian classes) from Kaggle."""
from __future__ import annotations

import base64
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.acquire_detection_and_classification_bulk import download_kaggle_dataset


def main() -> int:
    kcfg = json.loads((Path.home() / ".kaggle/kaggle.json").read_text(encoding="utf-8"))
    tok = base64.b64encode(f"{kcfg['username']}:{kcfg['key']}".encode()).decode()
    download_kaggle_dataset(
        "l33tc0d3r/indian-food-classification",
        ROOT / "datasets/raw/indian_food_20_mit/indian-food-classification.zip",
        ROOT / "datasets/raw/indian_food_20_mit/extracted",
        {"Authorization": f"Basic {tok}"},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
