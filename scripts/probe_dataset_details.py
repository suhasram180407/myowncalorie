"""Inspect exact file trees, sizes, and dataset URLs for target datasets."""
from __future__ import annotations

import json
import sys
import urllib.request

from huggingface_hub import HfApi

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
UA = "MyOwnCalorie-DatasetAudit/0.2"


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read().decode("utf-8", errors="replace")


def main() -> int:
    # 1. Check rest of Indian_Thali_ICVGIP2025 README and file tree
    it_tree = json.loads(fetch("https://api.github.com/repos/yasharora102/Indian_Thali_ICVGIP2025/git/trees/main?recursive=1"))
    print("INDIAN_THALI_FILES:", [x["path"] for x in it_tree.get("tree", [])[:30]])
    readme = fetch("https://raw.githubusercontent.com/yasharora102/Indian_Thali_ICVGIP2025/main/README.md")
    print("INDIAN_THALI_README_TAIL:", readme[3000:7000])

    # 2. Check HF repo trees & sizes
    api = HfApi()
    for repo in (
        "EduardoPacheco/FoodSeg103",
        "SohlHealth/sohl-multidish-yolo-dataset",
        "SohlHealth/enhanced-indian-food-classification",
        "Anupam007/indian-recipe-dataset",
        "nf-analyst/indian_recipe",
    ):
        try:
            tree = list(api.list_repo_tree(repo, repo_type="dataset", recursive=True))
            files = [(t.path, getattr(t, "size", None)) for t in tree if hasattr(t, "size")]
            total_mb = round(sum(s or 0 for _, s in files) / (1024 * 1024), 2)
            print("HF_TREE", repo, f"files={len(files)} total_mb={total_mb}", files[:6])
        except Exception as exc:
            print("HF_ERR", repo, exc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
