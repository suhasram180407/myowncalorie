"""Dataset discovery, validation, and split-leakage checks for Kaggle training runs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def manifest_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def discover_foodseg103_assets(input_root: Path) -> tuple[Path, Path, Path | None, Path | None]:
    """Locate (images_root, seg_manifest_path, seed_ckpt_path, category_id_path) under input_root."""
    seg_manifest = next(iter(input_root.rglob("seg_manifest.json")), None)
    if seg_manifest is None:
        for cand in input_root.rglob("manifest.json"):
            try:
                m = json.loads(cand.read_text(encoding="utf-8"))
                if m.get("num_classes") == 104:
                    seg_manifest = cand
                    break
            except Exception:
                continue
    if seg_manifest is None:
        raise FileNotFoundError(f"Could not locate seg_manifest.json under {input_root}")

    seed_ck = next(iter(input_root.rglob("last_full.pt")), None)
    cat_path = next(iter(input_root.rglob("category_id.txt")), None)

    img_root = None
    for p in input_root.rglob("00000000.jpg"):
        if "img_dir" in p.parts:
            img_root = p.parents[3]
            break
    if img_root is None:
        raise FileNotFoundError(f"Could not locate FoodSeg103 Images/img_dir/train under {input_root}")
    return img_root, seg_manifest, seed_ck, cat_path


def discover_portion_manifest(input_root: Path) -> Path:
    """Locate Nutrition5k portion_manifest.json under input_root."""
    p = next(iter(input_root.rglob("portion_manifest.json")), None)
    if p is not None:
        return p
    for cand in input_root.rglob("manifest.json"):
        try:
            m = json.loads(cand.read_text(encoding="utf-8"))
            if "nutrition5k" in str(m.get("dataset", "")).lower():
                return cand
        except Exception:
            continue
    raise FileNotFoundError(f"Could not locate portion_manifest.json under {input_root}")


def check_split_disjoint(samples: list[dict[str, Any]], key: str) -> dict[str, Any]:
    """Verify train/val/test sets share zero overlapping sample identifiers."""
    buckets: dict[str, set[str]] = {}
    for s in samples:
        sp = str(s.get("split", "unknown"))
        buckets.setdefault(sp, set()).add(str(s[key]))
    overlaps: dict[str, int] = {}
    names = sorted(buckets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ov = len(buckets[a] & buckets[b])
            if ov:
                overlaps[f"{a}&{b}"] = ov
    return {
        "counts": {k: len(v) for k, v in buckets.items()},
        "overlaps": overlaps,
        "disjoint": len(overlaps) == 0,
    }
