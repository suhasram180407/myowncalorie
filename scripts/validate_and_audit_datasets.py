"""Validate, deduplicate, prepare splits, generate contact sheets, and audit datasets.

Covers Sections 9-12 of the Dataset Acquisition phase without initiating any model training.
Excludes model weights, .venv, node_modules, and checkpoints from dataset storage totals.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
RAW_ROOT = ROOT / "datasets/raw"
PROC_ROOT = ROOT / "datasets/processed"
SHEETS_DIR = ROOT / "reports/contact_sheets"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def inspect_fast(path: Path) -> dict:
    try:
        size = path.stat().st_size
        sha = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 256), b""):
                sha.update(chunk)
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            w, h = im.size
        if w < 16 or h < 16:
            return {"path": path, "valid": False, "bytes": size, "error": f"too small {w}x{h}"}
        return {"path": path, "valid": True, "bytes": size, "sha256": sha.hexdigest(), "width": w, "height": h}
    except Exception as exc:
        return {"path": path, "valid": False, "bytes": path.stat().st_size if path.exists() else 0, "error": str(exc)}


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def make_contact_sheet(tiles: list[tuple[Image.Image, str]], out_path: Path, cols: int = 4, tile_w: int = 280, tile_h: int = 210) -> None:
    if not tiles:
        return
    rows = (len(tiles) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tile_w, rows * (tile_h + 28)), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    for idx, (img, caption) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x0, y0 = c * tile_w, r * (tile_h + 28)
        thumb = ImageOps.fit(img.convert("RGB"), (tile_w - 8, tile_h - 4), Image.Resampling.LANCZOS)
        canvas.paste(thumb, (x0 + 4, y0 + 4))
        draw.text((x0 + 6, y0 + tile_h + 4), caption[:42], fill=(235, 235, 235))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


def main() -> int:
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ("classification", "detection", "segmentation", "ingredients", "portion"):
        (PROC_ROOT / sub).mkdir(parents=True, exist_ok=True)

    # 1. Collect dataset image inventories
    sources: dict[str, list[dict]] = defaultdict(list)

    # 1a. Wikimedia Commons collections
    commons_dirs = [
        ("commons_food_research", RAW_ROOT / "commons_food_research"),
        ("commons_sharealike_research", RAW_ROOT / "commons_sharealike_research"),
        ("commons_indian_expanded", RAW_ROOT / "commons_indian_expanded"),
        ("vlm_benchmark_commons", RAW_ROOT / "vlm_benchmark_commons_20261216"),
        ("vlm_south_indian_eval", RAW_ROOT / "vlm_south_indian_eval_20261217"),
    ]
    for src_name, dpath in commons_dirs:
        if not dpath.exists():
            continue
        for p in sorted(dpath.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                # Infer label from parent dir when structured by class
                lbl = p.parent.name if src_name in {"commons_indian_expanded"} else (p.parent.parent.name if src_name == "commons_sharealike_research" else src_name)
                sources[src_name].append({"path": p, "label": lbl, "is_eval": "eval" in src_name or "benchmark" in src_name, "original": True})

    # 1b. Indian Food Images 80 (Kaggle)
    if80_root = RAW_ROOT / "indian_food_images_80/extracted"
    if if80_root.exists():
        for p in sorted(if80_root.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                sources["indian_food_images_80"].append({"path": p, "label": p.parent.name, "is_eval": False, "original": True})

    # 1b-2. Indian Food 20 MIT (l33tc0d3r)
    if20_root = RAW_ROOT / "indian_food_20_mit/extracted"
    if if20_root.exists():
        for p in sorted(if20_root.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                split_hint = "val" if "val" in str(p.parent.parent.name).lower() else "train"
                sources["indian_food_20_mit"].append({"path": p, "label": p.parent.name, "split_hint": split_hint, "is_eval": False, "original": True})

    # 1c. Sohl Enhanced South Indian classes
    sohl_enh_root = RAW_ROOT / "sohl_enhanced_south_indian"
    if sohl_enh_root.exists():
        for p in sorted(sohl_enh_root.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                split_hint = "eval" if p.name.startswith("test_") else ("val" if p.name.startswith("validation_") else "train")
                sources["sohl_enhanced_south_indian"].append({"path": p, "label": p.parent.name, "split_hint": split_hint, "is_eval": False, "original": True})

    # 1d. Sohl Multi-Dish YOLO (identify .rf. augmented duplicates vs unique base plates)
    sohl_yolo_root = RAW_ROOT / "sohl_multidish_yolo"
    yolo_boxes_total = 0
    yolo_unique_plates: set[str] = set()
    if (sohl_yolo_root / "images").exists():
        for p in sorted((sohl_yolo_root / "images").iterdir()):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                base_plate = p.name.split(".rf.")[0]
                is_first = base_plate not in yolo_unique_plates
                yolo_unique_plates.add(base_plate)
                lbl_file = sohl_yolo_root / "labels" / (p.stem + ".txt")
                boxes = []
                if lbl_file.exists():
                    for line in lbl_file.read_text(encoding="utf-8").splitlines():
                        parts = line.strip().split()
                        if len(parts) == 5:
                            boxes.append([int(parts[0])] + [float(v) for v in parts[1:]])
                    yolo_boxes_total += len(boxes)
                sources["sohl_multidish_yolo"].append({
                    "path": p,
                    "label": "multi_dish_plate",
                    "base_plate": base_plate,
                    "boxes": boxes,
                    "is_eval": False,
                    "original": is_first,
                })

    # 1e. FoodSeg103 (images + semantic/ingredient segmentation masks)
    fs_root = RAW_ROOT / "foodseg103/extracted"
    fs_img_dirs = list(fs_root.rglob("img_dir")) if fs_root.exists() else []
    fs_ann_dirs = list(fs_root.rglob("ann_dir")) if fs_root.exists() else []
    foodseg_masks_matched = 0
    foodseg_records: list[dict] = []
    if fs_img_dirs and fs_ann_dirs:
        img_dir, ann_dir = fs_img_dirs[0], fs_ann_dirs[0]
        for split in ("train", "test"):
            s_img = img_dir / split
            s_ann = ann_dir / split
            if not s_img.exists():
                continue
            for p in sorted(s_img.iterdir()):
                if p.is_file() and p.suffix.lower() in IMG_EXTS:
                    mask_p = s_ann / (p.stem + ".png")
                    has_mask = mask_p.exists()
                    if has_mask:
                        foodseg_masks_matched += 1
                    rec = {"path": p, "mask_path": mask_p if has_mask else None, "split_hint": split, "label": "foodseg103_plate", "is_eval": False, "original": True}
                    sources["foodseg103"].append(rec)
                    foodseg_records.append(rec)

    # 1f. Nutrition5k (paired RGB + depth_raw + measured weight)
    n5k_manifest = ROOT / "datasets/manifests/nutrition5k_paired_manifest.json"
    n5k_plates: list[dict] = []
    n5k_depth_count = 0
    if n5k_manifest.exists():
        n5k_data = json.loads(n5k_manifest.read_text(encoding="utf-8"))
        for plate in n5k_data.get("plates", []):
            rgb_p = ROOT / plate["files"]["rgb.png"]["path"]
            dep_p = ROOT / plate["files"]["depth_raw.png"]["path"]
            if rgb_p.exists():
                if dep_p.exists():
                    n5k_depth_count += 1
                rec = {
                    "path": rgb_p,
                    "depth_path": dep_p if dep_p.exists() else None,
                    "dish_id": plate["dish_id"],
                    "total_mass_g": plate["total_mass_g"],
                    "total_calories": plate["total_calories"],
                    "label": "nutrition5k_plate",
                    "is_eval": False,
                    "original": True,
                }
                sources["nutrition5k_paired"].append(rec)
                n5k_plates.append(rec)

    # Include any Nutrition5k legacy 24 dish RGBs only if not already in nutrition5k_paired
    paired_ids = {r["dish_id"] for r in n5k_plates}
    n5k_legacy_dir = RAW_ROOT / "nutrition5k"
    if n5k_legacy_dir.exists():
        for p in sorted(n5k_legacy_dir.glob("dish_*/rgb.png")):
            did = p.parent.name
            if did not in paired_ids:
                sources["nutrition5k_legacy_extra"].append({"path": p, "dish_id": did, "label": "nutrition5k_plate", "is_eval": False, "original": True})

    # 2. Validate every image in parallel
    all_entries = [(sname, idx, item) for sname, items in sources.items() for idx, item in enumerate(items)]
    print(f"Validating {len(all_entries)} image files across {len(sources)} dataset sources...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda t: inspect_fast(t[2]["path"]), all_entries))

    seen_sha: dict[str, str] = {}
    cross_dups = 0
    corrupt_count = 0
    unique_originals = 0
    total_valid = 0
    class_counts: Counter = Counter()
    dataset_stats: dict[str, dict] = defaultdict(lambda: {"files": 0, "valid": 0, "corrupt": 0, "unique_sha": 0, "originals": 0, "bytes": 0})

    for (sname, _, item), res in zip(all_entries, results):
        st = dataset_stats[sname]
        st["files"] += 1
        st["bytes"] += res["bytes"]
        if not res["valid"]:
            st["corrupt"] += 1
            corrupt_count += 1
            item["valid"] = False
            continue
        st["valid"] += 1
        total_valid += 1
        item["valid"] = True
        item["sha256"] = res["sha256"]
        item["width"] = res["width"]
        item["height"] = res["height"]

        sha = res["sha256"]
        if sha in seen_sha:
            cross_dups += 1
            item["duplicate_of"] = seen_sha[sha]
        else:
            seen_sha[sha] = f"{sname}:{item['path'].name}"
            st["unique_sha"] += 1
            if item.get("original", True):
                st["originals"] += 1
                unique_originals += 1
                class_counts[item["label"]] += 1

    # 3. Write processed task manifests (grouped splits, no training run)
    rng = random.Random(20261217)

    # 3a. Classification manifest
    cls_sources = ("commons_food_research", "commons_sharealike_research", "commons_indian_expanded", "indian_food_images_80", "indian_food_20_mit", "sohl_enhanced_south_indian")
    cls_rows = []
    for sname in cls_sources:
        for item in sources.get(sname, []):
            if not item.get("valid") or item.get("duplicate_of"):
                continue
            split = item.get("split_hint") or ("val" if rng.random() < 0.15 else "train")
            cls_rows.append({
                "image_path": str(item["path"].relative_to(ROOT)).replace("\\", "/"),
                "label": item["label"],
                "source": sname,
                "split": split,
                "sha256": item["sha256"],
                "width": item["width"],
                "height": item["height"],
            })
    (PROC_ROOT / "classification/manifest.json").write_text(
        json.dumps({"count": len(cls_rows), "split_counts": dict(Counter(r["split"] for r in cls_rows)), "samples": cls_rows}, indent=2) + "\n",
        encoding="utf-8",
    )

    # 3b. Detection manifest (Sohl Multi-Dish YOLO, grouped by base_plate!)
    plate_splits: dict[str, str] = {}
    det_rows = []
    for item in sources.get("sohl_multidish_yolo", []):
        if not item.get("valid"):
            continue
        bp = item["base_plate"]
        if bp not in plate_splits:
            r = rng.random()
            plate_splits[bp] = "val" if r < 0.15 else ("test" if r < 0.30 else "train")
        det_rows.append({
            "image_path": str(item["path"].relative_to(ROOT)).replace("\\", "/"),
            "base_plate": bp,
            "is_original_representative": item["original"],
            "split": plate_splits[bp],
            "box_count": len(item["boxes"]),
            "boxes": item["boxes"],
            "sha256": item["sha256"],
        })
    (PROC_ROOT / "detection/manifest.json").write_text(
        json.dumps({"total_files": len(det_rows), "unique_base_plates": len(plate_splits), "total_boxes": yolo_boxes_total, "samples": det_rows}, indent=2) + "\n",
        encoding="utf-8",
    )

    # 3c. Segmentation & Ingredients manifest (FoodSeg103)
    seg_rows = []
    for item in sources.get("foodseg103", []):
        if not item.get("valid") or not item.get("mask_path"):
            continue
        seg_rows.append({
            "image_path": str(item["path"].relative_to(ROOT)).replace("\\", "/"),
            "mask_path": str(item["mask_path"].relative_to(ROOT)).replace("\\", "/"),
            "split": item.get("split_hint", "train"),
            "sha256": item["sha256"],
            "width": item["width"],
            "height": item["height"],
        })
    (PROC_ROOT / "segmentation/manifest.json").write_text(
        json.dumps({"count": len(seg_rows), "split_counts": dict(Counter(r["split"] for r in seg_rows)), "samples": seg_rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    (PROC_ROOT / "ingredients/manifest.json").write_text(
        json.dumps({"foodseg103_mask_count": len(seg_rows), "nutrition5k_ingredient_plates": len(n5k_plates)}, indent=2) + "\n",
        encoding="utf-8",
    )

    # 3d. Portion manifest (Nutrition5k paired RGB + depth + measured mass)
    por_rows = []
    for item in sources.get("nutrition5k_paired", []):
        if not item.get("valid") or not item.get("depth_path"):
            continue
        r = rng.random()
        sp = "val" if r < 0.15 else ("test" if r < 0.30 else "train")
        por_rows.append({
            "dish_id": item["dish_id"],
            "rgb_path": str(item["path"].relative_to(ROOT)).replace("\\", "/"),
            "depth_raw_path": str(item["depth_path"].relative_to(ROOT)).replace("\\", "/"),
            "total_mass_g": item["total_mass_g"],
            "total_calories": item["total_calories"],
            "split": sp,
            "sha256": item["sha256"],
        })
    (PROC_ROOT / "portion/manifest.json").write_text(
        json.dumps({"count": len(por_rows), "split_counts": dict(Counter(r["split"] for r in por_rows)), "samples": por_rows}, indent=2) + "\n",
        encoding="utf-8",
    )

    # 4. Generate 4 Contact Sheets & Annotation Visualizations
    # Sheet 1: South Indian classes
    si_tiles = []
    for lbl in ("idli", "masala_dosa", "medu_vada", "uttapam", "rava_upma", "bonda", "carrot_poriyal", "beans_poriyal", "sambar", "rasam", "coconut_chutney", "chapati"):
        found = next(
            (
                it
                for sname in ("indian_food_20_mit", "commons_indian_expanded", "vlm_south_indian_eval", "indian_food_images_80")
                for it in sources.get(sname, [])
                if it.get("valid") and (it["label"] == lbl or lbl in str(it["path"].parent.name).lower().split("_"))
            ),
            None,
        )
        if found:
            with Image.open(found["path"]) as im:
                si_tiles.append((im.copy(), f"{lbl} ({found['path'].parent.name})"))
    make_contact_sheet(si_tiles, SHEETS_DIR / "south_indian_classes_sheet.png", cols=4)

    # Sheet 2: Multi-food YOLO boxes
    yolo_tiles = []
    for item in [x for x in sources.get("sohl_multidish_yolo", []) if x.get("valid") and x.get("boxes")][:8]:
        with Image.open(item["path"]) as im:
            vis = im.convert("RGB")
            d = ImageDraw.Draw(vis)
            w, h = vis.size
            for cid, cx, cy, bw, bh in item["boxes"][:12]:
                x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
                x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
                d.rectangle([x1, y1, x2, y2], outline=(255, 80, 40), width=3)
            yolo_tiles.append((vis, f"{item['base_plate'][:18]} ({len(item['boxes'])} boxes)"))
    make_contact_sheet(yolo_tiles, SHEETS_DIR / "multifood_yolo_boxes_sheet.png", cols=4)

    # Sheet 3: FoodSeg103 masks
    fs_tiles = []
    palette = np.random.default_rng(42).integers(40, 255, size=(120, 3), dtype=np.uint8)
    palette[0] = [20, 20, 24]
    for item in [x for x in sources.get("foodseg103", []) if x.get("valid") and x.get("mask_path")][:4]:
        with Image.open(item["path"]) as im, Image.open(item["mask_path"]) as mk:
            fs_tiles.append((im.copy(), f"RGB: {item['path'].stem}"))
            arr = np.asarray(mk, dtype=np.uint8)
            color_mk = Image.fromarray(palette[np.clip(arr, 0, 119)])
            fs_tiles.append((color_mk, f"Mask: {item['mask_path'].stem} ({len(np.unique(arr))-1} classes)"))
    make_contact_sheet(fs_tiles, SHEETS_DIR / "foodseg103_masks_sheet.png", cols=4)

    # Sheet 4: Nutrition5k paired RGB + Depth + Measured weight
    n5k_tiles = []
    for item in [x for x in sources.get("nutrition5k_paired", []) if x.get("valid") and x.get("depth_path")][:4]:
        with Image.open(item["path"]) as im, Image.open(item["depth_path"]) as dp:
            n5k_tiles.append((im.copy(), f"{item['dish_id']}: {item['total_mass_g']:.0f}g, {item['total_calories']:.0f} kcal"))
            d_arr = np.asarray(dp, dtype=np.float32)
            d_norm = np.clip((d_arr / max(1.0, float(d_arr.max()))) * 255.0, 0, 255).astype(np.uint8)
            n5k_tiles.append((Image.fromarray(d_norm).convert("RGB"), f"Depth raw: {item['dish_id']}"))
    make_contact_sheet(n5k_tiles, SHEETS_DIR / "nutrition5k_rgb_depth_weight_sheet.png", cols=4)

    # 5. Exact Storage Audit (excluding models, .venv, checkpoints, node_modules)
    raw_dir_bytes = dir_size_bytes(RAW_ROOT)
    proc_dir_bytes = dir_size_bytes(PROC_ROOT)
    nutr_bytes = dir_size_bytes(RAW_ROOT / "usda") + dir_size_bytes(RAW_ROOT / "recipes_external") + dir_size_bytes(PROC_ROOT / "nutrition")

    with (ROOT / "reports/dataset_storage_audit.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset_source", "total_files", "valid_images", "corrupt_images", "unique_sha256", "unique_originals", "size_bytes", "size_mb"])
        for sname in sorted(dataset_stats.keys()):
            st = dataset_stats[sname]
            w.writerow([sname, st["files"], st["valid"], st["corrupt"], st["unique_sha"], st["originals"], st["bytes"], round(st["bytes"] / (1024 * 1024), 2)])
        w.writerow(["TOTAL_RAW_DIR", "-", total_valid, corrupt_count, len(seen_sha), unique_originals, raw_dir_bytes, round(raw_dir_bytes / (1024 * 1024), 2)])
        w.writerow(["TOTAL_PROCESSED_DIR", "-", "-", "-", "-", "-", proc_dir_bytes, round(proc_dir_bytes / (1024 * 1024), 2)])

    with (ROOT / "reports/food_class_distribution.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class_label", "unique_original_count"])
        for lbl, cnt in class_counts.most_common():
            w.writerow([lbl, cnt])

    summary = {
        "total_scanned_image_files": len(all_entries),
        "total_valid_images": total_valid,
        "corrupt_images": corrupt_count,
        "cross_dataset_duplicates": cross_dups,
        "unique_original_images": unique_originals,
        "raw_storage_gb": round(raw_dir_bytes / (1024**3), 3),
        "processed_storage_mb": round(proc_dir_bytes / (1024**2), 2),
        "nutrition_data_mb": round(nutr_bytes / (1024**2), 2),
        "multifood_foodseg103_masks": foodseg_masks_matched,
        "multifood_sohl_yolo_plates_unique": len(yolo_unique_plates),
        "multifood_sohl_yolo_boxes": yolo_boxes_total,
        "nutrition5k_paired_rgb_depth_plates": len(por_rows),
        "classification_processed_count": len(cls_rows),
    }
    print("AUDIT_SUMMARY:", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
