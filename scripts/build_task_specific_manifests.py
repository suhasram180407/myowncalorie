"""Build separate task-specific dataset manifests and contact sheets for negatives & regional_v2."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys

from PIL import Image, ImageDraw, ImageOps

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "datasets/processed"
SHEETS = ROOT / "reports/contact_sheets"


def make_sheet(paths_labels: list[tuple[Path, str]], out_path: Path, cols: int = 4) -> None:
    if not paths_labels:
        return
    tw, th = 260, 195
    rows = (len(paths_labels) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tw, rows * (th + 26)), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    for i, (p, lbl) in enumerate(paths_labels):
        r, c = divmod(i, cols)
        try:
            with Image.open(p) as im:
                thumb = ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"), (tw - 8, th - 4), Image.Resampling.LANCZOS)
            canvas.paste(thumb, (c * tw + 4, r * (th + 26) + 4))
            draw.text((c * tw + 6, r * (th + 26) + th + 3), lbl[:38], fill=(235, 235, 235))
        except Exception:
            continue
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


def main() -> int:
    rng = random.Random(20261219)
    for sub in ("multi_food", "food_vs_nonfood", "regional_fine_grained", "piece_counting", "independent_eval"):
        (PROC / sub).mkdir(parents=True, exist_ok=True)

    # Load quarantine hard exclusions
    q_path = ROOT / "datasets/manifests/quarantine_manifest.json"
    hard_excluded = set()
    if q_path.exists():
        q_data = json.loads(q_path.read_text(encoding="utf-8"))
        hard_excluded = {e["path"] for e in q_data.get("entries", []) if e.get("hard_exclude")}

    # 1. Load controlled negatives & regional_v2
    neg_data = json.loads((ROOT / "datasets/manifests/negatives_controlled_manifest.json").read_text(encoding="utf-8")) if (ROOT / "datasets/manifests/negatives_controlled_manifest.json").exists() else {"images": []}
    reg_data = json.loads((ROOT / "datasets/manifests/commons_regional_v2_manifest.json").read_text(encoding="utf-8")) if (ROOT / "datasets/manifests/commons_regional_v2_manifest.json").exists() else {"images": []}
    exp_data = json.loads((ROOT / "datasets/manifests/commons_indian_expanded_manifest.json").read_text(encoding="utf-8")) if (ROOT / "datasets/manifests/commons_indian_expanded_manifest.json").exists() else {"images": []}
    si_eval = json.loads((ROOT / "datasets/manifests/vlm_south_indian_eval_manifest.json").read_text(encoding="utf-8")) if (ROOT / "datasets/manifests/vlm_south_indian_eval_manifest.json").exists() else {"images": []}
    vlm_eval = json.loads((ROOT / "datasets/manifests/vlm_benchmark_manifest.json").read_text(encoding="utf-8")) if (ROOT / "datasets/manifests/vlm_benchmark_manifest.json").exists() else {"images": []}

    # 2. multi_food manifest
    fs_m = json.loads((PROC / "segmentation/manifest.json").read_text(encoding="utf-8")) if (PROC / "segmentation/manifest.json").exists() else {"samples": []}
    det_m = json.loads((PROC / "detection/manifest.json").read_text(encoding="utf-8")) if (PROC / "detection/manifest.json").exists() else {"samples": []}
    por_m = json.loads((PROC / "portion/manifest.json").read_text(encoding="utf-8")) if (PROC / "portion/manifest.json").exists() else {"samples": []}
    multi_food = {
        "schema_version": 1,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "foodseg103_plates": len(fs_m["samples"]),
        "sohl_yolo_unique_base_plates": len({s["base_plate"] for s in det_m["samples"]}),
        "nutrition5k_multi_ingredient_plates": len(por_m["samples"]),
        "note": "Semantic ingredient masks (FoodSeg103), YOLO dish boxes (Sohl), and Nutrition5k ingredient plates kept typed separately.",
    }
    (PROC / "multi_food/manifest.json").write_text(json.dumps(multi_food, indent=2) + "\n", encoding="utf-8")

    # 3. food_vs_nonfood manifest (controlled negatives + balanced food eval/train sample)
    cls_m = json.loads((PROC / "classification/manifest.json").read_text(encoding="utf-8")) if (PROC / "classification/manifest.json").exists() else {"samples": []}
    food_pool = [s for s in cls_m["samples"] if s["image_path"] not in hard_excluded]
    rng.shuffle(food_pool)
    neg_items = [
        {"image_path": x["image_path"], "label": "non_food", "category": x["category"], "split": "eval" if i % 3 == 0 else "train"}
        for i, x in enumerate(neg_data["images"])
    ]
    pos_items = [
        {"image_path": x["image_path"], "label": "food", "category": x["label"], "split": "eval" if i % 3 == 0 else "train"}
        for i, x in enumerate(food_pool[: max(60, len(neg_items) * 3)])
    ]
    fvn = {"count": len(neg_items) + len(pos_items), "negatives": len(neg_items), "positives": len(pos_items), "samples": neg_items + pos_items}
    (PROC / "food_vs_nonfood/manifest.json").write_text(json.dumps(fvn, indent=2) + "\n", encoding="utf-8")

    # 4. regional_fine_grained manifest
    reg_samples = []
    for row in reg_data["images"]:
        reg_samples.append({"image_path": row["image_path"], "label": row["category"], "source": "commons_regional_v2", "split": "train"})
    for row in exp_data["images"]:
        reg_samples.append({"image_path": row["image_path"], "label": row["target_category"], "source": "commons_indian_expanded", "split": "train"})
    for row in si_eval["images"]:
        reg_samples.append({"image_path": row["image_path"], "label": row["target_category"], "source": "vlm_south_indian_eval", "split": "eval"})
    (PROC / "regional_fine_grained/manifest.json").write_text(
        json.dumps({"count": len(reg_samples), "class_counts": dict(Counter(x["label"] for x in reg_samples)), "samples": reg_samples}, indent=2) + "\n",
        encoding="utf-8",
    )

    # 5. piece_counting manifest (countable dishes subset)
    countable_labels = {"idli", "masala_dosa", "dosa", "medu_vada", "bonda", "samosa", "chapati", "poori", "puttu", "pesarattu"}
    pc_samples = [
        {"image_path": s["image_path"], "label": s["label"], "source": s["source"], "piece_count_annotated": False}
        for s in food_pool
        if s["label"] in countable_labels
    ]
    (PROC / "piece_counting/manifest.json").write_text(
        json.dumps({"count": len(pc_samples), "class_counts": dict(Counter(x["label"] for x in pc_samples)), "note": "Countable dish subset queued for piece-count annotation review.", "samples": pc_samples}, indent=2) + "\n",
        encoding="utf-8",
    )

    # 6. dedicated independent_eval manifest (regional dishes + multi-food + non-food negatives)
    eval_entries = []
    for row in vlm_eval.get("images", []):
        if row.get("use_for_vlm_inference") is False:
            continue
        eval_entries.append({"id": row["id"], "image_path": row["image_path"], "kind": row["kind"], "source": "vlm_benchmark_commons"})
    for row in si_eval.get("images", []):
        eval_entries.append({"id": row["id"], "image_path": row["image_path"], "kind": row["kind"], "label": row["target_category"], "source": "vlm_south_indian_eval"})
    for neg in neg_items:
        if neg["split"] == "eval":
            eval_entries.append({"id": Path(neg["image_path"]).stem, "image_path": neg["image_path"], "kind": "non_food", "label": neg["category"], "source": "negatives_controlled"})
    (PROC / "independent_eval/manifest.json").write_text(
        json.dumps({"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(), "count": len(eval_entries), "kind_counts": dict(Counter(e["kind"] for e in eval_entries)), "samples": eval_entries}, indent=2) + "\n",
        encoding="utf-8",
    )

    # 7. Generate contact sheets for negatives and regional_v2
    make_sheet([(ROOT / x["image_path"], f"{x['category']} ({x['commons_page_id']})") for x in neg_data["images"][:12]], SHEETS / "negatives_controlled_sheet.png")
    make_sheet([(ROOT / x["image_path"], f"{x['category']} ({x['commons_page_id']})") for x in reg_data["images"][:16]], SHEETS / "regional_v2_sheet.png")

    print(json.dumps({
        "multi_food": multi_food,
        "food_vs_nonfood_total": fvn["count"],
        "food_vs_nonfood_negatives": fvn["negatives"],
        "regional_fine_grained_total": len(reg_samples),
        "piece_counting_candidates": len(pc_samples),
        "independent_eval_total": len(eval_entries),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
