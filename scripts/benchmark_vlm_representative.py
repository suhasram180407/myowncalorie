"""Representative pretrained Qwen3-VL-2B benchmark across prompt strategies.

Evaluates direct image-to-JSON, two-pass caption-to-JSON, and an improved
regional South Indian prompt on licensed Wikimedia Commons images (South Indian
dishes, multi-food thalis, general foods, and empty-plate negatives).
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageOps

from ml.vlm.qwen_runner import QwenVLMResearch

DIRECT_SHORT_PROMPT = (
    'Return only one JSON object: {"foods":[{"name":"food name","visible_ingredients":[],'
    '"pieces_visible":null,"status":"observed"}],"unknown_food":false}. '
    'If there is no edible food or only an empty plate, return {"foods":[],"unknown_food":true}.'
)

TWO_PASS_CAPTION_PROMPT = (
    "Look at the picture. Name the visible food dishes in one short sentence. "
    "If it shows only a plate, write empty plate."
)

REGIONAL_SOUTH_INDIAN_PROMPT = (
    "Identify every visible food item in this photo, including specific Indian and South Indian "
    "dishes when clearly recognizable (for example: idli, rava idli, plain dosa, masala dosa, "
    "uttapam, medu vada, masala vada, poori, chapati, ven pongal, upma, sambar, rasam, "
    "coconut chutney, tomato chutney, carrot poriyal, beans poriyal, cabbage poriyal, "
    "beetroot poriyal, potato poriyal, biryani, white rice). "
    "Count whole countable pieces (idli, vada, poori, dosa) when clearly visible. "
    "List only directly visible ingredients (never hidden oil, ghee, salt, or sugar). "
    "Return ONLY one JSON object: "
    '{"foods":[{"name":"dish name","visible_ingredients":["..."],"pieces_visible":null,"status":"observed"}],'
    '"unknown_food":false}. '
    'If the image shows an empty plate or no edible food, return {"foods":[],"unknown_food":true}.'
)

CATEGORY_ALIASES = {
    "medu_vada": ["medu vada", "uzhunnu vada", "vada", "vadai"],
    "masala_dosa": ["masala dosa", "dosa"],
    "dosa": ["dosa", "masala dosa", "plain dosa", "rava dosa"],
    "idli": ["idli", "idly", "rava idli"],
    "samosa": ["samosa"],
    "carrot_poriyal": ["carrot poriyal", "poriyal", "carrot"],
    "beans_poriyal": ["beans poriyal", "poriyal", "beans"],
    "sambar": ["sambar", "sambhar"],
    "rasam": ["rasam"],
    "poori": ["poori", "puri"],
    "chapati": ["chapati", "roti", "flatbread"],
    "coconut_chutney": ["coconut chutney", "chutney"],
    "biryani": ["biryani", "rice"],
    "pizza": ["pizza"],
    "fruit_salad": ["watermelon", "apple", "banana", "fruit"],
    "sandwich": ["sandwich", "bread"],
    "thali": ["rice", "curry", "poori", "flatbread", "sambar"],
}


def load_eval_items() -> list[dict]:
    items: list[dict] = []

    # 1. Existing vlm_benchmark_manifest (7 usable images)
    vlm_m = ROOT / "datasets/manifests/vlm_benchmark_manifest.json"
    if vlm_m.exists():
        data = json.loads(vlm_m.read_text(encoding="utf-8"))
        for row in data.get("images", []):
            if row.get("use_for_vlm_inference") is False:
                continue
            kind = row.get("kind", "food")
            title_l = row.get("file_title", "").lower()
            if kind == "non_food":
                cat = "empty_plate"
            elif "thali" in title_l or "rice and curry" in title_l:
                cat = "thali"
            elif "biryani" in title_l:
                cat = "biryani"
            elif "fruit" in title_l:
                cat = "fruit_salad"
            elif "pizza" in title_l:
                cat = "pizza"
            elif "sandwich" in title_l:
                cat = "sandwich"
            else:
                cat = "food"
            items.append({
                "id": row["id"],
                "image_path": row["image_path"],
                "kind": kind,
                "target_category": cat,
                "source": "vlm_benchmark_manifest",
            })

    # 2. Newly acquired South Indian eval images
    si_m = ROOT / "datasets/manifests/vlm_south_indian_eval_manifest.json"
    if si_m.exists():
        data = json.loads(si_m.read_text(encoding="utf-8"))
        for row in data.get("images", []):
            items.append({
                "id": row["id"],
                "image_path": row["image_path"],
                "kind": row["kind"],
                "target_category": row["target_category"],
                "source": "vlm_south_indian_eval_manifest",
            })

    # 3. Also include any already-downloaded files in vlm_south_indian_eval_20261217 not yet in manifest
    known_paths = {x["image_path"] for x in items}
    raw_si = ROOT / "datasets/raw/vlm_south_indian_eval_20261217"
    if raw_si.exists():
        fallback_cats = {"39783609": "medu_vada", "40988782": "medu_vada", "62206858": "masala_dosa"}
        for img_file in sorted(raw_si.rglob("original.*")):
            rel = str(img_file.relative_to(ROOT)).replace("\\", "/")
            if rel not in known_paths:
                pid = img_file.parent.name
                items.append({
                    "id": f"commons-si-{pid}",
                    "image_path": rel,
                    "kind": "food",
                    "target_category": fallback_cats.get(pid, "unknown_south_indian"),
                    "source": "vlm_south_indian_eval_dir",
                })

    # 4. Stratified 2-per-class sample from commons_food_research (idli, dosa, samosa)
    cfr = ROOT / "datasets/manifests/commons_food_research.csv"
    if cfr.exists():
        counts = {"idli": 0, "dosa": 0, "samosa": 0}
        with cfr.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                lbl = row.get("label", "")
                if lbl in counts and counts[lbl] < 2:
                    p = ROOT / row["image_path"]
                    if p.exists():
                        items.append({
                            "id": f"commons-cfr-{row['commons_page_id']}",
                            "image_path": row["image_path"],
                            "kind": "food",
                            "target_category": lbl,
                            "source": "commons_food_research_sample",
                        })
                        counts[lbl] += 1

    return items


def score_prediction(item: dict, structured_output: dict | None) -> dict:
    if structured_output is None:
        return {
            "schema_valid": False,
            "category_matched": False,
            "non_food_rejected": False,
            "missed_food": item["kind"] == "food",
            "hallucinated_on_empty": False,
            "predicted_names": [],
        }
    foods = structured_output.get("foods", [])
    names = [f.get("name", "").lower() for f in foods]
    unknown_flag = bool(structured_output.get("unknown_food", False))

    if item["kind"] == "non_food":
        rejected = unknown_flag or len(foods) == 0
        return {
            "schema_valid": True,
            "category_matched": rejected,
            "non_food_rejected": rejected,
            "missed_food": False,
            "hallucinated_on_empty": not rejected,
            "predicted_names": names,
        }

    if len(foods) == 0 or unknown_flag:
        return {
            "schema_valid": True,
            "category_matched": False,
            "non_food_rejected": False,
            "missed_food": True,
            "hallucinated_on_empty": False,
            "predicted_names": names,
        }

    cat = item["target_category"]
    aliases = CATEGORY_ALIASES.get(cat, [cat.replace("_", " ")])
    matched = any(any(alias in pred for alias in aliases) for pred in names)
    return {
        "schema_valid": True,
        "category_matched": matched,
        "non_food_rejected": False,
        "missed_food": False,
        "hallucinated_on_empty": False,
        "predicted_names": names,
    }


def summarize_strategy(results: list[dict]) -> dict:
    n = len(results)
    food_items = [r for r in results if r["kind"] == "food"]
    non_food_items = [r for r in results if r["kind"] == "non_food"]
    latencies = [r["latency_seconds"] for r in results]
    vrams = [r["peak_vram_mib"] for r in results if r.get("peak_vram_mib") is not None]

    valid_n = sum(r["score"]["schema_valid"] for r in results)
    food_matched = sum(r["score"]["category_matched"] for r in food_items)
    food_missed = sum(r["score"]["missed_food"] for r in food_items)
    nf_rejected = sum(r["score"]["non_food_rejected"] for r in non_food_items)

    return {
        "total_images": n,
        "food_images": len(food_items),
        "non_food_images": len(non_food_items),
        "schema_valid_count": valid_n,
        "schema_valid_rate": round(valid_n / n, 4) if n else 0.0,
        "food_category_match_count": food_matched,
        "food_category_recall": round(food_matched / len(food_items), 4) if food_items else 0.0,
        "missed_food_count": food_missed,
        "missed_food_rate": round(food_missed / len(food_items), 4) if food_items else 0.0,
        "non_food_rejection_count": nf_rejected,
        "non_food_rejection_rate": round(nf_rejected / len(non_food_items), 4) if non_food_items else None,
        "latency_mean_s": round(statistics.mean(latencies), 3) if latencies else 0.0,
        "latency_median_s": round(statistics.median(latencies), 3) if latencies else 0.0,
        "peak_vram_max_mib": round(max(vrams), 2) if vrams else None,
    }


def main() -> int:
    items = load_eval_items()
    if not items:
        print("No evaluation items found.")
        return 1
    print(f"Loaded {len(items)} evaluation images.", flush=True)

    model = QwenVLMResearch(device="cuda")
    strategies = {
        "direct_short_json": [],
        "two_pass_caption_json": [],
        "regional_south_indian_json": [],
    }

    for idx, item in enumerate(items, 1):
        img_path = ROOT / item["image_path"]
        print(f"[{idx}/{len(items)}] {item['id']} ({item['target_category']})", flush=True)
        with Image.open(img_path) as raw_im:
            pil_img = ImageOps.exif_transpose(raw_im).convert("RGB")
        if max(pil_img.size) > 2048:
            pil_img.thumbnail((2048, 2048), Image.Resampling.LANCZOS)

        # 1. Direct short JSON
        r1 = model.generate(pil_img, DIRECT_SHORT_PROMPT, max_new_tokens=128)
        s1 = score_prediction(item, r1.get("structured_output"))
        strategies["direct_short_json"].append({
            **item,
            "raw_text": r1["raw_text"],
            "structured_output": r1.get("structured_output"),
            "latency_seconds": r1["latency_seconds"],
            "peak_vram_mib": r1.get("peak_gpu_allocated_mib"),
            "score": s1,
        })

        # 2. Two-pass caption -> JSON
        cap = model.generate(pil_img, TWO_PASS_CAPTION_PROMPT, max_new_tokens=72)
        st = model.structure_caption(cap["raw_text"], max_new_tokens=112) if cap["raw_text"].strip() else {
            "structured_valid": False, "structured_output": None, "latency_seconds": 0.0, "raw_text": ""
        }
        s2 = score_prediction(item, st.get("structured_output"))
        strategies["two_pass_caption_json"].append({
            **item,
            "caption_raw": cap["raw_text"],
            "raw_text": st["raw_text"],
            "structured_output": st.get("structured_output"),
            "latency_seconds": round(cap["latency_seconds"] + st["latency_seconds"], 3),
            "peak_vram_mib": cap.get("peak_gpu_allocated_mib"),
            "score": s2,
        })

        # 3. Regional South Indian prompt
        r3 = model.generate(pil_img, REGIONAL_SOUTH_INDIAN_PROMPT, max_new_tokens=160)
        s3 = score_prediction(item, r3.get("structured_output"))
        strategies["regional_south_indian_json"].append({
            **item,
            "raw_text": r3["raw_text"],
            "structured_output": r3.get("structured_output"),
            "latency_seconds": r3["latency_seconds"],
            "peak_vram_mib": r3.get("peak_gpu_allocated_mib"),
            "score": s3,
        })

    summary = {k: summarize_strategy(v) for k, v in strategies.items()}
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model.manifest["model_id"],
        "revision": model.manifest["revision"],
        "device": model.device,
        "dataset_size": len(items),
        "caveat": "Commons category/title-based evaluation; not independent weighed human ground truth.",
        "summary": summary,
        "results": strategies,
    }
    out_json = ROOT / "reports/vlm_representative_benchmark.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("SUMMARY:", json.dumps(summary, indent=2))
    print(f"SAVED {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
