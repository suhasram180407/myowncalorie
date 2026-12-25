"""Build multimodal instruction fine-tuning JSONL datasets for Qwen3-VL-2B.

Enforces strict exclusion of independent_eval / benchmark images, creator/group
split isolation, and zero leakage of hidden cooking additions (oil, salt, sugar).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import random
from typing import Any

from ml.vlm.contracts import VisualFood, VisualObservation

INSTRUCTION_TEMPLATES = (
    "Identify every food item visible in this photograph and return structured JSON.",
    "Distinguish the specific Indian or South Indian dish variety visible in this photo and return JSON.",
    "Identify the visible primary ingredients and food items, counting whole pieces if clearly visible.",
    "Return structured food recognition results. If the plate is empty or has no edible food, set unknown_food to true.",
)

HIDDEN_ADDITIONS = {"oil", "ghee", "salt", "sugar", "cooking oil", "olive oil"}


def build_assistant_json(
    foods: list[dict[str, Any]],
    *,
    unknown_food: bool = False,
) -> str:
    """Validate and serialize a target VisualObservation JSON string."""
    validated_foods: list[VisualFood] = []
    for item in foods:
        vis = [
            ing.strip()
            for ing in item.get("visible_ingredients", [])
            if ing and ing.strip() and ing.strip().casefold() not in HIDDEN_ADDITIONS
        ]
        validated_foods.append(
            VisualFood(
                name=item["name"],
                category=item.get("category"),
                visible_ingredients=vis,
                pieces_visible=item.get("pieces_visible"),
                status=item.get("status", "observed"),
            )
        )
    obs = VisualObservation(foods=validated_foods, unknown_food=unknown_food)
    return json.dumps(obs.model_dump(exclude_none=True), ensure_ascii=False)


def build_finetune_datasets(
    repo_root: Path,
    *,
    out_dir: Path | None = None,
    seed: int = 20261217,
    val_fraction: float = 0.15,
) -> dict[str, Any]:
    """Assemble train.jsonl and val.jsonl from reviewed non-eval sources."""
    target_dir = out_dir or (repo_root / "datasets/processed/vlm_finetune")
    target_dir.mkdir(parents=True, exist_ok=True)

    # Collect excluded page IDs & SHA-256 hashes from held-out eval manifests
    excluded_page_ids: set[str] = set()
    excluded_hashes: set[str] = set()
    for eval_manifest in (
        repo_root / "datasets/manifests/vlm_benchmark_manifest.json",
        repo_root / "datasets/manifests/vlm_south_indian_eval_manifest.json",
    ):
        if eval_manifest.exists():
            data = json.loads(eval_manifest.read_text(encoding="utf-8"))
            for row in data.get("images", []):
                if row.get("commons_page_id"):
                    excluded_page_ids.add(str(row["commons_page_id"]))
                if row.get("sha256"):
                    excluded_hashes.add(row["sha256"])

    real_meals_manifest = repo_root / "datasets/manifests/real_meals_manifest.json"
    real_train_rows: list[dict[str, Any]] = []
    if real_meals_manifest.exists():
        rm = json.loads(real_meals_manifest.read_text(encoding="utf-8"))
        for meal in rm.get("meals", []):
            if meal.get("split_designation") == "independent_eval":
                if meal.get("sha256"):
                    excluded_hashes.add(meal["sha256"])
            elif meal.get("consent_for_training") and meal.get("split_designation") in {"train", "val"}:
                real_train_rows.append(meal)

    examples: list[dict[str, Any]] = []
    rng = random.Random(seed)

    # Map food_id -> human-readable name from taxonomy
    id_to_name = {"food_005": "idli", "food_006": "dosa", "food_015": "samosa"}

    # 1. Reviewed Commons 3-class crops (commons_3class_provisional_v3.csv)
    c3_csv = repo_root / "datasets/splits/commons_3class_provisional_v3.csv"
    if c3_csv.exists():
        with c3_csv.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                pid = str(row.get("original_page_id") or row.get("commons_page_id") or "")
                if pid in excluded_page_ids:
                    continue
                img_rel = row.get("image_path", "")
                if not img_rel:
                    continue
                if (repo_root / img_rel).exists():
                    resolved_rel = img_rel
                elif (repo_root / "datasets/interim" / img_rel).exists():
                    resolved_rel = f"datasets/interim/{img_rel}"
                else:
                    continue
                raw_label = row.get("class_name", "").strip().lower()
                label = id_to_name.get(raw_label, raw_label.replace("_", " "))
                if not label:
                    continue
                instr = INSTRUCTION_TEMPLATES[len(examples) % len(INSTRUCTION_TEMPLATES)]
                target = build_assistant_json([{"name": label, "status": "observed"}])
                examples.append({
                    "id": f"cfr_{pid}_{len(examples)}",
                    "image_path": resolved_rel,
                    "group_id": row.get("group_id") or f"commons_page_{pid}",
                    "source": "commons_3class_provisional_v3",
                    "messages": [
                        {"role": "user", "content": [{"type": "image", "image": resolved_rel}, {"type": "text", "text": instr}]},
                        {"role": "assistant", "content": [{"type": "text", "text": target}]},
                    ],
                })

    # 2. Expanded South Indian Commons pool (commons_indian_expanded_manifest.json)
    exp_manifest = repo_root / "datasets/manifests/commons_indian_expanded_manifest.json"
    if exp_manifest.exists():
        exp_data = json.loads(exp_manifest.read_text(encoding="utf-8"))
        for row in exp_data.get("images", []):
            pid = str(row.get("commons_page_id", ""))
            if pid in excluded_page_ids or row.get("sha256") in excluded_hashes:
                continue
            img_rel = row.get("image_path", "")
            if not img_rel or not (repo_root / img_rel).exists():
                continue
            cat = row.get("target_category", "").replace("_", " ").strip()
            if not cat:
                continue
            instr = INSTRUCTION_TEMPLATES[len(examples) % len(INSTRUCTION_TEMPLATES)]
            vis_ings = []
            if "carrot poriyal" in cat:
                vis_ings = ["carrot"]
            elif "beans poriyal" in cat:
                vis_ings = ["green beans"]
            elif "cabbage poriyal" in cat:
                vis_ings = ["cabbage"]
            elif "beetroot poriyal" in cat:
                vis_ings = ["beetroot"]
            target = build_assistant_json([{"name": cat, "visible_ingredients": vis_ings, "status": "observed"}])
            examples.append({
                "id": f"exp_{pid}_{len(examples)}",
                "image_path": img_rel,
                "group_id": row.get("creator_group_id") or f"commons_page_{pid}",
                "source": "commons_indian_expanded",
                "messages": [
                    {"role": "user", "content": [{"type": "image", "image": img_rel}, {"type": "text", "text": instr}]},
                    {"role": "assistant", "content": [{"type": "text", "text": target}]},
                ],
            })

    # 3. Reviewed ShareAlike Commons pool (commons_sharealike_plan_reviewed.json)
    sa_manifest = repo_root / "datasets/manifests/commons_sharealike_plan_reviewed.json"
    sa_raw_dir = repo_root / "datasets/raw/commons_sharealike_research"
    if sa_manifest.exists() and sa_raw_dir.exists():
        sa_data = json.loads(sa_manifest.read_text(encoding="utf-8"))
        for row in sa_data.get("images", []):
            pid = str(row.get("commons_page_id", ""))
            if pid in excluded_page_ids:
                continue
            cat = str(row.get("class_candidate", "")).replace("_", " ").strip()
            if not cat:
                continue
            pid_dir = sa_raw_dir / cat / pid
            matches = [m for m in (pid_dir.glob("*") if pid_dir.is_dir() else []) if m.is_file() and m.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
            if not matches:
                continue
            img_rel = str(matches[0].relative_to(repo_root)).replace("\\", "/")
            instr = INSTRUCTION_TEMPLATES[len(examples) % len(INSTRUCTION_TEMPLATES)]
            target = build_assistant_json([{"name": cat, "status": "observed"}])
            examples.append({
                "id": f"sa_{pid}_{len(examples)}",
                "image_path": img_rel,
                "group_id": f"sa_creator_{row.get('creator', pid)[:24]}",
                "source": "commons_sharealike_reviewed",
                "messages": [
                    {"role": "user", "content": [{"type": "image", "image": img_rel}, {"type": "text", "text": instr}]},
                    {"role": "assistant", "content": [{"type": "text", "text": target}]},
                ],
            })

    # 4. User-contributed train/val meals from real_meals_manifest.json
    for meal in real_train_rows:
        if meal.get("sha256") in excluded_hashes:
            continue
        img_rel = meal["image_path"]
        if not (repo_root / img_rel).exists():
            continue
        foods_payload = []
        is_empty = True
        for item in meal.get("items", []):
            fname = item["food_name"]
            if fname in {"empty_plate", "non_food"}:
                continue
            is_empty = False
            foods_payload.append({
                "name": fname.replace("_", " "),
                "visible_ingredients": item.get("visible_ingredients", []),
                "pieces_visible": item.get("piece_count"),
                "status": "observed",
            })
        instr = INSTRUCTION_TEMPLATES[len(examples) % len(INSTRUCTION_TEMPLATES)]
        target = build_assistant_json(foods_payload, unknown_food=is_empty)
        examples.append({
            "id": f"real_{meal['meal_id']}",
            "image_path": img_rel,
            "group_id": meal["group_id"],
            "source": "real_meals_manifest",
            "explicit_split": meal["split_designation"],
            "messages": [
                {"role": "user", "content": [{"type": "image", "image": img_rel}, {"type": "text", "text": instr}]},
                {"role": "assistant", "content": [{"type": "text", "text": target}]},
            ],
        })

    # Group-safe train/val split
    groups: dict[str, list[dict[str, Any]]] = {}
    for ex in examples:
        groups.setdefault(ex["group_id"], []).append(ex)

    train_rows, val_rows = [], []
    group_keys = sorted(groups.keys())
    rng.shuffle(group_keys)
    val_target = max(1, int(round(len(examples) * val_fraction))) if len(examples) >= 4 else 0

    for gk in group_keys:
        grp_items = groups[gk]
        explicit = {x.get("explicit_split") for x in grp_items if x.get("explicit_split")}
        if "val" in explicit:
            val_rows.extend(grp_items)
        elif "train" in explicit:
            train_rows.extend(grp_items)
        elif len(val_rows) < val_target and len(train_rows) >= len(grp_items):
            val_rows.extend(grp_items)
        else:
            train_rows.extend(grp_items)

    train_file = target_dir / "train.jsonl"
    val_file = target_dir / "val.jsonl"
    train_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + ("\n" if train_rows else ""),
        encoding="utf-8",
    )
    val_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + ("\n" if val_rows else ""),
        encoding="utf-8",
    )

    return {
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "total_examples": len(examples),
        "excluded_eval_page_ids": len(excluded_page_ids),
        "train_path": str(train_file),
        "val_path": str(val_file),
    }
