"""Incremental real-meal annotation validator and manifest importer."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
import yaml

from data_pipeline.deduplication.duplicates import hamming
from data_pipeline.validation.images import inspect_image

HIDDEN_ADDITIONS = {"oil", "ghee", "salt", "sugar", "cooking oil", "olive oil"}
SPECIAL_NON_TAXONOMY = {"empty_plate", "non_food", "unknown_food"}


class MealItemAnnotation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    food_name: str = Field(min_length=2, max_length=100)
    visible_ingredients: list[str] = Field(default_factory=list, max_length=20)
    known_recipe_ingredients: list[str] = Field(default_factory=list, max_length=30)
    piece_count: int | None = Field(default=None, ge=0, le=100)
    measured_weight_g: float | None = Field(default=None, gt=0, le=5000)

    @field_validator("food_name")
    @classmethod
    def normalize_food_name(cls, value: str) -> str:
        return value.strip().lower().replace(" ", "_")

    @field_validator("visible_ingredients", "known_recipe_ingredients")
    @classmethod
    def clean_ingredient_list(cls, values: list[str]) -> list[str]:
        cleaned = [v.strip() for v in values if v and v.strip()]
        if any(len(v) > 80 for v in cleaned):
            raise ValueError("Ingredient name exceeds 80 characters")
        return cleaned

    @model_validator(mode="after")
    def validate_visible_vs_hidden(self) -> "MealItemAnnotation":
        for ing in self.visible_ingredients:
            if ing.casefold() in HIDDEN_ADDITIONS:
                raise ValueError(
                    f"Hidden cooking addition '{ing}' cannot be listed as visible_ingredients; "
                    "use known_recipe_ingredients instead"
                )
        return self


class RealMealAnnotation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    meal_id: str = Field(min_length=2, max_length=100)
    image_path: str = Field(min_length=3, max_length=500)
    split_designation: Literal["train", "val", "independent_eval"] = "independent_eval"
    group_id: str = Field(min_length=2, max_length=120)
    preparation_type: Literal["homemade", "restaurant", "packaged", "unknown"] = "unknown"
    camera_angle: Literal["top_down", "oblique_45", "side", "other"] = "oblique_45"
    lighting: Literal["daylight", "indoor_warm", "indoor_bright", "low_light", "mixed"] = "mixed"
    plate_diameter_cm: float | None = Field(default=None, gt=5.0, le=60.0)
    license_or_source: str = Field(min_length=2, max_length=200)
    consent_for_evaluation: bool = False
    consent_for_training: bool = False
    notes: str | None = Field(default=None, max_length=500)
    items: list[MealItemAnnotation] = Field(min_length=1, max_length=25)

    @model_validator(mode="after")
    def validate_consent(self) -> "RealMealAnnotation":
        if self.split_designation == "independent_eval" and not self.consent_for_evaluation:
            raise ValueError("consent_for_evaluation must be true for independent_eval records")
        if self.split_designation in {"train", "val"} and not self.consent_for_training:
            raise ValueError("consent_for_training must be true for train/val records")
        return self


def load_taxonomy_lookup(taxonomy_path: Path) -> dict[str, str]:
    if not taxonomy_path.exists():
        return {}
    payload = yaml.safe_load(taxonomy_path.read_text(encoding="utf-8")) or {}
    lookup: dict[str, str] = {}
    for entry in payload.get("classes", []):
        name = str(entry.get("name", "")).strip().lower()
        food_id = str(entry.get("id", "")).strip()
        if name and food_id:
            lookup[name] = food_id
    return lookup


def _parse_pipe_list(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return []
    return [part.strip() for part in raw.split("|") if part.strip()]


def _parse_bool(raw: str | bool) -> bool:
    if isinstance(raw, bool):
        return raw
    norm = raw.strip().lower()
    if norm in {"true", "1", "yes"}:
        return True
    if norm in {"false", "0", "no", ""}:
        return False
    raise ValueError(f"Invalid boolean value: {raw!r}")


def load_annotations_file(path: Path) -> list[RealMealAnnotation]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        meals_raw = payload.get("meals", payload) if isinstance(payload, dict) else payload
        if not isinstance(meals_raw, list):
            raise ValueError("JSON annotation file must contain a list or {'meals': [...]}")
        return [RealMealAnnotation.model_validate(item) for item in meals_raw]

    if suffix == ".csv":
        grouped: dict[str, dict] = {}
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                meal_id = (row.get("meal_id") or "").strip()
                if not meal_id:
                    raise ValueError("CSV row missing meal_id")
                item = MealItemAnnotation(
                    food_name=row.get("food_name") or "",
                    visible_ingredients=_parse_pipe_list(row.get("visible_ingredients")),
                    known_recipe_ingredients=_parse_pipe_list(row.get("known_recipe_ingredients")),
                    piece_count=int(row["piece_count"]) if (row.get("piece_count") or "").strip() else None,
                    measured_weight_g=float(row["measured_weight_g"]) if (row.get("measured_weight_g") or "").strip() else None,
                )
                if meal_id not in grouped:
                    grouped[meal_id] = {
                        "meal_id": meal_id,
                        "image_path": (row.get("image_path") or "").strip(),
                        "split_designation": (row.get("split_designation") or "independent_eval").strip(),
                        "group_id": (row.get("group_id") or "").strip(),
                        "preparation_type": (row.get("preparation_type") or "unknown").strip(),
                        "camera_angle": (row.get("camera_angle") or "oblique_45").strip(),
                        "lighting": (row.get("lighting") or "mixed").strip(),
                        "plate_diameter_cm": float(row["plate_diameter_cm"]) if (row.get("plate_diameter_cm") or "").strip() else None,
                        "license_or_source": (row.get("license_or_source") or "").strip(),
                        "consent_for_evaluation": _parse_bool(row.get("consent_for_evaluation") or "false"),
                        "consent_for_training": _parse_bool(row.get("consent_for_training") or "false"),
                        "notes": (row.get("notes") or "").strip() or None,
                        "items": [item],
                    }
                else:
                    grouped[meal_id]["items"].append(item)
        return [RealMealAnnotation.model_validate(data) for data in grouped.values()]

    raise ValueError(f"Unsupported annotation format: {suffix} (expected .json or .csv)")


def import_real_meals(
    input_path: Path,
    *,
    repo_root: Path,
    manifest_path: Path | None = None,
    taxonomy_path: Path | None = None,
    dry_run: bool = False,
) -> dict:
    """Validate and incrementally import real-meal annotations into manifest."""
    manifest_file = manifest_path or (repo_root / "datasets/manifests/real_meals_manifest.json")
    taxonomy_file = taxonomy_path or (repo_root / "configs/food_taxonomy.yaml")
    taxonomy = load_taxonomy_lookup(taxonomy_file)

    if manifest_file.exists():
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    else:
        manifest = {
            "schema_version": 1,
            "purpose": "Incrementally imported user-provided real-world meals with split isolation",
            "updated_utc": None,
            "meals": [],
        }

    existing_meals = manifest.get("meals", [])
    existing_ids = {m["meal_id"] for m in existing_meals}
    existing_hashes = {m["sha256"]: m for m in existing_meals if m.get("sha256")}
    group_splits = {m["group_id"]: m["split_designation"] for m in existing_meals}

    annotations = load_annotations_file(input_path)
    added: list[dict] = []
    skipped_duplicates: list[dict] = []
    errors: list[dict] = []
    warnings: list[str] = []

    for ann in annotations:
        if ann.meal_id in existing_ids:
            skipped_duplicates.append({"meal_id": ann.meal_id, "reason": "meal_id already exists"})
            continue

        img_candidate = Path(ann.image_path)
        resolved_img = img_candidate if img_candidate.is_absolute() else (repo_root / img_candidate)
        img_res = inspect_image(resolved_img)
        if not img_res.valid or not img_res.sha256 or not img_res.dhash:
            errors.append({"meal_id": ann.meal_id, "error": img_res.error or "Invalid image"})
            continue

        if img_res.sha256 in existing_hashes:
            skipped_duplicates.append({
                "meal_id": ann.meal_id,
                "reason": f"exact sha256 duplicate of {existing_hashes[img_res.sha256]['meal_id']}",
            })
            continue

        if ann.group_id in group_splits and group_splits[ann.group_id] != ann.split_designation:
            errors.append({
                "meal_id": ann.meal_id,
                "error": (
                    f"Split leakage: group_id '{ann.group_id}' is already assigned to "
                    f"'{group_splits[ann.group_id]}', cannot import into '{ann.split_designation}'"
                ),
            })
            continue

        near_dups: list[str] = []
        leakage_error = None
        for other in existing_meals + added:
            if other.get("dhash") and hamming(img_res.dhash, other["dhash"]) <= 4:
                near_dups.append(other["meal_id"])
                if other["split_designation"] != ann.split_designation:
                    leakage_error = (
                        f"Near-duplicate image (dHash<=4) of '{other['meal_id']}' "
                        f"in split '{other['split_designation']}' cannot enter '{ann.split_designation}'"
                    )
                    break
        if leakage_error:
            errors.append({"meal_id": ann.meal_id, "error": leakage_error})
            continue

        if near_dups:
            warnings.append(f"{ann.meal_id}: near-duplicate dHash<=4 with {near_dups}")
        if img_res.blurry:
            warnings.append(f"{ann.meal_id}: image flagged blurry (blur_score={img_res.blur_score})")

        mapped_items = []
        for item in ann.items:
            food_id = taxonomy.get(item.food_name)
            if food_id is None and item.food_name not in SPECIAL_NON_TAXONOMY:
                warnings.append(f"{ann.meal_id}: '{item.food_name}' not in food_taxonomy.yaml")
            item_dict = item.model_dump()
            item_dict["food_id"] = food_id
            mapped_items.append(item_dict)

        record = {
            "meal_id": ann.meal_id,
            "image_path": ann.image_path,
            "split_designation": ann.split_designation,
            "group_id": ann.group_id,
            "preparation_type": ann.preparation_type,
            "camera_angle": ann.camera_angle,
            "lighting": ann.lighting,
            "plate_diameter_cm": ann.plate_diameter_cm,
            "license_or_source": ann.license_or_source,
            "consent_for_evaluation": ann.consent_for_evaluation,
            "consent_for_training": ann.consent_for_training,
            "notes": ann.notes,
            "sha256": img_res.sha256,
            "dhash": img_res.dhash,
            "width": img_res.width,
            "height": img_res.height,
            "blur_score": img_res.blur_score,
            "blurry": img_res.blurry,
            "near_duplicate_ids": near_dups,
            "items": mapped_items,
            "imported_utc": datetime.now(timezone.utc).isoformat(),
        }
        added.append(record)
        existing_ids.add(ann.meal_id)
        existing_hashes[img_res.sha256] = record
        group_splits[ann.group_id] = ann.split_designation

    if not dry_run and added:
        manifest["meals"] = existing_meals + added
        manifest["updated_utc"] = datetime.now(timezone.utc).isoformat()
        manifest_file.parent.mkdir(parents=True, exist_ok=True)
        manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return {
        "dry_run": dry_run,
        "manifest_path": str(manifest_file),
        "total_input": len(annotations),
        "added_count": len(added),
        "skipped_duplicates_count": len(skipped_duplicates),
        "error_count": len(errors),
        "warning_count": len(warnings),
        "added_ids": [m["meal_id"] for m in added],
        "skipped_duplicates": skipped_duplicates,
        "errors": errors,
        "warnings": warnings,
    }
