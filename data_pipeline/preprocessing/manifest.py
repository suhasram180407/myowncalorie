"""Build portable, deterministic, image-only manifests from an approved root.

CLI example (from the project directory, not the dataset directory):
  .venv/Scripts/python.exe -I data_pipeline/preprocessing/manifest.py \
    --root datasets/raw/nutrition5k/imagery/realsense_overhead \
    --output data_pipeline/preprocessing/nutrition5k_manifest.json

The parent directory is the default grouping key; supply explicit groups to
build_manifest for multiple views of the same subject outside one directory.
No nutrient values, class labels, or image bytes are copied into the manifest.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Callable

# -I deliberately omits the current directory. Load only trusted project code,
# never imports from the downloaded image directory.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data_pipeline.deduplication.duplicates import duplicate_components, duplicate_pairs
from data_pipeline.splitting.groups import split_records
from data_pipeline.validation.images import inspect_image


def build_manifest(root: str | Path, *, group_for_path: Callable[[Path], str] | None = None,
                   seed: int = 42, max_distance: int = 4,
                   validation_options: dict | None = None) -> dict:
    base = Path(root).resolve(strict=True)
    if not base.is_dir():
        raise ValueError("Image root must be a directory")
    # Do not traverse symlinked subdirectories or read linked files outside root.
    files = sorted((path for path in base.rglob("*") if path.suffix.lower() in {".png", ".jpg", ".jpeg"}),
                   key=lambda path: path.relative_to(base).as_posix())
    if not files:
        raise ValueError("No images found")
    records = []
    for path in files:
        relative = path.relative_to(base).as_posix()
        if path.is_symlink() or any(part.is_symlink() for part in path.parents if part != base and base in part.parents):
            raise ValueError(f"Refusing symlinked image or directory: {relative}")
        if not path.resolve().is_relative_to(base):
            raise ValueError(f"Image outside root: {relative}")
        result = inspect_image(path, **(validation_options or {}))
        group = group_for_path(path) if group_for_path else path.parent.relative_to(base).as_posix()
        if not isinstance(group, str) or not group or group == ".":
            raise ValueError(f"Explicit group required for image in root: {relative}")
        record = {"id": relative, "group_id": group, **{key: value for key, value in result.to_dict().items()
                      if key not in {"path", "valid", "error"} and value is not None},
                  "valid": result.valid}
        if result.error:
            record["error"] = result.error
        records.append(record)
    valid = [item for item in records if item["valid"]]
    assignments = split_records(valid, seed=seed, max_distance=max_distance) if valid else {}
    for record in records:
        record["split"] = assignments.get(record["id"])
    return {"schema_version": 1, "image_root": ".", "seed": seed,
            "dhash_max_distance": max_distance,
            "group_rule": "parent_directory" if group_for_path is None else "caller_supplied",
            "records": records, "duplicate_components": [group for group in duplicate_components(valid, max_distance=max_distance)
                                                     if len(group) > 1],
            "duplicate_pairs": duplicate_pairs(valid, max_distance=max_distance)}


def write_manifest(manifest: dict, output: str | Path) -> None:
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".writing")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-distance", type=int, default=4)
    args = parser.parse_args()
    # The CLI only emits artifacts into the owned preprocessing directory.
    allowed = Path(__file__).resolve().parent
    if not args.output.resolve().is_relative_to(allowed):
        parser.error("--output must be inside data_pipeline/preprocessing")
    manifest = build_manifest(args.root, seed=args.seed, max_distance=args.max_distance)
    write_manifest(manifest, args.output)
    print(json.dumps({"records": len(manifest["records"]),
                      "valid": sum(item["valid"] for item in manifest["records"]),
                      "duplicates": len(manifest["duplicate_pairs"]), "output": str(args.output)}))


if __name__ == "__main__":
    main()
