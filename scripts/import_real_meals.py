"""CLI for validating and incrementally importing real-meal photos and annotations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data_pipeline.annotation.real_meal_importer import import_real_meals


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and import real-meal dataset records.")
    parser.add_argument("--input", required=True, help="Path to .json or .csv annotation file")
    parser.add_argument("--manifest", default=None, help="Optional custom output manifest path")
    parser.add_argument("--dry-run", action="store_true", help="Validate without modifying manifest")
    args = parser.parse_args()

    result = import_real_meals(
        Path(args.input),
        repo_root=ROOT,
        manifest_path=Path(args.manifest) if args.manifest else None,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))
    return 1 if result["error_count"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
