"""Download MIT-licensed South Indian YOLO object-detection dataset from Hugging Face."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from huggingface_hub import snapshot_download

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    out_dir = ROOT / "datasets/raw/indian_food_yolo_si_mit"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Downloading siddharthhf1709/indian_food_dataset (excluding .npy) ...", flush=True)
    snapshot_download(
        repo_id="siddharthhf1709/indian_food_dataset",
        repo_type="dataset",
        local_dir=str(out_dir),
        ignore_patterns=["*.npy", ".DS_Store"],
    )
    imgs = [p for p in out_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    lbls = [p for p in (out_dir / "labels").rglob("*.txt")] if (out_dir / "labels").exists() else []
    (out_dir / "download_manifest.json").write_text(
        json.dumps(
            {
                "dataset_ref": "siddharthhf1709/indian_food_dataset",
                "license": "MIT (HF dataset card; verify upstream provenance before commercial release)",
                "image_count": len(imgs),
                "label_txt_count": len(lbls),
                "downloaded_utc": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"DONE indian_food_yolo_si_mit: images={len(imgs)}, labels={len(lbls)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
