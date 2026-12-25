"""Download Food-5K (CC0, food vs non-food), Indian Sweets & Savouries (MIT), and inspect candidate datasets."""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import urllib.parse
import urllib.request
import zipfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent


def kaggle_auth() -> str:
    cred = json.loads((Path.home() / ".kaggle/kaggle.json").read_text(encoding="utf-8"))
    return "Basic " + base64.b64encode(f"{cred['username']}:{cred['key']}".encode()).decode()


def download_kaggle_zip(ref: str, dest_dir: Path, zip_name: str, license_note: str) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / zip_name
    if not zip_path.exists() or zip_path.stat().st_size < 10_000:
        owner, slug = ref.split("/", 1)
        url = f"https://www.kaggle.com/api/v1/datasets/download/{owner}/{slug}"
        req = urllib.request.Request(url, headers={"Authorization": kaggle_auth(), "User-Agent": "MyOwnCal/0.4"})
        print(f"Downloading {ref} -> {zip_path} ...", flush=True)
        total = 0
        tmp = zip_path.with_suffix(".part")
        with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                total += len(chunk)
                if total % (50 * 1024 * 1024) < 1024 * 1024:
                    print(f"  {ref}: {round(total / (1024*1024), 1)} MB", flush=True)
        tmp.replace(zip_path)
        print(f"Downloaded {ref}: {round(zip_path.stat().st_size / (1024*1024), 2)} MB", flush=True)
    else:
        print(f"Cached {zip_path}: {round(zip_path.stat().st_size / (1024*1024), 2)} MB", flush=True)

    ext_dir = dest_dir / "extracted"
    if not ext_dir.exists() or not any(ext_dir.iterdir()):
        ext_dir.mkdir(parents=True, exist_ok=True)
        ext_resolved = ext_dir.resolve()
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                target = (ext_dir / member.filename).resolve()
                if not str(target).startswith(str(ext_resolved)):
                    raise ValueError(f"Unsafe zip path blocked: {member.filename}")
                zf.extract(member, ext_dir)
        print(f"Extracted {ref} -> {ext_dir}", flush=True)

    manifest_path = dest_dir / "download_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "dataset_ref": ref,
                "license": license_note,
                "zip_path": str(zip_path.relative_to(ROOT)).replace("\\", "/"),
                "zip_bytes": zip_path.stat().st_size,
                "downloaded_utc": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    return ext_dir


def main() -> int:
    download_kaggle_zip(
        "trolukovich/food5k-image-dataset",
        ROOT / "datasets/raw/food5k",
        "food5k.zip",
        "CC0: Public Domain (Kaggle card)",
    )
    download_kaggle_zip(
        "chidvilaskumkapalla/indian-sweets-and-savouries-classification",
        ROOT / "datasets/raw/indian_sweets_savouries_mit",
        "indian_sweets_savouries.zip",
        "MIT (Kaggle card)",
    )
    download_kaggle_zip(
        "thepbordin/indoor-object-detection",
        ROOT / "datasets/raw/indoor_objects_negatives",
        "indoor_objects.zip",
        "LGPL-3.0 (Kaggle card) — non-food household/indoor objects",
    )
    print("EXPANSION_DOWNLOADS_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
