"""Download South Indian and priority Indian classes from SohlHealth/enhanced-indian-food-classification.

Uses Hugging Face datasets-server /filter API (with explicit license caveat:
uploader-marked CC BY 4.0; original photographer provenance pending review).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import urllib.parse
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "datasets/raw/sohl_enhanced_south_indian"
MANIFEST = ROOT / "datasets/manifests/sohl_south_indian_manifest.json"
UA = "MyOwnCalorie-DatasetAcquisition/0.3"

TARGET_CLASSES = [
    "idli",
    "masala_dosa",
    "coconut_chutney",
    "white_rice",
    "fish_curry",
    "chicken_curry",
]


def fetch_json(url: str) -> dict:
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=45) as r:
                return json.load(r)
        except Exception:
            if attempt == 2:
                raise
            import time
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def download_img(split: str, label: str, row_idx: int, src_url: str) -> dict | None:
    dest = OUT_DIR / label / f"{split}_{row_idx:05d}.jpg"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        sha = hashlib.sha256(dest.read_bytes()).hexdigest()
        return {
            "id": f"sohl-enh-{split}-{row_idx}",
            "split": split,
            "label": label,
            "image_path": str(dest.relative_to(ROOT)).replace("\\", "/"),
            "bytes": dest.stat().st_size,
            "sha256": sha,
            "status": "cached",
        }
    req = urllib.request.Request(src_url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = r.read(10_000_000)
    if len(data) < 500:
        return None
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    sha = hashlib.sha256(data).hexdigest()
    return {
        "id": f"sohl-enh-{split}-{row_idx}",
        "split": split,
        "label": label,
        "image_path": str(dest.relative_to(ROOT)).replace("\\", "/"),
        "bytes": len(data),
        "sha256": sha,
        "status": "downloaded",
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    download_jobs: list[tuple[str, str, int, str]] = []

    for split in ("train", "validation", "test"):
        for label in TARGET_CLASSES:
            offset = 0
            while True:
                q = urllib.parse.urlencode({
                    "dataset": "SohlHealth/enhanced-indian-food-classification",
                    "config": "default",
                    "split": split,
                    "where": f"\"label\"='{label}'",
                    "offset": str(offset),
                    "length": "100",
                })
                try:
                    data = fetch_json("https://datasets-server.huggingface.co/filter?" + q)
                except Exception as exc:
                    print(f"SKIP_FILTER {split}/{label}@{offset}: {exc}", flush=True)
                    break
                rows = data.get("rows", [])
                if not rows:
                    break
                for item in rows:
                    row_idx = item["row_idx"]
                    img_info = item["row"]["image"]
                    download_jobs.append((split, label, row_idx, img_info["src"]))
                offset += len(rows)
                if offset >= data.get("num_rows_total", 0):
                    break
            print(f"QUEUED {split}/{label}: total queued={len(download_jobs)}", flush=True)

    print(f"Downloading {len(download_jobs)} images across {len(TARGET_CLASSES)} classes...", flush=True)
    errors = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(download_img, s, l, idx, u) for s, l, idx, u in download_jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                res = fut.result()
                if res:
                    records.append(res)
            except Exception as exc:
                errors += 1
            if i % 300 == 0:
                print(f"PROGRESS {i}/{len(download_jobs)} (ok={len(records)}, err={errors})", flush=True)

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source": "SohlHealth/enhanced-indian-food-classification",
                "claimed_license": "CC BY 4.0 (uploader-declared; original photo provenance unverified)",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "image_count": len(records),
                "images": sorted(records, key=lambda x: x["id"]),
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"DONE: {len(records)} images -> {MANIFEST} (errors={errors})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
