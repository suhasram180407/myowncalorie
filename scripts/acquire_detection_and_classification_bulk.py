"""Download multi-food detection, segmentation, and Indian classification datasets.

1. SohlHealth/sohl-multidish-yolo-dataset (HF, 377 multi-dish plates + YOLO boxes)
2. fontainenathan/foodseg103 (Kaggle, Apache 2.0, 7,118 images + 104-class pixel masks)
3. iamsouravbanerjee/indian-food-images-dataset (Kaggle, 80 Indian classes ~4,000 images)
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
import sys
import urllib.request
import zipfile

from huggingface_hub import snapshot_download

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
UA = "MyOwnCalorie-DatasetAcquisition/0.3"


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> int:
    dest_dir.mkdir(parents=True, exist_ok=True)
    root_resolved = dest_dir.resolve()
    count = 0
    with zipfile.ZipFile(zip_path) as zf:
        if zf.testzip() is not None:
            raise RuntimeError(f"Corrupt ZIP: {zip_path}")
        for member in zf.infolist():
            if member.is_dir():
                continue
            target = (dest_dir / member.filename).resolve()
            if not target.is_relative_to(root_resolved):
                raise ValueError(f"Unsafe zip path traversal: {member.filename}")
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src, target.open("wb") as dst:
                    while True:
                        buf = src.read(1024 * 512)
                        if not buf:
                            break
                        dst.write(buf)
            count += 1
    return count


def download_kaggle_dataset(ref: str, zip_path: Path, extract_dir: Path, headers: dict[str, str]) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists() or zip_path.stat().st_size == 0:
        url = f"https://www.kaggle.com/api/v1/datasets/download/{ref}"
        tmp = zip_path.with_suffix(".zip.part")
        req = urllib.request.Request(url, headers={"User-Agent": UA, **headers})
        with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out:
            total = 0
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                total += len(chunk)
                if total % (50 * 1024 * 1024) == 0:
                    print(f"  {ref}: {total // (1024*1024)} MB...", flush=True)
        tmp.replace(zip_path)
        print(f"DOWNLOADED {zip_path.name} ({zip_path.stat().st_size} bytes)", flush=True)
    else:
        print(f"EXISTS {zip_path.name} ({zip_path.stat().st_size} bytes)", flush=True)

    extracted_n = safe_extract_zip(zip_path, extract_dir)
    print(f"EXTRACTED {ref}: {extracted_n} entries -> {extract_dir}", flush=True)


def main() -> int:
    # 1. Hugging Face SohlHealth/sohl-multidish-yolo-dataset
    sohl_dir = ROOT / "datasets/raw/sohl_multidish_yolo"
    print("Downloading SohlHealth/sohl-multidish-yolo-dataset...", flush=True)
    snapshot_download(
        repo_id="SohlHealth/sohl-multidish-yolo-dataset",
        repo_type="dataset",
        local_dir=str(sohl_dir),
    )
    print(f"DONE sohl_multidish_yolo -> {sohl_dir}", flush=True)

    # 2. Kaggle datasets
    kcfg = json.loads((Path.home() / ".kaggle/kaggle.json").read_text(encoding="utf-8"))
    tok = base64.b64encode(f"{kcfg['username']}:{kcfg['key']}".encode()).decode()
    k_headers = {"Authorization": f"Basic {tok}"}

    download_kaggle_dataset(
        "iamsouravbanerjee/indian-food-images-dataset",
        ROOT / "datasets/raw/indian_food_images_80/indian-food-images-dataset.zip",
        ROOT / "datasets/raw/indian_food_images_80/extracted",
        k_headers,
    )
    download_kaggle_dataset(
        "fontainenathan/foodseg103",
        ROOT / "datasets/raw/foodseg103/foodseg103.zip",
        ROOT / "datasets/raw/foodseg103/extracted",
        k_headers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
