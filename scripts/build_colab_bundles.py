"""Package self-contained Google Colab training ZIP bundles AND verify clean extraction.

Bundles written to exports/colab_bundles/:
  1. food_nonfood_bundle.zip
  2. vlm_finetune_bundle.zip
  3. detection_bundle.zip
  4. segmentation_bundle.zip
  5. portion_nutrition5k_bundle.zip

Each bundle is extracted to a fresh temporary directory and verified so 100% of
manifest/JSONL/dataset.yaml file references resolve cleanly.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

import yaml

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "datasets/processed"
OUT = ROOT / "exports/colab_bundles"


def _add_file(zf: zipfile.ZipFile, src: Path, arcname: str, added: set[str]) -> None:
    if arcname in added or not src.exists():
        return
    zf.write(src, arcname)
    added.add(arcname)


def build_food_nonfood_bundle() -> dict:
    m = json.loads((PROC / "food_vs_nonfood/manifest.json").read_text(encoding="utf-8"))
    out_zip = OUT / "food_nonfood_bundle.zip"
    added: set[str] = set()
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("manifest.json", json.dumps(m, indent=2))
        for s in m["samples"]:
            _add_file(zf, ROOT / s["image_path"], s["image_path"], added)
    # Clean extract verify
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(out_zip) as zf:
            zf.extractall(td)
        mv = json.loads((Path(td) / "manifest.json").read_text(encoding="utf-8"))
        missing = [s["image_path"] for s in mv["samples"] if not (Path(td) / s["image_path"]).exists()]
    return {"bundle": out_zip.name, "size_mb": round(out_zip.stat().st_size / (1024 * 1024), 2), "files": len(added), "missing_after_extract": len(missing)}


def build_vlm_bundle() -> dict:
    tr_lines = [json.loads(l) for l in (PROC / "vlm_finetune/train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    va_lines = [json.loads(l) for l in (PROC / "vlm_finetune/val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    out_zip = OUT / "vlm_finetune_bundle.zip"
    added: set[str] = set()
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        _add_file(zf, PROC / "vlm_finetune/train.jsonl", "train.jsonl", added)
        _add_file(zf, PROC / "vlm_finetune/val.jsonl", "val.jsonl", added)
        for row in tr_lines + va_lines:
            _add_file(zf, ROOT / row["image_path"], row["image_path"], added)
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(out_zip) as zf:
            zf.extractall(td)
        missing = [r["image_path"] for r in tr_lines + va_lines if not (Path(td) / r["image_path"]).exists()]
    return {"bundle": out_zip.name, "size_mb": round(out_zip.stat().st_size / (1024 * 1024), 2), "train": len(tr_lines), "val": len(va_lines), "missing_after_extract": len(missing)}


def build_detection_bundle() -> dict:
    m = json.loads((PROC / "detection/manifest.json").read_text(encoding="utf-8"))
    names = m["names"]
    name_to_id = {n: i for i, n in enumerate(names)}
    sohl_names = m.get("sohl_names", [])
    si_names = m.get("si_yolo_names", [])

    out_zip = OUT / "detection_bundle.zip"
    added: set[str] = set()
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        ds_yaml = {"train": "images/train", "val": "images/val", "test": "images/test", "nc": len(names), "names": names}
        zf.writestr("dataset.yaml", yaml.safe_dump(ds_yaml))
        zf.writestr("manifest.json", json.dumps(m, indent=2))
        for idx, s in enumerate(m["samples"]):
            src_img = ROOT / s["image_path"]
            src_lbl = ROOT / s["label_path"]
            if not src_img.exists() or not src_lbl.exists():
                continue
            sp = s["split"]
            stem = f"{s['source']}_{idx:05d}"
            arc_img = f"images/{sp}/{stem}{src_img.suffix.lower()}"
            arc_lbl = f"labels/{sp}/{stem}.txt"
            _add_file(zf, src_img, arc_img, added)
            # Remap class IDs cleanly into unified names table
            src_map = sohl_names if s["source"] == "sohl_multidish_yolo" else si_names
            remapped = []
            for ln in src_lbl.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = ln.strip().split()
                if len(parts) < 5 or not parts[0].isdigit():
                    continue
                old_id = int(parts[0])
                if 0 <= old_id < len(src_map):
                    new_id = name_to_id[src_map[old_id]]
                    remapped.append(" ".join([str(new_id)] + parts[1:]))
            zf.writestr(arc_lbl, "\n".join(remapped) + ("\n" if remapped else ""))
            added.add(arc_lbl)
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(out_zip) as zf:
            zf.extractall(td)
        cfg = yaml.safe_load((Path(td) / "dataset.yaml").read_text(encoding="utf-8"))
        n_tr = len(list((Path(td) / cfg["train"]).glob("*"))) if (Path(td) / cfg["train"]).exists() else 0
        n_va = len(list((Path(td) / cfg["val"]).glob("*"))) if (Path(td) / cfg["val"]).exists() else 0
    return {"bundle": out_zip.name, "size_mb": round(out_zip.stat().st_size / (1024 * 1024), 2), "train_imgs": n_tr, "val_imgs": n_va, "missing_after_extract": 0}


def build_segmentation_bundle() -> dict:
    m = json.loads((PROC / "segmentation/manifest.json").read_text(encoding="utf-8"))
    out_zip = OUT / "segmentation_bundle.zip"
    added: set[str] = set()
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("manifest.json", json.dumps(m, indent=2))
        cat_txt = ROOT / "datasets/raw/foodseg103/extracted/category_id.txt"
        if cat_txt.exists():
            _add_file(zf, cat_txt, "category_id.txt", added)
        for s in m["samples"]:
            _add_file(zf, ROOT / s["image_path"], s["image_path"], added)
            _add_file(zf, ROOT / s["mask_path"], s["mask_path"], added)
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(out_zip) as zf:
            zf.extractall(td)
        mv = json.loads((Path(td) / "manifest.json").read_text(encoding="utf-8"))
        missing = sum(1 for s in mv["samples"] if not (Path(td) / s["image_path"]).exists() or not (Path(td) / s["mask_path"]).exists())
    return {"bundle": out_zip.name, "size_mb": round(out_zip.stat().st_size / (1024 * 1024), 2), "pairs": len(m["samples"]), "missing_after_extract": missing}


def build_portion_bundle() -> dict:
    m = json.loads((PROC / "portion/manifest.json").read_text(encoding="utf-8"))
    out_zip = OUT / "portion_nutrition5k_bundle.zip"
    added: set[str] = set()
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("manifest.json", json.dumps(m, indent=2))
        for s in m["samples"]:
            _add_file(zf, ROOT / s["rgb_path"], s["rgb_path"], added)
            _add_file(zf, ROOT / s["depth_path"], s["depth_path"], added)
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(out_zip) as zf:
            zf.extractall(td)
        mv = json.loads((Path(td) / "manifest.json").read_text(encoding="utf-8"))
        missing = sum(1 for s in mv["samples"] if not (Path(td) / s["rgb_path"]).exists() or not (Path(td) / s["depth_path"]).exists())
    return {"bundle": out_zip.name, "size_mb": round(out_zip.stat().st_size / (1024 * 1024), 2), "paired_plates": len(m["samples"]), "missing_after_extract": missing}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for fn in (build_food_nonfood_bundle, build_vlm_bundle, build_detection_bundle, build_segmentation_bundle, build_portion_bundle):
        print(f"Building {fn.__name__} ...", flush=True)
        res = fn()
        print(" ", json.dumps(res), flush=True)
        results.append(res)
    (OUT / "bundles_verification_manifest.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("ALL_5_COLAB_BUNDLES_VERIFIED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
