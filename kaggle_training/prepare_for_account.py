"""Generate account-scoped Kaggle metadata without modifying existing suhasramm configs or credentials."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]
KT = ROOT / "kaggle_training"


def stage_account(username: str) -> None:
    out_root = ROOT / "exports/kaggle_account_runs" / username
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Seed dataset metadata (46.56 MB: last_full.pt + manifests + category_id.txt)
    seed_src = ROOT / "exports/kaggle_staging/seed_manifests_ckpt"
    seed_dst = out_root / "seed_dataset"
    seed_dst.mkdir(parents=True, exist_ok=True)
    for fn in ("category_id.txt", "last_full.pt", "portion_manifest.json", "seg_manifest.json"):
        src = seed_src / fn
        if src.exists():
            shutil.copy2(src, seed_dst / fn)
    (seed_dst / "dataset-metadata.json").write_text(
        json.dumps({
            "title": "MyOwnCal Seed Manifests and Ckpt",
            "id": f"{username}/myowncal-seed-manifests-ckpt",
            "licenses": [{"name": "other"}],
            "isPrivate": True,
        }, indent=2) + "\n",
        encoding="utf-8",
    )

    # 2. GPU Diagnostic notebook
    diag_dst = out_root / "diag_gpu_nb"
    diag_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(KT / "diag_gpu_nb/diag_nb.ipynb", diag_dst / "diag_nb.ipynb")
    (diag_dst / "kernel-metadata.json").write_text(
        json.dumps({
            "id": f"{username}/myowncal-gpu-diagnostic",
            "title": "MyOwnCal GPU Diagnostic",
            "code_file": "diag_nb.ipynb",
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
        }, indent=2) + "\n",
        encoding="utf-8",
    )

    # 3. Model 04 SegFormer-B0
    m4_dst = out_root / "model_04_segmentation"
    m4_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(KT / "model_04_segmentation/train_04_segformer_kaggle.py", m4_dst / "train_04_segformer_kaggle.py")
    (m4_dst / "kernel-metadata.json").write_text(
        json.dumps({
            "id": f"{username}/myowncal-model04-segformer-training",
            "title": "MyOwnCal Model04 SegFormer Training",
            "code_file": "train_04_segformer_kaggle.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [
                "fontainenathan/foodseg103",
                f"{username}/myowncal-seed-manifests-ckpt",
            ],
            "competition_sources": [],
            "kernel_sources": [],
        }, indent=2) + "\n",
        encoding="utf-8",
    )

    # 4. Model 05 Portion Nutrition5k
    m5_dst = out_root / "model_05_portion"
    m5_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(KT / "model_05_portion/train_05_portion_kaggle.py", m5_dst / "train_05_portion_kaggle.py")
    (m5_dst / "kernel-metadata.json").write_text(
        json.dumps({
            "id": f"{username}/myowncal-model05-portion-training",
            "title": "MyOwnCal Model05 Portion Training",
            "code_file": "train_05_portion_kaggle.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [f"{username}/myowncal-seed-manifests-ckpt"],
            "competition_sources": [],
            "kernel_sources": [],
        }, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Staged Kaggle account run folders for '{username}' under: {out_root}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: prepare_for_account.py <kaggle_username>")
        raise SystemExit(2)
    stage_account(sys.argv[1].strip())
