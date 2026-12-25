"""Kaggle FREE GPU (T4) training script for Model 04 — SegFormer-B0 FoodSeg103.

Uses attached public dataset `fontainenathan/foodseg103` (0s upload) + private seed dataset
`suhasramm/myowncal-seed-manifests-ckpt` (exact deduplicated `seg_manifest.json`, `category_id.txt`,
and existing local epoch-4 checkpoint `last_full.pt`!).

Resumes automatically from `/kaggle/working/ckpt_segformer/last_full.pt` (if resuming a Kaggle
session) or `/kaggle/input/myowncal-seed-manifests-ckpt/last_full.pt` (epoch 4, mIoU=0.1995).
Evaluates ALL 2,129 test pairs at end, exports `foodseg103_segformer_b0.zip` + `metadata.json` +
`category_id.txt` + `04_segformer_metrics.json` + `04_segformer_curve.png` + SHA-256 checksums.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
CKPT_DIR = WORK / "ckpt_segformer"
EXPORT_DIR = WORK / "export_segformer"
MAX_SESSION_SEC = 10.5 * 3600  # Clean exit guard under Kaggle's 12h session limit

CKPT_DIR.mkdir(parents=True, exist_ok=True)
EXPORT_DIR.mkdir(parents=True, exist_ok=True)
START_WALL = time.time()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_deps() -> None:
    try:
        import transformers  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.44.0", "safetensors"])


def locate_assets() -> tuple[Path, Path, Path | None, Path | None]:
    """Return (foodseg_images_root, seg_manifest_path, seed_ckpt_path, category_id_path)."""
    seg_manifest = None
    for p in INPUT.rglob("seg_manifest.json"):
        seg_manifest = p
        break
    if seg_manifest is None:
        for p in INPUT.rglob("manifest.json"):
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
                if m.get("num_classes") == 104:
                    seg_manifest = p
                    break
            except Exception:
                pass
    if seg_manifest is None:
        raise FileNotFoundError(f"Could not find seg_manifest.json under {INPUT}")

    seed_ck = next(iter(INPUT.rglob("last_full.pt")), None)
    cat_path = next(iter(INPUT.rglob("category_id.txt")), None)

    # Locate the directory that directly contains `Images/img_dir/train`
    img_root = None
    for p in INPUT.rglob("00000000.jpg"):
        if "img_dir" in p.parts:
            # .../Images/img_dir/train/00000000.jpg -> parent.parent.parent.parent
            img_root = p.parents[3]
            break
    if img_root is None:
        raise FileNotFoundError(f"Could not locate FoodSeg103 Images/img_dir/train under {INPUT}")
    return img_root, seg_manifest, seed_ck, cat_path


def main() -> int:
    ensure_deps()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image, ImageOps
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from transformers import SegformerForSemanticSegmentation

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU available in Kaggle session — aborting.")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU VERIFIED: {gpu_name} (PyTorch {torch.__version__})", flush=True)
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv"], check=False)

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    img_root, seg_manifest_p, seed_ck, cat_path = locate_assets()
    print(f"[ASSETS] img_root={img_root} manifest={seg_manifest_p} seed_ck={seed_ck} cat={cat_path}", flush=True)

    manifest = json.loads(seg_manifest_p.read_text(encoding="utf-8"))

    def resolve_rel(rel: str) -> Path:
        # Local manifest paths look like: datasets/raw/foodseg103/extracted/Images/img_dir/train/00000000.jpg
        marker = "Images/"
        if marker in rel:
            sub = rel[rel.index(marker):]
            cand = img_root / sub
            if cand.exists():
                return cand
        cand2 = img_root / rel
        if cand2.exists():
            return cand2
        raise FileNotFoundError(f"Missing FoodSeg103 file for {rel} under {img_root}")

    tr_rows = [s for s in manifest["samples"] if s["split"] == "train"]
    va_rows = [s for s in manifest["samples"] if s["split"] in ("val", "test")]
    # Verify ALL file paths exist before starting GPU training
    tr_ok = [s for s in tr_rows if resolve_rel(s["image_path"]).exists() and resolve_rel(s["mask_path"]).exists()]
    va_ok = [s for s in va_rows if resolve_rel(s["image_path"]).exists() and resolve_rel(s["mask_path"]).exists()]
    print(f"[DATA] verified train={len(tr_ok)}/{len(tr_rows)} val_test={len(va_ok)}/{len(va_rows)}", flush=True)
    assert len(tr_ok) == len(tr_rows) and len(va_ok) == len(va_rows), "Missing FoodSeg103 files!"

    img_size = 384
    num_classes = 104
    batch = 8  # effective batch 8 matches local 4x2 exactly
    max_epochs = 100
    patience = 20
    min_delta = 1e-4

    class FS103Dataset(Dataset):
        def __init__(self, rows: list[dict], augment: bool = False) -> None:
            self.rows = rows
            self.augment = augment
            self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int):
            r = self.rows[idx]
            im = ImageOps.exif_transpose(Image.open(resolve_rel(r["image_path"]))).convert("RGB").resize(
                (img_size, img_size), Image.Resampling.BILINEAR
            )
            mk = Image.open(resolve_rel(r["mask_path"])).resize(
                (img_size, img_size), Image.Resampling.NEAREST
            )
            if self.augment and random.random() < 0.5:
                im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mk = mk.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            arr = (np.asarray(im, dtype=np.float32) / 255.0 - self.mean) / self.std
            px = torch.tensor(arr.transpose(2, 0, 1), dtype=torch.float32)
            lb = torch.tensor(np.asarray(mk, dtype=np.int64)).clamp(0, num_classes - 1)
            return px, lb

    rng = random.Random(42)
    va_fast = list(va_ok)
    rng.shuffle(va_fast)
    va_fast = va_fast[:400]

    tr_ld = DataLoader(FS103Dataset(tr_ok, augment=True), batch_size=batch, shuffle=True, num_workers=2, pin_memory=True)
    va_fast_ld = DataLoader(FS103Dataset(va_fast, augment=False), batch_size=batch, shuffle=False, num_workers=2, pin_memory=True)
    va_full_ld = DataLoader(FS103Dataset(va_ok, augment=False), batch_size=batch, shuffle=False, num_workers=2, pin_memory=True)

    device = torch.device("cuda")
    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/mit-b0", num_labels=num_classes, ignore_mismatched_sizes=True
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-5, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    last_ck = CKPT_DIR / "last_full.pt"
    best_dir = CKPT_DIR / "best_model"
    start_ep, best_miou, bad_ep, hist = 1, -1.0, 0, []

    resume_src = last_ck if last_ck.exists() else seed_ck
    if resume_src is not None and resume_src.exists():
        ck = torch.load(resume_src, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        start_ep = int(ck["epoch"]) + 1
        best_miou = float(ck["best_miou"])
        bad_ep = int(ck.get("bad_ep", 0))
        hist = list(ck.get("history", []))
        print(f"[RESUME] Loaded {resume_src} -> epoch {ck['epoch']} (best_mIoU={best_miou:.4f}, bad_ep={bad_ep})", flush=True)
        if not (best_dir / "config.json").exists():
            model.save_pretrained(str(best_dir))

    def eval_seg(loader: DataLoader) -> dict:
        model.eval()
        inter = np.zeros(num_classes, dtype=np.float64)
        union = np.zeros(num_classes, dtype=np.float64)
        d_sum = np.zeros(num_classes, dtype=np.float64)
        correct_px = 0
        total_px = 0
        with torch.inference_mode():
            for px, lb in loader:
                with torch.amp.autocast("cuda", enabled=True):
                    logits = F.interpolate(
                        model(pixel_values=px.to(device, non_blocking=True)).logits,
                        size=(img_size, img_size),
                        mode="bilinear",
                        align_corners=False,
                    )
                pred = logits.argmax(1).cpu().numpy()
                gt = lb.numpy()
                correct_px += int((pred == gt).sum())
                total_px += int(gt.size)
                for c in np.unique(gt):
                    ic = float(((pred == c) & (gt == c)).sum())
                    pc = float((pred == c).sum())
                    gc_ = float((gt == c).sum())
                    inter[c] += ic
                    union[c] += (pc + gc_ - ic)
                    d_sum[c] += (pc + gc_)
        valid = union > 0
        per_class_iou = {str(int(c)): round(float(inter[c] / union[c]), 4) for c in np.where(valid)[0]}
        return {
            "miou": round(float((inter[valid] / union[valid]).mean()), 4),
            "dice": round(float((2.0 * inter[valid] / np.maximum(1.0, d_sum[valid])).mean()), 4),
            "pixel_acc": round(float(correct_px / max(1, total_px)), 4),
            "classes_seen": int(valid.sum()),
            "per_class_iou": per_class_iou,
        }

    stopped_for_time = False
    t_all = time.time()
    for ep in range(start_ep, max_epochs + 1):
        if bad_ep >= patience:
            print(f"[EARLY_STOP] Already reached (bad_ep={bad_ep}/{patience}).", flush=True)
            break
        if (time.time() - START_WALL) > MAX_SESSION_SEC:
            print(f"[SESSION_GUARD] Exiting cleanly at epoch {ep - 1} to preserve checkpoint.", flush=True)
            stopped_for_time = True
            break

        t0 = time.time()
        model.train()
        tl = 0.0
        for px, lb in tr_ld:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=True):
                out = model(pixel_values=px.to(device, non_blocking=True), labels=lb.to(device, non_blocking=True))
                loss = out.loss
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += float(loss.detach())
        sched.step()

        vm = eval_seg(va_fast_ld)
        rec = {
            "epoch": ep,
            "train_loss": round(tl / max(1, len(tr_ld)), 4),
            "val_miou": vm["miou"],
            "val_dice": vm["dice"],
            "val_pixel_acc": vm["pixel_acc"],
            "lr": round(float(opt.param_groups[0]["lr"]), 8),
            "sec": round(time.time() - t0, 1),
            "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        }
        hist.append(rec)
        print(f"[SegFormer] {rec}", flush=True)

        if vm["miou"] > best_miou + min_delta:
            best_miou = vm["miou"]
            bad_ep = 0
            model.save_pretrained(str(best_dir))
        else:
            bad_ep += 1

        # Atomic checkpoint save
        tmp_ck = last_ck.with_suffix(".tmp")
        torch.save({
            "epoch": ep, "model": model.state_dict(), "opt": opt.state_dict(),
            "sched": sched.state_dict(), "scaler": scaler.state_dict(),
            "best_miou": best_miou, "bad_ep": bad_ep, "history": hist,
        }, tmp_ck)
        tmp_ck.replace(last_ck)

        (WORK / "04_segformer_progress.json").write_text(
            json.dumps({"latest": rec, "best_miou": best_miou, "bad_ep": bad_ep, "stopped_for_time": False}, indent=2),
            encoding="utf-8",
        )

        if bad_ep >= patience:
            print(f"[EARLY_STOP] Triggered at epoch {ep} (best_mIoU={best_miou:.4f}).", flush=True)
            break

    if stopped_for_time:
        (WORK / "04_segformer_progress.json").write_text(
            json.dumps({"epochs_completed": len(hist), "best_miou": best_miou, "bad_ep": bad_ep, "stopped_for_time": True}, indent=2),
            encoding="utf-8",
        )
        return 0

    # Full 2,129 test evaluation on best checkpoint
    best_model = SegformerForSemanticSegmentation.from_pretrained(str(best_dir)).to(device)
    model = best_model
    full_eval = eval_seg(va_full_ld)
    per_class = full_eval.pop("per_class_iou")

    if EXPORT_DIR.exists():
        shutil.rmtree(EXPORT_DIR)
    shutil.copytree(best_dir, EXPORT_DIR)
    if cat_path and cat_path.exists():
        shutil.copy2(cat_path, EXPORT_DIR / "category_id.txt")

    rep = {
        "architecture": "segformer_b0 (nvidia/mit-b0)",
        "platform": "kaggle_free_gpu",
        "gpu": gpu_name,
        "mask_type": "semantic_ingredient_104class_NOT_dish_instances",
        "img_size": img_size,
        "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "train_n": len(tr_ok),
        "test_n": len(va_ok),
        "epochs_completed": len(hist),
        "best_val_fast_miou": best_miou,
        "full_test_metrics": full_eval,
        "per_class_iou": per_class,
        "elapsed_sec": round(time.time() - t_all, 1),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "history": hist,
    }
    meta_no_hist = {k: v for k, v in rep.items() if k not in ("history", "per_class_iou")}
    (EXPORT_DIR / "metadata.json").write_text(json.dumps(meta_no_hist, indent=2) + "\n", encoding="utf-8")
    (WORK / "04_segformer_metrics.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    zip_path = WORK / "foodseg103_segformer_b0.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(EXPORT_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(EXPORT_DIR))
    sha = sha256_file(zip_path)
    meta_no_hist["zip_sha256"] = sha
    meta_no_hist["zip_bytes"] = zip_path.stat().st_size
    (WORK / "04_segformer_export_manifest.json").write_text(json.dumps(meta_no_hist, indent=2) + "\n", encoding="utf-8")

    if hist:
        plt.figure(figsize=(8, 4.5))
        plt.plot([h["epoch"] for h in hist], [h["val_miou"] for h in hist], label="val_mIoU")
        plt.plot([h["epoch"] for h in hist], [h["val_dice"] for h in hist], label="val_Dice")
        plt.plot([h["epoch"] for h in hist], [h["val_pixel_acc"] for h in hist], label="val_pixel_acc", linestyle="--")
        plt.xlabel("Epoch")
        plt.ylabel("Score")
        plt.legend()
        plt.title("SegFormer-B0 FoodSeg103 (Kaggle T4, resumed from ep 4)")
        plt.tight_layout()
        plt.savefig(WORK / "04_segformer_curve.png")
        plt.close()

    print("MODEL 4 COMPLETE:", json.dumps(meta_no_hist, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

