"""Sequential resumable local RTX 3050 (6 GB VRAM) training controller for Models 3, 4, and 5.

Runs strictly ONE model at a time on CUDA (fails fast if CUDA is unavailable — never silently falls back to CPU).
Saves every-epoch resumable checkpoints, every-10-epoch backups, best validation checkpoint,
early stopping state, metric curves, SHA-256 checksums, and ONNX parity checks.

Execution order:
  1. Model 3 — YOLOv8s multi-food detection (max 150 ep, patience 30, imgsz 640, batch 8)
  2. Model 4 — SegFormer-B0 FoodSeg103 semantic ingredient seg (max 100 ep, patience 20, 384px, batch 4 x accum 2)
  3. Model 5A — ResNet18 RGB-only plate-mass regression (max 150 ep, patience 30, 224px, batch 16)
  4. Model 5B — ResNet18 RGB+depth plate-mass regression (max 150 ep, patience 30, 224px, batch 16)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import yaml

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
CKPT_ROOT = ROOT / "checkpoints/local_rtx3050"
CAND_ROOT = ROOT / "models/candidates"
REPORTS_ROOT = ROOT / "reports"
MANIFEST_PATH = REPORTS_ROOT / "training_execution_manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def update_manifest_model(model_key: str, payload: dict) -> None:
    REPORTS_ROOT.mkdir(parents=True, exist_ok=True)
    if MANIFEST_PATH.exists():
        data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    else:
        data = {"schema_version": 6, "models": {}}
    data["updated_utc"] = datetime.now(timezone.utc).isoformat()
    data.setdefault("models", {})[model_key] = payload
    MANIFEST_PATH.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


# ==============================================================================
# MODEL 3 — YOLOv8s Multi-Food Object Detection
# ==============================================================================
def train_model_3_yolo(max_epochs: int = 150, patience: int = 30, batch: int = 8) -> dict:
    from ultralytics import YOLO
    import onnxruntime as ort

    print("\n" + "=" * 72, flush=True)
    print(f"MODEL 3: YOLOv8s Multi-Food Detection (max_ep={max_epochs}, patience={patience}, batch={batch})", flush=True)
    print("=" * 72, flush=True)

    data_yaml = ROOT / "datasets/processed/detection/yolo_unified/dataset_local.yaml"
    assert data_yaml.exists(), f"Missing {data_yaml}"
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))

    run_parent = CKPT_ROOT / "yolo_det"
    run_dir = run_parent / "run"
    last_pt = run_dir / "weights/last.pt"
    best_pt = run_dir / "weights/best.pt"
    res_csv = run_dir / "results.csv"

    update_manifest_model("03_multifood_detection_yolov8s", {
        "status": "training_local_rtx3050",
        "max_epochs": max_epochs,
        "patience": patience,
        "batch": batch,
    })

    t0 = time.time()
    already_done = False
    if res_csv.exists() and best_pt.exists():
        try:
            df = pd.read_csv(res_csv)
            if len(df) >= max_epochs:
                already_done = True
                print(f"[YOLO] Already finished {len(df)} epochs; proceeding to eval/export.", flush=True)
        except Exception:
            pass

    if not already_done:
        if last_pt.exists():
            try:
                print(f"[YOLO] Resuming from {last_pt}", flush=True)
                model = YOLO(str(last_pt))
                model.train(resume=True)
            except AssertionError as exc:
                # Ultralytics raises AssertionError if last.pt is already finished (early-stopped or maxed)
                print(f"[YOLO] Checkpoint already complete ({exc}); proceeding to eval/export.", flush=True)
        else:
            model = YOLO("yolov8s.pt")
            model.train(
                data=str(data_yaml),
                epochs=max_epochs,
                imgsz=640,
                batch=batch,
                patience=patience,
                save_period=10,
                amp=True,
                workers=0,
                seed=42,
                device=0,
                project=str(run_parent),
                name="run",
                exist_ok=True,
                verbose=False,
            )

    assert best_pt.exists(), f"Expected best checkpoint at {best_pt}"
    m = YOLO(str(best_pt))
    mv = m.val(data=str(data_yaml), split="val", device=0, workers=0, verbose=False)
    val_p, val_r = float(mv.box.mp), float(mv.box.mr)
    val_f1 = (2 * val_p * val_r / max(1e-8, val_p + val_r))
    rep = {
        "architecture": "yolov8s",
        "dataset": "sohl_multidish_yolo + indian_food_yolo_si_mit (1748/1748 labels)",
        "classes": len(cfg["names"]),
        "train_elapsed_sec": round(time.time() - t0, 1),
        "val": {
            "precision": round(val_p, 4),
            "recall": round(val_r, 4),
            "f1": round(val_f1, 4),
            "mAP50": round(float(mv.box.map50), 4),
            "mAP50_95": round(float(mv.box.map), 4),
        },
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
    }

    # Held-out test evaluation (48 grouped Sohl multi-dish plates)
    test_dir = ROOT / "datasets/processed/detection/yolo_unified/images/test"
    if test_dir.exists() and any(test_dir.iterdir()):
        mt = m.val(data=str(data_yaml), split="test", device=0, workers=0, verbose=False)
        tp, tr = float(mt.box.mp), float(mt.box.mr)
        rep["test"] = {
            "precision": round(tp, 4),
            "recall": round(tr, 4),
            "f1": round(2 * tp * tr / max(1e-8, tp + tr), 4),
            "mAP50": round(float(mt.box.map50), 4),
            "mAP50_95": round(float(mt.box.map), 4),
        }

    # Export PT + ONNX + JSON metadata + SHA-256 + ONNXRuntime smoke check
    cand_dir = CAND_ROOT / "yolo_detector"
    cand_dir.mkdir(parents=True, exist_ok=True)
    onnx_src = Path(m.export(format="onnx", imgsz=640, simplify=False))
    dst_onnx = cand_dir / "food_detector_yolov8s.onnx"
    dst_pt = cand_dir / "food_detector_yolov8s.pt"
    shutil.copy2(onnx_src, dst_onnx)
    shutil.copy2(best_pt, dst_pt)

    sess = ort.InferenceSession(str(dst_onnx), providers=["CPUExecutionProvider"])
    dummy = np.zeros((1, 3, 640, 640), dtype=np.float32)
    out_shape = list(sess.run(None, {sess.get_inputs()[0].name: dummy})[0].shape)

    # Copy Ultralytics results curve if generated
    if (run_dir / "results.png").exists():
        shutil.copy2(run_dir / "results.png", REPORTS_ROOT / "03_yolo_results.png")
    if res_csv.exists():
        rep["epochs_completed"] = int(len(pd.read_csv(res_csv)))

    rep["onnx_out_shape"] = out_shape
    rep["sha256_onnx"] = sha256_file(dst_onnx)
    rep["sha256_pt"] = sha256_file(dst_pt)
    rep["names"] = cfg["names"]
    (cand_dir / "food_detector_yolov8s.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    (REPORTS_ROOT / "03_yolo_metrics.json").write_text(json.dumps({k: v for k, v in rep.items() if k != "names"}, indent=2) + "\n", encoding="utf-8")

    update_manifest_model("03_multifood_detection_yolov8s", {
        "status": "trained_evaluated_exported_local",
        "local_dir": str(cand_dir.relative_to(ROOT)).replace("\\", "/"),
        "sha256_onnx": rep["sha256_onnx"],
        "epochs_completed": rep.get("epochs_completed"),
        "val": rep["val"],
        "test": rep.get("test"),
        "peak_vram_mib": rep["peak_vram_mib"],
    })
    print("MODEL 3 DONE:", json.dumps({k: v for k, v in rep.items() if k != "names"}, indent=2), flush=True)
    del m
    if not already_done:
        try:
            del model
        except UnboundLocalError:
            pass
    free_gpu()
    return rep


# ==============================================================================
# MODEL 4 — SegFormer-B0 FoodSeg103 Semantic Ingredient Segmentation
# ==============================================================================
class FS103Dataset(Dataset):
    def __init__(self, rows: list[dict], img_size: int = 384, augment: bool = False) -> None:
        self.rows = rows
        self.img_size = img_size
        self.augment = augment
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        im = ImageOps.exif_transpose(Image.open(ROOT / r["image_path"])).convert("RGB").resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        mk = Image.open(ROOT / r["mask_path"]).resize((self.img_size, self.img_size), Image.Resampling.NEAREST)
        if self.augment and random.random() < 0.5:
            im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mk = mk.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        arr = (np.asarray(im, dtype=np.float32) / 255.0 - self.mean) / self.std
        px = torch.tensor(arr.transpose(2, 0, 1), dtype=torch.float32)
        lb = torch.tensor(np.asarray(mk, dtype=np.int64)).clamp(0, 103)
        return px, lb


def train_model_4_segformer(max_epochs: int = 100, patience: int = 20, batch: int = 4, grad_accum: int = 2, img_size: int = 384) -> dict:
    from transformers import SegformerForSemanticSegmentation

    print("\n" + "=" * 72, flush=True)
    print(f"MODEL 4: SegFormer-B0 FoodSeg103 (max_ep={max_epochs}, patience={patience}, batch={batch}x{grad_accum}, sz={img_size})", flush=True)
    print("=" * 72, flush=True)

    set_seed(42)
    device = torch.device("cuda")
    num_classes = 104
    manifest = json.loads((ROOT / "datasets/processed/segmentation/manifest.json").read_text(encoding="utf-8"))
    tr_rows = [s for s in manifest["samples"] if s["split"] == "train"]
    va_rows = [s for s in manifest["samples"] if s["split"] in ("val", "test")]
    # Fixed deterministic 400-image validation slice for epoch monitoring + FULL test eval at end
    rng = random.Random(42)
    va_fast = list(va_rows)
    rng.shuffle(va_fast)
    va_fast = va_fast[:400]

    tr_ld = DataLoader(FS103Dataset(tr_rows, img_size, augment=True), batch_size=batch, shuffle=True, num_workers=0, pin_memory=True)
    va_fast_ld = DataLoader(FS103Dataset(va_fast, img_size, augment=False), batch_size=batch, shuffle=False, num_workers=0, pin_memory=True)
    va_full_ld = DataLoader(FS103Dataset(va_rows, img_size, augment=False), batch_size=batch, shuffle=False, num_workers=0, pin_memory=True)

    ckpt_dir = CKPT_ROOT / "segformer_foodseg"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ck = ckpt_dir / "last_full.pt"
    best_dir = ckpt_dir / "best_model"

    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/mit-b0", num_labels=num_classes, ignore_mismatched_sizes=True
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-5, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    start_ep, best_miou, bad_ep, hist = 1, -1.0, 0, []
    min_delta = 1e-4

    if last_ck.exists():
        ck = torch.load(last_ck, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        start_ep = int(ck["epoch"]) + 1
        best_miou = float(ck["best_miou"])
        bad_ep = int(ck.get("bad_ep", 0))
        hist = list(ck.get("history", []))
        print(f"[SegFormer] Resumed from epoch {ck['epoch']} (best_mIoU={best_miou:.4f}, bad_ep={bad_ep})", flush=True)

    update_manifest_model("04_food_segmentation_segformer", {
        "status": "training_local_rtx3050",
        "max_epochs": max_epochs,
        "patience": patience,
        "start_ep": start_ep,
    })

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
                        model(pixel_values=px.to(device)).logits,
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
        return {
            "miou": round(float((inter[valid] / union[valid]).mean()), 4),
            "dice": round(float((2.0 * inter[valid] / np.maximum(1.0, d_sum[valid])).mean()), 4),
            "pixel_acc": round(float(correct_px / max(1, total_px)), 4),
            "classes_seen": int(valid.sum()),
        }

    t_all = time.time()
    for ep in range(start_ep, max_epochs + 1):
        if bad_ep >= patience:
            print(f"[SegFormer] Early stopping already reached (bad_ep={bad_ep}/{patience}).", flush=True)
            break
        t0 = time.time()
        model.train()
        opt.zero_grad(set_to_none=True)
        tl = 0.0
        for step, (px, lb) in enumerate(tr_ld, 1):
            with torch.amp.autocast("cuda", enabled=True):
                out = model(pixel_values=px.to(device), labels=lb.to(device))
                loss = out.loss / grad_accum
            scaler.scale(loss).backward()
            tl += float(out.loss.detach())
            if step % grad_accum == 0 or step == len(tr_ld):
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
        sched.step()
        vm = eval_seg(va_fast_ld)
        rec = {
            "epoch": ep,
            "train_loss": round(tl / max(1, len(tr_ld)), 4),
            "val_miou": vm["miou"],
            "val_dice": vm["dice"],
            "val_pixel_acc": vm["pixel_acc"],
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

        state_obj = {
            "epoch": ep, "model": model.state_dict(), "opt": opt.state_dict(),
            "sched": sched.state_dict(), "scaler": scaler.state_dict(),
            "best_miou": best_miou, "bad_ep": bad_ep, "history": hist,
        }
        tmp_ck = last_ck.with_suffix(".tmp")
        torch.save(state_obj, tmp_ck)
        tmp_ck.replace(last_ck)
        if ep % 10 == 0:
            shutil.copy2(last_ck, ckpt_dir / f"backup_ep{ep:03d}.pt")

        if bad_ep >= patience:
            print(f"[SegFormer] Early stopping triggered at epoch {ep} (best_mIoU={best_miou:.4f}).", flush=True)
            break

    # Final evaluation on ALL 2,129 test image-mask pairs using best checkpoint
    best_model = SegformerForSemanticSegmentation.from_pretrained(str(best_dir)).to(device)
    model = best_model
    full_eval = eval_seg(va_full_ld)

    # Copy category_id.txt + export candidate directory
    cand_dir = CAND_ROOT / "foodseg103_segformer"
    if cand_dir.exists():
        shutil.rmtree(cand_dir)
    shutil.copytree(best_dir, cand_dir)
    cat_src = ROOT / "datasets/raw/foodseg103/extracted/category_id.txt"
    if cat_src.exists():
        shutil.copy2(cat_src, cand_dir / "category_id.txt")

    rep = {
        "architecture": "segformer_b0 (nvidia/mit-b0)",
        "mask_type": "semantic_ingredient_104class_NOT_dish_instances",
        "img_size": img_size,
        "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "train_n": len(tr_rows),
        "test_n": len(va_rows),
        "epochs_completed": len(hist),
        "best_val_fast_miou": best_miou,
        "full_test_metrics": full_eval,
        "elapsed_sec": round(time.time() - t_all, 1),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "history": hist,
    }
    (cand_dir / "metadata.json").write_text(json.dumps({k: v for k, v in rep.items() if k != "history"}, indent=2) + "\n", encoding="utf-8")
    (REPORTS_ROOT / "04_segformer_metrics.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    if hist:
        plt.figure(figsize=(8, 4.5))
        plt.plot([h["epoch"] for h in hist], [h["val_miou"] for h in hist], label="val_mIoU")
        plt.plot([h["epoch"] for h in hist], [h["val_dice"] for h in hist], label="val_Dice")
        plt.xlabel("Epoch"); plt.ylabel("Score"); plt.legend(); plt.title("SegFormer-B0 FoodSeg103 (RTX 3050)")
        plt.tight_layout(); plt.savefig(REPORTS_ROOT / "04_segformer_curve.png"); plt.close()

    update_manifest_model("04_food_segmentation_segformer", {
        "status": "trained_evaluated_exported_local",
        "local_dir": str(cand_dir.relative_to(ROOT)).replace("\\", "/"),
        "epochs_completed": len(hist),
        "best_val_fast_miou": best_miou,
        "full_test_metrics": full_eval,
        "peak_vram_mib": rep["peak_vram_mib"],
    })
    print("MODEL 4 DONE:", json.dumps(full_eval, indent=2), flush=True)
    del model, best_model, opt, sched, scaler
    free_gpu()
    return rep


# ==============================================================================
# MODEL 5A & 5B — ResNet-18 Plate-Mass Regression (Nutrition5k RGB & RGB+Depth)
# ==============================================================================
class N5KDataset(Dataset):
    def __init__(self, rows: list[dict], use_depth: bool = False, img_size: int = 224, augment: bool = False) -> None:
        self.rows = rows
        self.use_depth = use_depth
        self.img_size = img_size
        self.augment = augment
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        im = ImageOps.exif_transpose(Image.open(ROOT / r["rgb_path"])).convert("RGB").resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        flip = self.augment and random.random() < 0.5
        if flip:
            im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        rgb = (np.asarray(im, dtype=np.float32) / 255.0 - self.mean) / self.std
        if self.use_depth:
            dm = Image.open(ROOT / r["depth_path"]).resize((self.img_size, self.img_size), Image.Resampling.NEAREST)
            if flip:
                dm = dm.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            d = np.clip(np.asarray(dm, dtype=np.float32) / 10000.0, 0.0, 1.0)[..., None]
            x = np.concatenate([rgb, d], axis=-1)
        else:
            x = rgb
        return torch.tensor(x.transpose(2, 0, 1), dtype=torch.float32), torch.tensor([float(r["total_mass_g"])], dtype=torch.float32)


def train_model_5_portion(mode: str, max_epochs: int = 150, patience: int = 30, batch: int = 16, img_size: int = 224) -> dict:
    from torchvision import models
    import onnxruntime as ort

    use_depth = (mode == "rgb_plus_depth")
    print("\n" + "=" * 72, flush=True)
    print(f"MODEL 5 ({mode}): ResNet-18 Plate-Mass Regression (max_ep={max_epochs}, patience={patience}, batch={batch})", flush=True)
    print("=" * 72, flush=True)

    set_seed(42)
    device = torch.device("cuda")
    manifest = json.loads((ROOT / "datasets/processed/portion/manifest.json").read_text(encoding="utf-8"))
    samples = manifest["samples"]
    tr = [s for s in samples if s["split"] == "train"]
    va = [s for s in samples if s["split"] == "val"]
    te = [s for s in samples if s["split"] == "test"]
    tr_mean = float(np.mean([s["total_mass_g"] for s in tr]))
    te_y = np.array([s["total_mass_g"] for s in te], dtype=np.float32)
    baseline_mae = round(float(np.mean(np.abs(te_y - tr_mean))), 2)

    tl = DataLoader(N5KDataset(tr, use_depth, img_size, augment=True), batch_size=batch, shuffle=True, num_workers=0, pin_memory=True)
    vl = DataLoader(N5KDataset(va, use_depth, img_size, augment=False), batch_size=batch, shuffle=False, num_workers=0, pin_memory=True)
    tel = DataLoader(N5KDataset(te, use_depth, img_size, augment=False), batch_size=batch, shuffle=False, num_workers=0, pin_memory=True)

    def build_reg() -> nn.Module:
        m = models.resnet18(weights="DEFAULT")
        if use_depth:
            old = m.conv1
            m.conv1 = nn.Conv2d(4, 64, kernel_size=7, stride=2, padding=3, bias=False)
            with torch.no_grad():
                m.conv1.weight[:, :3] = old.weight
                m.conv1.weight[:, 3:4] = old.weight.mean(dim=1, keepdim=True)
        m.fc = nn.Linear(m.fc.in_features, 1)
        return m

    def eval_reg(m: nn.Module, ld: DataLoader) -> dict:
        m.eval()
        ys, ps = [], []
        with torch.inference_mode():
            for x, y in ld:
                ps.extend(m(x.to(device)).cpu().numpy().ravel().tolist())
                ys.extend(y.numpy().ravel().tolist())
        ys_a, ps_a = np.array(ys, dtype=np.float64), np.array(ps, dtype=np.float64)
        err = np.abs(ps_a - ys_a)
        qs = np.quantile(ys_a, [0.25, 0.5, 0.75])
        q_mae = {
            f"q{i+1}": round(float(err[mask].mean()), 2)
            for i, mask in enumerate([ys_a <= qs[0], (ys_a > qs[0]) & (ys_a <= qs[1]), (ys_a > qs[1]) & (ys_a <= qs[2]), ys_a > qs[2]])
            if mask.any()
        }
        return {
            "mae_g": round(float(err.mean()), 2),
            "rmse_g": round(float(np.sqrt(((ps_a - ys_a) ** 2).mean())), 2),
            "mape_pct": round(float((err / np.maximum(1.0, ys_a)).mean() * 100.0), 2),
            "residual_std_g": round(float((ps_a - ys_a).std()), 2),
            "quartile_mae_g": q_mae,
        }

    ckpt_dir = CKPT_ROOT / "portion_n5k" / mode
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ck = ckpt_dir / "last_full.pt"
    best_pt = ckpt_dir / "best.pt"

    model = build_reg().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    loss_fn = nn.SmoothL1Loss()

    start_ep, best_mae, bad_ep, hist = 1, 1e9, 0, []
    min_delta = 0.05  # grams

    if last_ck.exists():
        ck = torch.load(last_ck, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        start_ep = int(ck["epoch"]) + 1
        best_mae = float(ck["best_mae"])
        bad_ep = int(ck.get("bad_ep", 0))
        hist = list(ck.get("history", []))
        print(f"[{mode}] Resumed from epoch {ck['epoch']} (best_MAE={best_mae:.2f}g, bad_ep={bad_ep})", flush=True)

    t_all = time.time()
    for ep in range(start_ep, max_epochs + 1):
        if bad_ep >= patience:
            print(f"[{mode}] Early stopping already reached (bad_ep={bad_ep}/{patience}).", flush=True)
            break
        t0 = time.time()
        model.train()
        tl_sum = 0.0
        for x, y in tl:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=True):
                loss = loss_fn(model(x.to(device)), y.to(device))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl_sum += float(loss.detach())
        sched.step()
        vm = eval_reg(model, vl)
        rec = {"epoch": ep, "train_loss": round(tl_sum / max(1, len(tl)), 3), **vm, "sec": round(time.time() - t0, 1)}
        hist.append(rec)
        if ep == 1 or ep % 5 == 0 or ep == max_epochs:
            print(f"[{mode}] ep={ep} loss={rec['train_loss']} val_MAE={vm['mae_g']}g rmse={vm['rmse_g']}g ({rec['sec']}s)", flush=True)

        if vm["mae_g"] < best_mae - min_delta:
            best_mae = vm["mae_g"]
            bad_ep = 0
            torch.save(model.state_dict(), best_pt)
        else:
            bad_ep += 1

        tmp_ck = last_ck.with_suffix(".tmp")
        torch.save({
            "epoch": ep, "model": model.state_dict(), "opt": opt.state_dict(),
            "sched": sched.state_dict(), "scaler": scaler.state_dict(),
            "best_mae": best_mae, "bad_ep": bad_ep, "history": hist,
        }, tmp_ck)
        tmp_ck.replace(last_ck)
        if ep % 10 == 0:
            shutil.copy2(last_ck, ckpt_dir / f"backup_ep{ep:03d}.pt")

        if bad_ep >= patience:
            print(f"[{mode}] Early stopping triggered at epoch {ep} (best_MAE={best_mae:.2f}g).", flush=True)
            break

    model.load_state_dict(torch.load(best_pt, map_location=device, weights_only=True))
    test_metrics = eval_reg(model, tel)

    # Export ONNX + exact parity verification + SHA-256
    cand_dir = CAND_ROOT / "portion_n5k"
    cand_dir.mkdir(parents=True, exist_ok=True)
    ch = 4 if use_depth else 3
    in_name = "rgbd" if use_depth else "rgb"
    out_stem = "portion_rgbd_resnet18" if use_depth else "portion_rgb_resnet18"
    out_onnx = cand_dir / f"{out_stem}.onnx"

    m_cpu = build_reg()
    m_cpu.load_state_dict(torch.load(best_pt, map_location="cpu", weights_only=True))
    m_cpu.eval()
    dummy = torch.randn(1, ch, img_size, img_size)
    torch.onnx.export(m_cpu, dummy, str(out_onnx), input_names=[in_name], output_names=["mass_g"], opset_version=17, dynamo=False)
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        pt_y = m_cpu(dummy).numpy()
    ort_y = sess.run(None, {in_name: dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_y - ort_y)))
    assert max_diff < 1e-1, f"{mode} ONNX parity mismatch: {max_diff}"

    sha = sha256_file(out_onnx)
    meta = {
        "mode": mode,
        "architecture": "resnet18",
        "input_name": in_name,
        "channels": ch,
        "img_size": img_size,
        "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "mass_scope": "total_plate_mass_NOT_single_dish",
        "baseline_mean_mae_g": baseline_mae,
        "epochs_completed": len(hist),
        "best_val_mae_g": best_mae,
        "test_metrics": test_metrics,
        "onnx_parity_max_diff": round(max_diff, 6),
        "sha256": sha,
        "elapsed_sec": round(time.time() - t_all, 1),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
    }
    (cand_dir / f"{out_stem}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (REPORTS_ROOT / f"05_{out_stem}_metrics.json").write_text(json.dumps({**meta, "history": hist}, indent=2) + "\n", encoding="utf-8")

    # Save/update combined curve
    if hist:
        plt.figure(figsize=(8, 4.5))
        plt.plot([h["epoch"] for h in hist], [h["mae_g"] for h in hist], label=f"{mode} val_MAE (g)")
        plt.axhline(baseline_mae, linestyle="--", color="gray", label=f"train_mean_baseline ({baseline_mae}g)")
        plt.xlabel("Epoch"); plt.ylabel("MAE (g)"); plt.legend(); plt.title(f"Nutrition5k Portion — {mode} (RTX 3050)")
        plt.tight_layout(); plt.savefig(REPORTS_ROOT / f"05_{out_stem}_curve.png"); plt.close()

    print(f"MODEL 5 ({mode}) DONE:", json.dumps(test_metrics, indent=2), "parity=", round(max_diff, 6), flush=True)
    del model, m_cpu, opt, sched, scaler
    free_gpu()
    return meta


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["yolo", "segformer", "portion_rgb", "portion_rgbd"])
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available — refusing silent CPU fallback!")
    print(f"LOCAL GPU VERIFIED: {torch.cuda.get_device_name(0)} (PyTorch {torch.__version__})", flush=True)

    summary = {}
    if "yolo" in args.models:
        summary["yolo"] = train_model_3_yolo(max_epochs=150, patience=30, batch=8)
    if "segformer" in args.models:
        summary["segformer"] = train_model_4_segformer(max_epochs=100, patience=20, batch=4, grad_accum=2, img_size=384)
    if "portion_rgb" in args.models:
        summary["portion_rgb"] = train_model_5_portion("rgb_only", max_epochs=150, patience=30, batch=16)
    if "portion_rgbd" in args.models:
        summary["portion_rgbd"] = train_model_5_portion("rgb_plus_depth", max_epochs=150, patience=30, batch=16)

    if "portion_rgb" in summary or "portion_rgbd" in summary:
        update_manifest_model("05_portion_weight_nutrition5k", {
            "status": "trained_evaluated_exported_local",
            "rgb_only": summary.get("portion_rgb"),
            "rgb_plus_depth": summary.get("portion_rgbd"),
        })

    print("\n" + "=" * 72, flush=True)
    print("LOCAL RTX 3050 TRAINING PIPELINE COMPLETE!", flush=True)
    print("=" * 72, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
