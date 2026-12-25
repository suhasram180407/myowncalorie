"""Kaggle FREE GPU (NvidiaTeslaT4) training script for Model 04 — SegFormer-B0 (FoodSeg103).

Scientific note: FoodSeg103 provides 104-class semantic INGREDIENT masks (0=background, 1..103=ingredients),
NOT individual dish instance masks. Never label these outputs as single-dish instance segmentation.

Resumes automatically from:
  1. /kaggle/working/ckpt_segformer/last_full.pt (same/resumed Kaggle session), OR
  2. /kaggle/input/myowncal-seed-manifests-ckpt/last_full.pt (verified local epoch-4 checkpoint, mIoU=0.1995).

Optional Drive backup via Kaggle Secrets (NEVER hardcode tokens):
  GDRIVE_CLIENT_ID, GDRIVE_CLIENT_SECRET, GDRIVE_REFRESH_TOKEN, GDRIVE_SEG_FOLDER_ID
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

CONFIG: dict[str, Any] = {
    "model": "SegFormer-B0 (nvidia/mit-b0)",
    "dataset": "FoodSeg103 (104-class semantic ingredient masks)",
    "img_size": 384,
    "num_classes": 104,
    "max_epochs": 100,
    "early_stop_patience": 20,
    "min_delta_miou": 1e-4,
    "batch_size": 8,  # matches local 4 x grad_accum=2
    "learning_rate": 6e-5,
    "weight_decay": 1e-2,
    "checkpoint_frequency_epochs": 1,
    "backup_frequency_epochs": 10,
    "seed": 42,
    "max_session_hours": 10.5,
    "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
}

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
CKPT_DIR = WORK / "ckpt_segformer"
EXPORT_DIR = WORK / "export_segformer"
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
        import onnxruntime  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.44.0", "safetensors", "onnx", "onnxruntime"])


def read_secret(name: str) -> str | None:
    val = os.environ.get(name)
    if val:
        return val
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]
        return UserSecretsClient().get_secret(name)
    except Exception:
        return None


def maybe_upload_drive(local_file: Path, folder_secret: str) -> dict[str, Any]:
    folder_id = read_secret(folder_secret)
    cid, csec, rtok = read_secret("GDRIVE_CLIENT_ID"), read_secret("GDRIVE_CLIENT_SECRET"), read_secret("GDRIVE_REFRESH_TOKEN")
    if not (folder_id and cid and csec and rtok):
        return {"uploaded": False, "reason": "drive_secrets_not_configured"}
    try:
        body = urllib.parse.urlencode({
            "client_id": cid, "client_secret": csec, "refresh_token": rtok, "grant_type": "refresh_token"
        }).encode("utf-8")
        with urllib.request.urlopen(urllib.request.Request("https://oauth2.googleapis.com/token", data=body, method="POST"), timeout=20) as resp:
            token = json.loads(resp.read().decode("utf-8")).get("access_token")
        if not token:
            return {"uploaded": False, "reason": "empty_access_token"}
        meta = json.dumps({"name": local_file.name, "parents": [folder_id]}).encode("utf-8")
        boundary = "===MyOwnCalSegBoundary==="
        raw = local_file.read_bytes()
        payload = (
            f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n".encode()
            + meta
            + f"\r\n--{boundary}\r\nContent-Type: application/octet-stream\r\n\r\n".encode()
            + raw
            + f"\r\n--{boundary}--\r\n".encode()
        )
        req = urllib.request.Request(
            "https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&fields=id,name,size,sha256Checksum",
            data=payload,
            method="POST",
            headers={"Authorization": f"Bearer {token}", "Content-Type": f"multipart/related; boundary={boundary}"},
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        ok = int(info.get("size", -1)) == len(raw)
        return {"uploaded": ok, "file_id": info.get("id"), "name": info.get("name"), "size": int(info.get("size", -1))}
    except Exception as exc:
        return {"uploaded": False, "reason": str(exc)}


def locate_assets() -> tuple[Path, Path, Path | None, Path | None]:
    seg_manifest = next(iter(INPUT.rglob("seg_manifest.json")), None)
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
    img_root = None
    for p in INPUT.rglob("00000000.jpg"):
        if "img_dir" in p.parts:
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
    import onnxruntime as ort
    from PIL import Image, ImageOps
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from transformers import SegformerForSemanticSegmentation

    print("CONFIG:", json.dumps(CONFIG, indent=2), flush=True)
    print("Python:", platform.python_version(), "PyTorch:", torch.__version__, flush=True)
    print("CUDA available:", torch.cuda.is_available(), flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU available in Kaggle session — aborting. Check Kaggle phone verification.")
    gpu_name = torch.cuda.get_device_name(0)
    vram_bytes = torch.cuda.get_device_properties(0).total_memory
    print("GPU:", gpu_name, "| VRAM:", vram_bytes, f"({vram_bytes/2**30:.2f} GiB)", flush=True)
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv"], check=False)

    seed = CONFIG["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    img_root, seg_manifest_p, seed_ck, cat_path = locate_assets()
    manifest_hash = sha256_file(seg_manifest_p)
    print(f"[ASSETS] img_root={img_root} manifest={seg_manifest_p} sha256={manifest_hash[:12]} seed_ck={seed_ck} cat={cat_path}", flush=True)

    manifest = json.loads(seg_manifest_p.read_text(encoding="utf-8"))

    def resolve_rel(rel: str) -> Path:
        marker = "Images/"
        if marker in rel:
            cand = img_root / rel[rel.index(marker):]
            if cand.exists():
                return cand
        cand2 = img_root / rel
        if cand2.exists():
            return cand2
        raise FileNotFoundError(f"Missing FoodSeg103 file for {rel} under {img_root}")

    tr_rows = [s for s in manifest["samples"] if s["split"] == "train"]
    va_rows = [s for s in manifest["samples"] if s["split"] in ("val", "test")]
    # Verify disjoint splits
    assert not ({s["image_path"] for s in tr_rows} & {s["image_path"] for s in va_rows}), "Split leakage detected!"
    # Verify physical files exist
    assert all(resolve_rel(s["image_path"]).exists() and resolve_rel(s["mask_path"]).exists() for s in tr_rows)
    assert all(resolve_rel(s["image_path"]).exists() and resolve_rel(s["mask_path"]).exists() for s in va_rows)
    print(f"[DATA] Verified disjoint train={len(tr_rows)} val_test={len(va_rows)} (0 missing)", flush=True)

    img_size = CONFIG["img_size"]
    num_classes = CONFIG["num_classes"]
    batch = CONFIG["batch_size"]
    max_epochs = CONFIG["max_epochs"]
    patience = CONFIG["early_stop_patience"]
    min_delta = CONFIG["min_delta_miou"]

    class FS103Dataset(Dataset):
        def __init__(self, rows: list[dict], augment: bool = False) -> None:
            self.rows = rows
            self.augment = augment
            self.mean = np.array(CONFIG["normalization"]["mean"], dtype=np.float32)
            self.std = np.array(CONFIG["normalization"]["std"], dtype=np.float32)

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int):
            r = self.rows[idx]
            im = ImageOps.exif_transpose(Image.open(resolve_rel(r["image_path"]))).convert("RGB").resize((img_size, img_size), Image.Resampling.BILINEAR)
            mk = Image.open(resolve_rel(r["mask_path"])).resize((img_size, img_size), Image.Resampling.NEAREST)
            if self.augment and random.random() < 0.5:
                im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mk = mk.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            arr = (np.asarray(im, dtype=np.float32) / 255.0 - self.mean) / self.std
            return torch.tensor(arr.transpose(2, 0, 1), dtype=torch.float32), torch.tensor(np.asarray(mk, dtype=np.int64)).clamp(0, num_classes - 1)

    rng = random.Random(seed)
    va_fast = list(va_rows)
    rng.shuffle(va_fast)
    va_fast = va_fast[:400]

    tr_ld = DataLoader(FS103Dataset(tr_rows, augment=True), batch_size=batch, shuffle=True, num_workers=2, pin_memory=True)
    va_fast_ld = DataLoader(FS103Dataset(va_fast, augment=False), batch_size=batch, shuffle=False, num_workers=2, pin_memory=True)
    va_full_ld = DataLoader(FS103Dataset(va_rows, augment=False), batch_size=batch, shuffle=False, num_workers=2, pin_memory=True)

    device = torch.device("cuda")
    model = SegformerForSemanticSegmentation.from_pretrained("nvidia/mit-b0", num_labels=num_classes, ignore_mismatched_sizes=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"], weight_decay=CONFIG["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    last_ck = CKPT_DIR / "last_full.pt"
    best_dir = CKPT_DIR / "best_model"
    start_ep, global_step, best_miou, bad_ep, hist = 1, 0, -1.0, 0, []

    resume_src = last_ck if last_ck.exists() else seed_ck
    if resume_src is not None and resume_src.exists():
        ck = torch.load(resume_src, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        if "sched" in ck:
            sched.load_state_dict(ck["sched"])
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        if "rng_state" in ck:
            try:
                random.setstate(ck["rng_state"]["python"])
                np.random.set_state(ck["rng_state"]["numpy"])
                torch.set_rng_state(ck["rng_state"]["torch_cpu"])
                if "torch_cuda_all" in ck["rng_state"]:
                    torch.cuda.set_rng_state_all(ck["rng_state"]["torch_cuda_all"])
            except Exception as exc:
                print(f"[WARN] RNG restore skipped: {exc}", flush=True)
        start_ep = int(ck["epoch"]) + 1
        global_step = int(ck.get("global_step", ck["epoch"] * len(tr_ld)))
        best_miou = float(ck.get("best_miou", -1.0))
        bad_ep = int(ck.get("bad_ep", 0))
        hist = list(ck.get("history", []))
        print(f"[RESUME] Loaded {resume_src} -> epoch {ck['epoch']} (step={global_step}, best_mIoU={best_miou:.4f}, bad_ep={bad_ep})", flush=True)
        if not (best_dir / "config.json").exists():
            model.save_pretrained(str(best_dir))

    def eval_seg(loader: DataLoader) -> dict[str, Any]:
        model.eval()
        inter = np.zeros(num_classes, dtype=np.float64)
        union = np.zeros(num_classes, dtype=np.float64)
        d_sum = np.zeros(num_classes, dtype=np.float64)
        correct_px = 0
        total_px = 0
        val_loss_sum = 0.0
        n_batches = 0
        with torch.inference_mode():
            for px, lb in loader:
                px_d, lb_d = px.to(device, non_blocking=True), lb.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=True):
                    out = model(pixel_values=px_d, labels=lb_d)
                    logits = F.interpolate(out.logits, size=(img_size, img_size), mode="bilinear", align_corners=False)
                val_loss_sum += float(out.loss.detach())
                n_batches += 1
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
            "val_loss": round(val_loss_sum / max(1, n_batches), 4),
            "miou": round(float((inter[valid] / union[valid]).mean()), 4),
            "dice": round(float((2.0 * inter[valid] / np.maximum(1.0, d_sum[valid])).mean()), 4),
            "pixel_acc": round(float(correct_px / max(1, total_px)), 4),
            "classes_seen": int(valid.sum()),
            "per_class_iou": {str(int(c)): round(float(inter[c] / union[c]), 4) for c in np.where(valid)[0]},
        }

    stopped_for_time = False
    t_all = time.time()
    max_sec = CONFIG["max_session_hours"] * 3600.0
    for ep in range(start_ep, max_epochs + 1):
        if bad_ep >= patience:
            print(f"[EARLY_STOP] Already reached (bad_ep={bad_ep}/{patience}).", flush=True)
            break
        if (time.time() - START_WALL) > max_sec:
            print(f"[SESSION_GUARD] Exiting cleanly at epoch {ep - 1}.", flush=True)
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
            global_step += 1
        sched.step()

        vm = eval_seg(va_fast_ld)
        rec = {
            "epoch": ep,
            "global_step": global_step,
            "train_loss": round(tl / max(1, len(tr_ld)), 4),
            "val_loss": vm["val_loss"],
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

        # Atomic checkpoint save with full resume state (Phase 6 required files)
        ckpt_payload = {
            "epoch": ep,
            "global_step": global_step,
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "scaler": scaler.state_dict(),
            "best_miou": best_miou,
            "bad_ep": bad_ep,
            "history": hist,
            "config": CONFIG,
            "manifest_sha256": manifest_hash,
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda_all": torch.cuda.get_rng_state_all(),
            },
        }
        tmp_ck = last_ck.with_suffix(".tmp")
        torch.save(ckpt_payload, tmp_ck)
        tmp_ck.replace(last_ck)
        shutil.copy2(last_ck, CKPT_DIR / "last_checkpoint.pt")
        if bad_ep == 0:
            shutil.copy2(last_ck, CKPT_DIR / "best_checkpoint.pt")
        if ep % CONFIG["backup_frequency_epochs"] == 0:
            shutil.copy2(last_ck, CKPT_DIR / f"backup_ep{ep:03d}.pt")
            maybe_upload_drive(last_ck, "GDRIVE_SEG_FOLDER_ID")

        import csv as _csv
        with (CKPT_DIR / "metrics_history.csv").open("w", newline="", encoding="utf-8") as cf:
            w = _csv.DictWriter(cf, fieldnames=list(hist[0].keys()))
            w.writeheader()
            w.writerows(hist)
        state_json = {"latest": rec, "best_miou": best_miou, "bad_ep": bad_ep, "stopped_for_time": False, "last_checkpoint_sha256": sha256_file(last_ck)}
        (CKPT_DIR / "training_state.json").write_text(json.dumps(state_json, indent=2) + "\n", encoding="utf-8")
        (CKPT_DIR / "run_manifest.json").write_text(json.dumps({"config": CONFIG, "manifest_sha256": manifest_hash, "gpu": gpu_name, "resumed_from": str(resume_src) if resume_src else None, "epochs_in_history": len(hist)}, indent=2) + "\n", encoding="utf-8")
        (WORK / "04_segformer_progress.json").write_text(json.dumps(state_json, indent=2) + "\n", encoding="utf-8")
        if bad_ep >= patience:
            print(f"[EARLY_STOP] Triggered at epoch {ep} (best_mIoU={best_miou:.4f}).", flush=True)
            break

    if stopped_for_time:
        (WORK / "04_segformer_progress.json").write_text(
            json.dumps({"epochs_completed": len(hist), "best_miou": best_miou, "bad_ep": bad_ep, "stopped_for_time": True}, indent=2),
            encoding="utf-8",
        )
        return 0

    # Full test evaluation on ALL 2,129 test pairs
    best_model = SegformerForSemanticSegmentation.from_pretrained(str(best_dir)).to(device)
    model = best_model
    full_eval = eval_seg(va_full_ld)
    per_class = full_eval.pop("per_class_iou")

    # CPU latency benchmark on best PyTorch model
    best_cpu = SegformerForSemanticSegmentation.from_pretrained(str(best_dir)).cpu().eval()
    dummy = torch.randn(1, 3, img_size, img_size)
    with torch.inference_mode():
        _ = best_cpu(pixel_values=dummy).logits
        t_runs = []
        for _ in range(5):
            t0 = time.perf_counter()
            pt_logits = best_cpu(pixel_values=dummy).logits
            t_runs.append((time.perf_counter() - t0) * 1000.0)
    pt_cpu_ms = round(float(np.median(t_runs)), 2)

    # Export package (PyTorch + safetensors + config + category_id.txt + ONNX + report + SHA-256 manifest)
    if EXPORT_DIR.exists():
        shutil.rmtree(EXPORT_DIR)
    shutil.copytree(best_dir, EXPORT_DIR)
    torch.save(best_cpu.state_dict(), EXPORT_DIR / "segformer_b0_best.pt")
    if cat_path and cat_path.exists():
        shutil.copy2(cat_path, EXPORT_DIR / "category_id.txt")

    onnx_info: dict[str, Any] = {"exported": False}
    try:
        class _SegWrap(nn.Module):
            def __init__(self, m: nn.Module) -> None:
                super().__init__()
                self.m = m
            def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
                return self.m(pixel_values=pixel_values).logits
        onnx_p = EXPORT_DIR / "segformer_b0.onnx"
        torch.onnx.export(_SegWrap(best_cpu), dummy, str(onnx_p), input_names=["pixel_values"], output_names=["logits"], opset_version=17, dynamo=False)
        sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {"pixel_values": dummy.numpy()})[0]
        diff = float(np.max(np.abs(pt_logits.numpy() - ort_out)))
        onnx_info = {"exported": True, "max_abs_diff": round(diff, 6), "sha256": sha256_file(onnx_p), "bytes": onnx_p.stat().st_size}
    except Exception as exc:
        onnx_info = {"exported": False, "error": str(exc)}

    rep: dict[str, Any] = {
        "architecture": CONFIG["model"],
        "platform": "kaggle_free_gpu",
        "gpu": gpu_name,
        "mask_type": "semantic_ingredient_104class_NOT_dish_instances",
        "config": CONFIG,
        "manifest_sha256": manifest_hash,
        "train_n": len(tr_rows),
        "test_n": len(va_rows),
        "epochs_completed": len(hist),
        "best_val_fast_miou": best_miou,
        "full_test_metrics": full_eval,
        "pt_cpu_median_ms": pt_cpu_ms,
        "onnx_export": onnx_info,
        "elapsed_sec": round(time.time() - t_all, 1),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "per_class_iou": per_class,
        "history": hist,
    }
    meta_no_hist = {k: v for k, v in rep.items() if k not in ("history", "per_class_iou")}
    (EXPORT_DIR / "segformer_config.json").write_text(json.dumps(meta_no_hist, indent=2) + "\n", encoding="utf-8")
    (EXPORT_DIR / "metadata.json").write_text(json.dumps(meta_no_hist, indent=2) + "\n", encoding="utf-8")
    (EXPORT_DIR / "metrics.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    (WORK / "04_segformer_metrics.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    if (CKPT_DIR / "metrics_history.csv").exists():
        shutil.copy2(CKPT_DIR / "metrics_history.csv", EXPORT_DIR / "training_history.csv")
    (EXPORT_DIR / "evaluation_report.md").write_text(
        f"# Model 04 — SegFormer-B0 FoodSeg103 Evaluation\n\n"
        f"- **GPU:** {gpu_name}\n- **Epochs completed:** {len(hist)}\n"
        f"- **Best val mIoU (400-img monitor):** {best_miou:.4f}\n"
        f"- **Full test metrics (n={len(va_rows)}):** `{json.dumps(full_eval)}`\n"
        f"- **ONNX export:** `{json.dumps(onnx_info)}`\n"
        f"- **Limitation:** 104-class semantic *ingredient* masks, NOT individual dish instances.\n",
        encoding="utf-8",
    )
    sha_map = {p.name: {"sha256": sha256_file(p), "bytes": p.stat().st_size} for p in sorted(EXPORT_DIR.iterdir()) if p.is_file()}
    (EXPORT_DIR / "sha256_manifest.json").write_text(json.dumps(sha_map, indent=2) + "\n", encoding="utf-8")

    zip_path = WORK / "foodseg103_segformer_b0.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(EXPORT_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(EXPORT_DIR))
    sha = sha256_file(zip_path)
    meta_no_hist["zip_sha256"] = sha
    meta_no_hist["zip_bytes"] = zip_path.stat().st_size
    drive_res = maybe_upload_drive(zip_path, "GDRIVE_SEG_EXPORT_FOLDER_ID")
    meta_no_hist["drive_export"] = drive_res
    (WORK / "04_segformer_export_manifest.json").write_text(json.dumps(meta_no_hist, indent=2) + "\n", encoding="utf-8")

    if hist:
        plt.figure(figsize=(9, 4.5))
        plt.subplot(1, 2, 1)
        plt.plot([h["epoch"] for h in hist], [h["train_loss"] for h in hist], label="train_loss")
        plt.plot([h["epoch"] for h in hist], [h.get("val_loss") for h in hist], label="val_loss")
        plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.title("SegFormer-B0 Loss")
        plt.subplot(1, 2, 2)
        plt.plot([h["epoch"] for h in hist], [h["val_miou"] for h in hist], label="val_mIoU")
        plt.plot([h["epoch"] for h in hist], [h["val_dice"] for h in hist], label="val_Dice")
        plt.plot([h["epoch"] for h in hist], [h["val_pixel_acc"] for h in hist], label="val_pixel_acc", linestyle="--")
        plt.xlabel("Epoch"); plt.ylabel("Score"); plt.legend(); plt.title("SegFormer-B0 Metrics")
        plt.tight_layout(); plt.savefig(WORK / "04_segformer_curve.png"); plt.close()

    print("MODEL 4 COMPLETE:", json.dumps(meta_no_hist, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
