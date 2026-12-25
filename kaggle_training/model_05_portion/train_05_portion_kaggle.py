"""Kaggle FREE GPU (NvidiaTeslaT4) training script for Model 05 — ResNet-18 Portion Regression (Nutrition5k).

CRITICAL SCIENTIFIC LIMITATION:
  Nutrition5k labels represent TOTAL PLATE MASS (g), NOT independently measured individual-dish mass.
  Never claim this model predicts validated individual-dish weight.

Reads `portion_manifest.json` from `suhasramm/myowncal-seed-manifests-ckpt` and fetches the exact 3,473
paired `rgb.png` + `depth_raw.png` plates from Google Research's official public GCS bucket:
  https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset/imagery/realsense_overhead/

Trains both variants sequentially:
  1. rgb_only       -> portion_rgb_resnet18.{onnx,json}
  2. rgb_plus_depth -> portion_rgbd_resnet18.{onnx,json}
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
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
from pathlib import Path
from typing import Any

CONFIG: dict[str, Any] = {
    "model": "ResNet-18 (ImageNet pretrained; 4-ch adapted for RGB+D)",
    "dataset": "Nutrition5k (3,473 paired RGB + depth_raw plates)",
    "mass_scope": "total_plate_mass_NOT_single_dish",
    "img_size": 224,
    "max_epochs": 150,
    "early_stop_patience": 30,
    "min_delta_mae_g": 0.05,
    "batch_size": 32,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "loss": "SmoothL1Loss",
    "checkpoint_frequency_epochs": 1,
    "backup_frequency_epochs": 10,
    "seed": 42,
    "max_session_hours": 10.5,
    "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
}

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
DATA_ROOT = WORK / "data_n5k"
CKPT_ROOT = WORK / "ckpt_portion"
EXPORT_DIR = WORK / "export_portion"
GCS_MEDIA = "https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset/imagery/realsense_overhead/"
DATA_ROOT.mkdir(parents=True, exist_ok=True)
CKPT_ROOT.mkdir(parents=True, exist_ok=True)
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
        import onnxruntime  # noqa: F401
        import onnx  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime"])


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
        raw = local_file.read_bytes()
        meta = json.dumps({"name": local_file.name, "parents": [folder_id]}).encode("utf-8")
        boundary = "===MyOwnCalPortionBoundary==="
        payload = (
            f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n".encode()
            + meta
            + f"\r\n--{boundary}\r\nContent-Type: application/octet-stream\r\n\r\n".encode()
            + raw
            + f"\r\n--{boundary}--\r\n".encode()
        )
        req = urllib.request.Request(
            "https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&fields=id,name,size",
            data=payload, method="POST",
            headers={"Authorization": f"Bearer {token}", "Content-Type": f"multipart/related; boundary={boundary}"},
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        return {"uploaded": int(info.get("size", -1)) == len(raw), "file_id": info.get("id"), "name": info.get("name")}
    except Exception as exc:
        return {"uploaded": False, "reason": str(exc)}


def locate_portion_manifest() -> Path:
    p = next(iter(INPUT.rglob("portion_manifest.json")), None)
    if p is not None:
        return p
    for cand in INPUT.rglob("manifest.json"):
        try:
            m = json.loads(cand.read_text(encoding="utf-8"))
            if "nutrition5k" in str(m.get("dataset", "")).lower():
                return cand
        except Exception:
            pass
    raise FileNotFoundError(f"Could not find portion_manifest.json under {INPUT}")


def download_one(dish_id: str, fname: str) -> tuple[bool, str]:
    dst = DATA_ROOT / dish_id / fname
    if dst.exists() and dst.stat().st_size > 100:
        return True, "cached"
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"{GCS_MEDIA}{dish_id}/{fname}"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "MyOwnCalorie-Kaggle/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            if len(data) < 100:
                raise RuntimeError(f"Short read {len(data)}")
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(dst)
            return True, "ok"
        except Exception as exc:
            if attempt == 2:
                return False, f"{dish_id}/{fname}: {exc}"
            time.sleep(0.5 * (attempt + 1))
    return False, "unreachable"


def fetch_n5k_pairs(samples: list[dict]) -> list[dict]:
    t0 = time.time()
    tasks = [(s["dish_id"], fn) for s in samples for fn in ("rgb.png", "depth_raw.png")]
    ok_set: set[tuple[str, str]] = set()
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=24) as pool:
        futs = {pool.submit(download_one, did, fn): (did, fn) for did, fn in tasks}
        for done, fut in enumerate(as_completed(futs), 1):
            did, fn = futs[fut]
            ok, msg = fut.result()
            if ok:
                ok_set.add((did, fn))
            else:
                failures.append(msg)
            if done % 1000 == 0 or done == len(tasks):
                print(f"[GCS] {done}/{len(tasks)} fetched ({len(failures)} failures, {time.time() - t0:.1f}s)", flush=True)
    if failures:
        print(f"[GCS] Sample failures: {failures[:5]}", flush=True)
    kept = [s for s in samples if (s["dish_id"], "rgb.png") in ok_set and (s["dish_id"], "depth_raw.png") in ok_set]
    print(f"[DATA] Verified paired RGB+depth plates: {len(kept)}/{len(samples)}", flush=True)
    return kept


def main() -> int:
    import torch
    print("CONFIG:", json.dumps(CONFIG, indent=2), flush=True)
    print("Python:", platform.python_version(), "PyTorch:", torch.__version__, flush=True)
    print("CUDA available:", torch.cuda.is_available(), flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU available in Kaggle session — aborting. Check Kaggle phone verification.")
    gpu_name = torch.cuda.get_device_name(0)
    vram_bytes = torch.cuda.get_device_properties(0).total_memory
    print("GPU:", gpu_name, "| VRAM:", vram_bytes, f"({vram_bytes/2**30:.2f} GiB)", flush=True)
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv"], check=False)

    ensure_deps()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import onnxruntime as ort
    from PIL import Image, ImageOps
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision import models

    manifest_p = locate_portion_manifest()
    manifest_hash = sha256_file(manifest_p)
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    samples = fetch_n5k_pairs(manifest["samples"])
    assert len(samples) >= 3000, f"Too few Nutrition5k pairs fetched: {len(samples)}"

    tr = [s for s in samples if s["split"] == "train"]
    va = [s for s in samples if s["split"] == "val"]
    te = [s for s in samples if s["split"] == "test"]
    assert not ({s["dish_id"] for s in tr} & {s["dish_id"] for s in va}), "train/val leakage!"
    assert not ({s["dish_id"] for s in tr} & {s["dish_id"] for s in te}), "train/test leakage!"
    print(f"[SPLIT] Disjoint train={len(tr)} val={len(va)} test={len(te)}", flush=True)

    mean = np.array(CONFIG["normalization"]["mean"], dtype=np.float32)
    std = np.array(CONFIG["normalization"]["std"], dtype=np.float32)
    img_size = CONFIG["img_size"]

    class N5KDataset(Dataset):
        def __init__(self, rows: list[dict], use_depth: bool, augment: bool) -> None:
            self.rows = rows
            self.use_depth = use_depth
            self.augment = augment

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int):
            r = self.rows[idx]
            did = r["dish_id"]
            im = ImageOps.exif_transpose(Image.open(DATA_ROOT / did / "rgb.png")).convert("RGB").resize((img_size, img_size), Image.Resampling.BILINEAR)
            flip = self.augment and random.random() < 0.5
            if flip:
                im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            rgb = (np.asarray(im, dtype=np.float32) / 255.0 - mean) / std
            if self.use_depth:
                dm = Image.open(DATA_ROOT / did / "depth_raw.png").resize((img_size, img_size), Image.Resampling.NEAREST)
                if flip:
                    dm = dm.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                d = np.clip(np.asarray(dm, dtype=np.float32) / 10000.0, 0.0, 1.0)[..., None]
                x = np.concatenate([rgb, d], axis=-1)
            else:
                x = rgb
            return torch.tensor(x.transpose(2, 0, 1), dtype=torch.float32), torch.tensor([float(r["total_mass_g"])], dtype=torch.float32)

    def run_variant(mode: str) -> dict[str, Any]:
        use_depth = (mode == "rgb_plus_depth")
        seed = CONFIG["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        device = torch.device("cuda")
        max_epochs = CONFIG["max_epochs"]
        patience = CONFIG["early_stop_patience"]

        tr_mean = float(np.mean([s["total_mass_g"] for s in tr]))
        te_y = np.array([s["total_mass_g"] for s in te], dtype=np.float64)
        baseline_mae = round(float(np.mean(np.abs(te_y - tr_mean))), 2)

        tl = DataLoader(N5KDataset(tr, use_depth, augment=True), batch_size=CONFIG["batch_size"], shuffle=True, num_workers=2, pin_memory=True)
        vl = DataLoader(N5KDataset(va, use_depth, augment=False), batch_size=CONFIG["batch_size"], shuffle=False, num_workers=2, pin_memory=True)
        tel = DataLoader(N5KDataset(te, use_depth, augment=False), batch_size=CONFIG["batch_size"], shuffle=False, num_workers=2, pin_memory=True)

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

        loss_fn = nn.SmoothL1Loss()

        def eval_reg(m: nn.Module, ld: DataLoader) -> dict[str, Any]:
            m.eval()
            ys, ps = [], []
            vloss_sum, nb = 0.0, 0
            with torch.inference_mode():
                for x, y in ld:
                    pred = m(x.to(device, non_blocking=True))
                    vloss_sum += float(loss_fn(pred, y.to(device, non_blocking=True)).detach())
                    nb += 1
                    ps.extend(pred.cpu().numpy().ravel().tolist())
                    ys.extend(y.numpy().ravel().tolist())
            ys_a, ps_a = np.array(ys, dtype=np.float64), np.array(ps, dtype=np.float64)
            err = np.abs(ps_a - ys_a)
            ss_res = float(np.sum((ys_a - ps_a) ** 2))
            ss_tot = float(np.sum((ys_a - ys_a.mean()) ** 2))
            qs = np.quantile(ys_a, [0.25, 0.5, 0.75])
            q_mae = {
                f"q{i+1}": round(float(err[mask].mean()), 2)
                for i, mask in enumerate([ys_a <= qs[0], (ys_a > qs[0]) & (ys_a <= qs[1]), (ys_a > qs[1]) & (ys_a <= qs[2]), ys_a > qs[2]])
                if mask.any()
            }
            return {
                "val_loss": round(vloss_sum / max(1, nb), 3),
                "mae_g": round(float(err.mean()), 2),
                "rmse_g": round(float(np.sqrt(((ps_a - ys_a) ** 2).mean())), 2),
                "r2": round(float(1.0 - ss_res / max(1e-8, ss_tot)), 4),
                "mape_pct": round(float((err / np.maximum(1.0, ys_a)).mean() * 100.0), 2),
                "residual_std_g": round(float((ps_a - ys_a).std()), 2),
                "quartile_mae_g": q_mae,
            }

        ckpt_dir = CKPT_ROOT / mode
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        last_ck = ckpt_dir / "last_full.pt"
        best_pt = ckpt_dir / "best.pt"

        model = build_reg().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"], weight_decay=CONFIG["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=True)

        start_ep, global_step, best_mae, bad_ep, hist = 1, 0, 1e9, 0, []
        if last_ck.exists():
            ck = torch.load(last_ck, map_location=device, weights_only=False)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            if "scaler" in ck:
                scaler.load_state_dict(ck["scaler"])
            start_ep = int(ck["epoch"]) + 1
            global_step = int(ck.get("global_step", ck["epoch"] * len(tl)))
            best_mae = float(ck["best_mae"])
            bad_ep = int(ck.get("bad_ep", 0))
            hist = list(ck.get("history", []))
            print(f"[{mode}] Resumed from epoch {ck['epoch']} (best_MAE={best_mae:.2f}g)", flush=True)

        t_all = time.time()
        max_sec = CONFIG["max_session_hours"] * 3600.0
        for ep in range(start_ep, max_epochs + 1):
            if bad_ep >= patience:
                break
            if (time.time() - START_WALL) > max_sec:
                return {"status": "stopped_for_time", "epoch": ep - 1, "best_val_mae_g": best_mae}
            t0 = time.time()
            model.train()
            tl_sum = 0.0
            for x, y in tl:
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=True):
                    loss = loss_fn(model(x.to(device, non_blocking=True)), y.to(device, non_blocking=True))
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                tl_sum += float(loss.detach())
                global_step += 1
            sched.step()
            vm = eval_reg(model, vl)
            rec = {"epoch": ep, "global_step": global_step, "train_loss": round(tl_sum / max(1, len(tl)), 3), **vm, "sec": round(time.time() - t0, 1)}
            hist.append(rec)
            if ep == 1 or ep % 5 == 0 or ep == max_epochs:
                print(f"[{mode}] ep={ep} loss={rec['train_loss']} val_MAE={vm['mae_g']}g rmse={vm['rmse_g']}g r2={vm['r2']} ({rec['sec']}s)", flush=True)

            if vm["mae_g"] < best_mae - CONFIG["min_delta_mae_g"]:
                best_mae = vm["mae_g"]
                bad_ep = 0
                torch.save(model.state_dict(), best_pt)
            else:
                bad_ep += 1

            tmp_ck = last_ck.with_suffix(".tmp")
            torch.save({
                "epoch": ep, "global_step": global_step, "model": model.state_dict(),
                "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                "best_mae": best_mae, "bad_ep": bad_ep, "history": hist, "config": CONFIG,
                "manifest_sha256": manifest_hash,
                "rng_state": {
                    "python": random.getstate(), "numpy": np.random.get_state(),
                    "torch_cpu": torch.get_rng_state(), "torch_cuda_all": torch.cuda.get_rng_state_all(),
                },
            }, tmp_ck)
            tmp_ck.replace(last_ck)
            shutil.copy2(last_ck, ckpt_dir / "last_checkpoint.pt")
            if bad_ep == 0:
                shutil.copy2(last_ck, ckpt_dir / "best_checkpoint.pt")
            if ep % CONFIG["backup_frequency_epochs"] == 0:
                shutil.copy2(last_ck, ckpt_dir / f"backup_ep{ep:03d}.pt")
            import csv as _csv
            with (ckpt_dir / "metrics_history.csv").open("w", newline="", encoding="utf-8") as cf:
                w = _csv.DictWriter(cf, fieldnames=list(hist[0].keys()))
                w.writeheader()
                w.writerows(hist)
            (ckpt_dir / "training_state.json").write_text(json.dumps({"epoch": ep, "best_mae_g": best_mae, "bad_ep": bad_ep, "last_checkpoint_sha256": sha256_file(last_ck)}, indent=2) + "\n", encoding="utf-8")
            (ckpt_dir / "run_manifest.json").write_text(json.dumps({"mode": mode, "config": CONFIG, "manifest_sha256": manifest_hash, "gpu": gpu_name}, indent=2) + "\n", encoding="utf-8")

        model.load_state_dict(torch.load(best_pt, map_location=device, weights_only=True))
        test_metrics = eval_reg(model, tel)

        ch = 4 if use_depth else 3
        in_name = "rgbd" if use_depth else "rgb"
        out_stem = "portion_rgbd_resnet18" if use_depth else "portion_rgb_resnet18"
        out_onnx = EXPORT_DIR / f"{out_stem}.onnx"
        shutil.copy2(best_pt, EXPORT_DIR / f"{out_stem}.pt")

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
        t_runs = []
        for _ in range(10):
            t0 = time.perf_counter()
            _ = sess.run(None, {in_name: dummy.numpy()})
            t_runs.append((time.perf_counter() - t0) * 1000.0)

        sha = sha256_file(out_onnx)
        meta: dict[str, Any] = {
            "mode": mode,
            "platform": "kaggle_free_gpu",
            "gpu": gpu_name,
            "architecture": "resnet18",
            "input_name": in_name,
            "channels": ch,
            "img_size": img_size,
            "normalization": CONFIG["normalization"],
            "mass_scope": "total_plate_mass_NOT_single_dish",
            "manifest_sha256": manifest_hash,
            "baseline_mean_mae_g": baseline_mae,
            "epochs_completed": len(hist),
            "best_val_mae_g": best_mae,
            "test_metrics": test_metrics,
            "onnx_parity_max_diff": round(max_diff, 6),
            "cpu_median_ms": round(float(np.median(t_runs)), 2),
            "sha256": sha,
            "bytes": out_onnx.stat().st_size,
            "elapsed_sec": round(time.time() - t_all, 1),
            "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        }
        (EXPORT_DIR / f"{out_stem}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        (WORK / f"05_{out_stem}_metrics.json").write_text(json.dumps({**meta, "history": hist}, indent=2) + "\n", encoding="utf-8")
        meta["drive_export"] = maybe_upload_drive(out_onnx, "GDRIVE_PORTION_EXPORT_FOLDER_ID")

        if hist:
            plt.figure(figsize=(8, 4.5))
            plt.plot([h["epoch"] for h in hist], [h["mae_g"] for h in hist], label=f"{mode} val_MAE (g)")
            plt.axhline(baseline_mae, linestyle="--", color="gray", label=f"train_mean_baseline ({baseline_mae}g)")
            plt.xlabel("Epoch"); plt.ylabel("MAE (g)"); plt.legend()
            plt.title(f"Nutrition5k Portion — {mode} (Kaggle T4)")
            plt.tight_layout(); plt.savefig(WORK / f"05_{out_stem}_curve.png"); plt.close()

        print(f"MODEL 5 ({mode}) COMPLETE:", json.dumps(meta, indent=2), flush=True)
        del model, m_cpu, opt, sched, scaler
        gc.collect()
        torch.cuda.empty_cache()
        return meta

    rgb_res = run_variant("rgb_only")
    rgbd_res = run_variant("rgb_plus_depth")
    summary = {
        "mass_scope": "total_plate_mass_NOT_single_dish",
        "rgb_only": rgb_res,
        "rgb_plus_depth": rgbd_res,
        "comparison": {
            "rgb_test_mae_g": rgb_res.get("test_metrics", {}).get("mae_g"),
            "rgbd_test_mae_g": rgbd_res.get("test_metrics", {}).get("mae_g"),
            "rgb_test_rmse_g": rgb_res.get("test_metrics", {}).get("rmse_g"),
            "rgbd_test_rmse_g": rgbd_res.get("test_metrics", {}).get("rmse_g"),
            "rgb_test_r2": rgb_res.get("test_metrics", {}).get("r2"),
            "rgbd_test_r2": rgbd_res.get("test_metrics", {}).get("r2"),
        },
    }
    (EXPORT_DIR / "portion_config.json").write_text(json.dumps(CONFIG, indent=2) + "\n", encoding="utf-8")
    (EXPORT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (EXPORT_DIR / "evaluation_report.md").write_text(
        f"# Model 05 — Nutrition5k Portion Regression Evaluation\n\n"
        f"- **CRITICAL LIMITATION:** Total plate mass (g), NOT independently validated single-dish weight.\n"
        f"- **RGB test:** `{json.dumps(rgb_res.get('test_metrics'))}`\n"
        f"- **RGB+D test:** `{json.dumps(rgbd_res.get('test_metrics'))}`\n",
        encoding="utf-8",
    )
    sha_map = {p.name: {"sha256": sha256_file(p), "bytes": p.stat().st_size} for p in sorted(EXPORT_DIR.iterdir()) if p.is_file()}
    (EXPORT_DIR / "sha256_manifest.json").write_text(json.dumps(sha_map, indent=2) + "\n", encoding="utf-8")
    (WORK / "05_portion_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("MODEL 5 BOTH VARIANTS DONE!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
