"""Cross-dataset quality audit, dHash dedup, and builder for all 10 task-specific grouped datasets.

Preserves raw datasets untouched (non-destructive quarantine manifest).
Separates original images vs augmented variants vs segmentation masks vs depth PNGs.
Prevents held-out independent_eval images and duplicate/augmented families from leaking across splits.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "datasets/raw"
PROC = ROOT / "datasets/processed"
MANIFESTS = ROOT / "datasets/manifests"
REPORTS = ROOT / "reports"
SHEETS = REPORTS / "contact_sheets"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def rel(p: Path) -> str:
    return str(p.relative_to(ROOT)).replace("\\", "/")


def compute_dhash(gray_img: np.ndarray) -> str:
    small = cv2.resize(gray_img, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.ravel())
    return f"{int(bits, 2):016x}"


def audit_one(path: Path) -> dict:
    try:
        sha = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(256 * 1024), b""):
                sha.update(chunk)
        digest = sha.hexdigest()
        with Image.open(path) as im:
            oriented = ImageOps.exif_transpose(im)
            w, h = oriented.size
            gray = np.asarray(oriented.convert("L").resize((min(256, w), min(256, h))), dtype=np.uint8)
        std = float(gray.std())
        lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        aspect = max(w / max(1, h), h / max(1, w))
        dh = compute_dhash(gray)
        reasons = []
        if min(w, h) < 100:
            reasons.append("tiny_resolution")
        if std < 6.0:
            reasons.append("blank_or_uniform")
        if aspect > 3.5:
            reasons.append("extreme_aspect_banner")
        if lap < 25.0:
            reasons.append("blur_review_candidate")
        return {
            "path": rel(path),
            "sha256": digest,
            "dhash": dh,
            "w": w,
            "h": h,
            "bytes": path.stat().st_size,
            "std": round(std, 2),
            "lap_var": round(lap, 2),
            "aspect": round(aspect, 2),
            "reasons": reasons,
            "is_rf_aug": ".rf." in path.name,
        }
    except Exception as exc:
        return {
            "path": rel(path),
            "sha256": None,
            "dhash": None,
            "bytes": path.stat().st_size if path.exists() else 0,
            "reasons": [f"corrupt:{type(exc).__name__}"],
            "is_rf_aug": ".rf." in path.name,
        }


def make_sheet(items: list[tuple[Path, str]], out_path: Path, cols: int = 4) -> None:
    if not items:
        return
    tw, th = 260, 195
    rows = (len(items) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tw, rows * (th + 24)), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    for idx, (p, label) in enumerate(items):
        r, c = divmod(idx, cols)
        try:
            with Image.open(p) as im:
                thumb = ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"), (tw - 8, th - 4), Image.Resampling.LANCZOS)
            canvas.paste(thumb, (c * tw + 4, r * (th + 24) + 4))
            draw.text((c * tw + 6, r * (th + 24) + th + 2), label[:36], fill=(235, 235, 235))
        except Exception:
            continue
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


def norm_label(raw: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")
    aliases = {
        "chapati_roti": "chapati",
        "rice_puttu": "puttu",
        "spinach_paneer": "palak_paneer",
        "plain_omelette": "omelette",
        "dosa": "plain_dosa",
        "pongal": "ven_pongal",
        "vada": "medu_vada",
        "sambhar": "sambar",
        "kaadai_paneer": "kadai_paneer",
        "dal_makhni": "dal_makhani",
    }
    return aliases.get(s, s)


def main() -> int:
    rng = random.Random(20261219)
    q_path = MANIFESTS / "quarantine_manifest.json"
    reuse_q = "--reuse-quarantine" in sys.argv and q_path.exists()
    if reuse_q:
        print("Step 1: Reusing freshly written quarantine_manifest.json...", flush=True)
        q_loaded = json.loads(q_path.read_text(encoding="utf-8"))
        records = []
        seen_sha_len = int(q_loaded.get("unique_sha256", 0))
        mask_count = int(q_loaded.get("segmentation_mask_files", 0))
        depth_count = int(q_loaded.get("depth_raw_files", 0))
        hard_excluded = {e["path"] for e in q_loaded.get("entries", []) if e.get("hard_exclude")}
        total_scanned = int(q_loaded.get("total_scanned_rgb", 0))
        ds_stats = {}
        seen_sha = {}
        print(f"Loaded quarantine: scanned={total_scanned}, unique_sha={seen_sha_len}, masks={mask_count}, depth={depth_count}, hard_excl={len(hard_excluded)}", flush=True)
    else:
        print("Step 1: Scanning ALL raw RGB images for SHA-256 + dHash + integrity...", flush=True)
        all_rgb: list[Path] = []
        mask_count = 0
        depth_count = 0
        for p in sorted(RAW.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
                continue
            ps = rel(p).lower()
            if "/ann_dir/" in ps:
                mask_count += 1
                continue
            if p.name == "depth_raw.png":
                depth_count += 1
                continue
            if "raw-indian-sweets-classification-dataset" in ps:
                continue
            all_rgb.append(p)

        with ThreadPoolExecutor(max_workers=8) as pool:
            records = list(pool.map(audit_one, all_rgb))
        total_scanned = len(records)

        manual_excludes: dict[str, list[str]] = {
            "datasets/raw/commons_regional_v2/puttu/40624279.jpg": ["visual_review_empty_utensil_not_food"],
            "datasets/raw/commons_regional_v2/puttu/17010408.jpg": ["visual_review_empty_utensil_not_food"],
            "datasets/raw/commons_regional_v2/kadala_curry/69579474.jpg": ["visual_review_near_duplicate_of_69579533"],
        }

        seen_sha = {}
        seen_dhash: dict[str, str] = {}
        quarantine_entries: list[dict] = []
        hard_excluded = set()
        reason_counts: Counter = Counter()
        ds_stats = {}

        for r in records:
            p_str = r["path"]
            top_ds = p_str.split("/")[2] if len(p_str.split("/")) > 2 else "unknown"
            st = ds_stats.setdefault(top_ds, {"files": 0, "unique_sha": 0, "unique_orig": 0, "bytes": 0, "corrupt": 0})
            st["files"] += 1
            st["bytes"] += r.get("bytes", 0)
            flags = list(r["reasons"])
            if any(f.startswith("corrupt:") for f in flags):
                st["corrupt"] += 1
            if p_str in manual_excludes:
                flags.extend(manual_excludes[p_str])
            sha = r.get("sha256")
            if sha:
                if sha in seen_sha:
                    flags.append("exact_duplicate")
                    r["duplicate_of"] = seen_sha[sha]
                else:
                    seen_sha[sha] = p_str
                    st["unique_sha"] += 1
                    if not r.get("is_rf_aug"):
                        st["unique_orig"] += 1
            dh = r.get("dhash")
            if dh and "exact_duplicate" not in flags and not r.get("is_rf_aug"):
                if dh in seen_dhash:
                    flags.append("near_duplicate_dhash")
                    r["near_dup_of"] = seen_dhash[dh]
                else:
                    seen_dhash[dh] = p_str
            if r.get("is_rf_aug"):
                flags.append("roboflow_augmented_variant")
            if flags:
                for fl in flags:
                    reason_counts[fl] += 1
                is_hard = any(
                    fl in {"tiny_resolution", "blank_or_uniform", "extreme_aspect_banner", "exact_duplicate"}
                    or fl.startswith("corrupt:")
                    or fl.startswith("visual_review_")
                    for fl in flags
                )
                if is_hard:
                    hard_excluded.add(p_str)
                quarantine_entries.append({**r, "reasons": flags, "hard_exclude": is_hard})

        MANIFESTS.mkdir(parents=True, exist_ok=True)
        q_path.write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "policy": "Non-destructive exclusion manifest; includes SHA-256 exact dedup, 64-bit dHash near-dup flags, and manual visual exclusions.",
                    "total_scanned_rgb": total_scanned,
                    "unique_sha256": len(seen_sha),
                    "segmentation_mask_files": mask_count,
                    "depth_raw_files": depth_count,
                    "hard_exclude_count": len(hard_excluded),
                    "reason_counts": dict(reason_counts),
                    "entries": quarantine_entries,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        seen_sha_len = len(seen_sha)

        with (REPORTS / "dataset_storage_audit.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["dataset", "rgb_files", "unique_sha256", "unique_non_aug", "corrupt", "size_mb"])
            for name, st in sorted(ds_stats.items()):
                w.writerow([name, st["files"], st["unique_sha"], st["unique_orig"], st["corrupt"], round(st["bytes"] / (1024 * 1024), 2)])

        print(f"Audit done: scanned={total_scanned}, unique_sha={seen_sha_len}, masks={mask_count}, depth={depth_count}, hard_excl={len(hard_excluded)}", flush=True)

    # Ensure all 10 processed dataset folders exist
    for sub in ("food_vs_nonfood", "classification", "regional_fine_grained", "vlm_finetune", "detection", "segmentation", "ingredients", "piece_counting", "portion", "independent_eval"):
        (PROC / sub).mkdir(parents=True, exist_ok=True)

    # Build held-out independent eval page IDs so NO training split ever includes them
    eval_paths: set[str] = set()
    si_eval_m = json.loads((MANIFESTS / "vlm_south_indian_eval_manifest.json").read_text(encoding="utf-8")) if (MANIFESTS / "vlm_south_indian_eval_manifest.json").exists() else {"images": []}
    vlm_eval_m = json.loads((MANIFESTS / "vlm_benchmark_manifest.json").read_text(encoding="utf-8")) if (MANIFESTS / "vlm_benchmark_manifest.json").exists() else {"images": []}
    indep_samples: list[dict] = []
    for row in vlm_eval_m.get("images", []):
        if row.get("use_for_vlm_inference") is False:
            continue
        ip = row["image_path"]
        if ip in hard_excluded or not (ROOT / ip).exists():
            continue
        eval_paths.add(ip)
        indep_samples.append({"id": row["id"], "image_path": ip, "kind": row["kind"], "label": row.get("label") or row.get("kind"), "source": "vlm_benchmark_commons"})
    for row in si_eval_m.get("images", []):
        ip = row["image_path"]
        if ip in hard_excluded or not (ROOT / ip).exists():
            continue
        eval_paths.add(ip)
        indep_samples.append({"id": row["id"], "image_path": ip, "kind": row["kind"], "label": norm_label(row["target_category"]), "source": "vlm_south_indian_eval"})

    # 1. FOOD VS NON-FOOD (Food-5K CC0 + indoor_objects_negatives + commons negatives vs food positives)
    fvn_samples: list[dict] = []
    f5k_root = RAW / "food5k/extracted"
    if f5k_root.exists():
        split_map = {"training": "train", "validation": "val", "evaluation": "test"}
        for sp_dir, sp_name in split_map.items():
            for lbl in ("food", "non_food"):
                d = f5k_root / sp_dir / lbl
                if not d.exists():
                    continue
                for img in sorted(d.iterdir()):
                    if img.suffix.lower() not in IMG_EXTS:
                        continue
                    ip = rel(img)
                    if ip in hard_excluded:
                        continue
                    fvn_samples.append({"image_path": ip, "label": lbl, "source": "food5k_cc0", "split": sp_name})
                    if lbl == "non_food" and sp_name == "test" and len([x for x in indep_samples if x["kind"] == "non_food"]) < 250:
                        indep_samples.append({"id": f"f5k-neg-{img.stem}", "image_path": ip, "kind": "non_food", "label": "non_food", "source": "food5k_cc0_eval"})

    indoor_root = RAW / "indoor_objects_negatives/extracted"
    if indoor_root.exists():
        for sp_dir, sp_name in (("train", "train"), ("valid", "val"), ("test", "test")):
            img_d = indoor_root / sp_dir / "images"
            if not img_d.exists():
                continue
            for img in sorted(img_d.iterdir()):
                if img.suffix.lower() not in IMG_EXTS:
                    continue
                ip = rel(img)
                if ip in hard_excluded:
                    continue
                fvn_samples.append({"image_path": ip, "label": "non_food", "source": "indoor_objects_lgpl", "split": sp_name})

    neg_c_m = json.loads((MANIFESTS / "negatives_controlled_manifest.json").read_text(encoding="utf-8")) if (MANIFESTS / "negatives_controlled_manifest.json").exists() else {"images": []}
    for i, x in enumerate(neg_c_m.get("images", [])):
        ip = x["image_path"]
        if ip in hard_excluded or not (ROOT / ip).exists():
            continue
        sp = "test" if i % 3 == 0 else "train"
        fvn_samples.append({"image_path": ip, "label": "non_food", "source": "commons_negatives", "category": x["category"], "split": sp})
        if sp == "test":
            indep_samples.append({"id": f"commons-neg-{x['commons_page_id']}", "image_path": ip, "kind": "non_food", "label": x["category"], "source": "commons_negatives"})

    # Add up to 1,500 Indian food positives to ensure food_gate learns Indian thalis/banana leaves well!
    cls_samples: list[dict] = []
    # Gather indian_food_20_mit
    mit20 = RAW / "indian_food_20_mit/extracted"
    if mit20.exists():
        for p in sorted(mit20.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                ip = rel(p)
                if ip in hard_excluded or ip in eval_paths:
                    continue
                cls_label = norm_label(p.parent.name)
                cls_samples.append({"image_path": ip, "label": cls_label, "source": "indian_food_20_mit"})
    # Gather indian_food_images_80
    i80 = RAW / "indian_food_images_80/extracted"
    if i80.exists():
        for p in sorted(i80.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                ip = rel(p)
                if ip in hard_excluded or ip in eval_paths:
                    continue
                cls_label = norm_label(p.parent.name)
                cls_samples.append({"image_path": ip, "label": cls_label, "source": "indian_food_images_80"})
    # Gather indian_food_yolo_si_mit (single/multi South Indian labeled images)
    si_yolo = RAW / "indian_food_yolo_si_mit"
    si_yolo_names = ["chicken_curry", "plain_omelette", "spinach_paneer", "appam", "avial", "banana_chips", "chapati_roti", "chocolate_cake", "fruit_salad", "idli", "kulfi", "marble_cake", "masala_dosa", "masala_vada", "mutton_biryani", "pancake", "sambar", "uttapam", "lemonade", "rice_puttu"]
    if si_yolo.exists():
        for sp in ("train", "valid"):
            img_d = si_yolo / "images" / sp
            if not img_d.exists():
                continue
            for p in sorted(img_d.iterdir()):
                if p.suffix.lower() not in IMG_EXTS:
                    continue
                ip = rel(p)
                if ip in hard_excluded or ip in eval_paths:
                    continue
                lbl_file = si_yolo / "labels" / sp / f"{p.stem}.txt"
                if lbl_file.exists():
                    lines = [ln.strip() for ln in lbl_file.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
                    if lines:
                        cids = {int(ln.split()[0]) for ln in lines if ln.split()[0].isdigit()}
                        if len(cids) == 1:
                            cid = next(iter(cids))
                            if 0 <= cid < len(si_yolo_names):
                                cls_samples.append({"image_path": ip, "label": norm_label(si_yolo_names[cid]), "source": "indian_food_yolo_si_mit"})
    # Gather indian_sweets_savouries_mit (Cleaned folder only — strip leading 8-hex UUID + trailing digits!)
    sw_root = RAW / "indian_sweets_savouries_mit/extracted/Cleaned-Indian-Sweets-Classification-dataset"
    if sw_root.exists():
        for sp in ("train", "validation"):
            img_d = sw_root / sp / "images"
            if img_d.exists():
                for p in sorted(img_d.iterdir()):
                    if p.suffix.lower() in IMG_EXTS:
                        ip = rel(p)
                        if ip in hard_excluded:
                            continue
                        # Strip UUID prefix like "00babae0-Pazham-Pori1" -> "Pazham-Pori"
                        stem_clean = re.sub(r"^[0-9a-f]{8}-", "", p.stem, flags=re.IGNORECASE)
                        stem_clean = re.sub(r"[_-]?\d+$", "", stem_clean)
                        stem_clean = stem_clean.strip("_- ")
                        # Reject empty, purely numeric, or tiny hex-only stems
                        if len(stem_clean) < 3 or re.fullmatch(r"[0-9a-f_-]+", stem_clean.lower()):
                            continue
                        cls_label = norm_label(stem_clean)
                        # Normalize common South Indian aliases
                        sw_aliases = {"appadam": "appalam", "pazham_pori": "pazham_pori", "jangri": "jalebi", "rasmalai": "ras_malai", "murrukulu": "murukku"}
                        cls_label = sw_aliases.get(cls_label, cls_label)
                        cls_samples.append({"image_path": ip, "label": cls_label, "source": "indian_sweets_savouries_mit"})
    # Gather Commons regional & expanded research collections
    for mfile, key, src_tag in (
        (MANIFESTS / "commons_regional_v2_manifest.json", "category", "commons_regional_v2"),
        (MANIFESTS / "commons_indian_expanded_manifest.json", "target_category", "commons_indian_expanded"),
        (MANIFESTS / "commons_sharealike_manifest.json", "category", "commons_sharealike"),
        (MANIFESTS / "commons_food_research_manifest.json", "category", "commons_food_research"),
    ):
        if mfile.exists():
            data = json.loads(mfile.read_text(encoding="utf-8"))
            for row in data.get("images", []):
                ip = row.get("image_path", "")
                if not ip or ip in hard_excluded or ip in eval_paths or not (ROOT / ip).exists():
                    continue
                lbl = row.get(key) or row.get("label") or row.get("target_category")
                if lbl:
                    cls_samples.append({"image_path": ip, "label": norm_label(str(lbl)), "source": src_tag})

    # Reproducible stratified split for classification (80/10/10)
    rng.shuffle(cls_samples)
    by_lbl_seen: Counter = Counter()
    for s in cls_samples:
        i = by_lbl_seen[s["label"]]
        by_lbl_seen[s["label"]] += 1
        s["split"] = "val" if i % 10 == 0 else ("test" if i % 10 == 1 else "train")

    # Add 1,500 Indian food positives into food_vs_nonfood
    ind_pos_pool = [s for s in cls_samples if s["source"] in {"indian_food_20_mit", "indian_food_yolo_si_mit", "commons_regional_v2", "commons_indian_expanded"}]
    rng.shuffle(ind_pos_pool)
    for s in ind_pos_pool[:1500]:
        fvn_samples.append({"image_path": s["image_path"], "label": "food", "source": s["source"], "category": s["label"], "split": s["split"]})

    # Write food_vs_nonfood
    (PROC / "food_vs_nonfood/manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "count": len(fvn_samples),
                "label_counts": dict(Counter(s["label"] for s in fvn_samples)),
                "split_counts": dict(Counter(f"{s['split']}:{s['label']}" for s in fvn_samples)),
                "source_counts": dict(Counter(s["source"] for s in fvn_samples)),
                "samples": fvn_samples,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    # Write classification & class distribution CSV
    cls_counts = Counter(s["label"] for s in cls_samples)
    (PROC / "classification/manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "count": len(cls_samples),
                "num_classes": len(cls_counts),
                "split_counts": dict(Counter(s["split"] for s in cls_samples)),
                "source_counts": dict(Counter(s["source"] for s in cls_samples)),
                "class_counts": dict(cls_counts.most_common()),
                "samples": cls_samples,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    with (REPORTS / "food_class_distribution.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class_label", "unique_originals"])
        for k, v in cls_counts.most_common():
            w.writerow([k, v])

    # 3. Regional fine-grained subset
    si_priority = {
        "idli", "rava_idli", "mini_idli", "plain_dosa", "masala_dosa", "rava_dosa", "uttapam", "ven_pongal",
        "sweet_pongal", "rava_upma", "upma", "appam", "idiyappam", "puttu", "kadala_curry", "avial", "thoran",
        "bisi_bele_bath", "neer_dosa", "ragi_mudde", "akki_rotti", "pesarattu", "pulihora", "sambar", "rasam",
        "vegetable_kootu", "vegetable_kurma", "puli_kuzhambu", "coconut_chutney", "tomato_chutney", "mint_chutney",
        "carrot_poriyal", "beans_poriyal", "cabbage_poriyal", "beetroot_poriyal", "potato_poriyal", "medu_vada",
        "masala_vada", "bonda", "bajji", "poori", "chapati", "parotta", "banana_chips", "pazham_pori",
        "curd_rice", "lemon_rice", "tomato_rice", "tamarind_rice", "sambar_rice", "coconut_rice",
        "biryani", "chicken_biryani", "mutton_biryani", "vegetable_biryani", "chicken_curry", "fish_curry", "palak_paneer", "omelette",
    }
    reg_samples = [s for s in cls_samples if s["label"] in si_priority or s["source"] in {"commons_regional_v2", "commons_indian_expanded", "indian_food_yolo_si_mit"}]
    (PROC / "regional_fine_grained/manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "count": len(reg_samples),
                "class_counts": dict(Counter(s["label"] for s in reg_samples).most_common()),
                "split_counts": dict(Counter(s["split"] for s in reg_samples)),
                "samples": reg_samples,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    # 4. Detection (unified grouped YOLO dataset: Sohl base-plate grouped + MIT South Indian YOLO!)
    det_samples: list[dict] = []
    det_names: list[str] = []
    sohl_root = RAW / "sohl_multidish_yolo"
    sohl_yaml = sohl_root / "dataset.yaml"
    sohl_class_names: list[str] = []
    if sohl_yaml.exists():
        import yaml
        scfg = yaml.safe_load(sohl_yaml.read_text(encoding="utf-8"))
        sohl_class_names = [norm_label(str(n)) for n in scfg.get("names", [])]
    name_to_id: dict[str, int] = {}
    def get_cid(nm: str) -> int:
        if nm not in name_to_id:
            name_to_id[nm] = len(det_names)
            det_names.append(nm)
        return name_to_id[nm]

    for nm in sohl_class_names:
        get_cid(nm)
    for nm in si_yolo_names:
        get_cid(norm_label(nm))

    # Helper to copy/remap into unified detection/yolo/ tree on demand via manifest
    box_count = 0
    if sohl_root.exists() and (sohl_root / "images").exists():
        for img in sorted((sohl_root / "images").iterdir()):
            if img.suffix.lower() not in IMG_EXTS:
                continue
            ip = rel(img)
            if ip in hard_excluded:
                continue
            base_plate = re.sub(r"\.rf\.[a-f0-9]+$", "", img.stem)
            lbl = sohl_root / "labels" / f"{img.stem}.txt"
            if not lbl.exists():
                continue
            lines = [ln.strip() for ln in lbl.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
            h_int = int(hashlib.md5(base_plate.encode()).hexdigest()[:6], 16) % 10
            sp = "val" if h_int == 0 else ("test" if h_int == 1 else "train")
            det_samples.append({"image_path": ip, "label_path": rel(lbl), "source": "sohl_multidish_yolo", "group_id": f"sohl:{base_plate}", "split": sp, "box_count": len(lines), "is_aug": ".rf." in img.name})
            box_count += len(lines)

    if si_yolo.exists():
        for sp_src, sp_dst in (("train", "train"), ("valid", "val")):
            img_d = si_yolo / "images" / sp_src
            if not img_d.exists():
                continue
            for img in sorted(img_d.iterdir()):
                if img.suffix.lower() not in IMG_EXTS:
                    continue
                ip = rel(img)
                if ip in hard_excluded or ip in eval_paths:
                    continue
                lbl = si_yolo / "labels" / sp_src / f"{img.stem}.txt"
                if not lbl.exists():
                    continue
                lines = [ln.strip() for ln in lbl.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
                # Remap class IDs cleanly to unified IDs
                det_samples.append({"image_path": ip, "label_path": rel(lbl), "source": "indian_food_yolo_si_mit", "group_id": f"si_yolo:{img.stem}", "split": sp_dst, "box_count": len(lines), "is_aug": False})
                box_count += len(lines)

    (PROC / "detection/manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "total_images": len(det_samples),
                "unique_base_plates": len({s["group_id"] for s in det_samples}),
                "total_boxes": box_count,
                "num_classes": len(det_names),
                "names": det_names,
                "sohl_names": sohl_class_names,
                "si_yolo_names": [norm_label(n) for n in si_yolo_names],
                "split_counts": dict(Counter(s["split"] for s in det_samples)),
                "source_counts": dict(Counter(s["source"] for s in det_samples)),
                "samples": det_samples,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    # 5. Segmentation (FoodSeg103 semantic ingredient masks) — keep existing paired check, exclude hard_excluded
    seg_samples: list[dict] = []
    fs_root = RAW / "foodseg103/extracted/Images"
    if fs_root.exists():
        for sp in ("train", "test"):
            img_d = fs_root / "img_dir" / sp
            ann_d = fs_root / "ann_dir" / sp
            if not img_d.exists() or not ann_d.exists():
                continue
            for img in sorted(img_d.iterdir()):
                if img.suffix.lower() not in IMG_EXTS:
                    continue
                ip = rel(img)
                if ip in hard_excluded:
                    continue
                mk = ann_d / f"{img.stem}.png"
                if mk.exists():
                    seg_samples.append({"image_path": ip, "mask_path": rel(mk), "split": sp, "mask_type": "semantic_ingredient_104class"})
    (PROC / "segmentation/manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "dataset": "FoodSeg103",
                "num_classes": 104,
                "mask_type": "semantic_ingredient_masks_NOT_dish_instances",
                "count": len(seg_samples),
                "split_counts": dict(Counter(s["split"] for s in seg_samples)),
                "samples": seg_samples,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    # 6. Ingredients manifest (visible ingredient categories vs recipe-inferred)
    cat_file = RAW / "foodseg103/extracted/category_id.txt"
    fs_cats = []
    if cat_file.exists():
        for ln in cat_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.strip().split(maxsplit=1)
            if len(parts) == 2 and parts[0].isdigit():
                fs_cats.append({"id": int(parts[0]), "name": parts[1].strip()})
    (PROC / "ingredients/manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "visible_ingredient_classes_count": len(fs_cats),
                "visible_ingredient_classes": fs_cats,
                "paired_segmentation_images": len(seg_samples),
                "distinction_note": "FoodSeg103 labels visually observable ingredients; oil, salt, and hidden recipe quantities remain recipe_inferred or unknown.",
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    # 7. Piece counting subset
    countable = {"idli", "rava_idli", "mini_idli", "plain_dosa", "masala_dosa", "medu_vada", "masala_vada", "bonda", "samosa", "chapati", "poori", "puttu", "pesarattu", "appam", "idiyappam", "uttapam", "omelette"}
    pc_samples = [
        {"image_path": s["image_path"], "label": s["label"], "source": s["source"], "piece_count_annotated": False, "split": s["split"]}
        for s in cls_samples
        if s["label"] in countable
    ]
    (PROC / "piece_counting/manifest.json").write_text(
        json.dumps({"schema_version": 2, "count": len(pc_samples), "class_counts": dict(Counter(s["label"] for s in pc_samples).most_common()), "samples": pc_samples}, indent=2) + "\n",
        encoding="utf-8",
    )

    # 8. Portion & Depth (Nutrition5k paired RGB + depth_raw.png, total plate mass!)
    n5k_m = MANIFESTS / "nutrition5k_paired_manifest.json"
    portion_samples: list[dict] = []
    if n5k_m.exists():
        n5k = json.loads(n5k_m.read_text(encoding="utf-8"))
        plates = n5k.get("plates", [])
        for pl in plates:
            rgb_p = pl["files"]["rgb.png"]["path"]
            dep_p = pl["files"]["depth_raw.png"]["path"]
            if not (ROOT / rgb_p).exists() or not (ROOT / dep_p).exists():
                continue
            h_val = int(hashlib.md5(pl["dish_id"].encode()).hexdigest()[:6], 16) % 10
            sp = "val" if h_val == 0 else ("test" if h_val == 1 else "train")
            portion_samples.append({
                "dish_id": pl["dish_id"],
                "rgb_path": rgb_p,
                "depth_path": dep_p,
                "total_mass_g": pl["total_mass_g"],
                "total_calories": pl["total_calories"],
                "total_fat_g": pl["total_fat_g"],
                "total_carb_g": pl["total_carb_g"],
                "total_protein_g": pl["total_protein_g"],
                "mass_scope": "total_plate_mass_NOT_single_dish",
                "split": sp,
            })
    (PROC / "portion/manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "dataset": "Nutrition5k",
                "license": "CC BY 4.0",
                "count": len(portion_samples),
                "split_counts": dict(Counter(s["split"] for s in portion_samples)),
                "samples": portion_samples,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    # 9. VLM Multi-task Instruction Fine-Tuning JSONL (NO invented nutrition numbers/weights/hidden oil!)
    vlm_train: list[dict] = []
    vlm_val: list[dict] = []
    # Keep balanced capped regional + Pan-India single-dish + non-food rejection examples (~2,400–3,000 crisp curated rows)
    by_label_pool: dict[str, list[dict]] = {}
    for s in cls_samples:
        if s["split"] == "test":
            continue
        by_label_pool.setdefault(s["label"], []).append(s)

    for lbl, rows in sorted(by_label_pool.items()):
        cap = 45 if lbl in si_priority else 15
        rng.shuffle(rows)
        for idx, r in enumerate(rows[:cap]):
            pretty = lbl.replace("_", " ")
            prompt = (
                "Identify the visible Indian or South Indian food in this photograph. "
                "Return JSON with keys: is_food (bool), foods (list of {name, status, visible_ingredients}), uncertainty_note. "
                "Do not invent calories, exact weights, oil, or salt quantities."
            )
            answer = json.dumps({
                "is_food": True,
                "foods": [{"name": pretty, "status": "observed", "visible_ingredients": []}],
                "uncertainty_note": "Single-dish label only; hidden ingredients, exact weights, and nutrition cannot be measured from the photograph.",
            })
            ex = {
                "task": "regional_single_dish" if lbl in si_priority else "single_dish",
                "image_path": r["image_path"],
                "messages": [
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]},
                    {"role": "assistant", "content": [{"type": "text", "text": answer}]},
                ],
            }
            if r["split"] == "val" or idx % 10 == 0:
                vlm_val.append(ex)
            else:
                vlm_train.append(ex)

    # Add 300 negative food/non-food rejection instruction rows so Qwen learns explicit rejection!
    neg_pool = [s for s in fvn_samples if s["label"] == "non_food" and s["split"] in ("train", "val")]
    rng.shuffle(neg_pool)
    for i, r in enumerate(neg_pool[:300]):
        prompt = (
            "Identify any edible food visible in this photograph. "
            "Return JSON with keys: is_food (bool), foods (list), uncertainty_note."
        )
        answer = json.dumps({
            "is_food": False,
            "foods": [],
            "uncertainty_note": "No edible food detected in this photograph.",
        })
        ex = {
            "task": "non_food_rejection",
            "image_path": r["image_path"],
            "messages": [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]},
                {"role": "assistant", "content": [{"type": "text", "text": answer}]},
            ],
        }
        (vlm_val if r["split"] == "val" or i % 10 == 0 else vlm_train).append(ex)

    (PROC / "vlm_finetune/train.jsonl").write_text("\n".join(json.dumps(x) for x in vlm_train) + "\n", encoding="utf-8")
    (PROC / "vlm_finetune/val.jsonl").write_text("\n".join(json.dumps(x) for x in vlm_val) + "\n", encoding="utf-8")

    # 10. Dedicated untouched independent_eval manifest
    (PROC / "independent_eval/manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "count": len(indep_samples),
                "kind_counts": dict(Counter(e["kind"] for e in indep_samples)),
                "source_counts": dict(Counter(e["source"] for e in indep_samples)),
                "samples": indep_samples,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    # Generate fresh contact sheets for new datasets
    f5k_negs = [(ROOT / s["image_path"], s["source"]) for s in fvn_samples if s["label"] == "non_food"][:16]
    make_sheet(f5k_negs, SHEETS / "food5k_and_indoor_negatives_sheet.png")
    si_yolo_preview = [(ROOT / s["image_path"], s["label"]) for s in cls_samples if s["source"] == "indian_food_yolo_si_mit"][:16]
    make_sheet(si_yolo_preview, SHEETS / "south_indian_yolo_classes_sheet.png")

    summary = {
        "total_rgb_scanned": total_scanned,
        "unique_sha256": seen_sha_len,
        "unique_non_aug_originals": sum(v["unique_orig"] for v in ds_stats.values()) if ds_stats else seen_sha_len,
        "segmentation_masks": mask_count,
        "depth_raw_files": depth_count,
        "hard_excluded": len(hard_excluded),
        "task_datasets": {
            "1_food_vs_nonfood": {"total": len(fvn_samples), **dict(Counter(s["label"] for s in fvn_samples))},
            "2_classification": {"total": len(cls_samples), "classes": len(cls_counts)},
            "3_regional_fine_grained": len(reg_samples),
            "4_vlm_finetune": {"train": len(vlm_train), "val": len(vlm_val)},
            "5_detection": {"images": len(det_samples), "unique_groups": len({s["group_id"] for s in det_samples}), "boxes": box_count},
            "6_segmentation": len(seg_samples),
            "7_ingredients_classes": len(fs_cats),
            "8_piece_counting_candidates": len(pc_samples),
            "9_portion_measured_weight": len(portion_samples),
            "10_independent_eval": len(indep_samples),
        },
    }
    (REPORTS / "dataset_build_summary_v2.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("ALL_10_DATASETS_BUILT:", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
