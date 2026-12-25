"""Deep pre-training audit of all 5 task manifests & notebook configurations."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import zipfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "datasets/processed"
OUT_NB = ROOT / "notebooks/cloud_training"
BUNDLES = ROOT / "exports/colab_bundles"


def audit_split_leakage(name: str, rows: list[dict], path_key: str = "image_path", group_key: str | None = None) -> dict:
    by_path: dict[str, set[str]] = {}
    by_group: dict[str, set[str]] = {}
    splits = Counter()
    for r in rows:
        sp = str(r.get("split", "unknown"))
        splits[sp] += 1
        p = str(r.get(path_key, ""))
        by_path.setdefault(p, set()).add(sp)
        if group_key and r.get(group_key):
            by_group.setdefault(str(r[group_key]), set()).add(sp)
    path_leaks = sum(1 for s in by_path.values() if len(s) > 1)
    group_leaks = sum(1 for s in by_group.values() if len(s) > 1)
    return {
        "dataset": name,
        "rows": len(rows),
        "unique_paths": len(by_path),
        "splits": dict(splits),
        "path_leaks_across_splits": path_leaks,
        "group_leaks_across_splits": group_leaks,
    }


def main() -> int:
    print("=== 1. SPLIT LEAKAGE & COMPOSITION AUDIT ===")
    # 1. food_vs_nonfood
    fvn = json.loads((PROC / "food_vs_nonfood/manifest.json").read_text(encoding="utf-8"))
    print(json.dumps(audit_split_leakage("food_vs_nonfood", fvn["samples"]), indent=2))
    print("  label_x_split:", dict(Counter(f"{r['split']}:{r['label']}" for r in fvn["samples"])))
    print("  sources:", dict(Counter(r.get("source") for r in fvn["samples"])))

    # Check if any independent_eval non-food overlaps with food_vs_nonfood train/val!
    indep = json.loads((PROC / "independent_eval/manifest.json").read_text(encoding="utf-8"))
    indep_paths = {r["image_path"] for r in indep["samples"]}
    fvn_trainval = {r["image_path"] for r in fvn["samples"] if r["split"] in ("train", "val")}
    print("  eval_leak_in_fvn_trainval:", len(indep_paths & fvn_trainval))

    # 2. vlm_finetune
    v_tr = [json.loads(l) for l in (PROC / "vlm_finetune/train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v_va = [json.loads(l) for l in (PROC / "vlm_finetune/val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    tr_p = {r["image_path"] for r in v_tr}
    va_p = {r["image_path"] for r in v_va}
    print(json.dumps({
        "dataset": "vlm_finetune",
        "train_rows": len(v_tr),
        "val_rows": len(v_va),
        "unique_train_imgs": len(tr_p),
        "unique_val_imgs": len(va_p),
        "train_val_overlap": len(tr_p & va_p),
        "train_eval_overlap": len(tr_p & indep_paths),
        "val_eval_overlap": len(va_p & indep_paths),
        "train_tasks": dict(Counter(r.get("task") for r in v_tr)),
        "val_tasks": dict(Counter(r.get("task") for r in v_va)),
    }, indent=2))
    # Count dish diversity in vlm_finetune
    dishes = Counter()
    for r in v_tr:
        ans = json.loads(r["messages"][1]["content"][0]["text"])
        if ans.get("is_food") and ans.get("foods"):
            dishes[ans["foods"][0]["name"]] += 1
        else:
            dishes["__NON_FOOD__"] += 1
    print("  vlm_train_unique_dishes:", len(dishes), "top15:", dishes.most_common(15))
    print("  vlm_train_bottom10:", dishes.most_common()[-10:])

    # 3. detection
    det = json.loads((PROC / "detection/manifest.json").read_text(encoding="utf-8"))
    print(json.dumps(audit_split_leakage("detection", det["samples"], group_key="group_id"), indent=2))
    print("  det_sources:", dict(Counter(f"{r['source']}:{r['split']}" for r in det["samples"])))
    # Verify class ID bounds inside detection_bundle.zip
    bad_boxes = 0
    total_boxes = 0
    with zipfile.ZipFile(BUNDLES / "detection_bundle.zip") as zf:
        for nm in zf.namelist():
            if nm.startswith("labels/") and nm.endswith(".txt"):
                for ln in zf.read(nm).decode("utf-8", errors="ignore").splitlines():
                    ps = ln.strip().split()
                    if len(ps) < 5:
                        continue
                    total_boxes += 1
                    try:
                        cid = int(ps[0])
                        vals = [float(v) for v in ps[1:5]]
                        if not (0 <= cid < det["num_classes"]) or any(v < 0 or v > 1 for v in vals):
                            bad_boxes += 1
                    except ValueError:
                        bad_boxes += 1
    print(f"  det_bundle_boxes: total={total_boxes}, invalid={bad_boxes}, num_classes={det['num_classes']}")

    # 4. segmentation
    seg = json.loads((PROC / "segmentation/manifest.json").read_text(encoding="utf-8"))
    print(json.dumps(audit_split_leakage("segmentation", seg["samples"]), indent=2))

    # 5. portion
    por = json.loads((PROC / "portion/manifest.json").read_text(encoding="utf-8"))
    print(json.dumps(audit_split_leakage("portion", por["samples"], path_key="rgb_path", group_key="dish_id"), indent=2))
    masses = [float(r["total_mass_g"]) for r in por["samples"]]
    print(f"  portion_mass_g: min={min(masses):.1f}, median={sorted(masses)[len(masses)//2]:.1f}, max={max(masses):.1f}")

    # 6. independent_eval
    print("  independent_eval_kinds:", dict(Counter(r.get("kind") for r in indep["samples"])))
    print("  independent_eval_sources:", dict(Counter(r.get("source") for r in indep["samples"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
