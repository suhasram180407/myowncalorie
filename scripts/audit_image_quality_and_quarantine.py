"""Deep quality audit of existing 19k+ images; generates quarantine manifest (non-destructive)."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
RAW_ROOT = ROOT / "datasets/raw"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def check_one(path: Path) -> dict:
    try:
        sha = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 256), b""):
                sha.update(chunk)
        digest = sha.hexdigest()
        with Image.open(path) as im:
            oriented = ImageOps.exif_transpose(im)
            w, h = oriented.size
            gray = np.asarray(oriented.convert("L").resize((min(256, w), min(256, h))), dtype=np.uint8)
        std = float(gray.std())
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        aspect = max(w / max(1, h), h / max(1, w))
        reasons = []
        if min(w, h) < 100:
            reasons.append("tiny_resolution")
        if std < 6.0:
            reasons.append("blank_or_uniform")
        if aspect > 3.5:
            reasons.append("extreme_aspect_banner")
        if lap_var < 25.0:
            reasons.append("blur_review_candidate")
        return {
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": digest,
            "w": w,
            "h": h,
            "std": round(std, 2),
            "lap_var": round(lap_var, 2),
            "aspect": round(aspect, 2),
            "reasons": reasons,
            "is_rf_aug": ".rf." in path.name,
        }
    except Exception as exc:
        return {
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": None,
            "reasons": [f"corrupt:{type(exc).__name__}"],
            "is_rf_aug": ".rf." in path.name,
        }


def main() -> int:
    # Skip segmentation mask PNGs (ann_dir) and depth_raw.png
    files = []
    for p in sorted(RAW_ROOT.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
            continue
        ps = str(p).replace("\\", "/").lower()
        if "/ann_dir/" in ps or p.name == "depth_raw.png":
            continue
        files.append(p)

    print(f"Auditing {len(files)} RGB image files...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(check_one, files))

    seen_sha: dict[str, str] = {}
    quarantine: list[dict] = []
    reason_counts: Counter = Counter()

    for r in results:
        sha = r.get("sha256")
        flags = list(r["reasons"])
        if sha:
            if sha in seen_sha:
                flags.append("exact_duplicate")
                r["duplicate_of"] = seen_sha[sha]
            else:
                seen_sha[sha] = r["path"]
        if r.get("is_rf_aug"):
            flags.append("roboflow_augmented_variant")
        if flags:
            for fl in flags:
                reason_counts[fl] += 1
            # Severe exclusions (corrupt/tiny/blank/banner/dup) vs soft review flags (blur)
            hard_exclude = any(fl in {"tiny_resolution", "blank_or_uniform", "extreme_aspect_banner", "exact_duplicate"} or fl.startswith("corrupt:") for fl in flags)
            quarantine.append({**r, "reasons": flags, "hard_exclude": hard_exclude})

    out_json = ROOT / "datasets/manifests/quarantine_manifest.json"
    out_json.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "policy": "Non-destructive exclusion manifest; no original dataset files deleted.",
                "total_scanned_rgb": len(results),
                "total_flagged": len(quarantine),
                "hard_exclude_count": sum(1 for q in quarantine if q["hard_exclude"]),
                "reason_counts": dict(reason_counts),
                "entries": quarantine,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    hard_n = sum(1 for q in quarantine if q["hard_exclude"])
    report_lines = [
        "# Image Quality Audit & Quarantine Report — 2026-12-19",
        "",
        f"- **Total RGB images audited:** {len(results)}",
        f"- **Unique SHA-256 checksums:** {len(seen_sha)}",
        f"- **Total flagged entries:** {len(quarantine)}",
        f"- **Hard-exclude (corrupt / tiny / blank / extreme banner / exact duplicate):** {hard_n}",
        "- **Policy:** Non-destructive quarantine manifest (`datasets/manifests/quarantine_manifest.json`). Original dataset files remain intact.",
        "",
        "## Flagged Reason Breakdown",
        "",
        "| Reason | Count | Action |",
        "|---|---:|---|",
    ]
    for reason, cnt in reason_counts.most_common():
        action = "Review (keep grouped)" if reason in {"blur_review_candidate", "roboflow_augmented_variant"} else "Exclude from training"
        report_lines.append(f"| `{reason}` | {cnt} | {action} |")

    (ROOT / "reports/image_quality_audit_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print("QUALITY_AUDIT:", json.dumps({"total_scanned": len(results), "hard_exclude": hard_n, "reasons": dict(reason_counts)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
