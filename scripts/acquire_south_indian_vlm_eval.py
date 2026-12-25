"""Resumable, rate-limited Wikimedia Commons acquisition for South Indian VLM eval.

Acquires individually licensed (CC BY / CC BY-SA / CC0) originals disjoint from
existing training/research page IDs. Run with `.venv/Scripts/python.exe -I`.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from PIL import Image, ImageOps

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "datasets/raw/vlm_south_indian_eval_20261217"
MANIFEST = ROOT / "datasets/manifests/vlm_south_indian_eval_manifest.json"
API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "MyOwnCalorie-Research/0.2 (https://github.com/myowncal; educational food nutrition benchmark)"

ALLOWED_LICENSES = {
    "CC BY 4.0",
    "CC BY 3.0",
    "CC BY 2.0",
    "CC BY-SA 4.0",
    "CC BY-SA 3.0",
    "CC0",
    "CC0 1.0",
}

QUERIES = [
    ("medu_vada", "medu vada", 2),
    ("masala_dosa", "masala dosa", 2),
    ("uttapam", "uttapam", 2),
    ("ven_pongal", "ven pongal", 2),
    ("rava_upma", "upma south indian", 2),
    ("carrot_poriyal", "carrot poriyal", 2),
    ("beans_poriyal", "beans poriyal", 2),
    ("sambar", "sambar south indian", 2),
    ("rasam", "rasam soup indian", 2),
    ("poori", "poori masala", 2),
    ("chapati", "chapati plate", 2),
    ("coconut_chutney", "coconut chutney", 2),
    ("empty_plate", "empty dinner plate", 2),
]


def _request_json(params: dict) -> dict:
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(5):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 503) and attempt < 4:
                wait = min(30, 3 * (2 ** attempt))
                print(f"Rate-limited ({exc.code}), sleeping {wait}s...", flush=True)
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("Exceeded retry budget")


def _download_bytes(url: str) -> bytes:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != "upload.wikimedia.org":
        raise ValueError(f"Untrusted host: {url}")
    for attempt in range(4):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read(14_000_000)
                if len(data) >= 14_000_000:
                    raise ValueError("File exceeds 14MB limit")
                return data
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 503) and attempt < 3:
                time.sleep(min(30, 4 * (2 ** attempt)))
                continue
            raise
    raise RuntimeError("Exceeded download retry budget")


def _clean(value: str) -> str:
    return html.unescape(re.sub(r"<[^>]*>", " ", value or "")).strip()


def _existing_page_ids() -> set[str]:
    ids: set[str] = set()
    csv_path = ROOT / "datasets/manifests/commons_food_research.csv"
    if csv_path.exists():
        with csv_path.open(encoding="utf-8", newline="") as f:
            ids.update(str(r["commons_page_id"]) for r in csv.DictReader(f) if r.get("commons_page_id"))
    for name in ("commons_sharealike_plan.json", "commons_sharealike_plan_reviewed.json"):
        p = ROOT / "datasets/manifests" / name
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            ids.update(str(x["commons_page_id"]) for x in data.get("images", []))
    vlm_m = ROOT / "datasets/manifests/vlm_benchmark_manifest.json"
    if vlm_m.exists():
        data = json.loads(vlm_m.read_text(encoding="utf-8"))
        ids.update(str(x["commons_page_id"]) for x in data.get("images", []))
    return ids


def _compute_dhash(path: Path) -> tuple[int, int, str]:
    with Image.open(path) as im:
        im.verify()
    with Image.open(path) as im:
        oriented = ImageOps.exif_transpose(im)
        oriented.load()
        w, h = oriented.size
        if w < 200 or h < 200:
            raise ValueError(f"Image too small: {w}x{h}")
        gray = oriented.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        vals = list(gray.getdata())
        bits = 0
        for row in range(8):
            for col in range(8):
                bits = (bits << 1) | (vals[row * 9 + col] > vals[row * 9 + col + 1])
        return w, h, f"{bits:016x}"


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    else:
        manifest = {
            "schema_version": 1,
            "name": "South Indian & Negative VLM Evaluation Set (Wikimedia Commons)",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "purpose": "Representative South Indian VLM benchmarking; disjoint from training page IDs",
            "images": [],
        }

    existing_ids = _existing_page_ids() | {str(x["commons_page_id"]) for x in manifest["images"]}
    by_category = {}
    for img in manifest["images"]:
        by_category[img["target_category"]] = by_category.get(img["target_category"], 0) + 1

    for target_cat, query, target_n in QUERIES:
        if by_category.get(target_cat, 0) >= target_n:
            continue
        time.sleep(1.2)
        try:
            search_res = _request_json({
                "action": "query",
                "format": "json",
                "list": "search",
                "srsearch": f"filetype:bitmap {query}",
                "srnamespace": "6",
                "srlimit": "12",
            })
        except Exception as exc:
            print(f"NETWORK_ERR search {target_cat}: {exc}", flush=True)
            break
        titles = [item["title"] for item in search_res.get("query", {}).get("search", [])]
        if not titles:
            print(f"NO_SEARCH_RESULTS {target_cat}", flush=True)
            continue
        time.sleep(1.0)
        try:
            info_res = _request_json({
                "action": "query",
                "format": "json",
                "titles": "|".join(titles),
                "prop": "imageinfo",
                "iiprop": "url|size|sha1|mime|extmetadata",
                "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|ImageDescription",
            })
        except Exception as exc:
            print(f"NETWORK_ERR info {target_cat}: {exc}", flush=True)
            break
        pages = list(info_res.get("query", {}).get("pages", {}).values())
        for page in pages:
            if by_category.get(target_cat, 0) >= target_n:
                break
            page_id = str(page.get("pageid", ""))
            if not page_id or page_id in existing_ids or "imageinfo" not in page:
                continue
            ii = page["imageinfo"][0]
            mime = ii.get("mime", "")
            if mime not in ("image/jpeg", "image/png", "image/webp"):
                continue
            size = ii.get("size", 0)
            if not (10_000 <= size <= 12_000_000):
                continue
            ext = {k: _clean(v.get("value", "")) for k, v in ii.get("extmetadata", {}).items()}
            lic = ext.get("LicenseShortName", "")
            artist = ext.get("Artist", "")
            if lic not in ALLOWED_LICENSES or not artist:
                continue
            ext_suffix = ".jpg" if mime == "image/jpeg" else (".png" if mime == "image/png" else ".webp")
            dest = RAW_DIR / page_id / f"original{ext_suffix}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                if not dest.exists():
                    time.sleep(0.8)
                    raw_bytes = _download_bytes(ii["url"])
                    dest.write_bytes(raw_bytes)
                sha1 = hashlib.sha1(dest.read_bytes()).hexdigest()
                if ii.get("sha1") and sha1 != ii["sha1"]:
                    dest.unlink(missing_ok=True)
                    continue
                sha256 = hashlib.sha256(dest.read_bytes()).hexdigest()
                w, h, dhash = _compute_dhash(dest)
            except Exception as exc:
                print(f"SKIP {page_id} ({target_cat}): {exc}", flush=True)
                dest.unlink(missing_ok=True)
                continue

            rec = {
                "id": f"commons-si-{page_id}",
                "commons_page_id": page_id,
                "target_category": target_cat,
                "kind": "non_food" if target_cat == "empty_plate" else "food",
                "image_path": str(dest.relative_to(ROOT)).replace("\\", "/"),
                "file_title": page.get("title", ""),
                "source_file_page": f"https://commons.wikimedia.org/wiki/{urllib.parse.quote(page.get('title', '').replace(' ', '_'))}",
                "creator": artist[:120],
                "license": lic,
                "license_url": ext.get("LicenseUrl", ""),
                "source_description": ext.get("ImageDescription", "")[:240],
                "width": w,
                "height": h,
                "bytes": dest.stat().st_size,
                "sha256": sha256,
                "dhash": dhash,
                "acquired_utc": datetime.now(timezone.utc).isoformat(),
            }
            manifest["images"].append(rec)
            existing_ids.add(page_id)
            by_category[target_cat] = by_category.get(target_cat, 0) + 1
            manifest["updated_utc"] = datetime.now(timezone.utc).isoformat()
            MANIFEST.parent.mkdir(parents=True, exist_ok=True)
            MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"ACQUIRED {target_cat}: {rec['id']} ({w}x{h}, {lic})", flush=True)

    manifest["updated_utc"] = datetime.now(timezone.utc).isoformat()
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"TOTAL_IMAGES: {len(manifest['images'])} -> {MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
