"""Acquire expanded, license-verified South Indian food photos from Wikimedia Commons.

Saves originals into datasets/raw/commons_indian_expanded/ and records full
provenance in datasets/manifests/commons_indian_expanded_manifest.json.
Strictly excludes any page IDs in held-out evaluation manifests.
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
RAW_DIR = ROOT / "datasets/raw/commons_indian_expanded"
MANIFEST = ROOT / "datasets/manifests/commons_indian_expanded_manifest.json"
API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "MyOwnCalorie-Research/0.3 (https://github.com/myowncal; Indian food dataset)"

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
    ("uttapam", "uttapam", 4),
    ("ven_pongal", "pongal dish", 4),
    ("rava_upma", "upma", 4),
    ("poori", "poori", 4),
    ("bonda", "bonda snack", 4),
    ("beans_poriyal", "beans poriyal", 3),
    ("cabbage_poriyal", "cabbage poriyal", 3),
    ("beetroot_poriyal", "beetroot poriyal", 3),
    ("curd_rice", "curd rice", 4),
    ("lemon_rice", "lemon rice", 4),
    ("coconut_chutney", "coconut chutney", 4),
    ("tomato_chutney", "tomato chutney", 4),
    ("vegetable_biryani", "vegetable biryani", 4),
    ("appam", "appam", 4),
    ("idiyappam", "idiyappam", 4),
]


def _request_json(params: dict) -> dict:
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(4):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 503) and attempt < 3:
                time.sleep(min(20, 2 * (2 ** attempt)))
                continue
            raise
    raise RuntimeError("Exceeded retry budget")


def _download_bytes(url: str) -> bytes:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != "upload.wikimedia.org":
        raise ValueError(f"Untrusted host: {url}")
    for attempt in range(3):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=35) as resp:
                data = resp.read(12_000_000)
                if len(data) >= 12_000_000:
                    raise ValueError("File exceeds 12MB limit")
                return data
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 503) and attempt < 2:
                time.sleep(3 * (2 ** attempt))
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
    for name in (
        "commons_sharealike_plan.json",
        "commons_sharealike_plan_reviewed.json",
        "vlm_benchmark_manifest.json",
        "vlm_south_indian_eval_manifest.json",
    ):
        p = ROOT / "datasets/manifests" / name
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            ids.update(str(x["commons_page_id"]) for x in data.get("images", []) if x.get("commons_page_id"))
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
            "name": "Expanded South Indian Wikimedia Commons Training Pool",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "purpose": "Training/validation expansion for South Indian food classes; disjoint from held-out eval",
            "images": [],
        }

    existing_ids = _existing_page_ids() | {str(x["commons_page_id"]) for x in manifest["images"]}
    by_category: dict[str, int] = {}
    for img in manifest["images"]:
        by_category[img["target_category"]] = by_category.get(img["target_category"], 0) + 1

    for target_cat, query, target_n in QUERIES:
        if by_category.get(target_cat, 0) >= target_n:
            continue
        time.sleep(0.8)
        try:
            search_res = _request_json({
                "action": "query",
                "format": "json",
                "list": "search",
                "srsearch": query,
                "srnamespace": "6",
                "srlimit": "15",
            })
        except Exception as exc:
            print(f"NETWORK_ERR search {target_cat}: {exc}", flush=True)
            continue
        titles = [item["title"] for item in search_res.get("query", {}).get("search", [])]
        if not titles:
            print(f"NO_RESULTS {target_cat}", flush=True)
            continue
        time.sleep(0.8)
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
            continue

        for page in info_res.get("query", {}).get("pages", {}).values():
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
            if not (10_000 <= size <= 10_000_000):
                continue
            ext = {k: _clean(v.get("value", "")) for k, v in ii.get("extmetadata", {}).items()}
            lic = ext.get("LicenseShortName", "")
            artist = ext.get("Artist", "")
            if lic not in ALLOWED_LICENSES or not artist:
                continue
            ext_suffix = ".jpg" if mime == "image/jpeg" else (".png" if mime == "image/png" else ".webp")
            dest = RAW_DIR / target_cat / f"{page_id}{ext_suffix}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                if not dest.exists():
                    time.sleep(0.5)
                    dest.write_bytes(_download_bytes(ii["url"]))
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
                "id": f"commons-exp-{page_id}",
                "commons_page_id": page_id,
                "target_category": target_cat,
                "image_path": str(dest.relative_to(ROOT)).replace("\\", "/"),
                "file_title": page.get("title", ""),
                "source_file_page": f"https://commons.wikimedia.org/wiki/{urllib.parse.quote(page.get('title', '').replace(' ', '_'))}",
                "creator": artist[:120],
                "creator_group_id": "creator:" + hashlib.sha256(artist.encode("utf-8")).hexdigest()[:12],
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
            MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"ACQUIRED {target_cat}: {rec['id']} ({w}x{h}, {lic})", flush=True)

    print(f"TOTAL_EXPANDED_IMAGES: {len(manifest['images'])} -> {MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
