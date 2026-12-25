"""Acquire controlled negative (non-food) images and underrepresented South Indian dishes.

Uses Wikimedia Commons API with per-file license verification (CC BY / CC BY-SA / CC0),
SHA-1 check, SHA-256 hash, and polite rate limiting.
"""
from __future__ import annotations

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
API = "https://commons.wikimedia.org/w/api.php"
UA = "MyOwnCalorie-DatasetAcquisition/0.4 (https://github.com/myowncal; food vs non-food & regional dishes)"
ALLOWED_LICENSES = {"CC BY 4.0", "CC BY 3.0", "CC BY 2.0", "CC BY-SA 4.0", "CC BY-SA 3.0", "CC0", "CC0 1.0"}

NEGATIVE_QUERIES = [
    ("people", "portrait smiling person indoors", 4),
    ("furniture", "wooden chair table living room", 4),
    ("electronics", "laptop smartphone desk", 4),
    ("vehicles", "car street parked", 4),
    ("empty_plates", "empty ceramic plate", 4),
    ("kitchen_utensils", "stainless steel spoons forks empty", 4),
    ("scenery", "mountain landscape lake", 4),
]

REGIONAL_QUERIES = [
    ("puttu", "kerala puttu", 4),
    ("kadala_curry", "kadala curry", 4),
    ("avial", "avial kerala", 4),
    ("thoran", "thoran kerala", 4),
    ("bisi_bele_bath", "bisi bele bath", 4),
    ("neer_dosa", "neer dosa", 4),
    ("ragi_mudde", "ragi mudde", 4),
    ("akki_rotti", "akki rotti", 4),
    ("pesarattu", "pesarattu", 4),
    ("pulihora", "pulihora", 4),
    ("gongura", "gongura chutney", 3),
    ("sweet_pongal", "sakkarai pongal", 3),
    ("ven_pongal", "ven pongal", 3),
    ("idiyappam", "idiyappam", 4),
    ("mint_chutney", "mint chutney", 3),
]


def _api_json(params: dict) -> dict:
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=25) as r:
                return json.load(r)
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 503) and attempt < 3:
                time.sleep(2 * (2 ** attempt))
                continue
            raise
    return {}


def _dl_bytes(url: str) -> bytes:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != "upload.wikimedia.org":
        raise ValueError(f"Untrusted host: {url}")
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=35) as r:
        data = r.read(10_000_000)
        if len(data) >= 10_000_000:
            raise ValueError("Exceeds 10MB")
        return data


def _clean(val: str) -> str:
    return html.unescape(re.sub(r"<[^>]*>", " ", val or "")).strip()


def acquire_group(queries: list[tuple[str, str, int]], out_root: Path, manifest_path: Path, kind: str) -> int:
    out_root.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "schema_version": 1,
            "kind": kind,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "images": [],
        }
    seen_ids = {str(x["commons_page_id"]) for x in manifest["images"]}
    cat_counts: dict[str, int] = {}
    for x in manifest["images"]:
        cat_counts[x["category"]] = cat_counts.get(x["category"], 0) + 1

    for cat, query, target_n in queries:
        if cat_counts.get(cat, 0) >= target_n:
            continue
        time.sleep(0.6)
        try:
            s_res = _api_json({"action": "query", "format": "json", "list": "search", "srsearch": query, "srnamespace": "6", "srlimit": "12"})
            titles = [it["title"] for it in s_res.get("query", {}).get("search", [])]
            if not titles:
                print(f"NO_RES {kind}/{cat}", flush=True)
                continue
            time.sleep(0.6)
            i_res = _api_json({"action": "query", "format": "json", "titles": "|".join(titles), "prop": "imageinfo", "iiprop": "url|size|sha1|mime|extmetadata", "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|ImageDescription"})
        except Exception as exc:
            print(f"API_ERR {kind}/{cat}: {exc}", flush=True)
            continue

        for page in i_res.get("query", {}).get("pages", {}).values():
            if cat_counts.get(cat, 0) >= target_n:
                break
            pid = str(page.get("pageid", ""))
            if not pid or pid in seen_ids or "imageinfo" not in page:
                continue
            ii = page["imageinfo"][0]
            mime = ii.get("mime", "")
            if mime not in ("image/jpeg", "image/png", "image/webp") or not (10_000 <= ii.get("size", 0) <= 9_000_000):
                continue
            ext = {k: _clean(v.get("value", "")) for k, v in ii.get("extmetadata", {}).items()}
            lic, artist = ext.get("LicenseShortName", ""), ext.get("Artist", "")
            if lic not in ALLOWED_LICENSES or not artist:
                continue
            suffix = ".jpg" if mime == "image/jpeg" else (".png" if mime == "image/png" else ".webp")
            dest = out_root / cat / f"{pid}{suffix}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                if not dest.exists():
                    time.sleep(0.4)
                    dest.write_bytes(_dl_bytes(ii["url"]))
                raw = dest.read_bytes()
                if ii.get("sha1") and hashlib.sha1(raw).hexdigest() != ii["sha1"]:
                    dest.unlink(missing_ok=True)
                    continue
                with Image.open(dest) as im:
                    im.verify()
                with Image.open(dest) as im:
                    w, h = ImageOps.exif_transpose(im).size
                if min(w, h) < 200:
                    dest.unlink(missing_ok=True)
                    continue
            except Exception as exc:
                dest.unlink(missing_ok=True)
                continue

            rec = {
                "id": f"commons-{kind}-{pid}",
                "commons_page_id": pid,
                "category": cat,
                "kind": kind,
                "image_path": str(dest.relative_to(ROOT)).replace("\\", "/"),
                "creator": artist[:120],
                "license": lic,
                "license_url": ext.get("LicenseUrl", ""),
                "source_file_page": f"https://commons.wikimedia.org/wiki/{urllib.parse.quote(page.get('title', '').replace(' ', '_'))}",
                "width": w,
                "height": h,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
            manifest["images"].append(rec)
            seen_ids.add(pid)
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
            manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"OK {kind}/{cat}: {pid} ({w}x{h}, {lic})", flush=True)
    return len(manifest["images"])


def main() -> int:
    n_neg = acquire_group(
        NEGATIVE_QUERIES,
        ROOT / "datasets/raw/negatives_controlled",
        ROOT / "datasets/manifests/negatives_controlled_manifest.json",
        "non_food",
    )
    n_reg = acquire_group(
        REGIONAL_QUERIES,
        ROOT / "datasets/raw/commons_regional_v2",
        ROOT / "datasets/manifests/commons_regional_v2_manifest.json",
        "regional_food",
    )
    print(f"DONE negatives={n_neg}, regional_v2={n_reg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
