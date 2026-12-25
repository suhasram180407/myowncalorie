"""Acquire a small, individually licensed Wikimedia Commons food-photo research sample.

Only trusted stdlib/Pillow code runs; remote metadata and photographs are treated as data.
Invoked from outside dataset directories with the project's Python 3.11 -I.
"""
import csv
import hashlib
import html
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.parse
from PIL import Image, UnidentifiedImageError

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "datasets/raw/commons_food_research"
MANIFEST = ROOT / "datasets/manifests/commons_food_research.csv"
API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "MyOwnCalorie-Research/0.1 (noncommercial food image dataset audit; contact https://github.com/)", "Accept": "application/json"}
# Deliberately curate names that describe one predominantly visible food class.
CANDIDATES = {
    "idli": ["File:Hot idly at veena stores.jpg", "File:Idli with Sambar and cocnut chutney (1862290246).jpg", "File:Idli with Sambar - Tamil Nadu Restaurant, Bangkok (2025).jpg", "File:Sambar-idli.jpg", "File:Breakfast idli sambar.jpg", "File:My Home Made Idly, Rice and Sambar.jpg", "File:Rava Idly in Bangalore (6290925217).jpg", "File:Rawa Idly @ Idly Factory (7518187164).jpg", "File:Idli28.jpg", "File:Rava Idli (6005015965).jpg", "File:Rava Idli (6005561226).jpg", "File:Awesome idly-vada-sambhar at New Modern Hotel (4497249974).jpg", "File:Breakfast (6090558570).jpg", "File:FRIED PODI IDLY - Mini Madras 2026-03-13.jpg"],
    "dosa": ["File:Dosa-chutney-sambhar.jpg", "File:Dosa (36400591833).jpg", "File:Dosa 4.jpg", "File:Dosa with Chutney and Sambhar.jpg", "File:Masala Dosa served as lunch in Howrah Maidan, West Bengal.jpg", "File:Dosa Karachi.jpg", "File:Millet Dosa with peanut chutney.jpg", "File:Onion dosa 2.jpg", "File:Dosa at Sri Ganesha Restauran, Bangkok (44570742744).jpg", "File:Masala Dosa in Banana Leaf with Chutney.jpg", "File:Port Blair, Andamans, Indian Dosa.jpg"],
    "samosa": ["File:Samosa cross section, Tokyo Japan.jpg", "File:Samosa with sweet chutney.jpg", "File:Lamb samosa.jpg", "File:Samosas (mini), sauce, and salad - San Francisco, CA.jpg", "File:Samosas and chutney.jpg", "File:Samosas for sale at Taylors, Covered Market, Oxford 2025-05-04.jpg", "File:Chamuças.jpg", "File:Samosa vendor on the streets of Hyderabad.jpg", "File:Samosa with Chole.jpg", "File:Samosa Snacks.png", "File:Taste of the Himalayas at farmers market - May 2018 - Stierch 08.jpg", "File:Samosas.jpg", "File:စမူဆာ.jpg", "File:စမူဆာကြော်.jpg", "File:စမူဆာမုန့်ကြော်.jpg", "File:Veggie Samosa Inside.jpg", "File:Lunch sauces.jpg"],
}
FIELDS = ["image_path", "label", "source_file_page", "creator", "credit", "license", "license_url", "source_description", "sha256", "bytes", "width", "height", "commons_page_id", "commons_sha1", "retrieved_utc"]


def fetch(url):
    result = subprocess.run(["curl", "-fsS", "--proto", "=https", "--proto-redir", "=https", "--max-time", "35", "--max-filesize", "8000000", "-A", HEADERS["User-Agent"], url], capture_output=True, timeout=45, check=True)
    return result.stdout


def api(params):
    url = API + "?" + urllib.parse.urlencode(dict(action="query", format="json", **params))
    return json.loads(fetch(url))


def plain(value):
    return html.unescape(re.sub(r"<[^>]*>", " ", value or "")).strip()


def candidates():
    all_titles = [title for titles in CANDIDATES.values() for title in titles]
    pages = {}
    for start in range(0, len(all_titles), 30):
        block = api({"titles": "|".join(all_titles[start:start+30]), "prop": "imageinfo", "iiprop": "url|size|sha1|extmetadata", "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|Credit|ImageDescription|AttributionRequired|Copyrighted|UsageTerms"})
        pages.update(block.get("query", {}).get("pages", {}))
    for label, titles in CANDIDATES.items():
        for title in titles:
            page = next((p for p in pages.values() if p.get("title", "").casefold() == title.casefold()), None)
            if not page or "imageinfo" not in page:
                print("UNAVAILABLE", label, title)
                continue
            info = page["imageinfo"][0]
            meta = {k: plain(v.get("value")) for k, v in info.get("extmetadata", {}).items()}
            print("CANDIDATE", label, page["title"], info.get("size"), meta.get("LicenseShortName"), meta.get("Artist", "")[:100], meta.get("ImageDescription", "")[:120])
            yield label, page, info, meta


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "inspect"
    if mode == "category":
        for category in ("Idli", "Idlis", "Indian food", "South Indian cuisine"):
            result = api({"generator": "categorymembers", "gcmtitle": "Category:" + category, "gcmtype": "file", "gcmlimit": "max", "prop": "imageinfo", "iiprop": "url|size|extmetadata", "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|ImageDescription"})
            print("CATEGORY", category, "listed", len(result.get("query", {}).get("pages", {})), "continuation", bool(result.get("continue")))
            for page in result.get("query", {}).get("pages", {}).values():
                info = page.get("imageinfo", [{}])[0]
                meta = {k: plain(v.get("value")) for k, v in info.get("extmetadata", {}).items()}
                if meta.get("LicenseShortName") in ("CC BY 4.0", "CC BY 3.0", "CC BY 2.0", "CC0", "CC0 1.0") and info.get("size", 0) < 8_000_000 and "idli" in (page.get("title", "") + meta.get("ImageDescription", "")).casefold():
                    print("ELIGIBLE", category, page["title"], info.get("size"), meta.get("LicenseShortName"), meta.get("Artist", "")[:80], meta.get("ImageDescription", "")[:80])
        return
    if mode == "search":
        for label in CANDIDATES:
            searches = {"idli": ["rava idli", "idli sambar", "mini idli", "ragi idli", "idli breakfast", "idli coconut", "idli plate", "idli and chutney", "idli food", "idly chutney"], "dosa": [], "samosa": []}[label]
            for term in searches:
                result = api({"list": "search", "srsearch": "filetype:bitmap " + term, "srnamespace": "6", "srlimit": "100"})
                titles = [item["title"] for item in result.get("query", {}).get("search", [])]
                for start in range(0, len(titles), 20):
                    block = api({"titles": "|".join(titles[start:start+20]), "prop": "imageinfo", "iiprop": "url|size|extmetadata", "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|ImageDescription"})
                    for page in block.get("query", {}).get("pages", {}).values():
                        info = page.get("imageinfo", [{}])[0]
                        meta = {k: plain(v.get("value")) for k, v in info.get("extmetadata", {}).items()}
                        if meta.get("LicenseShortName") in ("CC BY 4.0", "CC BY 3.0", "CC BY 2.0", "CC0", "CC0 1.0") and info.get("size", 0) < 8_000_000:
                            print("ELIGIBLE", label, page["title"], info.get("size"), meta.get("LicenseShortName"), meta.get("Artist", "")[:80], meta.get("ImageDescription", "")[:80])
        return
    if mode not in ("inspect", "acquire", "expand"):
        raise SystemExit("Use inspect, acquire, search or expand")
    if mode == "expand":
        rejected_page_ids = {"7503484", "28526762", "154506674", "51356432", "57326639", "185397324", "25000624", "168989104", "69033498"}
        with MANIFEST.open(encoding="utf-8", newline="") as stream:
            records = [row for row in csv.DictReader(stream) if row["commons_page_id"] not in rejected_page_ids]
        print("REVIEW_REJECTED", sorted(rejected_page_ids), "ambiguous, mislabeled, near-duplicate or scene without dominant target")
    else:
        records = []
    for label, page, info, meta in candidates():
        license_name = meta.get("LicenseShortName", "")
        license_url = meta.get("LicenseUrl", "")
        if not (license_name in ("CC BY 4.0", "CC BY 3.0", "CC BY 2.0", "CC0", "CC0 1.0") and ("creativecommons.org/licenses/by/" in license_url or "creativecommons.org/publicdomain/zero/" in license_url)):
            print("REJECTED_LICENSE", page["title"], license_name, repr(license_url[:100]))
            continue
        if not meta.get("Artist") or not info.get("descriptionurl") or info.get("size", 0) > 8_000_000:
            print("REJECTED_METADATA", page["title"], bool(meta.get("Artist")), bool(info.get("descriptionurl")), info.get("size"))
            continue
        if mode == "inspect":
            continue
        if str(page["pageid"]) in {str(r["commons_page_id"]) for r in records} or (mode == "expand" and str(page["pageid"]) in rejected_page_ids):
            continue
        if sum(row["label"] == label for row in records) >= 20:
            continue
        url = info.get("url", "")
        if urllib.parse.urlparse(url).hostname != "upload.wikimedia.org":
            print("UNTRUSTED HOST", page["title"])
            continue
        try:
            image_bytes = fetch(url)
            if len(image_bytes) > 8_000_000 or not image_bytes.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")):
                print("REJECTED_BYTES", page["title"], len(image_bytes), repr(image_bytes[:12]))
                continue
            with Image.open(io.BytesIO(image_bytes)) as image:
                if image.format not in ("JPEG", "PNG") or image.width < 200 or image.height < 200:
                    print("REJECTED_FORMAT", page["title"], image.format, image.width, image.height)
                    continue
                image.verify()
            suffix = ".jpg" if image_bytes.startswith(b"\xff\xd8\xff") else ".png"
            digest = hashlib.sha256(image_bytes).hexdigest()
            folder = RAW / label / str(page["pageid"])
            if folder.exists():
                raise RuntimeError("Each untrusted image must have its own NEW empty directory: " + str(folder))
            folder.mkdir(parents=True, exist_ok=False)
            destination = folder / (digest[:16] + suffix)
            destination.write_bytes(image_bytes)
            with Image.open(io.BytesIO(image_bytes)) as image:
                width, height = image.size
            records.append(dict(image_path=destination.relative_to(ROOT).as_posix(), label=label, source_file_page=info["descriptionurl"], creator=meta["Artist"], credit=meta.get("Credit", ""), license=license_name, license_url=license_url, source_description=meta.get("ImageDescription", ""), sha256=digest, bytes=len(image_bytes), width=width, height=height, commons_page_id=page["pageid"], commons_sha1=info.get("sha1", ""), retrieved_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
            print("VERIFIED", label, destination, width, height, digest)
        except (OSError, ValueError, UnidentifiedImageError, subprocess.SubprocessError) as exc:
            print("REJECTED", page["title"], str(exc)[:180])
    if mode in ("acquire", "expand") and records:
        if mode == "acquire" and MANIFEST.exists():
            raise RuntimeError("Existing manifest: use expand after review")
        output = MANIFEST if mode == "acquire" else MANIFEST.with_suffix(".reviewed.tmp")
        with output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(records)
        if mode == "expand":
            output.replace(MANIFEST)
        print("MANIFEST", MANIFEST, "COUNTS", {label: sum(r["label"] == label for r in records) for label in CANDIDATES})


if __name__ == "__main__":
    main()
