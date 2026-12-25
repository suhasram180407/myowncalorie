"""Bounded, resumable acquisition of explicitly approved, public dataset objects.

Run from anywhere with `python -I path/to/acquire.py plan|acquire|report`.
No downloaded code is executed; archive contents are inspected, never extracted.
"""
import argparse
import base64
import csv
import hashlib
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "datasets/manifests/acquisition_plan.json"
STATE = ROOT / "datasets/manifests/acquisition_state.json"
REPORT = ROOT / "reports/dataset_acquisition.json"
RAW = ROOT / "datasets/raw"
BUCKET = "nutrition5k_dataset"
PREFIX = "nutrition5k_dataset/"
API = "https://storage.googleapis.com/storage/v1/b/nutrition5k_dataset/o?"
FOUNDATION = "https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_foundation_food_csv_2026-10-29.zip"
MAX_FILE = 12 * 1024 * 1024
MAX_TOTAL = 40 * 1024 * 1024
MAX_IMAGES = 24
METADATA = ["dish_metadata_cafe1.csv", "dish_metadata_cafe2.csv", "ingredients_metadata.csv"]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".writing")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def load(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def request(url, headers=None, method="GET", timeout=25):
    class OfficialOnly(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, hdrs, newurl):
            parsed = urllib.parse.urlparse(newurl)
            if parsed.scheme != "https" or parsed.hostname not in {"storage.googleapis.com", "fdc.nal.usda.gov"}:
                raise ValueError("Refusing redirect to non-allowlisted host")
            return super().redirect_request(req, fp, code, msg, hdrs, newurl)
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in {"storage.googleapis.com", "fdc.nal.usda.gov"}:
        raise ValueError("Refusing non-allowlisted URL")
    opener = urllib.request.build_opener(OfficialOnly)
    return opener.open(urllib.request.Request(url, headers=headers or {}, method=method), timeout=timeout)


def objects(prefix, max_results):
    query = urllib.parse.urlencode({"prefix": PREFIX + prefix, "maxResults": max_results})
    with request(API + query) as response:
        payload = response.read(512 * 1024)
    return json.loads(payload)["items"]


def item(obj, filename):
    name = obj["name"]
    size = int(obj["size"])
    if size <= 0 or size > MAX_FILE:
        raise ValueError("Object exceeds per-file bound: " + name)
    return {"url": "https://storage.googleapis.com/" + BUCKET + "/" + urllib.parse.quote(name, safe="/"),
            "path": "nutrition5k/" + filename, "bytes": size,
            "md5_base64": obj["md5Hash"], "source_object": name}


def plan():
    if PLAN.exists():
        print("Existing frozen plan retained:", PLAN)
        return load(PLAN, {})
    meta = {obj["name"].rsplit("/", 1)[-1]: obj for obj in objects("metadata/", 20)}
    if not all(name in meta for name in METADATA):
        raise ValueError("Required Nutrition5k metadata missing")
    files = [item(meta[name], "metadata/" + Path(name).stem + "/" + name) for name in METADATA]
    image_objects = objects("imagery/realsense_overhead/", 100)
    images = [obj for obj in image_objects if re.fullmatch(r"nutrition5k_dataset/imagery/realsense_overhead/dish_\d+/rgb\.png", obj["name"])]
    if len(images) < MAX_IMAGES:
        raise ValueError("Too few listed RGB images: " + str(len(images)))
    for obj in images[:MAX_IMAGES]:
        dish = obj["name"].split("/")[-2]
        files.append(item(obj, "imagery/realsense_overhead/" + dish + "/rgb.png"))
    with request(FOUNDATION, method="HEAD") as response:
        foundation_size = int(response.headers["Content-Length"])
        if response.status != 200 or foundation_size <= 0 or foundation_size > MAX_FILE:
            raise ValueError("USDA release unavailable or too large")
    files.append({"url": FOUNDATION, "path": "usda/foundation_2026-10-29.zip", "bytes": foundation_size})
    total = sum(x["bytes"] for x in files)
    if total > MAX_TOTAL:
        raise ValueError("Plan exceeds cumulative 40 MiB bound")
    result = {"created_utc": utc_now(), "max_total_bytes": MAX_TOTAL, "max_file_bytes": MAX_FILE,
              "estimated_bytes": total, "objects": files, "note": "24 RGB plates selected by lexicographic listing, not a representative sample. Metadata and CSV are not dish-class image labels."}
    dump(PLAN, result)
    print("Frozen plan:", len(files), "objects,", total, "bytes;", PLAN)
    return result


def digest(path):
    md5, sha = hashlib.md5(), hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            md5.update(block)
            sha.update(block)
    return base64.b64encode(md5.digest()).decode(), sha.hexdigest()


def valid(path, item):
    if not path.is_file() or path.stat().st_size != item["bytes"]:
        return False
    md5, _ = digest(path)
    return not item.get("md5_base64") or item["md5_base64"] == md5


def acquire(plan_data):
    budget = sum(obj["bytes"] for obj in plan_data["objects"])
    if budget > MAX_TOTAL or len(plan_data["objects"]) > 28:
        raise ValueError("Plan exceeds hard download bounds")
    state = load(STATE, {"objects": {}})
    for obj in plan_data["objects"]:
        relative = Path(obj["path"])
        if relative.is_absolute() or ".." in relative.parts or relative.parts[0] not in {"nutrition5k", "usda"}:
            raise ValueError("Unsafe output path")
        size = obj["bytes"]
        if size <= 0 or size > MAX_FILE:
            raise ValueError("File exceeds hard bound")
        path = RAW / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if valid(path, obj):
            print("verified existing", path)
        else:
            partial = path.with_name(path.name + ".part")
            start = partial.stat().st_size if partial.exists() else 0
            if start >= size:
                partial.unlink()
                start = 0
            headers = {"Range": f"bytes={start}-"} if start else {}
            with request(obj["url"], headers=headers) as response:
                expected_range = f"bytes {start}-{size - 1}/{size}"
                if start and (response.status != 206 or response.headers.get("Content-Range") != expected_range):
                    raise ValueError("Server did not honor exact byte range; partial retained")
                if not start and response.status != 200:
                    raise ValueError("Unexpected HTTP response")
                with partial.open("ab" if start else "wb") as out:
                    count = start
                    while True:
                        block = response.read(min(1024 * 1024, size - count + 1))
                        if not block:
                            break
                        count += len(block)
                        if count > size:
                            raise ValueError("Downloaded data exceeds declared size")
                        out.write(block)
            if not valid(partial, obj):
                raise ValueError("Length or GCS MD5 mismatch: " + str(partial))
            partial.replace(path)
            print("downloaded", path, size)
        md5, sha = digest(path)
        state["objects"][obj["path"]] = {"bytes": size, "sha256": sha, "md5_base64": md5, "verified_utc": utc_now()}
        dump(STATE, state)
    print("Acquisition complete:", STATE)


def report(plan_data):
    state = load(STATE, {"objects": {}})
    verified = [obj for obj in plan_data["objects"] if valid(RAW / obj["path"], obj)]
    images = [obj for obj in verified if obj["path"].endswith("/rgb.png")]
    dishes = set()
    csv_counts = {}
    for cafe in ("dish_metadata_cafe1.csv", "dish_metadata_cafe2.csv"):
        path = RAW / "nutrition5k/metadata" / Path(cafe).stem / cafe
        if path.exists():
            with path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.reader(stream))
            csv_counts[cafe] = len(rows)
            dishes.update(row[0] for row in rows if row and re.fullmatch(r"dish_\d+", row[0]))
    matches = sum(obj["path"].split("/")[-2] in dishes for obj in images)
    usda = RAW / "usda/foundation_2026-10-29.zip"
    zip_names = []
    if usda.is_file() and any(obj["path"].startswith("usda/") for obj in verified):
        with zipfile.ZipFile(usda) as archive:
            entries = archive.infolist()
            if len(entries) > 200 or sum(e.file_size for e in entries) > 100 * 1024 * 1024:
                raise ValueError("USDA archive exceeds inspection bounds")
            zip_names = [e.filename for e in entries]
    result = {"generated_utc": utc_now(), "planned_objects": len(plan_data["objects"]),
              "verified_objects": len(verified), "verified_bytes": sum(obj["bytes"] for obj in verified),
              "verified_rgb_plates": len(images), "rgb_plates_with_dish_metadata": matches,
              "dish_metadata_row_counts": csv_counts, "usda_archive_entries": zip_names,
              "classification_feasibility": "NOT DEMONSTRATED: no single-dish class labels on these plate images; ingredient IDs and nutrient totals are not mutually exclusive image classes. No claim of 30/100/300-class supervised classification is supported by this acquisition.",
              "manifest": str(STATE), "state_entries": len(state["objects"])}
    dump(REPORT, result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "acquire", "report"])
    args = parser.parse_args()
    if args.action == "plan":
        plan()
    else:
        if not PLAN.exists():
            raise SystemExit("Run plan first to estimate transfer and freeze inventory")
        data = load(PLAN, {})
        if args.action == "acquire":
            acquire(data)
        else:
            report(data)


if __name__ == "__main__":
    main()
