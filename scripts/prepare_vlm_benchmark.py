"""Acquire/verify a small, exploratory Commons-original VLM benchmark.

Run with Python 3.11 -I from outside the downloaded-data directory. No image is
cropped, resized, relabeled automatically, or used as model training input.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
import urllib.parse
import urllib.request
import urllib.error
import time
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / 'datasets/raw/vlm_benchmark_commons_20261216'
MANIFEST = ROOT / 'datasets/manifests/vlm_benchmark_manifest.json'
API = 'https://commons.wikimedia.org/w/api.php'
USER_AGENT = 'myowncalorie-research-benchmark/0.1 (Commons image provenance research)'
MAX_BYTES = 16_000_000
# Exact Commons titles, not a search-query label set. Each page is rechecked at acquisition.
TITLES = (
    'File:Indian thali with poori and rice.jpg',
    'File:Traditional South Indian Rice and Curry Meal Plate.jpg',
    'File:Indian thali.jpg',
    'File:Plain Biryani.jpg',
    'File:Fruit Salad 4.jpg',
    'File:Pizza photo.jpg',
    'File:Veg Sandwich.jpg',
    'File:Empty plate..jpg',
)
LICENSES = {
    'CC BY-SA 3.0': 'https://creativecommons.org/licenses/by-sa/3.0',
    'CC BY-SA 4.0': 'https://creativecommons.org/licenses/by-sa/4.0',
    'CC BY 4.0': 'https://creativecommons.org/licenses/by/4.0',
    'CC0': 'https://creativecommons.org/publicdomain/zero/1.0/',
}


def request(url: str):
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    for attempt in range(4):
        try:
            return urllib.request.urlopen(req, timeout=45)
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or attempt == 3:
                raise
            time.sleep(min(30, 5 * 2 ** attempt))
    raise AssertionError('Unreachable retry state')


def clean(value: str) -> str:
    return html.unescape(re.sub(r'<[^>]*>', '', value)).strip()


def existing_training_ids() -> set[str]:
    ids = set()
    with (ROOT / 'datasets/manifests/commons_food_research.csv').open(encoding='utf-8', newline='') as f:
        ids.update(row['commons_page_id'] for row in csv.DictReader(f))
    for name in ('commons_sharealike_plan.json', 'commons_sharealike_plan_reviewed.json'):
        plan = json.loads((ROOT / 'datasets/manifests' / name).read_text(encoding='utf-8'))
        ids.update(str(row['commons_page_id']) for row in plan['images'])
    return ids


def metadata():
    query = urllib.parse.urlencode({
        'action': 'query', 'format': 'json', 'titles': '|'.join(TITLES),
        'prop': 'imageinfo', 'iiprop': 'url|size|sha1|extmetadata',
    })
    with request(API + '?' + query) as response:
        pages = json.load(response)['query']['pages']
    by_title = {p['title']: p for p in pages.values()}
    if len(by_title) != len(TITLES):
        raise ValueError('Commons returned an unexpected page count')
    return [by_title[t] for t in TITLES]


def image_properties(path: Path):
    with path.open('rb') as f:
        sha256 = hashlib.file_digest(f, 'sha256').hexdigest()
    with path.open('rb') as f:
        sha1 = hashlib.file_digest(f, 'sha1').hexdigest()
    with Image.open(path) as im:
        im.verify()
    with Image.open(path) as im:
        im.load()
        decoded = ImageOps.exif_transpose(im)
        size = [decoded.width, decoded.height]
        if decoded.width < 150 or decoded.height < 150:
            raise ValueError(f'Image too small: {path}')
    return sha256, sha1, size


def acquire():
    if MANIFEST.exists():
        raise FileExistsError('Benchmark manifest already exists: inspect it; acquisition never replaces files')
    pages = metadata()
    previous = existing_training_ids()
    # Check all file metadata before creating a directory or downloading anything.
    rows = []
    for p in pages:
        if 'missing' in p or str(p['pageid']) in previous or p.get('imagerepository') != 'local':
            raise ValueError(f'Missing/previously used/nonlocal source: {p.get("title")}')
        ii = p['imageinfo'][0]
        ext = ii['extmetadata']
        field = lambda key: ext.get(key, {}).get('value', '')
        license_name = field('LicenseShortName')
        creator = clean(field('Artist'))
        url = ii['url']
        parsed = urllib.parse.urlparse(url)
        if license_name not in LICENSES or field('LicenseUrl').rstrip('/') != LICENSES[license_name].rstrip('/'):
            raise ValueError(f'License not independently confirmed: {p["title"]}')
        if not creator or not re.fullmatch(r'[0-9a-f]{40}', ii['sha1']):
            raise ValueError(f'Missing creator/hash: {p["title"]}')
        if not 0 < ii['size'] <= MAX_BYTES or parsed.scheme != 'https' or parsed.netloc != 'upload.wikimedia.org':
            raise ValueError(f'Size/host not allowed: {p["title"]}')
        if not p['title'].lower().endswith(('.jpg', '.jpeg', '.png')):
            raise ValueError(f'Unsupported image: {p["title"]}')
        rows.append((p, ii, creator, license_name))
    RAW.mkdir(parents=True, exist_ok=True)
    records = []
    for p, ii, creator, license_name in rows:
        page_id = str(p['pageid'])
        folder = RAW / page_id
        folder.mkdir(exist_ok=True)
        suffix = Path(p['title']).suffix.lower()
        dest = folder / ('original' + suffix)
        if dest.exists():
            if any(path != dest for path in folder.iterdir()):
                raise ValueError(f'Unexpected file in isolated download directory: {folder}')
            actual256, actual1, size = image_properties(dest)
            count = dest.stat().st_size
        else:
            if any(folder.iterdir()):
                raise ValueError(f'Expected empty download directory: {folder}')
            sha256, sha1 = hashlib.sha256(), hashlib.sha1()
            count = 0
            with request(ii['url']) as source, dest.open('xb') as output:
                while block := source.read(128 * 1024):
                    count += len(block)
                    if count > MAX_BYTES:
                        raise ValueError(f'Oversize download: {page_id}')
                    output.write(block)
                    sha256.update(block)
                    sha1.update(block)
            actual256, actual1, size = image_properties(dest)
            if (actual256, actual1) != (sha256.hexdigest(), sha1.hexdigest()):
                raise ValueError(f'Download hash mismatch: {page_id}')
        if count != ii['size'] or actual1 != ii['sha1'] or size != [ii['width'], ii['height']]:
            raise ValueError(f'Commons byte count/SHA-1/dimensions mismatch: {page_id}')
        records.append({
            'id': 'commons-' + page_id, 'split': 'exploratory_only', 'kind': 'non_food' if p['title'] == 'File:Empty plate..jpg' else 'food',
            'image_path': dest.relative_to(ROOT).as_posix(), 'commons_page_id': page_id,
            'source_group_id': 'commons-page-' + page_id, 'creator_group_id': 'commons-creator-' + re.sub(r'[^a-z0-9]+', '-', creator.lower()).strip('-'),
            'file_title': p['title'], 'source_file_page': ii['descriptionurl'],
            'source_image_url': ii['url'].split('?', 1)[0],
            'creator': creator, 'credit': clean(ii['extmetadata'].get('Credit', {}).get('value', '')),
            'license': license_name, 'license_url': LICENSES[license_name],
            'source_description': clean(ii['extmetadata'].get('ImageDescription', {}).get('value', ''))[:1000],
            'bytes': count, 'width': size[0], 'height': size[1], 'sha256': actual256, 'commons_sha1': actual1,
            'visual_review_status': 'unreviewed', 'expected_visible_foods': None,
            'visible_variety': None, 'visible_ingredients': None, 'annotation_notes': None,
        })
        print('Downloaded and decoded', page_id, count, 'bytes', size)
    manifest = {
        'schema_version': 1, 'name': 'Commons original food-photo exploratory VLM set',
        'retrieved_utc': datetime.now(timezone.utc).isoformat(), 'purpose': 'Exploratory independent food-photo inspection; not model training',
        'annotation_status': 'not_independently_annotated', 'ground_truth_accuracy_eligible': False,
        'independence': 'Distinct original Commons page ids from the 32 original classifier research images and the 81 planned share-alike originals; excludes Nutrition5k entirely. No guarantee of absence from unknown external pretraining.',
        'images': records,
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Saved', MANIFEST, 'images', len(records))


def verify():
    data = json.loads(MANIFEST.read_text(encoding='utf-8'))
    existing = existing_training_ids()
    ids, hashes = set(), set()
    with (ROOT / 'datasets/splits/commons_combined_provisional_v1.csv').open(encoding='utf-8', newline='') as f:
        classifier_creators = {row['creator'].casefold().strip() for row in csv.DictReader(f)}
    overlapping_creator_pages = set()
    for row in data['images']:
        path = (ROOT / row['image_path']).resolve(strict=True)
        if not path.is_relative_to(RAW) or path.parent.name != row['commons_page_id'] or path.name != 'original' + path.suffix:
            raise ValueError(f'Unsafe original path: {path}')
        sha256, sha1, size = image_properties(path)
        if (sha256, sha1, size, path.stat().st_size) != (row['sha256'], row['commons_sha1'], [row['width'], row['height']], row['bytes']):
            raise ValueError(f'Changed image: {path}')
        if row['commons_page_id'] in existing or row['commons_page_id'] in ids or sha256 in hashes:
            raise ValueError(f'Overlapping or duplicated source: {path}')
        ids.add(row['commons_page_id'])
        hashes.add(sha256)
        if row['creator'].casefold().strip() in classifier_creators:
            overlapping_creator_pages.add(row['commons_page_id'])
        print('Verified', row['id'], path.stat().st_size, size, sha256)
    if overlapping_creator_pages != set(data['creator_overlap_with_67crop_pool_page_ids']):
        raise ValueError('Manifest creator-overlap accounting differs from classifier pool')
    print('Verified originals', len(ids), 'creator-overlap IDs', sorted(overlapping_creator_pages), 'ground-truth accuracy eligible', data['ground_truth_accuracy_eligible'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('acquire', 'verify'))
    args = parser.parse_args()
    (acquire if args.operation == 'acquire' else verify)()
