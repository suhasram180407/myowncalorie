"""Plan and acquire CC BY-SA 4.0 *research-only* Commons dish photographs.

Every file has its own license/creator/Commons page. This sample is not a
human-labeled set and must not be used in commercial production. Review plan
before acquisition; downloaded files each get a new, empty page-ID folder.
Run Python 3.11 -I from the repository root, never from a downloaded directory.
"""
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from commons_sample import api, fetch, plain

PLAN = ROOT / 'datasets/manifests/commons_sharealike_plan_reviewed.json'
RAW = ROOT / 'datasets/raw/commons_sharealike_research'
CATEGORIES = {'idli': ['Idli'], 'dosa': ['Dosa'], 'samosa': ['Samosas', 'Samosa']}
KEYWORDS = {'idli': re.compile(r'\bidl[yi]\b|\bidlies\b', re.I),
            'dosa': re.compile(r'\bdosa\b|\bdosai\b|\bdosay\b', re.I),
            'samosa': re.compile(r'\bsamosas?\b', re.I)}
REJECT = re.compile(r'flour|batter|before cooking|raw rice|rice sold|sculpture|festival|recipe|making|preparation|stock photo|vector|illustration', re.I)


def plan():
    if PLAN.exists():
        raise FileExistsError('Review existing frozen plan; never silently expand it')
    existing = set()
    source = ROOT / 'datasets/manifests/commons_food_research.csv'
    if source.exists():
        import csv
        with source.open(encoding='utf-8', newline='') as stream:
            existing = {row['commons_page_id'] for row in csv.DictReader(stream)}
    entries = []
    seen = set(existing)
    for label, categories in CATEGORIES.items():
        candidates = []
        for category in categories:
            result = api({'generator': 'categorymembers', 'gcmtitle': 'Category:' + category,
                          'gcmtype': 'file', 'gcmlimit': 'max', 'prop': 'imageinfo',
                          'iiprop': 'url|size|sha1|extmetadata',
                          'iiextmetadatafilter': 'LicenseShortName|LicenseUrl|Artist|ImageDescription'})
            if result.get('continue'):
                raise ValueError('Category requires pagination; review before using partial inventory')
            for page in result.get('query', {}).get('pages', {}).values():
                info = page.get('imageinfo', [{}])[0]
                meta = {key: plain(item.get('value')) for key, item in info.get('extmetadata', {}).items()}
                page_id = str(page.get('pageid', ''))
                title = page.get('title', '')
                url = info.get('url', '')
                if page_id in seen or not KEYWORDS[label].search(title) or REJECT.search(title):
                    continue
                if meta.get('LicenseShortName') != 'CC BY-SA 4.0' or 'creativecommons.org/licenses/by-sa/4.0' not in meta.get('LicenseUrl', ''):
                    continue
                if not meta.get('Artist') or not info.get('descriptionurl'):
                    continue
                if not 0 < info.get('size', 0) <= 8_000_000 or urlparse(url).hostname != 'upload.wikimedia.org':
                    continue
                if Path(urlparse(url).path).suffix.lower() not in ('.jpg', '.jpeg', '.png'):
                    continue
                creator = meta['Artist'].strip()
                candidates.append({'class_candidate': label, 'commons_page_id': page_id,
                    'file_title': title, 'source_file_page': info['descriptionurl'],
                    'source_image_url': url, 'creator': creator,
                    'license': 'CC BY-SA 4.0', 'license_url': meta['LicenseUrl'],
                    'source_description': meta.get('ImageDescription', '')[:1000],
                    'expected_bytes': info['size'], 'commons_sha1': info.get('sha1', '')})
                seen.add(page_id)
        # Diversify by original photographer; no more than two per creator.
        candidates.sort(key=lambda x: (x['creator'].casefold(), x['file_title']))
        creator_counts = {}
        for entry in candidates:
            key = entry['creator'].casefold()
            if creator_counts.get(key, 0) >= 2:
                continue
            if sum(x['class_candidate'] == label for x in entries) >= 35:
                break
            creator_counts[key] = creator_counts.get(key, 0) + 1
            entries.append(entry)
    total = sum(x['expected_bytes'] for x in entries)
    if total > 160_000_000:
        raise ValueError(f'Planned transfer {total} bytes exceeds 160 MB cap')
    PLAN.write_text(json.dumps({'schema_version': 1, 'research_only': True,
        'license_requirement': 'Each crop/derivative carries CC BY-SA 4.0 attribution and share-alike; no production promotion',
        'planned_bytes': total, 'planned_objects': len(entries), 'images': entries}, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('PLAN', len(entries), 'objects', total, 'bytes; class candidates', {key: sum(x['class_candidate']==key for x in entries) for key in CATEGORIES})


def acquire():
    data = json.loads(PLAN.read_text(encoding='utf-8'))
    if not data.get('research_only') or sum(x['expected_bytes'] for x in data['images']) != data['planned_bytes']:
        raise ValueError('Frozen research plan integrity mismatch')
    checked = 0
    failures = []
    for entry in data['images']:
        target_dir = RAW / entry['class_candidate'] / entry['commons_page_id']
        if target_dir.exists():
            # Never overwrite external files; perform repeat verification instead.
            files = list(target_dir.iterdir())
            if len(files) != 1 or not files[0].is_file():
                raise ValueError('Existing untrusted directory has unexpected contents')
            blob = files[0].read_bytes()
        else:
            blob = None
            for attempt in range(1, 4):
                try:
                    blob = fetch(entry['source_image_url'])
                    break
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                    print('NETWORK_RETRY', entry['commons_page_id'], attempt, str(exc)[:150], flush=True)
                    if attempt < 3:
                        time.sleep(attempt)
            if blob is None:
                failures.append(entry['commons_page_id'])
                continue
            if len(blob) != entry['expected_bytes']:
                raise ValueError('Transfer length differs from Commons API plan')
            with Image.open(__import__('io').BytesIO(blob)) as img:
                if img.format not in ('JPEG', 'PNG') or min(img.size) < 200:
                    raise ValueError('Unexpected format or tiny image')
                img.verify()
            suffix = Path(urlparse(entry['source_image_url']).path).suffix.lower()
            target_dir.mkdir(parents=True, exist_ok=False)
            (target_dir / ('photo' + suffix)).write_bytes(blob)
        actual = hashlib.sha1(blob).hexdigest()
        if actual != entry['commons_sha1']:
            raise ValueError(f'Commons publisher SHA-1 mismatch for {entry["commons_page_id"]}')
        checked += 1
        print('VERIFIED',entry['class_candidate'],entry['commons_page_id'],len(blob),actual,flush=True)
    print('VERIFIED_TOTAL',checked,'PLANNED',data['planned_objects'],'NETWORK_FAILURES',failures)
    if failures:
        raise RuntimeError('Bounded research sample is incomplete; rerun safely to resume')

if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1] not in ('plan','acquire'):
        raise SystemExit('Usage: python -I commons_sharealike.py plan|acquire')
    {'plan':plan,'acquire':acquire}[sys.argv[1]]()
