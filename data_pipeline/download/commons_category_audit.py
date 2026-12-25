"""Read-only Commons category rights inventory; no photographs downloaded."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))  # trusted script directory, not data
from commons_sample import api, plain

for category in ('Idli', 'Dosa', 'Samosa'):
    result = api({'generator': 'categorymembers', 'gcmtitle': 'Category:' + category,
                  'gcmtype': 'file', 'gcmlimit': 'max', 'prop': 'imageinfo',
                  'iiprop': 'url|size|extmetadata',
                  'iiextmetadatafilter': 'LicenseShortName|LicenseUrl|Artist|ImageDescription'})
    pages = result.get('query', {}).get('pages', {})
    licenses = Counter()
    candidates = []
    for page in pages.values():
        info = page.get('imageinfo', [{}])[0]
        meta = {key: plain(value.get('value')) for key, value in info.get('extmetadata', {}).items()}
        license_name = meta.get('LicenseShortName', '')
        licenses[license_name] += 1
        if license_name in ('CC BY-SA 4.0', 'CC BY-SA 3.0', 'CC BY-SA 2.0') and info.get('size', 0) < 8_000_000 and meta.get('Artist'):
            candidates.append((page['title'], info.get('size'), license_name, meta['Artist'][:55]))
    print('CATEGORY', category, 'file_pages', len(pages), 'continuation', bool(result.get('continue')), 'license_counts', dict(licenses))
    for title, size, license_name, artist in candidates[:20]:
        print('RESEARCH_ONLY_SA_CANDIDATE', category, title, size, license_name, artist)
