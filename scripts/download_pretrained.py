"""Fetch one official TorchVision checkpoint as untrusted data into its own directory.

Run from repository root with Python 3.11 -I. This never imports from downloads and
checks the SHA-256 prefix embedded in TorchVision's official checkpoint filename.
"""
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from torchvision.models import MobileNet_V3_Small_Weights

ROOT = Path(__file__).resolve().parent.parent
URL = MobileNet_V3_Small_Weights.DEFAULT.url
NAME = Path(urlparse(URL).path).name
EXPECTED_PREFIX = NAME.removesuffix('.pth').rsplit('-', 1)[-1]
DESTINATION = ROOT / 'models' / 'pretrained' / 'torchvision_mobilenet_v3_small_v1'
MAX_BYTES = 20 * 1024 * 1024

class OfficialHostOnly(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        parsed = urlparse(newurl)
        if parsed.scheme != 'https' or parsed.hostname not in ('download.pytorch.org', 'download-r2.pytorch.org') or parsed.path != urlparse(URL).path:
            raise ValueError('Untrusted checkpoint redirect')
        return super().redirect_request(request, fp, code, msg, headers, newurl)

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    if urlparse(URL).hostname != 'download.pytorch.org' or not EXPECTED_PREFIX or len(EXPECTED_PREFIX) < 8:
        raise ValueError('Official checkpoint URL or hash prefix missing')
    path = DESTINATION / NAME
    if path.exists():
        checksum = digest(path)
        if not checksum.startswith(EXPECTED_PREFIX):
            raise ValueError('Existing checkpoint has invalid SHA-256 prefix; inspect, do not overwrite')
        print('Verified existing checkpoint', path, checksum)
    else:
        DESTINATION.mkdir(parents=True, exist_ok=True)
        if any(DESTINATION.iterdir()):
            raise ValueError('Nonempty checkpoint directory contains unverified files; inspect before retry')
        partial = DESTINATION / (NAME + '.part')
        opener = build_opener(OfficialHostOnly())
        request = Request(URL, headers={'User-Agent': 'MyOwnCal-research/0.1'})
        with opener.open(request, timeout=45) as response:
            length = int(response.headers.get('Content-Length', '0'))
            if length and length > MAX_BYTES:
                raise ValueError('Pretrained checkpoint exceeds 20 MiB plan')
            total = 0
            with partial.open('xb') as output:
                while chunk := response.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_BYTES:
                        raise ValueError('Pretrained checkpoint exceeded 20 MiB cap')
                    output.write(chunk)
            if length and total != length:
                raise IOError('Checkpoint transfer incomplete')
        checksum = digest(partial)
        if not checksum.startswith(EXPECTED_PREFIX):
            raise ValueError('Official SHA-256 filename prefix mismatch; artifact quarantined as .part')
        os.replace(partial, path)
        print('Downloaded and verified checkpoint', path, total, checksum)
    manifest = {
        'source_url': URL, 'torchvision_weight_enum': 'MobileNet_V3_Small_Weights.DEFAULT',
        'filename': NAME, 'size_bytes': path.stat().st_size, 'sha256': digest(path),
        'published_sha256_prefix': EXPECTED_PREFIX,
        'downloaded_utc': datetime.now(timezone.utc).isoformat(),
        'deployment_license_review': 'pending; do not auto-promote candidate models',
    }
    (ROOT / 'models' / 'registry' / 'pretrained_mobilenetv3_small.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')

if __name__ == '__main__':
    main()
