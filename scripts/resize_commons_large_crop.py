"""Resize one audited 26.7-Mpixel crop while preserving v1/v2 files."""
import csv
import hashlib
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
source = ROOT / 'datasets/interim/commons_food_crops/164779979/crop.jpg'
with source.open('rb') as stream:
    old_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
with (ROOT / 'datasets/splits/commons_3class_provisional_v2.csv').open(encoding='utf-8', newline='') as stream:
    rows = list(csv.DictReader(stream))
record = next(row for row in rows if row['original_page_id'] == '164779979')
if old_hash != record['crop_sha256']:
    raise ValueError('Existing crop differs from recorded SHA-256')
with Image.open(source) as image:
    image.load()
    crop = image.convert('RGB')
    crop.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
folder = ROOT / 'datasets/interim/commons_food_crops_v3/164779979'
folder.mkdir(parents=True, exist_ok=False)
file = folder / 'crop.jpg'
crop.save(file, 'JPEG', quality=92, optimize=True)
with file.open('rb') as stream:
    checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
record['image_path'] = 'commons_food_crops_v3/164779979/crop.jpg'
record['crop_sha256'] = checksum
metadata = ROOT / 'datasets/splits/commons_3class_provisional_v3.csv'
with metadata.open('x', encoding='utf-8', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print('Resized',source,'from 6202x4300 to',crop.size,'new sha256',checksum,'metadata',metadata)
