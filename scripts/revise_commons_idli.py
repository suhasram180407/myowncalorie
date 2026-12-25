"""Preserve first crop; publish a corrected, isolated idli crop and v2 manifest."""
import csv
import hashlib
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
manifest = ROOT / 'datasets/manifests/commons_food_research.csv'
with manifest.open(encoding='utf-8', newline='') as stream:
    original = next(row for row in csv.DictReader(stream) if row['commons_page_id'] == '28225558')
source = (ROOT / original['image_path']).resolve(strict=True)
with source.open('rb') as stream:
    assert hashlib.file_digest(stream, 'sha256').hexdigest() == original['sha256']
bounds = (.40, .39, .71, .74)
with Image.open(source) as image:
    image.load()
    photo = ImageOps.exif_transpose(image).convert('RGB')
    crop = photo.crop(tuple(round(z) for z in (bounds[0]*photo.width, bounds[1]*photo.height,
                                                 bounds[2]*photo.width, bounds[3]*photo.height)))
output_dir = ROOT / 'datasets/interim/commons_food_crops_v2/28225558'
output_dir.mkdir(parents=True, exist_ok=False)
file = output_dir / 'crop.jpg'
crop.save(file, 'JPEG', quality=92, optimize=True)
with file.open('rb') as stream:
    checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
with (ROOT / 'datasets/splits/commons_3class_provisional.csv').open(encoding='utf-8', newline='') as stream:
    rows = list(csv.DictReader(stream))
for row in rows:
    row['image_path'] = 'commons_food_crops/' + row['image_path']
    if row['original_page_id'] == '28225558':
        row['image_path'] = 'commons_food_crops_v2/28225558/crop.jpg'
        row['normalized_box_xyxy'] = ','.join(map(str, bounds))
        row['crop_sha256'] = checksum
out = ROOT / 'datasets/splits/commons_3class_provisional_v2.csv'
with out.open('x', encoding='utf-8', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print('Wrote corrected idli crop',file, crop.size,checksum,'and',out)
