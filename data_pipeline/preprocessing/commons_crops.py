"""Provisional visual crops of individually credited Commons food photos.

These AI-inspected candidate labels are NOT human-verified training ground truth;
no checkpoint trained from them may be deployed without independent label review.
Run with Python -I from project root, never from a downloaded-data directory.
"""
import csv
import hashlib
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'datasets/raw/commons_food_research'
OUT = ROOT / 'datasets/interim/commons_food_crops'
SOURCE = ROOT / 'datasets/manifests/commons_food_research.csv'
METADATA = ROOT / 'datasets/splits/commons_3class_provisional.csv'

# Original Commons page ID -> stable target ID and conservative normalized crop box.
# Thumbnail inspection log: reports/commons_review_contact_sheet.png. No masks inferred.
CROPS = {
    '41432080': ('food_005', (.10, .10, .88, .90)),
    '57326526': ('food_005', (.04, .43, .70, .98)),
    '202362440': ('food_005', (.25, .39, .95, .94)),
    '24253524': ('food_005', (.30, .44, .92, .93)),
    '28225558': ('food_005', (.01, .39, .52, .89)),
    '1405535': ('food_006', (.08, .25, .94, .84)),
    '64130235': ('food_006', (.02, .32, .98, .88)),
    '119100936': ('food_006', (.21, .03, .82, .96)),
    '117220266': ('food_006', (.10, .22, .80, .92)),
    '163970312': ('food_006', (.04, .07, .94, .64)),
    '149236980': ('food_006', (.08, .31, .89, .91)),
    '83172277': ('food_006', (.17, .18, .82, .92)),
    '85958191': ('food_006', (.06, .04, .97, .69)),
    '102248530': ('food_006', (.16, .13, .83, .87)),
    '29708807': ('food_015', (.03, .04, .98, .96)),
    '154516993': ('food_015', (.12, .02, .82, .98)),
    '29708863': ('food_015', (.05, .03, .96, .96)),
    '29708911': ('food_015', (.11, .25, .95, .88)),
    '164779979': ('food_015', (.15, .24, .91, .94)),
    '3355269': ('food_015', (.09, .09, .91, .91)),
    '164240559': ('food_015', (.05, .13, .95, .97)),
    '28527342': ('food_015', (.09, .08, .96, .96)),
    '203364270': ('food_015', (.05, .04, .96, .96)),
    '29708995': ('food_015', (.07, .04, .95, .95)),
}


def main():
    with SOURCE.open(encoding='utf-8', newline='') as stream:
        rows = {row['commons_page_id']: row for row in csv.DictReader(stream)}
    if not set(CROPS).issubset(rows):
        raise ValueError(f'Missing originals: {sorted(set(CROPS) - rows.keys())}')
    if METADATA.exists():
        raise FileExistsError(f'Review existing metadata before rebuilding: {METADATA}')
    OUT.mkdir(parents=True, exist_ok=True)
    output = []
    for page_id, (label, box) in CROPS.items():
        row = rows[page_id]
        source = (ROOT / row['image_path']).resolve(strict=True)
        if not source.is_relative_to(RAW):
            raise ValueError('Original photo escaped source dataset directory')
        with source.open('rb') as stream:
            checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
        if checksum != row['sha256']:
            raise ValueError(f'Source photo changed: {page_id}')
        if any(not 0 <= v <= 1 for v in box) or not (box[0] < box[2] and box[1] < box[3]):
            raise ValueError(f'Invalid normalized crop: {page_id}')
        with Image.open(source) as image:
            oriented = ImageOps.exif_transpose(image).convert('RGB')
            left, top, right, bottom = box
            bounds = tuple(round(v) for v in (left * oriented.width, top * oriented.height,
                                              right * oriented.width, bottom * oriented.height))
            crop = oriented.crop(bounds)
        if min(crop.size) < 64:
            raise ValueError(f'Crop too small: {page_id}')
        target_dir = OUT / page_id
        target_dir.mkdir(parents=True, exist_ok=False)
        dest = target_dir / 'crop.jpg'
        crop.save(dest, format='JPEG', quality=92, optimize=True)
        with dest.open('rb') as stream:
            crop_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
        creator_id = hashlib.sha256(row['creator'].casefold().strip().encode('utf-8')).hexdigest()[:16]
        output.append({'image_path': dest.relative_to(OUT).as_posix(),
                       'class_name': label, 'group_id': 'creator:' + creator_id,
                       'original_page_id': page_id, 'source_url': row['source_file_page'],
                       'license': row['license'], 'creator': row['creator'],
                       'original_sha256': checksum, 'crop_sha256': crop_hash,
                       'normalized_box_xyxy': ','.join(map(str, box)), 'review_status': 'provisional_ai_visual_review'})
    with METADATA.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print('Provisional crops', len(output), 'root', OUT, 'metadata', METADATA)


if __name__ == '__main__':
    main()
