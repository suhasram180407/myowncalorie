"""Create attribution-linked review thumbnails; never use a sheet as model labels.

Use -I and run from project root; downloaded files are opened only as image data.
"""
import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent.parent
manifest = ROOT / 'datasets/manifests/commons_food_research.csv'
with manifest.open(encoding='utf-8', newline='') as stream:
    rows = list(csv.DictReader(stream))
columns, width, height = 4, 242, 196
sheet = Image.new('RGB', (columns * width, ((len(rows) + columns - 1) // columns) * height), '#f1f3ee')
draw = ImageDraw.Draw(sheet)
for index, row in enumerate(rows):
    path = (ROOT / row['image_path']).resolve(strict=True)
    if not path.is_relative_to(ROOT / 'datasets' / 'raw' / 'commons_food_research'):
        raise ValueError('Image escaped acquired dataset root')
    try:
        with Image.open(path) as image:
            image.load()
            photo = ImageOps.exif_transpose(image).convert('RGB')
            photo.thumbnail((width - 14, height - 45))
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f'Corrupt image {row["image_path"]}') from exc
    x = (index % columns) * width
    y = (index // columns) * height
    sheet.paste(photo, (x + (width - photo.width) // 2, y + 2))
    draw.text((x + 5, y + height - 39), f'{index + 1:02d} {row["label"]} / Commons {row["commons_page_id"]}', fill='#111111')
    draw.text((x + 5, y + height - 22), f'{row["license"]} | {row["creator"][:25]}', fill='#333333')
output = ROOT / 'reports' / 'commons_review_contact_sheet.png'
if output.exists():
    raise FileExistsError(f'Review existing output before replacing: {output}')
sheet.save(output)
print('Wrote', output, 'records', len(rows))
