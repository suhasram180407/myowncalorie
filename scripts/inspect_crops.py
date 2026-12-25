"""Render provisional single-food crops for quality review; no generated annotations."""
import csv
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
source = ROOT / 'datasets/interim/commons_food_crops'
with (ROOT / 'datasets/splits/commons_3class_provisional.csv').open(encoding='utf-8', newline='') as stream:
    rows = list(csv.DictReader(stream))
columns, w, h = 4, 238, 194
sheet = Image.new('RGB', (columns*w, ((len(rows)+columns-1)//columns)*h), '#eeeeee')
draw = ImageDraw.Draw(sheet)
for index, row in enumerate(rows):
    path = (source / row['image_path']).resolve(strict=True)
    if not path.is_relative_to(source):
        raise ValueError('Crop path escaped dataset')
    with Image.open(path) as im:
        im.load()
        photo = im.convert('RGB')
        photo.thumbnail((w-12, h-40))
    x,y=(index%columns)*w,(index//columns)*h
    sheet.paste(photo,(x+(w-photo.width)//2,y))
    draw.text((x+4,y+h-34),f'{index+1:02d} {row["class_name"]} / {row["original_page_id"]}',fill='#111111')
    draw.text((x+4,y+h-18),row['review_status'],fill='#222222')
out=ROOT/'reports/commons_crops_review.png'
if out.exists():
    raise FileExistsError(f'Inspect existing output before overwriting: {out}')
sheet.save(out)
print('Wrote',out,'crops',len(rows))
