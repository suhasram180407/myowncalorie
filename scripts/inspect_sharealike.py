"""Visually inspect acquired CC BY-SA research photos; do not treat titles as labels.

Generate 3 attributed sheets in reports/, excluded from Git. Use Python -I.
"""
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent.parent
plan = json.loads((ROOT / 'datasets/manifests/commons_sharealike_plan_reviewed.json').read_text(encoding='utf-8'))
BASE = ROOT / 'datasets/raw/commons_sharealike_research'
for label in ('idli','dosa','samosa'):
    rows = [r for r in plan['images'] if r['class_candidate'] == label]
    columns,w,h=4,242,193
    sheet = Image.new('RGB',(columns*w,((len(rows)+columns-1)//columns)*h),'#f3f3f0')
    draw = ImageDraw.Draw(sheet)
    for index,row in enumerate(rows):
        suffix=Path(urlparse(row['source_image_url']).path).suffix.lower()
        path=(BASE/label/row['commons_page_id']/('photo'+suffix)).resolve(strict=True)
        if not path.is_relative_to(BASE):
            raise ValueError('Image escaped isolated source tree')
        with path.open('rb') as stream:
            if hashlib.file_digest(stream,'sha1').hexdigest()!=row['commons_sha1']:
                raise ValueError('Publisher SHA-1 mismatch '+row['commons_page_id'])
        with Image.open(path) as im:
            im.load()
            image=ImageOps.exif_transpose(im).convert('RGB')
            image.thumbnail((w-12,h-42))
        x,y=(index%columns)*w,(index//columns)*h
        sheet.paste(image,(x+(w-image.width)//2,y))
        draw.text((x+4,y+h-39),f'{index+1:02d} {label} / {row["commons_page_id"]}',fill='#171d1a')
        draw.text((x+4,y+h-24),row['creator'][:31],fill='#232923')
        draw.text((x+4,y+h-12),'CC BY-SA 4.0 (modified thumbnail)',fill='#444444')
    output=ROOT/'reports'/f'commons_sa_{label}_review.png'
    if output.exists():
        raise FileExistsError(f'Review existing sheet before overwriting: {output}')
    sheet.save(output)
    print('Rendered',output,len(rows),'attributed thumbnails')
