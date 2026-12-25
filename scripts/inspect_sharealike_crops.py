"""Contact sheets for provisional licensed research crops; never imply mask annotations."""
import csv
from pathlib import Path
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parent.parent
with (ROOT/'datasets/splits/commons_sharealike_provisional.csv').open(encoding='utf-8',newline='') as stream:
    rows=list(csv.DictReader(stream))
for label in ('food_005','food_006','food_015'):
    records=[row for row in rows if row['class_name']==label]
    w,h,cols=236,192,4
    out=Image.new('RGB',(cols*w,((len(records)+cols-1)//cols)*h),'#edf0e9')
    draw=ImageDraw.Draw(out)
    for i,row in enumerate(records):
        image_path=(ROOT/'datasets/interim'/row['image_path']).resolve(strict=True)
        with Image.open(image_path) as source:
            source.load();image=source.convert('RGB');image.thumbnail((w-12,h-39))
        x,y=(i%cols)*w,(i//cols)*h
        out.paste(image,(x+(w-image.width)//2,y))
        draw.text((x+4,y+h-36),f'{i+1:02d} {label} / {row["original_page_id"]}',fill='#101510')
        draw.text((x+4,y+h-21),row['creator'][:27],fill='#222222')
        draw.text((x+4,y+h-10),'CC BY-SA 4.0; crop modified',fill='#444444')
    path=ROOT/'reports'/f'commons_sa_{label}_crops_review.png'
    if path.exists():
        raise FileExistsError('Inspect existing sheet before replacing it')
    out.save(path)
    print('Rendered',path,len(records))
