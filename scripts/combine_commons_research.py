"""Combine two separately licensed *provisional* crop manifests for research only."""
import csv
import hashlib
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
FIRST=ROOT/'datasets/splits/commons_3class_provisional_v3.csv'
SECOND=ROOT/'datasets/splits/commons_sharealike_provisional.csv'
OUT=ROOT/'datasets/splits/commons_combined_provisional_v1.csv'
if OUT.exists():
    raise FileExistsError('Review existing combined metadata before replacing it')
rows=[]
ids=set()
for input_file in (FIRST,SECOND):
    with input_file.open(encoding='utf-8',newline='') as stream:
        for source in csv.DictReader(stream):
            key=source['original_page_id']
            if key in ids:
                raise ValueError(f'Source original reused: {key}')
            ids.add(key)
            image=(ROOT/'datasets/interim'/source['image_path']).resolve(strict=True)
            if not image.is_relative_to(ROOT/'datasets/interim'):
                raise ValueError('Image path escaped processed dataset')
            with image.open('rb') as stream:
                checksum=hashlib.file_digest(stream,'sha256').hexdigest()
            if checksum!=source['crop_sha256']:
                raise ValueError('Provisional crop checksum changed: '+key)
            rows.append({'image_path':source['image_path'],'class_name':source['class_name'],
                         'group_id':source['group_id'],'original_page_id':key,
                         'source_url':source['source_url'],'license':source['license'],
                         'creator':source['creator'],'crop_sha256':checksum,
                         'review_status':'AI-provisional; human ground-truth review pending; research-only'})
with OUT.open('x',encoding='utf-8',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
print('Research candidate combined',len(rows),'class counts',dict(Counter(row['class_name'] for row in rows)),
      'group count',len({row['group_id'] for row in rows}),'metadata',OUT)
