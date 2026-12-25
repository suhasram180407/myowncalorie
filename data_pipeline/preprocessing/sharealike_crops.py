"""Prepare AI-provisional single-dish crops from per-file CC BY-SA 4.0 photos.

Crops are approximate visual annotations, NOT human-reviewed masks or final
training ground truth. Each derived image remains isolated with source license,
creator, source page and crop coordinates in the manifest. Run Python -I.
"""
import csv
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse
from PIL import Image, ImageOps

ROOT=Path(__file__).resolve().parents[2]
PLAN=ROOT/'datasets/manifests/commons_sharealike_plan_reviewed.json'
RAW=ROOT/'datasets/raw/commons_sharealike_research'
OUT=ROOT/'datasets/interim/commons_sharealike_crops'
METADATA=ROOT/'datasets/splits/commons_sharealike_provisional.csv'
# Manually inspected contact-sheet candidate -> normalized rough xyxy crop.
BOXES={
'40974583':('food_005',(.08,.32,.94,.99)), '74703285':('food_005',(.10,.25,.88,.93)),
'102729310':('food_005',(.02,.25,.62,.98)), '40983406':('food_005',(.29,.31,.97,.96)),
'40890531':('food_005',(.02,.17,.58,.88)), '40847754':('food_005',(.02,.14,.77,.98)),
'102722574':('food_005',(.02,.24,.69,.97)), '139474246':('food_005',(.05,.08,.82,.96)),
'40503879':('food_005',(.29,.16,.98,.97)), '161529283':('food_005',(.02,.24,.69,.96)),
'40990863':('food_005',(.27,.31,.96,.99)), '40716283':('food_005',(.25,.19,.95,.98)),
'40875775':('food_005',(.06,.07,.94,.98)), '72773337':('food_005',(.22,.09,.94,.96)),
'40802331':('food_006',(.07,.07,.92,.94)), '40754063':('food_006',(.05,.18,.82,.92)),
'40916349':('food_006',(.02,.02,.98,.98)), '40960125':('food_006',(.05,.11,.94,.95)),
'40700806':('food_006',(.03,.23,.98,.93)), '40894528':('food_006',(.02,.25,.95,.94)),
'40977785':('food_006',(.02,.02,.98,.98)), '40987917':('food_006',(.03,.10,.97,.96)),
'162621724':('food_006',(.04,.11,.88,.95)), '40974928':('food_006',(.08,.07,.97,.92)),
'203071632':('food_006',(.10,.16,.95,.91)), '40983934':('food_006',(.03,.05,.97,.97)),
'40827055':('food_006',(.09,.19,.90,.93)), '40848186':('food_006',(.04,.03,.93,.95)),
'203829462':('food_006',(.04,.03,.93,.96)), '203672027':('food_006',(.03,.04,.90,.97)),
'40732542':('food_006',(.04,.05,.94,.97)), '40788251':('food_006',(.03,.17,.95,.97)),
'103447913':('food_006',(.04,.05,.94,.96)), '125738238':('food_006',(.03,.04,.97,.95)),
'95017304':('food_015',(.07,.08,.91,.94)), '163098874':('food_015',(.07,.03,.93,.97)),
'142498377':('food_015',(.06,.09,.94,.92)), '144598161':('food_015',(.04,.11,.94,.92)),
'139222428':('food_015',(.13,.18,.89,.89)), '102743630':('food_015',(.44,.29,.96,.95)),
'40954115':('food_015',(.06,.03,.94,.97)), '99992827':('food_015',(.03,.04,.97,.97)),
'54932024':('food_015',(.07,.09,.93,.95)),
}

def main():
    if METADATA.exists():
        raise FileExistsError('Inspect existing provisional metadata before rebuilding')
    plan=json.loads(PLAN.read_text(encoding='utf-8'))
    entries={item['commons_page_id']:item for item in plan['images']}
    if not set(BOXES).issubset(entries):
        raise ValueError('Reviewed plan lacks one or more chosen original photos')
    OUT.mkdir(parents=True,exist_ok=True)
    records=[]
    for page_id,(label,box) in BOXES.items():
        info=entries[page_id]
        if info['license']!='CC BY-SA 4.0' or 'creativecommons.org/licenses/by-sa/4.0' not in info['license_url']:
            raise ValueError('Derived photo does not meet per-file CC BY-SA terms')
        ext=Path(urlparse(info['source_image_url']).path).suffix.lower()
        source=(RAW/info['class_candidate']/page_id/('photo'+ext)).resolve(strict=True)
        if not source.is_relative_to(RAW):
            raise ValueError('Source escaped research raw directory')
        with source.open('rb') as stream:
            sha1=hashlib.file_digest(stream,'sha1').hexdigest()
        if sha1!=info['commons_sha1']:
            raise ValueError('Publisher image hash mismatch: '+page_id)
        with Image.open(source) as image:
            image.load()
            oriented=ImageOps.exif_transpose(image).convert('RGB')
            bounds=tuple(round(v) for v in (box[0]*oriented.width,box[1]*oriented.height,box[2]*oriented.width,box[3]*oriented.height))
            crop=oriented.crop(bounds)
            crop.thumbnail((1600,1600),Image.Resampling.LANCZOS)
        if min(crop.size)<64:
            raise ValueError('Crop too small: '+page_id)
        folder=OUT/page_id
        folder.mkdir(parents=True,exist_ok=False)
        target=folder/'crop.jpg'
        crop.save(target,'JPEG',quality=92,optimize=True)
        with target.open('rb') as stream:
            crop_hash=hashlib.file_digest(stream,'sha256').hexdigest()
        creator_hash=hashlib.sha256(info['creator'].casefold().strip().encode('utf-8')).hexdigest()[:16]
        records.append({'image_path':target.relative_to(ROOT/'datasets/interim').as_posix(),
                        'class_name':label,'group_id':'creator:'+creator_hash,
                        'original_page_id':page_id,'source_url':info['source_file_page'],
                        'creator':info['creator'],'license':'CC BY-SA 4.0',
                        'license_url':info['license_url'],'source_sha1':sha1,
                        'crop_sha256':crop_hash,'normalized_box_xyxy':','.join(map(str,box)),
                        'review_status':'provisional_ai_contact_sheet_review;sharealike_research_only'})
    with METADATA.open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader();writer.writerows(records)
    print('Research-only provisional cropped photos',len(records),'class counts',{key:sum(r['class_name']==key for r in records) for key in ('food_005','food_006','food_015')})

if __name__=='__main__':
    main()
