"""Compare concise Qwen prompts on SAME exploratory images; no final accuracy claim."""
import json
import sys
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from ml.vlm.qwen_runner import QwenVLMResearch

CAPTION='Look at the picture. Name the visible food dishes in one short sentence. If it shows only a plate, write empty plate.'
STRUCTURED=('Inspect the picture. Return one short valid JSON object ONLY, no Markdown. '
            'Use {"foods":[{"name":"dish name"}],"unknown_food":false}. '
            'List each visually distinct food dish once. For an empty plate use '
            '{"foods":[],"unknown_food":true}. Do not invent ingredients, oil, '
            'nutrients, recipes or weights.')
DATA=ROOT/'datasets/manifests/vlm_benchmark_manifest.json'
OUT=ROOT/'reports/vlm_qwen_prompt_short.json'
if OUT.exists():
    raise FileExistsError('Inspect existing candidate result before overwriting')
items=json.loads(DATA.read_text(encoding='utf-8'))['images']
model=QwenVLMResearch('cuda')
results=[]
for item in items:
    if item.get('use_for_vlm_inference') is False:
        continue
    path=(ROOT/item['image_path']).resolve(strict=True)
    caption=model.generate(path,CAPTION,max_new_tokens=60)
    structured=model.generate(path,STRUCTURED,max_new_tokens=128)
    results.append({'id':item['id'],'source_file_page':item['source_file_page'],
                    'expected_visible_foods_provisional':item['expected_visible_foods'],
                    'caption':caption,'structured':structured})
    print('OBSERVED',item['id'],'caption',repr(caption['raw_text'][:250]),
          'json_valid',structured['structured_valid'],'json',repr(structured['raw_text'][:450]),flush=True)
payload={'created_utc':datetime.now(timezone.utc).isoformat(),'model_id':model.manifest['model_id'],
         'revision':model.manifest['revision'],'benchmark_manifest':str(DATA),
         'caption_prompt':CAPTION,'structured_prompt':STRUCTURED,
         'annotation_status':'AI provisional; prompts tuned on same images, not independent evaluation',
         'samples':len(results),'structured_valid_count':sum(x['structured']['structured_valid'] for x in results),
         'results':results}
OUT.write_text(json.dumps(payload,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
print('SAVED',OUT,'valid_json',payload['structured_valid_count'],'/',len(results))
