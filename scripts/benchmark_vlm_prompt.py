"""Evaluate shorter schema prompt on the same exploratory VLM photos.

This is prompt-development data, NOT an independent test set. No metric is a
validated recognition accuracy without human-reviewed reference annotations.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from ml.vlm.smol_runner import SmolVLMResearch

PROMPT=('Look at this photograph. Reply with ONLY one minified JSON object. '
        'Use keys "foods" (an array of objects, each with only a "name" string) '
        'and "unknown_food" (boolean). List each distinct visible food once. '
        'If there is no food, use an empty array and unknown_food true. '
        'Do not add any other words, hidden ingredients, calories, weights or nutrient values.')
DATA=ROOT/'datasets/manifests/vlm_benchmark_manifest.json'
OUT=ROOT/'reports/vlm_smolvlm_short_prompt.json'
if OUT.exists():
    raise FileExistsError('Inspect previous prompt result before rerunning')
manifest=json.loads(DATA.read_text(encoding='utf-8'))
model=SmolVLMResearch('cuda',max_image_edge=768)
results=[]
for item in manifest['images']:
    if item.get('use_for_vlm_inference') is False:
        continue
    path=(ROOT/item['image_path']).resolve(strict=True)
    result=model.generate(path,prompt=PROMPT,max_new_tokens=96)
    results.append({'id':item['id'],'source_file_page':item['source_file_page'],
                    'expected_visible_foods_provisional':item['expected_visible_foods'],
                    'result':result})
    print('OBSERVED',item['id'],result['structured_valid'],repr(result['raw_text'][:400]),result['latency_seconds'],flush=True)
payload={'created_utc':datetime.now(timezone.utc).isoformat(),'model_id':model.manifest['model_id'],
         'revision':model.manifest['revision'],'benchmark_manifest':str(DATA),
         'prompt':PROMPT,'note':'Prompt optimization on same AI-provisional images; no held-out accuracy claim.',
         'samples':len(results),'valid_json_count':sum(x['result']['structured_valid'] for x in results),
         'results':results}
OUT.write_text(json.dumps(payload,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
print('SAVED',OUT,'structured_valid',payload['valid_json_count'],'/',len(results))
