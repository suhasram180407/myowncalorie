"""Convert actual Qwen image captions to strict JSON via same local VLM.

Uses exploratory same-image caption outputs, not independent accuracy evidence.
"""
import json
import sys
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from ml.vlm.qwen_runner import QwenVLMResearch
source=ROOT/'reports/vlm_qwen_prompt_short.json'
out=ROOT/'reports/vlm_qwen_two_pass.json'
if out.exists():
    raise FileExistsError('Inspect existing two-pass output before overwriting')
payload=json.loads(source.read_text(encoding='utf-8'))
model=QwenVLMResearch('cuda')
rows=[]
for item in payload['results']:
    caption=item['caption']['raw_text']
    result=model.structure_caption(caption,max_new_tokens=112)
    rows.append({'id':item['id'],'caption':caption,'structured':result,
                 'expected_visible_foods_provisional':item['expected_visible_foods_provisional']})
    print('OBSERVED',item['id'],repr(caption),result['structured_valid'],repr(result['raw_text'][:450]),flush=True)
report={'created_utc':datetime.now(timezone.utc).isoformat(),'model_id':model.manifest['model_id'],
        'revision':model.manifest['revision'],'source_caption_run':str(source),'results':rows,
        'valid_json_count':sum(x['structured']['structured_valid'] for x in rows),
        'note':'Prompt tuning on AI-provisional images; no independently measured food recognition metrics.'}
out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
print('SAVED',out,'valid_json_count',report['valid_json_count'],'/',len(rows))
