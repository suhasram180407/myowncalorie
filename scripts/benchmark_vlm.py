"""Run pinned pretrained VLM on real photo benchmarks; no fabricated accuracy.

Data labels are AI-provisional. Save raw model outputs verbatim for independent
human review; do not claim ground-truth precision/recall from this set.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from ml.vlm.smol_runner import PROMPT, SmolVLMResearch
from ml.vlm.qwen_runner import QwenVLMResearch

CAPTION='List only the distinct foods visibly present in this photograph. If there is no food, say there is no food. Do not infer hidden ingredients, oil, salt, weights or calories.'

def checksum(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',default=str(ROOT/'datasets/manifests/vlm_benchmark_manifest.json'))
    parser.add_argument('--output',required=True)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    parser.add_argument('--model',choices=('smolvlm2_500m','qwen3_vl_2b'),default='smolvlm2_500m')
    parser.add_argument('--max-images',type=int,default=0)
    parser.add_argument('--mode',choices=('caption','structured','both'),default='both')
    args=parser.parse_args()
    output=Path(args.output).resolve()
    if output.exists():
        raise FileExistsError('Review existing benchmark output before overwriting: '+str(output))
    benchmark=json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    if benchmark.get('ground_truth_accuracy_eligible') is not False:
        raise ValueError('Benchmark annotation status unexpectedly changed; review before running')
    entries=[item for item in benchmark['images'] if item.get('use_for_vlm_inference') is not False]
    if args.max_images:
        entries=entries[:args.max_images]
    model=SmolVLMResearch(device=args.device,max_image_edge=768) if args.model=='smolvlm2_500m' else QwenVLMResearch(device=args.device)
    results=[]
    for item in entries:
        image=(ROOT/item['image_path']).resolve(strict=True)
        if not image.is_relative_to(ROOT/'datasets/raw') or checksum(image)!=item['sha256']:
            raise ValueError('Benchmark image changed or escaped source root: '+item['id'])
        variants={}
        if args.mode in ('caption','both'):
            variants['caption']=model.generate(image,prompt=CAPTION,max_new_tokens=112)
        if args.mode in ('structured','both'):
            variants['structured']=model.generate(image,prompt=PROMPT,max_new_tokens=190)
        record={'id':item['id'],'image_path':item['image_path'],'source_file_page':item['source_file_page'],
                'image_sha256':item['sha256'],'expected_visible_foods_provisional':item['expected_visible_foods'],
                'expected_kind_provisional':item['kind'],'variants':variants}
        results.append(record)
        print('OBSERVED',item['id'],{name:{'text':value['raw_text'],'valid':value['structured_valid'],
                    'seconds':value['latency_seconds']} for name,value in variants.items()},flush=True)
    report={'schema_version':1,'created_utc':datetime.now(timezone.utc).isoformat(),
            'model_id':model.manifest['model_id'],'revision':model.manifest['revision'],
            'device':args.device,'model_choice':args.model,
            'processor_limits':'Smol longest edge 768 px; Qwen max 384*28*28 pixels (input thumbnail 2048px)','annotation_status':'AI provisional; not independent ground truth',
            'no_accuracy_claim':True,'samples':len(results),'results':results}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('BENCHMARK_SAVED',output,'samples',len(results))

if __name__=='__main__':
    main()
