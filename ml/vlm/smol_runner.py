"""Pinned local SmolVLM2 inference research adapter; never generates nutrient numbers.

Use only checksum-verified Safetensors from scripts/download_smolvlm2.py. Local
Transformers classes only (trust_remote_code=False). This is NOT production
multi-food segmentation or calibrated recognition.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # trusted project code, never a dataset directory
import psutil
import torch
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor
from ml.vlm.contracts import parse_visual_json

MANIFEST = ROOT / 'models/registry/smolvlm2_500m_source.json'
EXPECTED_ID = 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct'
EXPECTED_REVISION = '4cde9d208e19519c36917aa170fffc7e381aa0ad'
PROMPT = ('Describe ONLY what is visible in this food photograph. Identify each distinct food item, '
          'the most specific dish variety supported by the image, visible primary ingredients '
          '(not recipe assumptions), and visible piece counts where countable. If unclear, '
          'say uncertain and give at most three alternatives. If there is no recognizable food, '
          'set unknown_food=true. Never guess oil, ghee, salt, sugar, hidden ingredients, grams, '
          'calories or nutrient values. Return ONLY JSON: '
          '{"foods":[{"name":"...","category":"...","visible_ingredients":[],"pieces_visible":null,'
          '"alternatives":[],"visual_evidence":"...","status":"observed"}],'
          '"unknown_food":false,"image_quality_warning":null}.')


def sha256(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            value.update(block)
    return value.hexdigest()


def verify_local_model():
    manifest=json.loads(MANIFEST.read_text(encoding='utf-8'))
    if manifest['model_id'] != EXPECTED_ID or manifest['revision'] != EXPECTED_REVISION or manifest['trust_remote_code'] is not False:
        raise ValueError('Pinned official VLM identity/revision changed')
    folder=Path(manifest['prepared_directory']).resolve(strict=True)
    if not folder.is_relative_to(ROOT/'models/pretrained/smolvlm2_500m'):
        raise ValueError('VLM directory escaped reviewed model location')
    for item in manifest['files']:
        path=(folder/item['name']).resolve(strict=True)
        if not path.is_relative_to(ROOT/'models/pretrained/smolvlm2_500m') or path.stat().st_size != item['bytes']:
            raise ValueError('Model file missing, moved or changed: '+item['name'])
        if sha256(path) != item['local_sha256']:
            raise ValueError('Model checksum mismatch: '+item['name'])
    return folder, manifest


def inspect_image(path):
    path=Path(path).resolve(strict=True)
    if path.stat().st_size > 10_000_000:
        raise ValueError('Image exceeds research input byte limit')
    with Image.open(path) as image:
        if image.format not in ('JPEG','PNG','WEBP') or image.width*image.height > 24_000_000 or min(image.size) < 64:
            raise ValueError('Unsupported image encoding or dimensions')
        image.verify()
    with Image.open(path) as image:
        image.load()
        oriented=ImageOps.exif_transpose(image).convert('RGB')
        return oriented

class SmolVLMResearch:
    def __init__(self, device='cuda', max_image_edge=768):
        self.folder,self.manifest=verify_local_model()
        if device not in ('cuda','cpu'):
            raise ValueError('Device must be cpu or cuda')
        if device=='cuda' and (not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 2_500_000_000):
            raise RuntimeError('GPU not available or insufficient free VRAM; explicitly request CPU')
        if psutil.virtual_memory().available < 5_000_000_000:
            raise RuntimeError('Insufficient free system RAM for pinned VLM load')
        self.device=device
        self.processor=AutoProcessor.from_pretrained(str(self.folder),local_files_only=True,trust_remote_code=False)
        self.processor.image_processor.do_resize=True
        self.processor.image_processor.size={'longest_edge':int(max_image_edge)}
        dtype=torch.float16 if device=='cuda' else torch.float32
        self.model=AutoModelForImageTextToText.from_pretrained(str(self.folder),local_files_only=True,
            trust_remote_code=False,use_safetensors=True,low_cpu_mem_usage=True,
            dtype=dtype,device_map=device).eval()

    def generate(self, path, prompt=PROMPT, max_new_tokens=160):
        image=inspect_image(path)
        messages=[{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':prompt}]}]
        # Processor may accept PIL directly; first real execution establishes compatibility.
        before=time.perf_counter()
        inputs=self.processor.apply_chat_template(messages,add_generation_prompt=True,tokenize=True,
                     return_dict=True,return_tensors='pt').to(self.model.device)
        if self.device=='cuda':
            torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            output=self.model.generate(**inputs,max_new_tokens=max_new_tokens,do_sample=False)
        if self.device=='cuda':
            torch.cuda.synchronize()
        raw=self.processor.batch_decode(output[:,inputs['input_ids'].shape[-1]:],skip_special_tokens=True)[0]
        result={'model_id':self.manifest['model_id'],'revision':self.manifest['revision'],
                'device':self.device,'raw_text':raw,'latency_seconds':round(time.perf_counter()-before,3),
                'peak_gpu_allocated_mib':round(torch.cuda.max_memory_allocated()/1024**2,2) if self.device=='cuda' else None,
                'structured_output':None,'structured_valid':False,
                'warning':'Pretrained research VLM output is unverified visual description, not measured nutrition or segment masks.'}
        try:
            result['structured_output']=parse_visual_json(raw).model_dump()
            result['structured_valid']=True
        except (ValueError,Exception) as exc:
            # Preserve the actual generated text for error analysis, never invent JSON.
            result['parse_error']=str(exc)[:200]
        return result
