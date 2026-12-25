"""Disabled-by-default admin VLM research preview; NOT meal analysis.

This intentionally returns no food-ID mapping, nutrition, portions or masks.
Never enable for normal users until independent quality/security gates pass.
"""
import asyncio
import os
from functools import lru_cache
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool
from .models import User
from .security import current_user

router=APIRouter(prefix='/api/v1/research',tags=['research'])
_gpu_gate=asyncio.Semaphore(1)
CAPTION=('Look at the picture. Name the visible food dishes in one short sentence. '
         'If it shows only a plate, write empty plate.')

@lru_cache(maxsize=1)
def local_model():
    from ml.vlm.qwen_runner import QwenVLMResearch
    device=os.getenv('RESEARCH_VLM_DEVICE','cuda')
    return QwenVLMResearch(device=device)

@router.post('/vlm-analyze')
async def vlm_research_analyze(image: UploadFile=File(...),user: User=Depends(current_user)):
    if not user.is_admin or os.getenv('ENABLE_RESEARCH_VLM')!='1':
        raise HTTPException(403,'Research VLM is unavailable')
    from .main import validated_food_image  # imported after FastAPI module startup
    picture=await validated_food_image(image)
    try:
        async with _gpu_gate:
            model=await asyncio.wait_for(run_in_threadpool(local_model),timeout=90)
            caption=await asyncio.wait_for(run_in_threadpool(model.generate,picture,CAPTION,72),timeout=75)
            structure=await asyncio.wait_for(run_in_threadpool(model.structure_caption,caption['raw_text'],112),timeout=75)
    except asyncio.TimeoutError as exc:
        raise HTTPException(504,'Research VLM exceeded local CPU/GPU timeout') from exc
    except (ImportError,ValueError,OSError,RuntimeError) as exc:
        raise HTTPException(503,'Research VLM unavailable; inspect model loading logs') from exc
    return {'mode':'unverified_research_vlm','model_id':model.manifest['model_id'],
            'revision':model.manifest['revision'],'device':model.device,
            'caption_unverified':caption['raw_text'],
            'visual_observation_unverified':structure['structured_output'] if structure['structured_valid'] else None,
            'structured_valid':structure['structured_valid'],
            'latency_seconds':round(caption['latency_seconds']+structure['latency_seconds'],3),
            'image_retained':False,
            'warning':'Research-only; prompts were tuned on the same seven AI-provisional photos. No calibrated food IDs, segmentation, measured portions or nutrition. Do not save as a recognized meal.'}
