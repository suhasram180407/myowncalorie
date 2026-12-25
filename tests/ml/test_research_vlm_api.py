"""Real Qwen weights + original Commons photo API test; never product acceptance."""
from pathlib import Path
from types import SimpleNamespace
import pytest
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.security import current_user
from backend.app.vlm_research import local_model

ROOT=Path(__file__).resolve().parents[2]
PHOTO=ROOT/'datasets/raw/vlm_benchmark_commons_20261216/140905425/original.jpg'
WEIGHTS=ROOT/'models/pretrained/qwen3_vl_2b/prepared/model.safetensors'

@pytest.mark.skipif(not (PHOTO.exists() and WEIGHTS.exists()),reason='Pinned Qwen checkpoint or licensed photo unavailable')
def test_admin_opt_in_real_vlm_image_inference(monkeypatch):
    monkeypatch.setenv('ENABLE_RESEARCH_VLM','1')
    monkeypatch.setenv('RESEARCH_VLM_DEVICE','cuda')
    local_model.cache_clear()
    try:
        app.dependency_overrides[current_user]=lambda:SimpleNamespace(is_admin=False)
        with TestClient(app) as client:
            denied=client.post('/api/v1/research/vlm-analyze',files={'image':('pizza.jpg',PHOTO.read_bytes(),'image/jpeg')})
            assert denied.status_code==403
        app.dependency_overrides[current_user]=lambda:SimpleNamespace(is_admin=True)
        with TestClient(app) as client:
            result=client.post('/api/v1/research/vlm-analyze',files={'image':('pizza.jpg',PHOTO.read_bytes(),'image/jpeg')})
            assert result.status_code==200,result.text
            data=result.json()
            assert data['mode']=='unverified_research_vlm'
            assert data['model_id']=='Qwen/Qwen3-VL-2B-Instruct'
            assert data['revision']=='89644892e4d85e24eaac8bacfd4f463576704203'
            assert data['image_retained'] is False
            assert 'nutrition' not in data and 'calories' not in data
            assert 'pizza' in data['caption_unverified'].casefold()
            assert data['latency_seconds']>0
            assert client.post('/api/v1/recognition/analyze',files={'image':('pizza.jpg',PHOTO.read_bytes(),'image/jpeg')}).status_code==503
    finally:
        app.dependency_overrides.pop(current_user,None)
        local_model.cache_clear()
