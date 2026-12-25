"""Real research-weight API integration; never a production recognition acceptance test."""
import os
from pathlib import Path
from types import SimpleNamespace
import pytest
from fastapi.testclient import TestClient
from backend.app.main import app, research_classifier
from backend.app.security import current_user

ROOT = Path(__file__).resolve().parents[2]
IMAGE = ROOT / 'datasets/interim/commons_food_crops/41432080/crop.jpg'
RUN = '20261215T161717Z-b31937cd'
CHECKPOINT = ROOT / 'models/registry/runs' / RUN / 'model.pt'

@pytest.mark.skipif(not (IMAGE.exists() and CHECKPOINT.exists()), reason='Licensed research crop/checkpoint not available in this checkout')
def test_real_candidate_is_admin_only_and_uncalibrated(monkeypatch):
    monkeypatch.setenv('ENABLE_RESEARCH_INFERENCE', '1')
    monkeypatch.setenv('RESEARCH_RUN_ID', RUN)
    research_classifier.cache_clear()
    try:
        app.dependency_overrides[current_user] = lambda: SimpleNamespace(is_admin=False)
        with TestClient(app) as client:
            denied = client.post('/api/v1/research/classify-single', files={'image': ('idli.jpg', IMAGE.read_bytes(), 'image/jpeg')})
            assert denied.status_code == 403
        app.dependency_overrides[current_user] = lambda: SimpleNamespace(is_admin=True)
        with TestClient(app) as client:
            result = client.post('/api/v1/research/classify-single', files={'image': ('idli.jpg', IMAGE.read_bytes(), 'image/jpeg')})
            assert result.status_code == 200, result.text
            body = result.json()
            assert body['mode'] == 'research_only_single_food'
            assert body['model_version'] == RUN
            assert body['calibrated'] is False and body['image_retained'] is False
            assert len(body['candidates']) == 3
            assert all(candidate['score_type'] == 'uncalibrated_softmax' for candidate in body['candidates'])
            assert {candidate['label'] for candidate in body['candidates']} == {'food_005', 'food_006', 'food_015'}
            assert 'nutrients' not in body
    finally:
        app.dependency_overrides.pop(current_user, None)
        research_classifier.cache_clear()
