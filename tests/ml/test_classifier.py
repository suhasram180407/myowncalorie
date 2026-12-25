"""Synthetic architecture tests only; never real-food recognition or measured accuracy."""
import json
from pathlib import Path
import pytest
import torch
from PIL import Image
from ml.pipeline import build_model, check_near_duplicate_leakage, metrics, set_backbone_trainable, sha256
from ml.inference import Classifier


def test_transfer_learning_freezes_only_backbone():
    for architecture in ('mobilenet_v3_small', 'resnet18', 'efficientnet_b0'):
        model = build_model(architecture, 3, pretrained=False)
        set_backbone_trainable(model, architecture, False)
        assert any(parameter.requires_grad for parameter in model.parameters())
        assert any(not parameter.requires_grad for parameter in model.parameters())
        set_backbone_trainable(model, architecture, True)
        assert all(parameter.requires_grad for parameter in model.parameters())


def test_candidate_schema2_loader_returns_uncalibrated_scores(tmp_path: Path):
    model = build_model('mobilenet_v3_small', 2, pretrained=False)
    torch.save(model.state_dict(), tmp_path / 'model.pt')
    manifest = {'schema_version': 2, 'epochs_completed': 1,
                'checkpoint': 'model.pt', 'sha256': sha256(tmp_path / 'model.pt'),
                'labels': ['synthetic_red', 'synthetic_blue'], 'image_size': 96,
                'architecture': 'mobilenet_v3_small'}
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    candidate = Classifier(tmp_path / 'manifest.json')
    result = candidate.predict(Image.new('RGB', (100, 100), 'red'))
    assert len(result) == 2
    assert all(x['score_type'] == 'uncalibrated_softmax' and 0 <= x['score'] <= 1 for x in result)
    assert 'confidence' not in result[0]
    run_dir = tmp_path / 'runs' / 'synthetic-candidate'
    run_dir.mkdir(parents=True)
    (run_dir / 'model.pt').write_bytes((tmp_path / 'model.pt').read_bytes())
    (run_dir / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    registry = {'schema_version': 1, 'latest': 'synthetic-candidate', 'runs': [{
        'run_id': 'synthetic-candidate', 'manifest': 'runs/synthetic-candidate/manifest.json',
        'checkpoint_sha256': manifest['sha256'], 'status': 'candidate'}]}
    (tmp_path / 'registry.json').write_text(json.dumps(registry), encoding='utf-8')
    with pytest.raises(ValueError, match='production'):
        Classifier.from_registry(tmp_path / 'registry.json')
    assert Classifier.from_registry(tmp_path / 'registry.json', run_id='synthetic-candidate', development=True).labels == manifest['labels']
    (tmp_path / 'model.pt').write_bytes(b'corrupt synthetic checkpoint')
    with pytest.raises(ValueError, match='checksum'):
        Classifier(tmp_path / 'manifest.json')


def test_classifier_split_rejects_near_duplicate_plate_views():
    splits = {'train': [{'path': 'a.jpg', 'dhash': '0000000000000000'}],
              'val': [{'path': 'b.jpg', 'dhash': '0000000000000001'}], 'test': []}
    with pytest.raises(ValueError, match='Perceptual near-duplicate'):
        check_near_duplicate_leakage(splits)


def test_macro_metrics_and_top3_without_claiming_model_accuracy():
    result = metrics([0, 1, 2], [0, 0, 2], ['a', 'b', 'c'], [[0, 1, 2], [1, 0, 2], [2, 1, 0]])
    assert result['samples'] == 3
    assert result['accuracy'] == pytest.approx(2 / 3)
    assert result['macro_recall'] == pytest.approx(2 / 3)
    assert result['top3_accuracy'] == 1
