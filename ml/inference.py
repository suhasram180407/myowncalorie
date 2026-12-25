"""Load a genuinely trained, SHA-verified classifier and classify RGB images."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image
from .pipeline import build_model, image_transform, sha256


class Classifier:
    def __init__(self, manifest_path, device='cpu'):
        manifest_path = Path(manifest_path).resolve(strict=True)
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('schema_version') not in (1, 2) or manifest.get('epochs_completed', 0) <= 0:
            raise ValueError('Manifest is not a completed training run')
        name = manifest['checkpoint']
        if name != 'model.pt':
            raise ValueError('Unexpected checkpoint path')
        checkpoint = manifest_path.parent / name
        if sha256(checkpoint) != manifest['sha256']:
            raise ValueError('Checkpoint checksum mismatch')
        self.labels = manifest['labels']
        self.transform = image_transform(manifest['image_size'])
        self.device = torch.device(device)
        self.model = build_model(manifest['architecture'], len(self.labels))
        self.model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        self.model.to(self.device).eval()
        self.manifest = manifest

    @classmethod
    def from_registry(cls, registry_path, run_id=None, device='cpu', *, development=False):
        registry_path = Path(registry_path).resolve(strict=True)
        registry = json.loads(registry_path.read_text(encoding='utf-8'))
        target = run_id or registry.get('latest')
        if not target:
            raise ValueError('No approved production model in the registry')
        entry = next((r for r in registry['runs'] if r['run_id'] == target), None)
        if entry is None or entry['manifest'] != f'runs/{target}/manifest.json':
            raise ValueError('Run not found in registry')
        if not development:
            approval = entry.get('approval') or {}
            if entry.get('status') != 'production' or registry.get('latest') != target:
                raise ValueError('Only the explicitly promoted production model may be served')
            if any(approval.get(gate) != 'passed' for gate in ('license_review', 'independent_evaluation', 'cpu_parity', 'calibration')):
                raise ValueError('Model lacks independent production approval gates')
        elif entry.get('status') not in ('candidate', 'production'):
            raise ValueError('Unrecognized development model status')
        instance = cls(registry_path.parent / entry['manifest'], device=device)
        if instance.manifest['sha256'] != entry['checkpoint_sha256']:
            raise ValueError('Registry checksum mismatch')
        return instance

    def predict(self, image: str | Path | Image.Image, top_k=3):
        if isinstance(image, (str, Path)):
            with Image.open(image) as im:
                tensor = self.transform(im.convert('RGB'))
        else:
            tensor = self.transform(image.convert('RGB'))
        with torch.inference_mode():
            probabilities = self.model(tensor.unsqueeze(0).to(self.device)).softmax(1)[0]
        values, indices = probabilities.topk(min(max(int(top_k), 1), len(self.labels)))
        return [{'label': self.labels[idx], 'score': float(value), 'score_type': 'uncalibrated_softmax'}
                for value, idx in zip(values.cpu().tolist(), indices.cpu().tolist())]
