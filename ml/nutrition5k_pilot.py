"""Exploratory, non-production Nutrition5k RGB-to-kcal regression on licensed plates.

This is NOT a dish-class classifier or a calibrated calorie estimator.
"""
import argparse
import csv
import json
import math
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from pipeline import build_model, image_transform, save_json, sha256


class DishImages(Dataset):
    def __init__(self, records, train=False):
        self.records = records
        self.transform = image_transform(128, train=train)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(record['path']) as image:
            tensor = self.transform(image.convert('RGB'))
        return tensor, torch.tensor(record['kcal'] / 500, dtype=torch.float32)


def scores(model, records, device):
    model.eval()
    actual, predicted = [], []
    with torch.inference_mode():
        for images, targets in DataLoader(DishImages(records), batch_size=4, num_workers=0):
            actual.extend((targets * 500).numpy().tolist())
            predicted.extend((model(images.to(device)).flatten().cpu() * 500).numpy().tolist())
    errors = [abs(t - p) for t, p in zip(actual, predicted)]
    mean = sum(actual) / len(actual)
    denom = sum((t - mean) ** 2 for t in actual)
    return {'samples': len(actual), 'mae_kcal': sum(errors) / len(errors),
            'rmse_kcal': math.sqrt(sum((t - p) ** 2 for t, p in zip(actual, predicted)) / len(actual)),
            'r2': 1 - sum((t - p) ** 2 for t, p in zip(actual, predicted)) / denom if denom else None,
            'actual_kcal': actual, 'predicted_kcal': predicted}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, help='Verified Nutrition5k root containing imagery/ and metadata/')
    parser.add_argument('--pilot-dir', required=True, help='Output under models/registry/pilots/')
    parser.add_argument('--report', required=True)
    parser.add_argument('--epochs', type=int, default=5)
    args = parser.parse_args()
    if args.epochs < 1:
        raise ValueError('epochs must be positive')
    root = Path(args.data_root).resolve(strict=True)
    metadata = {}
    for path in (root / 'metadata').rglob('dish_metadata_cafe*.csv'):
        with path.open(newline='', encoding='utf-8') as f:
            for fields in csv.reader(f):
                if len(fields) < 6:
                    raise ValueError(f'Invalid dish metadata row in {path}')
                dish_id = fields[0].strip()
                kcal = float(fields[1])
                if dish_id in metadata or not math.isfinite(kcal) or kcal < 0:
                    raise ValueError(f'Invalid or duplicate dish kcal label: {dish_id}')
                metadata[dish_id] = kcal
    if not metadata:
        raise ValueError('No nutrition metadata found')
    records = []
    seen_hashes = set()
    for path in sorted((root / 'imagery' / 'realsense_overhead').glob('dish_*/rgb.png')):
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root) or path.parent.name not in metadata:
            raise ValueError(f'Image outside licensed data or lacking kcal metadata: {path}')
        digest = sha256(resolved)
        if digest in seen_hashes:
            raise ValueError('Duplicate image bytes would leak across dishes')
        seen_hashes.add(digest)
        records.append({'path': str(resolved), 'dish_id': path.parent.name,
                        'kcal': metadata[path.parent.name], 'sha256': digest})
    if len(records) < 12 or len({r['dish_id'] for r in records}) != len(records):
        raise ValueError('Need 12+ distinct independently labeled dishes; no duplicate dish IDs')
    seed = 20261214
    random.Random(seed).shuffle(records)
    n = len(records)
    n_train = round(n * .7)
    n_val = max(2, round(n * .15))
    splits = {'train': records[:n_train], 'val': records[n_train:n_train+n_val],
              'test': records[n_train+n_val:]}
    if min(map(len, splits.values())) < 2:
        raise ValueError('Each split must contain at least two dishes')
    assert len({r['dish_id'] for s in splits.values() for r in s}) == len(records)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model('mobilenet_v3_small', 1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    out = Path(args.pilot_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / 'split.json', {'seed': seed, 'dish_id_groups_disjoint': True,
                                   'splits': {s: [{k: r[k] for k in ('dish_id','kcal','sha256','path')} for r in records]
                                              for s, records in splits.items()}})
    best, history = float('inf'), []
    for epoch in range(args.epochs):
        model.train()
        for images, labels in DataLoader(DishImages(splits['train'], train=True), batch_size=4,
                                         shuffle=True, num_workers=0):
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images.to(device)).flatten()
            loss = torch.nn.functional.mse_loss(outputs, labels.to(device))
            loss.backward()
            optimizer.step()
        validation = scores(model, splits['val'], device)
        history.append({'epoch': epoch + 1, 'validation_mae_kcal': validation['mae_kcal']})
        print(json.dumps(history[-1]), flush=True)
        if validation['mae_kcal'] < best:
            best = validation['mae_kcal']
            torch.save(model.cpu().state_dict(), out / 'model.pt')
            model.to(device)
    model.load_state_dict(torch.load(out / 'model.pt', map_location='cpu', weights_only=True))
    model.to(device).eval()
    test = scores(model, splits['test'], device)
    baseline = sum(r['kcal'] for r in splits['train']) / len(splits['train'])
    baseline_mae = sum(abs(r['kcal'] - baseline) for r in splits['test']) / len(splits['test'])
    manifest = {'task': 'exploratory_nutrition5k_kcal_regression', 'status': 'pilot_not_promoted',
                'created_at_utc': datetime.now(timezone.utc).isoformat(), 'dataset_license': 'CC BY 4.0',
                'dataset_source': 'https://github.com/google-research-datasets/Nutrition5k',
                'seed': seed, 'architecture': 'mobilenet_v3_small', 'pretrained': False,
                'epochs_completed': args.epochs, 'device': str(device), 'split_counts': {k: len(v) for k, v in splits.items()},
                'validation_history': history, 'test_metrics': test, 'test_train_mean_baseline_mae_kcal': baseline_mae,
                'model_sha256': sha256(out / 'model.pt'), 'torch': torch.__version__}
    save_json(out / 'manifest.json', manifest)
    print(json.dumps({'pilot_dir': str(out), 'test': test, 'baseline_mae_kcal': baseline_mae}), flush=True)
    report = Path(args.report)
    previous = report.read_text(encoding='utf-8') if report.exists() else '# Classification training report\n'
    previous = previous.split('\n## Separate exploratory Nutrition5k kcal regression pilot')[0]
    previous += ('\n## Separate exploratory Nutrition5k kcal regression pilot\n\n'
                 'This is **not** a trained dish classifier and is **not** suitable for calorie estimates in production. '
                 '24 CC BY 4.0 single-overhead RGB dishes have kcal metadata; dish identity is disjoint across '
                 'train/validation/test. A randomly initialized MobileNetV3-small was fitted to predict kcal, '
                 'with its epoch selected by validation MAE; the test set was untouched until selection. '
                 f"Counts: {manifest['split_counts']}; seed {seed}; epochs {args.epochs}; device {device}. "
                 f"Held-out test MAE {test['mae_kcal']:.2f} kcal, RMSE {test['rmse_kcal']:.2f} kcal, "
                 f"R² {test['r2'] if test['r2'] is not None else 'undefined'}; "
                 f"train-mean test baseline MAE {baseline_mae:.2f} kcal. "
                 f"Only {len(splits['test'])} independent test dishes make this extremely uncertain; no dish-class accuracy exists. "
                 f"Artifact and exact labels/predictions: `{out / 'manifest.json'}`.\n\n"
                 f"Reproduce with `.venv/Scripts/python.exe -I ml/nutrition5k_pilot.py --data-root {root} "
                 f"--pilot-dir {out} --report {report} --epochs {args.epochs}` from the project root. "
                 "Re-running replaces this pilot's artifacts and report section; the saved split manifest "
                 "records dish IDs, calorie targets, image SHA-256s and seed. No classifier was promoted.\n")
    report.write_text(previous, encoding='utf-8')


if __name__ == '__main__':
    main()
