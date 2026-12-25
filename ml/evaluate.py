"""Evaluate a saved trained checkpoint against its untouched split manifest."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from torch.utils.data import DataLoader
from ml.inference import Classifier
from ml.pipeline import LabeledImages, config, evaluate, safe_relative, save_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--data-root', help='Override original dataset location if copied unchanged')
    parser.add_argument('--output', help='Optional JSON metrics output path')
    args = parser.parse_args()
    manifest_path = Path(args.manifest).resolve(strict=True)
    classifier = Classifier(manifest_path)
    split = json.loads((manifest_path.parent / 'split.json').read_text(encoding='utf-8'))
    root = Path(args.data_root or split['data_root']).resolve(strict=True)
    rows = split['splits']
    seen, groups = set(), []
    for name in ('train', 'val', 'test'):
        for record in rows[name]:
            path = safe_relative(root, record['path'])
            if path in seen or record['label'] not in classifier.labels:
                raise ValueError('Corrupt split manifest: overlapping paths or unknown label')
            if sha256(root / path) != record['sha256']:
                raise ValueError(f'Dataset image changed since training: {path}')
            seen.add(path)
        groups.append({r['group'] for r in rows[name] if r['group'] is not None})
    if any(groups) and (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]):
        raise ValueError('Group leakage detected in split manifest')
    batch_size = int(config(args.config)['evaluation']['batch_size'])
    results = {}
    for name in ('val', 'test'):
        loader = DataLoader(LabeledImages(root, rows[name], classifier.labels, classifier.manifest['image_size']),
                            batch_size=batch_size, num_workers=0)
        results[name] = evaluate(classifier.model, loader, classifier.device, classifier.labels)
    if args.output:
        save_json(args.output, results)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
