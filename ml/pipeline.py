"""Dataset validation, leakage-safe splits, architectures and classification metrics."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

# Add only this repository's trusted source root; never import from the data root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_pipeline.validation.images import inspect_image

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import models, transforms
import yaml

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
SPLITS = ('train', 'val', 'test')


def config(path):
    with open(path, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError('Configuration must be a YAML mapping')
    return cfg


def safe_relative(root: Path, value: str) -> str:
    if not value or Path(value).is_absolute() or '\\' in value:
        raise ValueError(f'Image path must be relative and use forward slashes: {value!r}')
    full = (root / value).resolve(strict=True)
    if not full.is_relative_to(root) or not full.is_file() or full.suffix.lower() not in EXTENSIONS:
        raise ValueError(f'Invalid or out-of-root image: {value!r}')
    return full.relative_to(root).as_posix()


def collect(root: Path, metadata: Path | None, image_column='image_path', label_column='class_name', group_column='group_id'):
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError('data_root must be a directory')
    rows = []
    if metadata:
        with metadata.open(newline='', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            needed = {image_column, label_column}
            if not reader.fieldnames or not needed.issubset(reader.fieldnames):
                raise ValueError(f'Metadata CSV must have columns {sorted(needed)}')
            grouped = group_column in reader.fieldnames
            for row in reader:
                path = safe_relative(root, row[image_column])
                label = row[label_column].strip()
                group = row[group_column].strip() if grouped else None
                if not label or (grouped and not group):
                    raise ValueError(f'Empty label/group for {path}')
                rows.append({'path': path, 'label': label, 'group': group})
    else:
        for child in sorted(root.iterdir()):
            if child.is_dir() and not child.is_symlink():
                for p in sorted(child.rglob('*')):
                    if p.suffix.lower() in EXTENSIONS:
                        rows.append({'path': safe_relative(root, p.relative_to(root).as_posix()),
                                     'label': child.name, 'group': None})
    paths = [r['path'] for r in rows]
    if len(set(paths)) != len(paths):
        raise ValueError('Duplicate image paths in dataset')
    if len(rows) < 3 or len({r['label'] for r in rows}) < 2:
        raise ValueError('Need at least two labeled classes and three images')
    # Validate full image decode and hash before any split; no labels are inferred.
    hashes = {}
    for row in rows:
        image = inspect_image(root / row['path'])
        if not image.valid:
            raise ValueError(f'Invalid image {row["path"]}: {image.error}')
        if image.sha256 in hashes:
            raise ValueError(f'Identical image bytes in {hashes[image.sha256]!r} and {row["path"]!r}; remove duplicate')
        hashes[image.sha256] = row['path']
        row['sha256'] = image.sha256
        row['dhash'] = image.dhash
    return rows


def split_rows(rows, ratios, seed):
    if len(ratios) != 3 or any(not 0 < v < 1 for v in ratios) or not np.isclose(sum(ratios), 1):
        raise ValueError('split ratios must be three positive values summing to 1')
    labels = sorted({r['label'] for r in rows})
    grouped = rows[0]['group'] is not None
    if any((r['group'] is not None) != grouped for r in rows):
        raise ValueError('Mixed grouped and ungrouped records')
    for label in labels:
        samples = [r for r in rows if r['label'] == label]
        if len({r['group'] for r in samples}) < 3 if grouped else len(samples) < 3:
            raise ValueError(f'Class {label!r} needs at least 3 independent groups/images for train/val/test')
    if not grouped:
        rng = random.Random(seed)
        result = {s: [] for s in SPLITS}
        for label in labels:
            items = sorted((r for r in rows if r['label'] == label), key=lambda x: x['path'])
            rng.shuffle(items)
            n = len(items)
            counts = [max(1, round(n * ratios[0])), max(1, round(n * ratios[1]))]
            counts[0] = min(counts[0], n - 2)
            counts[1] = min(counts[1], n - counts[0] - 1)
            for split, chunk in zip(SPLITS, (items[:counts[0]], items[counts[0]:sum(counts)], items[sum(counts):])):
                result[split].extend(chunk)
    else:
        groups = defaultdict(list)
        for row in rows:
            groups[row['group']].append(row)
        totals = Counter(r['label'] for r in rows)
        best = None
        best_score = float('inf')
        # Multiple deterministic restarts yield better coverage for imbalanced group sizes.
        for attempt in range(512):
            rng = random.Random(seed + attempt)
            keys = sorted(groups)
            rng.shuffle(keys)
            keys.sort(key=lambda k: -len(groups[k]))
            result = {s: [] for s in SPLITS}
            counts = {s: Counter() for s in SPLITS}
            for key in keys:
                group_counts = Counter(r['label'] for r in groups[key])
                def score(s):
                    candidate = counts[s] + group_counts
                    return sum(((candidate[c] - totals[c] * ratios[SPLITS.index(s)]) / max(totals[c], 1)) ** 2 -
                               ((counts[s][c] - totals[c] * ratios[SPLITS.index(s)]) / max(totals[c], 1)) ** 2
                               for c in labels)
                split = min(SPLITS, key=lambda s: (score(s), sum(counts[s].values()), s))
                result[split].extend(groups[key])
                counts[split].update(group_counts)
            if all(counts[s][c] > 0 for s in SPLITS for c in labels):
                deviation = sum(abs(counts[s][c] / totals[c] - ratios[i]) for i, s in enumerate(SPLITS) for c in labels)
                if deviation < best_score:
                    best, best_score = result, deviation
        if best is None:
            raise ValueError('Cannot make three group-disjoint splits containing every class; add independent groups')
        result = best
    for split in SPLITS:
        result[split].sort(key=lambda r: r['path'])
    assert len({r['path'] for s in SPLITS for r in result[s]}) == len(rows)
    if grouped:
        assert sum(len({r['group'] for r in result[s]}) for s in SPLITS) == len({r['group'] for r in rows})
    check_near_duplicate_leakage(result)
    return result


def check_near_duplicate_leakage(splits, max_distance=4):
    """Reject cross-split dHash candidates for human review, without relabeling.

    Five disjoint bit segments ensure any 64-bit hashes at Hamming distance <=4
    share at least one segment; avoids quadratic checks for ordinary photographs.
    Similar-looking foods may be false positives; an explicit reviewed grouping
    or separation of ambiguous images is required before trusted evaluation.
    """
    buckets = defaultdict(lambda: defaultdict(list))
    for split in SPLITS:
        for row in splits[split]:
            value = int(row['dhash'], 16)
            for segment, offset in enumerate((0, 13, 26, 39, 52)):
                width = 12 if segment == 4 else 13
                key = (segment, (value >> offset) & ((1 << width) - 1))
                for other_split, candidates in buckets[key].items():
                    if other_split == split:
                        continue
                    for other in candidates:
                        if (value ^ other['value']).bit_count() <= max_distance:
                            raise ValueError(f'Perceptual near-duplicate across {split}/{other_split}: '
                                             f'{row["path"]} vs {other["path"]}; review grouping')
                buckets[key][split].append({'path': row['path'], 'value': value})


def image_transform(image_size, train=False):
    steps = [transforms.Resize((image_size, image_size))]
    if train:
        steps.extend([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(12),
            transforms.RandomPerspective(distortion_scale=0.12, p=0.25),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.03, hue=0),
            transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.2, 1.0))], p=0.1),
        ])
    steps += [transforms.ToTensor(), transforms.Normalize([.485, .456, .406], [.229, .224, .225])]
    return transforms.Compose(steps)


class LabeledImages(Dataset):
    def __init__(self, root, rows, labels, image_size, train=False):
        self.root = Path(root).resolve()
        self.rows = rows
        self.mapping = {c: i for i, c in enumerate(labels)}
        self.transform = image_transform(image_size, train)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = self.root / safe_relative(self.root, row['path'])
        with Image.open(path) as im:
            image = ImageOps.exif_transpose(im).convert('RGB')
        return self.transform(image), self.mapping[row['label']]


def build_model(architecture, num_classes, pretrained=False, pretrained_checkpoint=None):
    """Load reviewed official weights from an isolated file, never auto-download.

    Inference always uses pretrained=False and restores the trained candidate state.
    """
    if architecture == 'mobilenet_v3_small':
        model = models.mobilenet_v3_small(weights=None)
        head = model.classifier[3]
        replace = lambda: model.classifier.__setitem__(3, torch.nn.Linear(head.in_features, num_classes))
    elif architecture == 'efficientnet_b0':
        model = models.efficientnet_b0(weights=None)
        head = model.classifier[1]
        replace = lambda: model.classifier.__setitem__(1, torch.nn.Linear(head.in_features, num_classes))
    elif architecture == 'resnet18':
        model = models.resnet18(weights=None)
        head = model.fc
        replace = lambda: setattr(model, 'fc', torch.nn.Linear(head.in_features, num_classes))
    else:
        raise ValueError(f'Unsupported architecture: {architecture}')
    if pretrained:
        if not pretrained_checkpoint:
            raise ValueError('An audited, checksum-verified official checkpoint is required')
        checkpoint = Path(pretrained_checkpoint).resolve(strict=True)
        # PyTorch 2.6 restricted deserialization; never run a script from this directory.
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        model.load_state_dict(state, strict=True)
    replace()
    return model


def set_backbone_trainable(model, architecture, trainable):
    """Freeze features but keep the newly initialized classification head trainable."""
    for parameter in model.parameters():
        parameter.requires_grad_(trainable)
    head = model.fc if architecture == 'resnet18' else model.classifier
    for parameter in head.parameters():
        parameter.requires_grad_(True)


def metrics(true, predicted, labels, top3_predictions=None):
    matrix = [[0] * len(labels) for _ in labels]
    for t, p in zip(true, predicted):
        matrix[t][p] += 1
    per_class = {}
    f1, precisions, recalls = [], [], []
    for i, label in enumerate(labels):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted_count = sum(row[i] for row in matrix)
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1.append(score)
        precisions.append(precision)
        recalls.append(recall)
        per_class[label] = {'support': support, 'precision': precision, 'recall': recall, 'f1': score}
    return {'accuracy': sum(matrix[i][i] for i in range(len(labels))) / len(true) if true else 0,
            'macro_precision': sum(precisions) / len(labels),
            'macro_recall': sum(recalls) / len(labels),
            'macro_f1': sum(f1) / len(labels),
            'top3_accuracy': (sum(t in top for t, top in zip(true, top3_predictions)) / len(true)) if true and top3_predictions is not None else None,
            'per_class': per_class, 'confusion_matrix': matrix,
            'confusion_labels': labels, 'samples': len(true)}


def evaluate(model, loader, device, labels, loss_function=None):
    model.eval()
    true, predictions, top3 = [], [], []
    loss_sum = 0.0
    with torch.inference_mode():
        for images, targets in loader:
            outputs = model(images.to(device))
            if loss_function is not None:
                loss_sum += loss_function(outputs, targets.to(device)).item() * len(targets)
            true.extend(targets.tolist())
            predictions.extend(outputs.argmax(1).cpu().tolist())
            top3.extend(outputs.topk(min(3, len(labels)), dim=1).indices.cpu().tolist())
    result = metrics(true, predictions, labels, top3)
    result['loss'] = loss_sum / len(true) if true and loss_function is not None else None
    return result


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True) + '\n', encoding='utf-8')
