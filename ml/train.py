"""Reproducible transfer-learning candidate trainer; no candidate is auto-promoted.

Execute only on source-licensed, reviewed single-dish labels with group-safe splits.
"""
import argparse
import gc
import json
import os
import random
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

# -I excludes untrusted dataset directories; add only our trusted sibling source.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from torch.utils.data import DataLoader
from pipeline import (LabeledImages, build_model, collect, config, evaluate,
                      metrics, save_json, set_backbone_trainable, sha256, split_rows)


def seed_everything(seed: int, deterministic: bool):
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def verified_pretrained(tcfg, config_path):
    if not tcfg.get('pretrained', True):
        return None, None
    project = Path(config_path).resolve().parent.parent
    manifest_path = (project / tcfg['pretrained_manifest']).resolve(strict=True)
    checkpoint = (project / tcfg['pretrained_checkpoint']).resolve(strict=True)
    if not checkpoint.is_relative_to(project / 'models' / 'pretrained'):
        raise ValueError('Pretrained checkpoint must be in the dedicated isolated directory')
    record = json.loads(manifest_path.read_text(encoding='utf-8'))
    if record.get('sha256') != sha256(checkpoint) or record.get('filename') != checkpoint.name:
        raise ValueError('Pretrained checkpoint hash/name differs from verified manifest')
    if not str(record.get('source_url', '')).startswith('https://download.pytorch.org/models/'):
        raise ValueError('Pretrained source URL is not official TorchVision')
    return checkpoint, record


def train_attempt(tcfg, root, split, labels, device, run_dir, batch_size, pretrained_checkpoint=None, evaluate_test=True):
    architecture = tcfg['architecture']
    use_pretrained = bool(tcfg.get('pretrained', True))
    model = build_model(architecture, len(labels), pretrained=use_pretrained,
                        pretrained_checkpoint=pretrained_checkpoint).to(device)
    counts = Counter(row['label'] for row in split['train'])
    class_weights = torch.tensor([len(split['train']) / (len(labels) * counts[label]) for label in labels], device=device)
    loss_function = torch.nn.CrossEntropyLoss(weight=class_weights)
    image_size = int(tcfg['image_size'])
    def loader(name, train=False):
        return DataLoader(LabeledImages(root, split[name], labels, image_size, train=train),
                          batch_size=batch_size, shuffle=train, num_workers=0,
                          pin_memory=(device.type == 'cuda'))
    train_loader, val_loader, test_loader = loader('train', True), loader('val'), loader('test')
    use_amp = device.type == 'cuda' and bool(tcfg.get('mixed_precision', True))
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    best_f1, stagnant, history = -1.0, 0, []
    freeze_epochs = min(int(tcfg.get('freeze_epochs', 2)), int(tcfg['epochs'])) if use_pretrained else 0
    patience = max(2, int(tcfg.get('early_stopping_patience', 4)))
    optimizer = scheduler = None
    best_path = run_dir / 'model.pt'
    for epoch in range(int(tcfg['epochs'])):
        if epoch == 0 or epoch == freeze_epochs:
            set_backbone_trainable(model, architecture, trainable=(epoch >= freeze_epochs))
            lr = float(tcfg['learning_rate'] if not use_pretrained or epoch < freeze_epochs else tcfg.get('finetune_learning_rate', 0.0001))
            optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr,
                                          weight_decay=float(tcfg['weight_decay']))
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)
            stagnant = 0
        model.train()
        train_loss = 0.0
        true, predicted, top3 = [], [], []
        start = time.perf_counter()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = loss_function(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * len(targets)
            true.extend(targets.cpu().tolist())
            predicted.extend(logits.detach().argmax(dim=1).cpu().tolist())
            top3.extend(logits.detach().topk(min(3, len(labels)), dim=1).indices.cpu().tolist())
        train_metrics = metrics(true, predicted, labels, top3)
        val = evaluate(model, val_loader, device, labels, loss_function)
        scheduler.step(val['macro_f1'])
        row = {'epoch': epoch + 1, 'phase': 'head' if epoch < freeze_epochs else 'finetune',
               'train_loss': train_loss / len(split['train']), 'train_accuracy': train_metrics['accuracy'],
               'val_loss': val['loss'], 'val_accuracy': val['accuracy'], 'val_macro_f1': val['macro_f1'],
               'val_top3_accuracy': val['top3_accuracy'], 'learning_rate': optimizer.param_groups[0]['lr'],
               'seconds': round(time.perf_counter() - start, 2),
               'gpu_peak_mib': round(torch.cuda.max_memory_allocated() / 1024**2, 2) if device.type == 'cuda' else None}
        history.append(row)
        print(json.dumps(row), flush=True)
        if val['macro_f1'] > best_f1:
            best_f1 = val['macro_f1']
            stagnant = 0
            torch.save({name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}, best_path)
        else:
            stagnant += 1
        if stagnant >= patience and epoch >= freeze_epochs:
            break
    model.load_state_dict(torch.load(best_path, map_location='cpu', weights_only=True))
    model.to(device)
    val = evaluate(model, val_loader, device, labels, loss_function)
    # Evaluate the held-out set only on final candidates; validation-only
    # iterations must not repeatedly inspect final test labels.
    test = evaluate(model, test_loader, device, labels, loss_function) if evaluate_test else None
    return history, val, test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--metadata', required=True, help='Reviewed CSV image_path,class_name,group_id; no ungrouped training')
    parser.add_argument('--registry', required=True)
    parser.add_argument('--validation-only', action='store_true', help='Do not inspect held-out test labels during iterative improvement')
    args = parser.parse_args()
    cfg = config(args.config)
    tcfg = cfg['training']
    if tcfg['device'] not in ('auto', 'cpu', 'cuda'):
        raise ValueError('device must be auto, cpu or cuda')
    seed = int(tcfg['seed'])
    seed_everything(seed, bool(tcfg.get('deterministic', True)))
    device = torch.device('cuda' if torch.cuda.is_available() and tcfg['device'] in ('auto', 'cuda') else 'cpu')
    if tcfg['device'] == 'cuda' and device.type != 'cuda':
        raise RuntimeError('CUDA requested but unavailable')
    root = Path(args.data_root).resolve(strict=True)
    rows = collect(root, Path(args.metadata),
                   cfg['dataset']['image_column'], cfg['dataset']['label_column'], cfg['dataset']['group_column'])
    pretrained_checkpoint, pretrained_record = verified_pretrained(tcfg, args.config)
    split = split_rows(rows, tcfg['split'], seed)
    labels = sorted({row['label'] for row in rows})
    image_size = int(tcfg['image_size'])
    batch_size = int(tcfg['batch_size'])
    if min(image_size, batch_size, int(tcfg['epochs'])) <= 0:
        raise ValueError('image_size, batch_size, epochs must be positive')
    registry = Path(args.registry).resolve()
    registry.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid4().hex[:8]
    run_dir = registry / 'runs' / run_id
    run_dir.mkdir(parents=True)
    save_json(run_dir / 'split.json', {'data_root': str(root), 'metadata': str(Path(args.metadata).resolve()) if args.metadata else None,
                                       'seed': seed, 'ratios': tcfg['split'], 'splits': split})
    failures = []
    while True:
        seed_everything(seed, bool(tcfg.get('deterministic', True)))
        attempt = run_dir / f'batch_{batch_size}'
        attempt.mkdir()
        try:
            history, val, test = train_attempt(tcfg, root, split, labels, device, attempt, batch_size,
                                               pretrained_checkpoint, evaluate_test=not args.validation_only)
            break
        except torch.cuda.OutOfMemoryError as exc:
            failures.append({'batch_size': batch_size, 'error': str(exc)[:500]})
            print(json.dumps({'gpu_oom_retry': failures[-1]}), flush=True)
            if batch_size == 1 or device.type != 'cuda':
                raise
            gc.collect()
            torch.cuda.empty_cache()
            batch_size = max(1, batch_size // 2)
    shutil.copyfile(attempt / 'model.pt', run_dir / 'model.pt')
    split_summary = {name: {'images': len(split[name]), 'class_counts': dict(Counter(row['label'] for row in split[name])),
                            'groups': len({row['group'] for row in split[name]}) if rows[0]['group'] is not None else None}
                     for name in ('train', 'val', 'test')}
    manifest = {'schema_version': 2, 'run_id': run_id, 'architecture': tcfg['architecture'],
                'pretrained': bool(tcfg.get('pretrained', True)),
                'pretrained_weights': ({'source_url': pretrained_record['source_url'],
                                        'sha256': pretrained_record['sha256'],
                                        'weight_enum': pretrained_record['torchvision_weight_enum']}
                                       if pretrained_record else None),
                'epochs_completed': len(history), 'labels': labels, 'image_size': image_size,
                'checkpoint': 'model.pt', 'sha256': sha256(run_dir / 'model.pt'),
                'data_root': str(root), 'metadata': str(Path(args.metadata).resolve()) if args.metadata else None,
                'split_summary': split_summary, 'seed': seed, 'device': str(device),
                'actual_batch_size': batch_size, 'oom_recovery': failures,
                'torch': torch.__version__, 'torchvision': __import__('torchvision').__version__,
                'history': history, 'validation_metrics': val, 'test_metrics': test,
                'created_at_utc': datetime.now(timezone.utc).isoformat(), 'status': 'candidate_not_promoted'}
    save_json(run_dir / 'manifest.json', manifest)
    registry_file = registry / 'registry.json'
    records = json.loads(registry_file.read_text(encoding='utf-8')) if registry_file.exists() else {'schema_version': 1, 'runs': []}
    records['runs'].append({'run_id': run_id, 'manifest': f'runs/{run_id}/manifest.json',
                            'checkpoint_sha256': manifest['sha256'], 'status': 'candidate',
                            'test_accuracy': test['accuracy'] if test else None,
                            'test_macro_f1': test['macro_f1'] if test else None})
    save_json(registry_file, records)
    print(json.dumps({'run_dir': str(run_dir), 'test_metrics': test}), flush=True)


if __name__ == '__main__':
    main()
