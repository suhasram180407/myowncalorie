"""Export a trained checkpoint to ONNX and check parity on held-out real images."""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image
from ml.inference import Classifier
from ml.pipeline import safe_relative, save_json, sha256


def benchmark(predict, array, repeats):
    for _ in range(5):
        predict(array)
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        predict(array)
        durations.append((time.perf_counter() - start) * 1000)
    return {'median_ms': statistics.median(durations), 'p95_ms': sorted(durations)[min(len(durations)-1, int(.95 * len(durations)))],
            'repeats': repeats, 'batch_size': 1, 'preprocessing_included': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--data-root', help='Original or relocated dataset root')
    parser.add_argument('--max-samples', type=int, default=16)
    parser.add_argument('--benchmark-report', help='Markdown report path')
    args = parser.parse_args()
    if args.max_samples < 1:
        raise ValueError('max-samples must be positive')
    manifest_path = Path(args.manifest).resolve(strict=True)
    classifier = Classifier(manifest_path, device='cpu')
    split = json.loads((manifest_path.parent / 'split.json').read_text(encoding='utf-8'))
    root = Path(args.data_root or split['data_root']).resolve(strict=True)
    test_rows = split['splits']['test'][:args.max_samples]
    if not test_rows:
        raise ValueError('No held-out test images for ONNX parity')
    torch.set_num_threads(1)
    model = classifier.model.cpu().eval()
    onnx_path = manifest_path.parent / 'model.onnx'
    dummy = torch.zeros(1, 3, classifier.manifest['image_size'], classifier.manifest['image_size'])
    torch.onnx.export(model, dummy, str(onnx_path), input_names=['images'], output_names=['logits'],
                      dynamic_axes={'images': {0: 'batch'}, 'logits': {0: 'batch'}}, opset_version=17,
                      dynamo=False)
    onnx.checker.check_model(str(onnx_path))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), opts, providers=['CPUExecutionProvider'])
    arrays = []
    for row in test_rows:
        path = root / safe_relative(root, row['path'])
        if sha256(path) != row['sha256']:
            raise ValueError(f'Dataset image changed since training: {row["path"]}')
        with Image.open(path) as im:
            arrays.append(classifier.transform(im.convert('RGB')).unsqueeze(0).numpy())
    absolute_errors, disagreements = [], 0
    with torch.inference_mode():
        for array in arrays:
            pytorch_logits = model(torch.from_numpy(array)).numpy()
            onnx_logits = session.run(['logits'], {'images': array})[0]
            absolute_errors.append(float(np.max(np.abs(pytorch_logits - onnx_logits))))
            disagreements += int(pytorch_logits.argmax(1)[0] != onnx_logits.argmax(1)[0])
    max_error = max(absolute_errors)
    if max_error > 1e-3 or disagreements:
        onnx_path.unlink(missing_ok=True)
        raise RuntimeError(f'ONNX parity failed: max_logit_error={max_error}, prediction_disagreements={disagreements}')
    array = arrays[0]
    with torch.inference_mode():
        torch_stats = benchmark(lambda x: model(torch.from_numpy(x)), array, 30)
        onnx_stats = benchmark(lambda x: session.run(['logits'], {'images': x}), array, 30)
    results = {'onnx_file': str(onnx_path), 'onnx_sha256': sha256(onnx_path), 'opset': 17,
               'parity_samples': len(arrays), 'max_absolute_logit_error': max_error,
               'prediction_disagreements': disagreements, 'test_sample_source': 'held-out test split',
               'cpu_torch': torch_stats, 'cpu_onnxruntime': onnx_stats,
               'onnxruntime_version': ort.__version__}
    save_json(manifest_path.parent / 'export.json', results)
    if args.benchmark_report:
        text = ('# CPU inference benchmark\n\n'
                f"Actual trained run: `{classifier.manifest['run_id']}`. Parity tested on {len(arrays)} held-out labeled images; "
                f"max absolute logit error {max_error:.8g}; class disagreements {disagreements}.\n\n"
                'CPU-only batch 1, fixed preprocessed real test image, 5 warmups, 30 measured calls, '
                'single Torch/ONNX Runtime thread. Preprocessing and file I/O excluded. '
                'These are local measurements, not deployment throughput.\n\n'
                f"| Runtime | Median ms | p95 ms |\n|---|---:|---:|\n"
                f"| PyTorch | {torch_stats['median_ms']:.3f} | {torch_stats['p95_ms']:.3f} |\n"
                f"| ONNX Runtime | {onnx_stats['median_ms']:.3f} | {onnx_stats['p95_ms']:.3f} |\n\n"
                f"Model: `{onnx_path}`; SHA-256: `{results['onnx_sha256']}`.\n")
        Path(args.benchmark_report).write_text(text, encoding='utf-8')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
