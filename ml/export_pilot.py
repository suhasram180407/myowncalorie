"""ONNX parity and measured CPU inference for the exploratory Nutrition5k pilot."""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image
from pipeline import build_model, image_transform, save_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot-dir', required=True)
    parser.add_argument('--report', required=True)
    args = parser.parse_args()
    directory = Path(args.pilot_dir).resolve(strict=True)
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['task'] != 'exploratory_nutrition5k_kcal_regression' or manifest['epochs_completed'] < 1:
        raise ValueError('Not a finished pilot regression checkpoint')
    checkpoint = directory / 'model.pt'
    if sha256(checkpoint) != manifest['model_sha256']:
        raise ValueError('Checkpoint hash mismatch')
    torch.set_num_threads(1)
    model = build_model('mobilenet_v3_small', 1)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model.eval()
    test = json.loads((directory / 'split.json').read_text(encoding='utf-8'))['splits']['test']
    arrays = []
    transform = image_transform(128)
    for row in test:
        image_path = Path(row['path']).resolve(strict=True)
        if sha256(image_path) != row['sha256']:
            raise ValueError('Pilot dataset image modified since training')
        with Image.open(image_path) as image:
            arrays.append(transform(image.convert('RGB')).unsqueeze(0).numpy())
    onnx_path = directory / 'model.onnx'
    torch.onnx.export(model, torch.zeros(1, 3, 128, 128), str(onnx_path),
                      input_names=['images'], output_names=['scaled_kcal'],
                      dynamic_axes={'images': {0: 'batch'}, 'scaled_kcal': {0: 'batch'}},
                      opset_version=17, dynamo=False)
    onnx.checker.check_model(str(onnx_path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), options, providers=['CPUExecutionProvider'])
    errors = []
    with torch.inference_mode():
        for array in arrays:
            expected = model(torch.from_numpy(array)).numpy()
            observed = session.run(['scaled_kcal'], {'images': array})[0]
            errors.append(float(np.max(np.abs(expected - observed)) * 500))
    maximum = max(errors)
    if maximum > .01:
        onnx_path.unlink(missing_ok=True)
        raise RuntimeError(f'ONNX parity failed: max kcal error {maximum:.5g}')
    def measure(fn):
        for _ in range(5):
            fn()
        durations = []
        for _ in range(30):
            t = time.perf_counter()
            fn()
            durations.append((time.perf_counter() - t) * 1000)
        return {'median_ms': statistics.median(durations), 'p95_ms': sorted(durations)[28]}
    # CPU end-to-end path loads and preprocesses a real held-out image each call.
    path = test[0]['path']
    def prepare():
        with Image.open(path) as im:
            return transform(im.convert('RGB')).unsqueeze(0).numpy()
    with torch.inference_mode():
        torch_cpu = measure(lambda: model(torch.from_numpy(prepare())))
        onnx_cpu = measure(lambda: session.run(['scaled_kcal'], {'images': prepare()}))
    results = {'task': 'non_production_calorie_regression_pilot', 'test_images_checked': len(arrays),
               'max_absolute_prediction_difference_kcal': maximum, 'onnx_sha256': sha256(onnx_path),
               'cpu_pytorch_ms': torch_cpu, 'cpu_onnxruntime_ms': onnx_cpu,
               'repeats': 30, 'warmups': 5, 'batch_size': 1, 'includes_image_io_and_preprocessing': True}
    save_json(directory / 'export.json', results)
    Path(args.report).write_text(
        '# CPU inference benchmark — exploratory regression pilot only\n\n'
        'This is **not a dish classifier or production calorie estimator**. The 24-image CC BY 4.0 '
        'Nutrition5k pilot predicts kcal from overhead images; model parity used distinct held-out dish IDs.\n\n'
        f"ONNX/PyTorch parity on {len(arrays)} held-out real images: max absolute output difference "
        f"{maximum:.6f} kcal (threshold 0.01 kcal). ONNX SHA-256 `{results['onnx_sha256']}`.\n\n"
        'CPU-only, single thread, batch 1; 5 warmups then 30 calls on a real held-out image; '
        'each call includes image file read, RGB conversion and resizing/normalization; results are local '
        'latencies, not production throughput.\n\n'
        '| Runtime | Median ms | p95 ms |\n|---|---:|---:|\n'
        f"| PyTorch | {torch_cpu['median_ms']:.3f} | {torch_cpu['p95_ms']:.3f} |\n"
        f"| ONNX Runtime | {onnx_cpu['median_ms']:.3f} | {onnx_cpu['p95_ms']:.3f} |\n\n"
        f"Artifacts: `{onnx_path}` and `{directory / 'export.json'}`. Classifier-specific "
        'ONNX parity and CPU benchmark remain unmeasured due to missing authorized class labels.\n\n'
        f"Reproduce from the project root: `.venv/Scripts/python.exe -I ml/export_pilot.py --pilot-dir "
        f"{directory} --report {args.report}`. Local CPU timings vary between runs.\n",
        encoding='utf-8')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
