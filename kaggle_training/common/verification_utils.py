"""SHA-256 hashing, ONNX parity checks, and latency helpers."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_onnx_parity_and_latency(
    pt_model: Any,
    onnx_path: Path,
    input_name: str,
    input_shape: tuple[int, ...],
    *,
    atol: float = 1e-1,
    runs: int = 10,
) -> dict[str, Any]:
    """Exported ONNX vs PyTorch numerical parity check and CPU latency measurement."""
    import onnxruntime as ort
    import torch

    pt_model.eval()
    dummy = torch.randn(*input_shape)
    with torch.inference_mode():
        pt_y = pt_model(dummy).numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_y = sess.run(None, {input_name: dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_y - ort_y)))
    if max_diff >= atol:
        raise AssertionError(f"ONNX parity mismatch for {onnx_path.name}: {max_diff} >= {atol}")

    # Warmup + timed latency
    _ = sess.run(None, {input_name: dummy.numpy()})
    times_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = sess.run(None, {input_name: dummy.numpy()})
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "max_abs_diff": round(max_diff, 6),
        "output_shape": list(ort_y.shape),
        "cpu_median_ms": round(float(np.median(times_ms)), 2),
        "sha256": sha256_file(onnx_path),
        "bytes": int(onnx_path.stat().st_size),
    }


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
