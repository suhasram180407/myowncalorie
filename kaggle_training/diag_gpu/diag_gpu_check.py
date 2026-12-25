"""Tiny GPU + Internet diagnostic kernel for Kaggle free NvidiaTeslaT4 verification."""
from __future__ import annotations

import json
import platform
import subprocess
import urllib.request
import torch

report: dict[str, object] = {
    "python": platform.python_version(),
    "torch": torch.__version__,
    "cuda_available": bool(torch.cuda.is_available()),
    "device_count": int(torch.cuda.device_count()),
}
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    report["gpu_name"] = torch.cuda.get_device_name(0)
    report["vram_bytes"] = int(props.total_memory)
    report["vram_gib"] = round(props.total_memory / (1024 ** 3), 2)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv"], capture_output=True, text=True)
    report["nvidia_smi"] = smi.stdout.strip()
    # Quick tensor matmul smoke on GPU
    a = torch.randn(512, 512, device="cuda")
    report["cuda_matmul_ok"] = bool(torch.isfinite((a @ a).sum()).item())

for name, url in [("pypi", "https://pypi.org/simple/onnxruntime/"), ("gcs_n5k", "https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset/imagery/realsense_overhead/dish_1556572657/rgb.png")]:
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "MyOwnCal-Diag/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            report[f"internet_{name}"] = {"ok": True, "status": int(resp.status)}
    except Exception as exc:
        report[f"internet_{name}"] = {"ok": False, "error": str(exc)}

print("DIAG_REPORT:", json.dumps(report, indent=2), flush=True)
with open("/kaggle/working/gpu_diag_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
if not report["cuda_available"]:
    raise RuntimeError("DIAG_FAILED: CUDA not available")
if not (report["internet_pypi"]["ok"] and report["internet_gcs_n5k"]["ok"]):
    raise RuntimeError("DIAG_FAILED: Internet check failed")
print("DIAG_ALL_PASSED=TRUE", flush=True)
