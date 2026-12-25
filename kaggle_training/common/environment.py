"""Environment, GPU, and Kaggle path helpers (never logs credentials or tokens)."""
from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path
from typing import Any


def detect_gpu_environment(*, require_cuda: bool = True) -> dict[str, Any]:
    """Inspect PyTorch CUDA availability, GPU model, VRAM, and host environment."""
    import torch

    info: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": None,
        "vram_bytes": None,
        "vram_gib": None,
    }
    print("CUDA available:", info["cuda_available"], flush=True)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["vram_bytes"] = int(props.total_memory)
        info["vram_gib"] = round(props.total_memory / (1024 ** 3), 2)
        print("GPU:", info["gpu_name"], flush=True)
        print("VRAM:", info["vram_bytes"], f"({info['vram_gib']} GiB)", flush=True)
        subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv"],
            check=False,
        )
    elif require_cuda:
        raise RuntimeError(
            "No CUDA GPU available in this session — aborting. "
            "Verify Kaggle Phone Verification at https://www.kaggle.com/settings and free GPU quota."
        )
    return info


def is_kaggle() -> bool:
    return Path("/kaggle").exists() or "KAGGLE_KERNEL_RUN_TYPE" in os.environ


def get_runtime_dirs(task_name: str) -> dict[str, Path]:
    """Return consistent writable directories for Kaggle or local fallback testing."""
    if is_kaggle():
        base_work = Path("/kaggle/working")
        base_in = Path("/kaggle/input")
    else:
        base_work = Path.cwd() / "tmp_kaggle_work"
        base_in = Path.cwd()
    dirs = {
        "input": base_in,
        "working": base_work,
        "checkpoints": base_work / f"ckpt_{task_name}",
        "exports": base_work / f"export_{task_name}",
        "data": base_work / f"data_{task_name}",
    }
    for key in ("working", "checkpoints", "exports", "data"):
        dirs[key].mkdir(parents=True, exist_ok=True)
    return dirs


def read_optional_kaggle_secret(name: str) -> str | None:
    """Safely read a secret from Kaggle Secrets or environment without printing its value."""
    val = os.environ.get(name)
    if val:
        return val
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]
        return UserSecretsClient().get_secret(name)
    except Exception:
        return None
