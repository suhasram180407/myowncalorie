"""Actual host diagnostics without claiming installed GPU compute support from the driver."""
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import psutil


def version(program, args=("--version",)):
    if not shutil.which(program):
        return None
    try:
        result = subprocess.run([program, *args], capture_output=True, text=True, timeout=10, check=False)
        return (result.stdout or result.stderr).strip().splitlines()[0]
    except (OSError, subprocess.TimeoutExpired, IndexError):
        return "detected; version unavailable"


def main():
    disk = shutil.disk_usage(Path(__file__).resolve().parent.parent)
    result = {
        "operating_system": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_logical_cores": os.cpu_count(),
        "ram_gib": round(psutil.virtual_memory().total / 1024**3, 2),
        "free_disk_gib": round(disk.free / 1024**3, 2),
        "node": version("node"), "npm": version("npm"),
        "postgresql_cli": version("psql"), "docker": version("docker"),
        "git": version("git"), "nvidia_driver": version("nvidia-smi"),
    }
    try:
        import torch
        result.update(torch_version=torch.__version__, cuda_available=torch.cuda.is_available(), gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except ImportError:
        result.update(torch_version=None, cuda_available=False, gpu_name=None)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
