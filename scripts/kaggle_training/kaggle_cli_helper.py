"""Helper to push, monitor, or download Kaggle FREE GPU kernels safely (never exposes credentials)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def kaggle_env() -> dict[str, str]:
    kpath = Path.home() / ".kaggle" / "kaggle.json"
    if not kpath.exists():
        raise FileNotFoundError(f"Missing Kaggle credentials file: {kpath}")
    key = str(json.loads(kpath.read_text(encoding="utf-8"))["key"])
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = key
    env["KAGGLE_USERNAME"] = "suhasramm"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def run_kaggle(args: list[str]) -> int:
    kaggle_exe = Path(__file__).resolve().parents[2] / ".venv/Scripts/kaggle.exe"
    cmd = [str(kaggle_exe), *args]
    proc = subprocess.run(cmd, env=kaggle_env(), capture_output=True, text=True, errors="replace")
    if proc.stdout:
        print(proc.stdout, end="", flush=True)
    if proc.stderr:
        print(proc.stderr, end="", file=sys.stderr, flush=True)
    return proc.returncode


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: kaggle_cli_helper.py quota|push|status|output|ds_status|ds_files [target] [out_dir]")
        return 2
    action = sys.argv[1]
    if action == "quota":
        os.environ.update(kaggle_env())
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        print(api.quota_view())
        return 0
    if len(sys.argv) < 3:
        print(f"Action '{action}' requires a target argument.")
        return 2
    target = sys.argv[2]
    if action == "push":
        return run_kaggle(["kernels", "push", "-p", target, "--accelerator", "NvidiaTeslaT4"])
    if action == "status":
        return run_kaggle(["kernels", "status", target])
    if action == "output":
        out_dir = sys.argv[3]
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        return run_kaggle(["kernels", "output", target, "-p", out_dir])
    if action == "ds_status":
        return run_kaggle(["datasets", "status", target])
    if action == "ds_files":
        return run_kaggle(["datasets", "files", target])
    print(f"Unknown action: {action}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
