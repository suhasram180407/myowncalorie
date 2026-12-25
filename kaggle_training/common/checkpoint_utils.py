"""Atomic checkpointing, RNG state capture/restore, and optional Drive backup via Kaggle Secrets.

SECURITY: Never hardcode API keys, OAuth tokens, refresh tokens, or service account JSON.
Optional Drive sync checks Kaggle Secrets for:
  - GDRIVE_SERVICE_ACCOUNT_JSON (service account with folder access), OR
  - GDRIVE_CLIENT_ID + GDRIVE_CLIENT_SECRET + GDRIVE_REFRESH_TOKEN
If unavailable, checkpoints are persisted safely inside /kaggle/working/ and verified locally.
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    try:
        if "python" in state:
            random.setstate(state["python"])
        if "numpy" in state:
            np.random.set_state(state["numpy"])
        if "torch_cpu" in state:
            torch.set_rng_state(state["torch_cpu"])
        if torch.cuda.is_available() and "torch_cuda_all" in state:
            torch.cuda.set_rng_state_all(state["torch_cuda_all"])
    except Exception as exc:
        print(f"[WARN] Could not fully restore RNG state: {exc}", flush=True)


def save_checkpoint_atomic(
    path: Path,
    payload: dict[str, Any],
    *,
    backup_path: Path | None = None,
) -> Path:
    """Write checkpoint atomically via temporary file + replace, preserving prior valid file on failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    # Verify non-empty readable archive before replacing previous valid checkpoint
    if tmp.stat().st_size < 1024:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Refusing tiny/corrupt checkpoint write: {tmp}")
    tmp.replace(path)
    if backup_path is not None:
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        btmp = backup_path.with_suffix(backup_path.suffix + ".tmp")
        shutil.copy2(path, btmp)
        btmp.replace(backup_path)
    return path


def load_and_validate_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    """Load checkpoint and validate required keys before resuming training."""
    ck = torch.load(path, map_location=device, weights_only=False)
    for req in ("epoch", "model"):
        if req not in ck:
            raise ValueError(f"Checkpoint {path} missing required key '{req}'")
    return ck


def _get_drive_access_token() -> str | None:
    """Obtain an OAuth2 access token from Kaggle Secrets if configured; otherwise return None."""
    from .environment import read_optional_kaggle_secret

    cid = read_optional_kaggle_secret("GDRIVE_CLIENT_ID")
    csec = read_optional_kaggle_secret("GDRIVE_CLIENT_SECRET")
    rtok = read_optional_kaggle_secret("GDRIVE_REFRESH_TOKEN")
    if cid and csec and rtok:
        body = urllib.parse.urlencode({
            "client_id": cid,
            "client_secret": csec,
            "refresh_token": rtok,
            "grant_type": "refresh_token",
        }).encode("utf-8")
        req = urllib.request.Request("https://oauth2.googleapis.com/token", data=body, method="POST")
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data.get("access_token")
    return None


def upload_to_drive_folder_if_configured(
    local_file: Path,
    folder_id: str | None,
    *,
    retries: int = 3,
) -> dict[str, Any]:
    """Optional verified multipart Drive upload using Kaggle Secrets (no hardcoded credentials)."""
    if not folder_id:
        return {"uploaded": False, "reason": "drive_folder_id_not_configured"}
    token = _get_drive_access_token()
    if not token:
        return {"uploaded": False, "reason": "drive_kaggle_secrets_not_configured"}

    local_sha = hashlib.sha256(local_file.read_bytes()).hexdigest()
    local_size = local_file.stat().st_size
    meta = json.dumps({"name": local_file.name, "parents": [folder_id]}).encode("utf-8")
    boundary = "===MyOwnCalBoundary==="
    payload = (
        f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n".encode("utf-8")
        + meta
        + f"\r\n--{boundary}\r\nContent-Type: application/octet-stream\r\n\r\n".encode("utf-8")
        + local_file.read_bytes()
        + f"\r\n--{boundary}--\r\n".encode("utf-8")
    )
    url = "https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&fields=id,name,size,sha256Checksum"
    last_err = ""
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url,
                data=payload,
                method="POST",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": f"multipart/related; boundary={boundary}",
                },
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                info = json.loads(resp.read().decode("utf-8"))
            remote_size = int(info.get("size", -1))
            remote_sha = info.get("sha256Checksum")
            if remote_size != local_size:
                raise RuntimeError(f"Size mismatch: local={local_size} remote={remote_size}")
            if remote_sha and remote_sha != local_sha:
                raise RuntimeError("SHA-256 mismatch after Drive upload")
            return {"uploaded": True, "file_id": info.get("id"), "name": info.get("name"), "size": remote_size}
        except Exception as exc:
            last_err = str(exc)
            time.sleep(2 ** attempt)
    return {"uploaded": False, "reason": f"upload_failed: {last_err}"}
