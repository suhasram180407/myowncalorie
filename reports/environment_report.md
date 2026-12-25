# Environment audit — 2026-12-14

Executed: `py -0p`, `df -h .`, `nvidia-smi`, `.venv/Scripts/python.exe scripts/diagnostics.py`, package installation, backend tests, and Alembic migration.

| Capability | Observed |
|---|---|
| Host | Windows 11 Home Single Language, build 26300 (Python reports `Windows-10-10.0.26300-SP0`) |
| Python | 3.11.9 isolated `.venv`; system default 3.14.2 |
| Logical CPU cores | 8 |
| RAM | 23.69 GiB |
| Disk | D: ~144–145 GiB free during audit |
| GPU | NVIDIA GeForce RTX 3050 6GB Laptop GPU; driver 591.66, CUDA driver API 13.1. After optional ML package installation, `torch==2.6.0+cu124` reported `cuda_available: true` and identified the GPU. |
| Node.js | v24.13.1 |
| npm | 11.8.0 (`npm --version` in shell; diagnostic subprocess on Windows did not resolve npm batch wrapper) |
| PostgreSQL | `psql` unavailable; local DB migration tested on SQLite only |
| Docker | unavailable |
| Git | 2.53.0.windows.1; directory was not a Git repository |
| Backend dependencies | Pinned initial set installed into Python 3.11 venv, import/pytest successful |

`requirements-lock.txt` was refreshed after optional ML/CV installation and import verification. PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124, NumPy 2.2.6, ONNX Runtime 1.22.0, OpenCV 4.11, pandas 2.3.0, scikit-learn 1.7.0 and Albumentations 2.0.8 were installed and imported; `torch.cuda.is_available()` is true. PostgreSQL and Docker deployments remain unverified until tools/services are installed and started.
