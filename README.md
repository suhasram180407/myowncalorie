# MyOwnCal

An in-progress, evidence-first food logging and nutrition research platform focused on South Indian dishes. **This checkout does not yet contain an evaluated multi-food recognition model or validated South Indian recipe catalogue.** It must not be used for dietary or medical decisions. Production image analysis returns HTTP 503 rather than inventing foods. Three source-checked USDA ready-to-eat references (cooked plain rice, boiled egg, whole milk) support limited manual logging, with ten additionally verified mg micronutrients per food; no Indian mixed-dish values are implied. A 24-photo, three-class transfer-learning **research candidate** was trained but remains unpromoted because validation contained only three images and no independent human annotation review.

## Local development (Windows)

Prerequisites: Python 3.11, Node.js 20+, PostgreSQL 15+ for production; Docker optional. For local API tests, SQLite is used. GPU training is optional and should not be mistaken for CPU inference validation.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-backend.txt
.\.venv\Scripts\python.exe scripts\diagnostics.py
$env:JWT_SECRET = '<generate a unique 48+ character secret>'
$env:DATABASE_URL = 'postgresql+psycopg://myowncal:password@localhost:5432/myowncal'
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m scripts.import_reference_foods # three USDA finished-food references
.\.venv\Scripts\python.exe -I scripts\import_reference_micros.py # versioned sourced micronutrients
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

In another shell: `cd frontend; npm ci; npm run dev`. API docs: <http://127.0.0.1:8000/docs>. Development without PostgreSQL uses SQLite `myowncal.dev.db`; deployed instances must configure PostgreSQL and run Alembic.

Run `powershell -NoProfile -File scripts/run_tests.ps1` under your existing PowerShell execution policy for Python tests, frontend tests and the production build. Do not bypass execution policy. For a real Chrome browser flow, start backend and Vite in separate shells and run `cd frontend; npm run test:e2e` (Chrome must be installed at the path configured in `frontend/tests/e2e.cjs`). This browser test logs only the three sourced USDA reference foods; it does **not** exercise model recognition. Dataset scripts document access and licensing; they do not silently acquire restricted assets. See [status](PROJECT_STATUS.md), [dataset report](reports/dataset_acquisition_report.md) and [acceptance](reports/FINAL_ACCEPTANCE_REPORT.md).

A separate, disabled-by-default admin-only route `/api/v1/research/classify-single` can run the **unpromoted** candidate on an isolated single-food crop for engineering tests; it returns uncalibrated scores, no nutrition and no multi-food detection. See `reports/classification_training_report.md` before enabling it. Do not use this route as the meal-analysis service.

Security: choose a persistent JWT secret before deployment. Do not use generated development tokens across restarts. No user photos are retained by the current recognition endpoint. JWT refresh tokens are persisted and rotated. This project is research software, not a medical device.
