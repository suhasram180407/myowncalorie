# MyOwnCal Complete Functionality Audit — 2026-12-19

**Scope:** Live execution against `http://127.0.0.1:8000` (FastAPI + SQLite `0002_auth_rate_events`) and `http://127.0.0.1:5173` (React + Vite), plus inspection of `ml/`, `nutrition/`, `backend/`, `frontend/`, and installed runtime dependencies.

| Feature / Subsystem | Implementation Type | Live / Test Evidence | Status | Identified Issues / Notes |
|---|---|---|---|---|
| Health & Migration Readiness (`/health`, `/ready`) | Rule-based / DB | HTTP 200; Alembic `0002_auth_rate_events` | **WORKING** | Verified live. |
| Auth (register, login, refresh rotation, logout, throttle) | Rule-based / Argon2 + JWT | HTTP 201 live; 9 pytest cases | **WORKING** | Verified live & automated. |
| Food Catalog & Search (`/api/v1/foods`, `/search`) | DB-backed | HTTP 200; 817 USDA + 5 South Indian dishes | **WORKING** | Verified live. |
| Regional Alias Matching (`/api/v1/foods/match`) | Rule-based + Jaccard | HTTP 200 (`sambhar` → Sambar); 2 pytest cases | **WORKING** | Expand aliases with Tamil/Malayalam/Kannada/Telugu names. |
| Deterministic Nutrition Calculation (`/calculate`, `/recalculate`) | Deterministic math | HTTP 200 live (`2 idlis + 1 bowl sambar`); 36 nutrients defined | **WORKING** | Missing/unmeasured heat-sensitive vitamins stay `null`. |
| Nutrition Explanation Engine (`/explain`, `/meals/{id}/explanation`) | Deterministic template | HTTP 200 live | **WORKING** | Uses DB-calculated totals only; no LLM hallucination. |
| Personalized Recommendations (`/analytics/suggestions`) | Rule-based | HTTP 200 live | **PARTIAL** | **Bug found:** `main.py` passed `nutrients: {}` when building `catalog_items` for `generate_food_recommendations`, preventing food suggestions from ranking actual DB nutrient values. Fixed in this phase. |
| Meal CRUD & Immutable Snapshots (`/meals`) | DB-backed | HTTP 201 create, 200 explanation, 204 delete live | **WORKING** | Meal type (`breakfast`/`lunch`/`dinner`/`snack`) not yet exposed in mobile capture UI. |
| Daily / Weekly / Monthly Analytics | DB-backed | HTTP 200 live; Chrome E2E verified | **WORKING** | Verified live. |
| Public Photo Recognition (`/api/v1/recognition/analyze`) | Gated (503) | Returns HTTP 503 intentionally | **PARTIAL** | Waiting for substantively trained & independently evaluated VLM/hybrid model (Colab phase). |
| Opt-in Preview Segmentation (`/api/v1/recognition/preview`) | Rule-based OpenCV | Pytest verified | **PARTIAL** | Heuristic contour/watershed segmentation only; no neural instance masks yet. |
| Research VLM Inference (`/api/v1/research/vlm-analyze`) | Actual ML (`Qwen3-VL-2B-Instruct`) | GPU & CPU tested; LoRA adapter trained (`val_loss` 2.3457 → 1.3274) | **PARTIAL** | Pretrained/LoRA recall 56.52% on 24-image benchmark; needs Colab training on cleaned regional datasets. |
| Non-Food & Image-Quality Rejection | Missing dedicated gate | Not wired before recognition | **NOT_IMPLEMENTED** | Implementing `ml/validation/food_gate.py` + endpoint in Phase 8. |
| Portion & Weight Estimation (`ml/portion_estimation/estimator.py`) | Heuristic prior + geometry | 3 pytest cases | **PARTIAL** | No trained RGB+depth regression model promoted yet (Colab notebook prepared in Phase 6). |
| Voice Meal Logging (`/api/v1/logging/voice/parse`) | Rule-based text parser | HTTP 200 live (`matched=2`) | **PARTIAL** | No live microphone recording or audio ASR endpoint; lacks Tamil/Malayalam & edit commands (`remove one idli`, `change quantity`). Extending in Phase 9. |
| Nutrition Label Scanning (`/api/v1/logging/label/parse`) | Rule-based regex | HTTP 200 live (`per_100g`) | **PARTIAL** | Text-only parsing; `pytesseract`/`easyocr`/`tesseract` absent locally. Adding image endpoint + honest engine detection in Phase 10. |
| Barcode Scanning (`/api/v1/logging/barcode/*`) | OpenCV + Open Food Facts | Pytest verified (validation) | **PARTIAL** | No live camera barcode scanner UI on mobile yet. Adding Expo live barcode scanner in Phase 7/10. |
| Mobile Application (Android-first) | Missing | Web React app only (`frontend/`) | **NOT_IMPLEMENTED** | Scaffolding Expo React Native foundation in `mobile/` in Phase 7. |
| PostgreSQL & Docker Deployment | Config only | Not installed locally | **PARTIAL** | SQLite dev works; PostgreSQL/Docker unverified locally. |

## Installed Local Dependencies Check
- **Present:** `torch` (CUDA RTX 3050 6 GiB), `transformers`, `cv2` (OpenCV 4.11.0), `onnxruntime`, `node`, `npm`, `npx`.
- **Absent locally (reported honestly):** `pytesseract`, `easyocr`, `faster_whisper`, `whisper`, `pyzbar`, `peft`, `bitsandbytes`, `tesseract` binary, `ffmpeg` binary.
