# Integration test report — updated 2026-12-15

## Live API smoke

Invoked `/run` skill. Started local FastAPI at `127.0.0.1:8000` and Vite at `127.0.0.1:5173`; `/health` and `/ready` HTTP 200, unauthenticated proxy HTTP 401, authenticated proxy HTTP 200. A blank image upload returned explicit HTTP 503 because no evaluated multi-food model is deployed; it was a transport check, **not food inference**.

## Real-browser exercise (no mocked API)

Launched installed Chrome headless through Playwright 1.66.0 against live Vite+FastAPI+SQLite. Command from `frontend/` with servers running: `node tests/e2e.cjs`. The script registered a disposable user, searched and added source-backed USDA cooked rice and boiled eggs, changed quantity to two eggs, selected restaurant source (same generic USDA reference), observed approximately 360 kcal, inspected missing calcium reported as **Not available**, saved the meal, confirmed one persisted history entry and dashboard update, switched to 390px viewport and confirmed mobile navigation. Result: `{"passed":true,"history_count":1,"mobile_nav_visible":true,"page_errors":[]}`. Screenshots were opened and visually inspected: `reports/browser_smoke.png`, `reports/browser_mobile.png`; both show the real backend's ~360 kcal log in responsive layouts. This is genuine browser/database integration **without ML inference**.

## 2026-12-15 research candidate integration (not production meal recognition)

`tests/ml/test_research_api.py` actually loaded the checksum-verified *locally trained* MobileNetV3 candidate `20261215T161717Z-b31937cd` on CPU, submitted a real Commons idli crop to `/api/v1/research/classify-single`, and checked the response's stable food IDs, explicit uncalibrated-score label and provenance. The route returned HTTP 403 to a non-admin and is disabled unless explicitly opted into with `ENABLE_RESEARCH_INFERENCE=1` and `RESEARCH_RUN_ID` set. No nutrition or portion is inferred; the normal meal-analysis endpoint continues to return HTTP 503. This is real research-only inference, **not a valid unseen Indian meal recognition demonstration**. The separate three-image validation set ranked one samosa as dosa.

After null-handling changes, the Chrome test initially raced the history fetch (zero rows at immediate assertion). It was fixed to await the persisted entry and rerun against isolated MyOwnCal backend port 8001 and Vite port 55204 because 8000/5173/5174 already belonged to other active services. A newly registered user first saw **Not available** instead of fabricated zero calories, then manually logged rice and two eggs, saved and saw ~360 kcal and history. Result: `{"passed":true,"history_count":1,"mobile_nav_visible":true,"page_errors":[]}`; the dark mobile screenshot was inspected at `frontend/tests/browser_mobile.png`. The isolated servers were stopped after the run; unrelated listeners were left alone.

PostgreSQL, Docker, evaluated multi-food model inference, Indian mixed-dish recipes, real-meal nutritional accuracy and physical-camera capture remain unverified. The three USDA finished-food references are not home/restaurant-specific recipes.
