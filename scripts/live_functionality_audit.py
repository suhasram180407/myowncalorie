"""Live HTTP functionality audit against running MyOwnCal backend (127.0.0.1:8000)."""
from __future__ import annotations

import io
import json
import sys
import time
import urllib.error
import urllib.request

from PIL import Image, ImageDraw

BASE = "http://127.0.0.1:8000"


def req(method: str, path: str, body: dict | None = None, headers: dict | None = None) -> tuple[int, dict | list | str]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = {"User-Agent": "MyOwnCal-Audit/1.0", **(headers or {})}
    if data is not None:
        hdrs["Content-Type"] = "application/json"
    r = urllib.request.Request(BASE + path, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(r, timeout=10) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except Exception:
                return resp.status, raw
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except Exception:
            return exc.code, raw


def main() -> int:
    results = []
    # Public checks
    for path in ("/health", "/ready"):
        st, body = req("GET", path)
        results.append((f"GET {path}", st, body))

    # Auth
    email = f"audit_{int(time.time())}@example.test"
    st, body = req("POST", "/api/v1/auth/register", {"email": email, "password": "AuditPassword123!"})
    results.append(("POST /api/v1/auth/register", st, "token_issued" if st == 201 else body))
    if st != 201:
        print(json.dumps(results, indent=2))
        return 1
    hdr = {"Authorization": f"Bearer {body['access_token']}"}

    # Core GETs
    for path in (
        "/api/v1/foods?limit=5",
        "/api/v1/foods/search?q=idli",
        "/api/v1/foods/match?q=sambhar",
        "/api/v1/meals",
        "/api/v1/analytics/daily",
        "/api/v1/analytics/weekly",
        "/api/v1/analytics/monthly",
        "/api/v1/analytics/suggestions",
        "/api/v1/preferences",
        "/api/v1/profile",
        "/api/v1/analytics/goals",
        "/api/v1/models/status",
    ):
        st, b = req("GET", path, headers=hdr)
        summary = f"len={len(b)}" if isinstance(b, list) else (list(b.keys()) if isinstance(b, dict) else str(b)[:80])
        results.append((f"GET {path}", st, summary))

    # Nutrition calculate & explain
    meal_payload = {"preparation": "homemade", "items": [{"food_id": "food_005", "quantity": 2, "unit": "piece"}, {"food_id": "food_007", "quantity": 1, "unit": "bowl"}]}
    for path in ("/api/v1/nutrition/calculate", "/api/v1/nutrition/explain"):
        st, b = req("POST", path, meal_payload, headers=hdr)
        results.append((f"POST {path}", st, list(b.keys()) if isinstance(b, dict) else b))

    # Logging endpoints
    st, b = req("POST", "/api/v1/logging/voice/parse", {"transcript": "I had 2 idlis and 1 bowl of sambar"}, headers=hdr)
    results.append(("POST /api/v1/logging/voice/parse", st, f"matched={len(b.get('matched_items', []))}" if isinstance(b, dict) else b))

    st, b = req("POST", "/api/v1/logging/label/parse", {"ocr_text": "Per 100 g: Energy 210 kcal, Protein 6 g, Fat 4 g"}, headers=hdr)
    results.append(("POST /api/v1/logging/label/parse", st, b.get("basis") if isinstance(b, dict) else b))

    # Create/Get/Delete meal
    st, created = req("POST", "/api/v1/meals", meal_payload, headers=hdr)
    results.append(("POST /api/v1/meals", st, created.get("id") if isinstance(created, dict) else created))
    if st == 201 and isinstance(created, dict):
        mid = created["id"]
        st_e, _ = req("GET", f"/api/v1/meals/{mid}/explanation", headers=hdr)
        results.append((f"GET /api/v1/meals/{mid}/explanation", st_e, "ok" if st_e == 200 else st_e))
        st_d, _ = req("DELETE", f"/api/v1/meals/{mid}", headers=hdr)
        results.append((f"DELETE /api/v1/meals/{mid}", st_d, "ok" if st_d == 204 else st_d))

    # Print formatted results
    for label, status, info in results:
        print(f"[{status}] {label} -> {info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
