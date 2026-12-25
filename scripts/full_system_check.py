"""Comprehensive live diagnostic for every MyOwnCal task/endpoint against 127.0.0.1:8000."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

from PIL import Image, ImageDraw
import requests

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = "http://127.0.0.1:8000"
ROOT = Path("D:/myowncalorie")


def main() -> int:
    # Wait up to 8s for backend
    for _ in range(16):
        try:
            r = requests.get(f"{BASE}/ready", timeout=2)
            if r.status_code == 200:
                break
        except Exception:
            time.sleep(0.5)

    checks: list[tuple[str, bool, str]] = []

    def rec(name: str, ok: bool, detail: str) -> None:
        checks.append((name, ok, detail))
        print(f"{'PASS' if ok else 'FAIL'} | {name:42s} | {detail}")

    # 1. Health & Ready
    r = requests.get(f"{BASE}/ready", timeout=5)
    rec("GET /ready", r.status_code == 200, f"{r.status_code} {r.text[:90]}")

    # 2. Auth register
    email = f"fullcheck_{int(time.time())}@example.test"
    r = requests.post(f"{BASE}/api/v1/auth/register", json={"email": email, "password": "FullCheckPassword123!"}, timeout=5)
    rec("POST /api/v1/auth/register", r.status_code == 201, f"status={r.status_code}")
    tok = r.json()["access_token"]
    h = {"Authorization": f"Bearer {tok}"}

    # 3. Food search & regional alias match
    r = requests.get(f"{BASE}/api/v1/foods/search", params={"q": "idli"}, headers=h, timeout=5)
    rec("GET /api/v1/foods/search?q=idli", r.status_code == 200 and len(r.json()) >= 1, f"hits={len(r.json())}")
    r = requests.get(f"{BASE}/api/v1/foods/match", params={"q": "sambhar"}, headers=h, timeout=5)
    rec("GET /api/v1/foods/match?q=sambhar", r.status_code == 200 and r.json().get("supported"), str(r.json().get("matched")))

    # 4. Nutrition calc & explain (2 idlis + 1 bowl sambar)
    meal = {"preparation": "homemade", "items": [{"food_id": "food_005", "quantity": 2, "unit": "piece"}, {"food_id": "food_007", "quantity": 1, "unit": "bowl"}]}
    r = requests.post(f"{BASE}/api/v1/nutrition/calculate", json=meal, headers=h, timeout=5)
    rec("POST /api/v1/nutrition/calculate", r.status_code == 200 and r.json()["totals"]["energy_kcal"] > 100, f"kcal={r.json()['totals']['energy_kcal']} vitC={r.json()['totals']['vitamin_c_mg']}")
    r = requests.post(f"{BASE}/api/v1/nutrition/explain", json=meal, headers=h, timeout=5)
    rec("POST /api/v1/nutrition/explain", r.status_code == 200 and len(r.json().get("highlights", [])) > 0, f"highlights={len(r.json().get('highlights', []))}")

    # 5. Suggestions with 3 separate logged days (tests our bugfix!)
    for d_off in (0, 1, 2):
        ts = time.strftime("%Y-%m-%dT12:00:00+00:00", time.gmtime(time.time() - d_off * 86400))
        requests.post(f"{BASE}/api/v1/meals", json={**meal, "eaten_at": ts}, headers=h, timeout=5)
    requests.put(f"{BASE}/api/v1/analytics/goals", json={"energy_kcal": 2000, "protein_g": 80, "fiber_g": 30}, headers=h, timeout=5)
    r = requests.get(f"{BASE}/api/v1/analytics/suggestions", headers=h, timeout=5)
    s_data = r.json()
    rec("GET /api/v1/analytics/suggestions (3d)", r.status_code == 200 and len(s_data.get("food_recommendations", [])) > 0, f"status={s_data.get('status')} recs={len(s_data.get('food_recommendations', []))}")

    # 6. Non-food/clarity gate (blank, empty plate, real idli, real negative!)
    blank = io.BytesIO(); Image.new("RGB", (200, 200), (120, 120, 120)).save(blank, format="JPEG")
    r = requests.post(f"{BASE}/api/v1/recognition/reject-check", files={"image": ("blank.jpg", blank.getvalue(), "image/jpeg")}, headers=h, timeout=10)
    rec("reject-check (blank)", r.status_code == 200 and r.json()["status"] == "unclear_image", f"{r.status_code} {r.json().get('status')} | {r.json().get('user_message')}")

    ep = io.BytesIO(); im = Image.new("RGB", (320, 320), (190, 190, 190)); ImageDraw.Draw(im).ellipse((30, 30, 290, 290), fill=(245, 245, 245), outline=(140, 140, 140), width=3); im.save(ep, format="JPEG")
    r = requests.post(f"{BASE}/api/v1/recognition/reject-check", files={"image": ("empty.jpg", ep.getvalue(), "image/jpeg")}, headers=h, timeout=10)
    rec("reject-check (empty plate)", r.status_code == 200 and r.json()["status"] == "no_food_detected", f"{r.status_code} {r.json().get('status')} | {r.json().get('user_message')}")

    idli_imgs = list((ROOT / "datasets/raw/commons_sharealike_research/idli").rglob("*.jpg"))
    if idli_imgs:
        r = requests.post(f"{BASE}/api/v1/recognition/reject-check", files={"image": ("idli.jpg", idli_imgs[0].read_bytes(), "image/jpeg")}, headers=h, timeout=10)
        rec("reject-check (real idli)", r.status_code == 200 and r.json()["accepted"] is True, f"{r.status_code} {r.json().get('status')} regions={r.json().get('metrics',{}).get('segmented_regions')}")

    neg_imgs = list((ROOT / "datasets/raw/negatives_controlled/people").glob("*"))
    if neg_imgs:
        r = requests.post(f"{BASE}/api/v1/recognition/reject-check", files={"image": ("person.jpg", neg_imgs[0].read_bytes(), "image/jpeg")}, headers=h, timeout=10)
        body = r.json()
        ok_person = r.status_code == 200 and body.get("accepted") is False and body.get("classifier_backend") == "ml_classifier"
        rec("reject-check (real person ML reject)", ok_person, f"accepted={body.get('accepted')} status={body.get('status')} prob={body.get('food_probability')} backend={body.get('classifier_backend')}")

    # 7. Preview & public 503 gate
    if idli_imgs:
        r = requests.post(f"{BASE}/api/v1/recognition/preview?opt_in=true", files={"image": ("idli.jpg", idli_imgs[0].read_bytes(), "image/jpeg")}, headers=h, timeout=10)
        rec("POST /api/v1/recognition/preview", r.status_code == 200 and r.json()["production_approved"] is False, f"regions={r.json().get('segmentation',{}).get('region_count')}")
        r503 = requests.post(f"{BASE}/api/v1/recognition/analyze", files={"image": ("idli.jpg", idli_imgs[0].read_bytes(), "image/jpeg")}, headers=h, timeout=10)
        rec("POST /api/v1/recognition/analyze (503)", r503.status_code == 503, f"status={r503.status_code} (expected gated)")

    # 8. Voice parse (EN / TA / ML / edit) & ASR 503
    for label, txt in [
        ("voice/parse (EN)", "I had three idlis and one vada for breakfast"),
        ("voice/parse (TA)", "மூன்று இட்லி, ஒரு வடை"),
        ("voice/parse (ML)", "രണ്ട് ദോശ and സാമ്പാർ"),
        ("voice/parse (edit)", "remove one idli"),
    ]:
        r = requests.post(f"{BASE}/api/v1/logging/voice/parse", json={"transcript": txt}, headers=h, timeout=5)
        body = r.json()
        ok = r.status_code == 200 and (len(body.get("matched_items", [])) >= 2 or body.get("edit_command") is not None)
        rec(label, ok, f"matched={len(body.get('matched_items', []))} edit={body.get('edit_command')} mt={body.get('meal_type')}")

    r = requests.post(f"{BASE}/api/v1/logging/voice/transcribe", files={"audio": ("m.wav", b"RIFF0000WAVE", "audio/wav")}, headers=h, timeout=15)
    rec("POST /logging/voice/transcribe (bad audio 422)", r.status_code == 422, f"status={r.status_code} (faster-whisper active; rejects corrupt wav)")

    # 9. Label parse, real RapidOCR scan & Barcode scan
    r = requests.post(f"{BASE}/api/v1/logging/label/parse", json={"ocr_text": "Serving size 40 g\nCalories 180 kcal\nProtein 5 g\nFat 6 g\nSodium 220 mg"}, headers=h, timeout=5)
    rec("POST /logging/label/parse", r.status_code == 200 and r.json()["nutrients"]["energy_kcal"] == 180.0, f"basis={r.json()['basis']}")

    lbl_im = Image.new("RGB", (600, 280), (255, 255, 255))
    ld = ImageDraw.Draw(lbl_im)
    for i, ln in enumerate(["Nutrition Facts", "Serving size 50g", "Calories 220 kcal", "Protein 8g", "Total Fat 5g"]):
        ld.text((24, 20 + i * 38), ln, fill=(0, 0, 0))
    lbuf = io.BytesIO()
    lbl_im.save(lbuf, format="PNG")
    r = requests.post(f"{BASE}/api/v1/logging/label/scan", files={"image": ("lbl.png", lbuf.getvalue(), "image/png")}, headers=h, timeout=20)
    ok_ocr = r.status_code == 200 and r.json().get("engine") == "rapidocr_onnxruntime" and r.json().get("nutrients", {}).get("energy_kcal") == 220.0
    rec("POST /logging/label/scan (RapidOCR)", ok_ocr, f"status={r.status_code} engine={r.json().get('engine')} kcal={r.json().get('nutrients', {}).get('energy_kcal')}")

    r = requests.post(f"{BASE}/api/v1/logging/barcode/scan", files={"image": ("nobc.jpg", blank.getvalue(), "image/jpeg")}, headers=h, timeout=5)
    rec("POST /logging/barcode/scan (no code)", r.status_code == 200 and r.json()["found"] is False, f"status={r.status_code} found={r.json()['found']}")

    # 10. Validate Colab notebooks JSON
    for nb in sorted((ROOT / "notebooks/cloud_training").glob("*.ipynb")):
        try:
            d = json.loads(nb.read_text(encoding="utf-8"))
            rec(f"Colab NB: {nb.name}", d.get("nbformat") == 4 and len(d.get("cells", [])) >= 4, f"cells={len(d['cells'])}")
        except Exception as exc:
            rec(f"Colab NB: {nb.name}", False, str(exc))

    # 11. Check live frontend server responds
    try:
        rf = requests.get("http://127.0.0.1:5173/", timeout=5)
        rec("GET frontend http://127.0.0.1:5173/", rf.status_code == 200 and "MyOwnCal" in rf.text, f"status={rf.status_code}")
    except Exception as exc:
        rec("GET frontend http://127.0.0.1:5173/", False, str(exc))

    failed = [c for c in checks if not c[1]]
    print(f"\nSUMMARY: {len(checks) - len(failed)}/{len(checks)} passed, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
