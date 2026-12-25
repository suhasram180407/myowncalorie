"""Additional food logging methods: voice transcript parsing, nutrition label OCR/parsing, and barcode lookup."""
from __future__ import annotations

import json
import re
from typing import Any
import urllib.error
import urllib.request

import cv2
import numpy as np
from PIL import Image

NUMBER_WORDS: dict[str, float] = {
    "a": 1.0,
    "an": 1.0,
    "half": 0.5,
    "quarter": 0.25,
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "seven": 7.0,
    "eight": 8.0,
    "nine": 9.0,
    "ten": 10.0,
    # Tamil & Malayalam number words
    "ஒரு": 1.0,
    "ஒன்று": 1.0,
    "இரண்டு": 2.0,
    "மூன்று": 3.0,
    "நான்கு": 4.0,
    "ஐந்து": 5.0,
    "ഒരു": 1.0,
    "രണ്ട്": 2.0,
    "മൂന്ന്": 3.0,
    "നാല്": 4.0,
}

MULTILINGUAL_REPLACEMENTS: dict[str, str] = {
    # Multilingual & ASR-phonetic food replacements (Tamil, Malayalam, English-accent Whisper spellings)
    "இட்லி": "idli",
    "தோசை": "dosa",
    "மசாலா தோசை": "masala dosa",
    "சாம்பார்": "sambar",
    "வடை": "vada",
    "மெது வடை": "medu vada",
    "தேங்காய் சட்னி": "coconut chutney",
    "புட்டு": "puttu",
    "ஆப்பம்": "appam",
    "ഇഡ്ഡലി": "idli",
    "ദോശ": "dosa",
    "സാമ്പാർ": "sambar",
    "വട": "vada",
    "പുട്ട്": "puttu",
    "കടല കറി": "kadala curry",
    "അപ്പം": "appam",
    "half a cup": "half cup",
    "1/2 cup": "0.5 cup",
    "1/4 cup": "0.25 cup",
    # Common Whisper phonetic spellings of South Indian foods
    "idly": "idli",
    "idlies": "idli",
    "idlees": "idli",
    "somber": "sambar",
    "sambhar": "sambar",
    "samber": "sambar",
    "dosai": "dosa",
    "thosai": "dosa",
    "wada": "vada",
    "vadai": "vada",
    "porial": "poriyal",
    "putu": "puttu",
    "appum": "appam",
    "rasum": "rasam",
    "pongul": "pongal",
    "upama": "upma",
}


def detect_meal_type(text: str) -> str | None:
    low = text.lower()
    for mt in ("breakfast", "lunch", "dinner", "snack"):
        if mt in low:
            return mt
    return None


def parse_voice_edit_command(text: str) -> dict[str, Any] | None:
    """Detect conversational meal-edit commands like 'remove one idli' or 'change quantity to 2'."""
    low = text.strip().lower()
    rem = re.match(r"^(?:remove|delete)\s+(?:(?P<qty>\d+|a|an|one|two|three|four)\s+)?(?P<food>[a-zA-Z\s]+)$", low)
    if rem:
        raw_q = rem.group("qty") or "1"
        qty = NUMBER_WORDS[raw_q] if raw_q in NUMBER_WORDS else (float(raw_q) if raw_q.isdigit() else 1.0)
        return {"action": "remove", "quantity": qty, "target_food": rem.group("food").strip()}
    chg = re.match(r"^change\s+(?:the\s+)?quantity(?:\s+of\s+(?P<food>[a-zA-Z\s]+?))?\s+to\s+(?P<qty>\d+(?:\.\d+)?|half|one|two|three|four|five)(?:\s+(?P<unit>pieces?|pcs|cups?|bowls?|grams?|g))?$", low)
    if chg:
        raw_q = chg.group("qty")
        qty = NUMBER_WORDS.get(raw_q) if raw_q in NUMBER_WORDS else float(raw_q)
        return {
            "action": "update_quantity",
            "quantity": qty,
            "unit": UNIT_ALIASES.get((chg.group("unit") or "").lower(), chg.group("unit")),
            "target_food": (chg.group("food") or "").strip() or None,
        }
    return None

UNIT_ALIASES: dict[str, str] = {
    "cup": "cup",
    "cups": "cup",
    "bowl": "bowl",
    "bowls": "bowl",
    "piece": "piece",
    "pieces": "piece",
    "pcs": "piece",
    "pc": "piece",
    "g": "grams",
    "gram": "grams",
    "grams": "grams",
    "tbsp": "tablespoon",
    "tablespoon": "tablespoon",
    "tablespoons": "tablespoon",
    "large egg": "large egg",
    "large eggs": "large egg",
}


def _normalize_food_token(text: str) -> str:
    t = re.sub(r"[^a-z0-9\s]", " ", text.lower()).strip()
    t = re.sub(r"\s+", " ", t)
    if t.endswith("ies") and len(t) > 4:
        t = t[:-3] + "y"
    elif t.endswith("s") and len(t) > 3 and not t.endswith("ss"):
        t = t[:-1]
    return t


def parse_meal_transcript(transcript: str, catalog_foods: list[dict[str, str]]) -> dict[str, Any]:
    """Parse spoken meal description into structured food candidates matched against catalog."""
    if not isinstance(transcript, str) or not transcript.strip():
        raise ValueError("Transcript must be a non-empty string")
    if len(transcript) > 1000:
        raise ValueError("Transcript exceeds 1000 character limit")

    # Build lookup from normalized catalog names + common food aliases
    lookup: dict[str, dict[str, str]] = {}
    for food in catalog_foods:
        fid = food["id"]
        fname = food["name"]
        norm = _normalize_food_token(fname)
        lookup[norm] = food
        lookup[fid.lower()] = food
        # Also index simplified forms (e.g. "plain white rice" -> "white rice", "rice")
        if "white rice" in norm:
            lookup.setdefault("white rice", food)
            lookup.setdefault("rice", food)
        if "boiled egg" in norm or norm == "egg":
            lookup.setdefault("egg", food)
            lookup.setdefault("boiled egg", food)
        if "whole milk" in norm or norm == "milk":
            lookup.setdefault("milk", food)

    # Normalize multilingual Tamil/Malayalam food & number terms and fractions before parsing
    normalized_text = transcript
    for src, dst in MULTILINGUAL_REPLACEMENTS.items():
        normalized_text = re.sub(re.escape(src), dst, normalized_text, flags=re.IGNORECASE)
    for num_w, num_v in NUMBER_WORDS.items():
        if not num_w.isascii():
            normalized_text = normalized_text.replace(num_w, str(int(num_v)) if num_v.is_integer() else str(num_v))

    meal_type = detect_meal_type(normalized_text)
    normalized_text = re.sub(r"\b(?:for|at)\s+(?:breakfast|lunch|dinner|snack)s?\b", "", normalized_text, flags=re.IGNORECASE)
    normalized_text = re.sub(r"[.!?]+", " ", normalized_text).strip()
    edit_cmd = parse_voice_edit_command(normalized_text)
    if edit_cmd is not None:
        return {
            "transcript": transcript,
            "meal_type": meal_type,
            "edit_command": edit_cmd,
            "matched_items": [],
            "unmatched_clauses": [],
            "requires_user_confirmation": True,
        }

    # Split by commas, "and", "with", and Tamil "மற்றும்"
    clauses = [c.strip() for c in re.split(r",|\band\b|\bwith\b|மற்றும்", normalized_text, flags=re.IGNORECASE) if c.strip()]
    matched_items: list[dict[str, Any]] = []
    unmatched_clauses: list[str] = []

    qty_pattern = re.compile(
        r"(?:^|\b)(?P<qty>\d+(?:\.\d+)?|a|an|half|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
        r"(?:(?P<unit>cups?|bowls?|pieces?|pcs|pc|grams?|g|tbsp|tablespoons?|large eggs?)\s+(?:of\s+)?)?"
        r"(?P<food>[a-zA-Z\s]+)$",
        re.IGNORECASE,
    )

    for clause in clauses:
        cleaned = re.sub(r"^(?:i\s+had|i\s+ate|for\s+\w+\s+i\s+had|with)\s+", "", clause, flags=re.IGNORECASE).strip()
        m = qty_pattern.search(cleaned)
        if m:
            raw_qty = m.group("qty").lower()
            qty = NUMBER_WORDS.get(raw_qty) if raw_qty in NUMBER_WORDS else float(raw_qty)
            raw_unit = (m.group("unit") or "").lower()
            unit = UNIT_ALIASES.get(raw_unit, "serving")
            food_phrase = _normalize_food_token(m.group("food"))
        else:
            qty = 1.0
            unit = "serving"
            food_phrase = _normalize_food_token(cleaned)

        matched_food = lookup.get(food_phrase)
        if not matched_food:
            # Substring fallback against catalog keys (longest match first)
            for key in sorted(lookup.keys(), key=len, reverse=True):
                if key and (key in food_phrase or food_phrase in key):
                    matched_food = lookup[key]
                    break

        if matched_food:
            matched_items.append({
                "food_id": matched_food["id"],
                "food_name": matched_food["name"],
                "quantity": qty,
                "unit": unit,
                "raw_clause": clause,
            })
        else:
            unmatched_clauses.append(clause)

    return {
        "transcript": transcript,
        "meal_type": meal_type,
        "edit_command": None,
        "matched_items": matched_items,
        "unmatched_clauses": unmatched_clauses,
        "requires_user_confirmation": True,
    }


def parse_nutrition_label_text(ocr_text: str) -> dict[str, Any]:
    """Extract structured nutrition facts from packaged-food label text."""
    if not isinstance(ocr_text, str) or not ocr_text.strip():
        raise ValueError("Label text must be non-empty")
    text = ocr_text[:5000]
    lower = text.lower()

    has_per_100g = bool(re.search(r"per\s*100\s*g", lower))
    has_per_serving = bool(re.search(r"per\s*serving|serving\s*size", lower))
    if has_per_100g and not has_per_serving:
        basis = "per_100g"
    elif has_per_serving and not has_per_100g:
        basis = "per_serving"
    elif has_per_100g and has_per_serving:
        basis = "both_present"
    else:
        basis = "ambiguous"

    def _extract_num(pattern: str) -> float | None:
        m = re.search(pattern, lower)
        if not m:
            return None
        try:
            return float(m.group(1))
        except ValueError:
            return None

    serving_g = _extract_num(r"serving\s*size[^0-9]{0,20}(\d+(?:\.\d+)?)\s*g")
    nutrients = {
        "energy_kcal": _extract_num(r"(?:calories|energy)\D{0,15}(\d+(?:\.\d+)?)\s*(?:kcal|cal)?"),
        "protein_g": _extract_num(r"protein\D{0,15}(\d+(?:\.\d+)?)\s*g"),
        "carbohydrate_g": _extract_num(r"(?:total\s+)?carbohydrates?\D{0,15}(\d+(?:\.\d+)?)\s*g"),
        "fat_g": _extract_num(r"(?:total\s+)?fat\D{0,15}(\d+(?:\.\d+)?)\s*g"),
        "saturated_fat_g": _extract_num(r"saturated\s*fat\D{0,15}(\d+(?:\.\d+)?)\s*g"),
        "fiber_g": _extract_num(r"(?:dietary\s+)?fib(?:er|re)\D{0,15}(\d+(?:\.\d+)?)\s*g"),
        "sugars_g": _extract_num(r"(?:total\s+)?sugars?\D{0,15}(\d+(?:\.\d+)?)\s*g"),
        "sodium_mg": _extract_num(r"sodium\D{0,15}(\d+(?:\.\d+)?)\s*mg"),
    }
    return {
        "basis": basis,
        "serving_size_g": serving_g,
        "nutrients": nutrients,
        "requires_user_review": True,
        "note": "Extracted from label text; missing nutrients remain null and must be reviewed before saving.",
    }


def decode_barcode_from_image(image: Image.Image) -> list[dict[str, str]]:
    """Decode barcodes or QR codes from an image using OpenCV."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    results: list[dict[str, str]] = []

    if hasattr(cv2, "barcode") and hasattr(cv2.barcode, "BarcodeDetector"):
        detector = cv2.barcode.BarcodeDetector()
        ok, decoded_info, decoded_type, _ = detector.detectAndDecodeWithType(bgr)
        if ok and decoded_info:
            for val, btype in zip(decoded_info, decoded_type):
                if val:
                    results.append({"value": str(val), "format": str(btype or "barcode")})

    qr = cv2.QRCodeDetector()
    val, _, _ = qr.detectAndDecode(bgr)
    if val:
        results.append({"value": str(val), "format": "QR_CODE"})

    return results


def lookup_barcode_openfoodfacts(barcode: str) -> dict[str, Any]:
    """Look up a validated EAN/UPC barcode on Open Food Facts with source attribution."""
    clean = barcode.strip()
    if not re.fullmatch(r"\d{8,14}", clean):
        raise ValueError("Barcode must be 8 to 14 numeric digits")
    url = f"https://world.openfoodfacts.org/api/v2/product/{clean}.json"
    req = urllib.request.Request(url, headers={"User-Agent": "MyOwnCalorie/0.2"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.load(resp)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return {"found": False, "barcode": clean, "source": "Open Food Facts", "product": None}
        raise

    if payload.get("status") != 1 or not payload.get("product"):
        return {"found": False, "barcode": clean, "source": "Open Food Facts", "product": None}

    p = payload["product"]
    nutr = p.get("nutriments", {})
    return {
        "found": True,
        "barcode": clean,
        "source": "Open Food Facts",
        "source_url": f"https://world.openfoodfacts.org/product/{clean}",
        "product": {
            "name": p.get("product_name") or p.get("generic_name"),
            "brands": p.get("brands"),
            "serving_size": p.get("serving_size"),
            "nutrients_per_100g": {
                "energy_kcal": nutr.get("energy-kcal_100g"),
                "protein_g": nutr.get("proteins_100g"),
                "carbohydrate_g": nutr.get("carbohydrates_100g"),
                "fat_g": nutr.get("fat_100g"),
                "fiber_g": nutr.get("fiber_100g"),
                "sugars_g": nutr.get("sugars_100g"),
                "sodium_mg": round(nutr["sodium_100g"] * 1000.0, 2) if isinstance(nutr.get("sodium_100g"), (int, float)) else None,
            },
        },
    }
