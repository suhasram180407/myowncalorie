"""API routes for voice transcript parsing, nutrition label parsing, and barcode lookup."""
from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from .db import session
from .logging_methods import (
    decode_barcode_from_image,
    lookup_barcode_openfoodfacts,
    parse_meal_transcript,
    parse_nutrition_label_text,
)
from .models import Food, User
from .security import current_user

router = APIRouter(prefix="/api/v1/logging", tags=["logging"])


class VoiceParseInput(BaseModel):
    transcript: str = Field(min_length=1, max_length=1000)


class LabelParseInput(BaseModel):
    ocr_text: str = Field(min_length=3, max_length=5000)


@router.post("/voice/parse")
def parse_voice_meal(
    data: VoiceParseInput,
    db: Session = Depends(session),
    user: User = Depends(current_user),
):
    foods = db.scalars(select(Food)).all()
    catalog = [{"id": f.id, "name": f.name} for f in foods]
    try:
        return parse_meal_transcript(data.transcript, catalog)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/label/parse")
def parse_label_text(
    data: LabelParseInput,
    user: User = Depends(current_user),
):
    try:
        return parse_nutrition_label_text(data.ocr_text)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


_WHISPER_CACHE: dict[str, object] = {}
_RAPID_OCR_INSTANCE: object | None = None


def _get_whisper_model(model_size: str = "base"):
    if model_size not in _WHISPER_CACHE:
        from faster_whisper import WhisperModel
        _WHISPER_CACHE[model_size] = WhisperModel(model_size, device="cpu", compute_type="int8")
    return _WHISPER_CACHE[model_size]


def _get_rapid_ocr():
    global _RAPID_OCR_INSTANCE
    if _RAPID_OCR_INSTANCE is None:
        from rapidocr_onnxruntime import RapidOCR
        _RAPID_OCR_INSTANCE = RapidOCR()
    return _RAPID_OCR_INSTANCE


@router.post("/voice/transcribe")
async def transcribe_voice_audio(
    audio: UploadFile = File(...),
    language: str | None = None,
    db: Session = Depends(session),
    user: User = Depends(current_user),
):
    """Transcribe uploaded meal audio using local faster-whisper/whisper when installed."""
    import importlib.util
    import os
    import tempfile

    raw = await audio.read(15_000_000)
    if not raw or len(raw) >= 15_000_000:
        raise HTTPException(422, "Audio file must be non-empty and under 15 MB")

    has_fw = importlib.util.find_spec("faster_whisper") is not None
    has_w = importlib.util.find_spec("whisper") is not None
    if not has_fw and not has_w:
        raise HTTPException(
            503,
            "Local speech recognition engine (faster-whisper or whisper) is not installed; "
            "use /api/v1/logging/voice/parse with transcript text or run ASR on Colab/device.",
        )
    suffix = ".wav"
    if audio.filename and "." in audio.filename:
        ext = "." + audio.filename.rsplit(".", 1)[-1].lower()
        if ext in {".wav", ".mp3", ".m4a", ".ogg", ".webm", ".flac"}:
            suffix = ext

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(raw)
            tmp_path = tmp.name

        detected_lang = language
        if has_fw:
            model_name = os.getenv("MYOWNCAL_WHISPER_MODEL", "base")
            model = _get_whisper_model(model_name)
            lang_arg = language if language in {"en", "ta", "ml", "hi", "kn", "te"} else None
            segments, info = model.transcribe(tmp_path, language=lang_arg, vad_filter=True)
            transcript = " ".join(s.text.strip() for s in segments).strip()
            detected_lang = getattr(info, "language", lang_arg)
            engine = f"faster_whisper:{model_name}"
        else:
            import whisper
            model = whisper.load_model(os.getenv("MYOWNCAL_WHISPER_MODEL", "base"))
            res = model.transcribe(tmp_path, language=language)
            transcript = str(res.get("text", "")).strip()
            detected_lang = res.get("language", language)
            engine = "whisper"
    except Exception as exc:
        raise HTTPException(422, f"Could not transcribe audio file ({type(exc).__name__}). Ensure valid audio format.") from exc
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    foods = db.scalars(select(Food)).all()
    catalog = [{"id": f.id, "name": f.name} for f in foods]
    parsed = parse_meal_transcript(transcript, catalog) if transcript else {
        "transcript": "",
        "meal_type": None,
        "edit_command": None,
        "matched_items": [],
        "unmatched_clauses": [],
        "requires_user_confirmation": True,
    }
    return {"audio_bytes": len(raw), "engine": engine, "detected_language": detected_lang, **parsed}


@router.post("/label/scan")
async def scan_label_image(
    image: UploadFile = File(...),
    user: User = Depends(current_user),
):
    """Run local OCR on uploaded nutrition label photo (RapidOCR / pytesseract / easyocr)."""
    import importlib.util
    import numpy as np
    import cv2
    from .main import validated_food_image

    pil_img = await validated_food_image(image)
    rgb = np.asarray(pil_img, dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

    engine = None
    text = ""
    if importlib.util.find_spec("rapidocr_onnxruntime") is not None:
        engine = "rapidocr_onnxruntime"
        ocr = _get_rapid_ocr()
        res, _ = ocr(rgb)
        if not res:
            res, _ = ocr(cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB))
        lines = [str(item[1]).strip() for item in (res or []) if len(item) >= 2 and str(item[1]).strip()]
        text = "\n".join(lines)
    elif importlib.util.find_spec("pytesseract") is not None:
        import pytesseract
        engine = "pytesseract"
        text = pytesseract.image_to_string(enhanced)
    elif importlib.util.find_spec("easyocr") is not None:
        import easyocr
        engine = "easyocr"
        reader = easyocr.Reader(["en"], gpu=False)
        text = "\n".join(reader.readtext(enhanced, detail=0))
    else:
        raise HTTPException(
            503,
            "Local OCR engine (rapidocr-onnxruntime, pytesseract, or easyocr) is not installed; "
            "use /api/v1/logging/label/parse with extracted text or enable OCR engine on deployment.",
        )
    if not text.strip():
        raise HTTPException(422, "No readable text detected on nutrition label. Try a clearer photo.")
    return {"engine": engine, "ocr_text": text[:5000], **parse_nutrition_label_text(text)}


@router.post("/barcode/scan")
async def scan_barcode_and_lookup(
    image: UploadFile = File(...),
    last_barcode: str | None = None,
    user: User = Depends(current_user),
):
    from .main import validated_food_image

    pil_img = await validated_food_image(image)
    decoded = decode_barcode_from_image(pil_img)
    if not decoded:
        return {"found": False, "duplicate_ignored": False, "decoded": [], "product": None}
    code = decoded[0]["value"]
    if last_barcode and code == last_barcode.strip():
        return {"found": False, "duplicate_ignored": True, "barcode": code, "decoded": decoded, "product": None}
    try:
        lookup = lookup_barcode_openfoodfacts(code)
    except ValueError:
        return {"found": False, "duplicate_ignored": False, "barcode": code, "decoded": decoded, "product": None}
    return {"duplicate_ignored": False, "decoded": decoded, **lookup}


@router.post("/barcode/decode")
async def decode_barcode_image(
    image: UploadFile = File(...),
    user: User = Depends(current_user),
):
    from .main import validated_food_image

    pil_img = await validated_food_image(image)
    decoded = decode_barcode_from_image(pil_img)
    return {"decoded": decoded, "count": len(decoded)}


@router.get("/barcode/{barcode}")
def lookup_barcode(
    barcode: str,
    user: User = Depends(current_user),
):
    try:
        return lookup_barcode_openfoodfacts(barcode)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(502, f"Barcode lookup failed: {type(exc).__name__}") from exc
