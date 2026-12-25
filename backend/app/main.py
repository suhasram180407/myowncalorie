"""MyOwnCal API. Recognition returns 503 until a verified model is promoted."""
import asyncio
import io
import json
import os
from functools import lru_cache
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from sqlalchemy import select, func, text, update
from sqlalchemy.orm import Session
from .db import session
from .models import (Food, FoodAlias, ServingSize, User, UserProfile, NutritionGoal, Meal, MealItem, NutritionSnapshot, UserCorrection, FoodPrediction, RefreshToken, ModelVersion)
from .nutrition_service import calculate, calculate_item, NUTRIENTS
from nutrition.explanations.engine import explain_meal, goal_context
from .security import current_user, decode, password_hasher, rate_limit, token_pair

class Credentials(BaseModel):
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=10, max_length=128)

class RefreshRequest(BaseModel):
    refresh_token: str

class ItemInput(BaseModel):
    food_id: str
    quantity: float = Field(gt=0, le=10000)
    unit: str = Field(max_length=40)

class MealInput(BaseModel):
    items: list[ItemInput] = Field(min_length=1, max_length=50)
    preparation: str = Field(pattern="^(homemade|restaurant)$")
    eaten_at: datetime | None = None

class CorrectionInput(BaseModel):
    prediction_id: int | None = Field(default=None, gt=0)
    corrected_food_id: str | None = Field(default=None, max_length=100)
    detail: dict = Field(default_factory=dict, max_length=20)

    @model_validator(mode="after")
    def bounded_feedback(self):
        if len(json.dumps(self.detail, ensure_ascii=False)) > 4096:
            raise ValueError("Feedback details exceed 4096 characters")
        if self.prediction_id is None and self.corrected_food_id is None and not self.detail:
            raise ValueError("Provide a correction or feedback details")
        return self

class GoalsInput(BaseModel):
    energy_kcal: float | None = Field(default=None, gt=0)
    protein_g: float | None = Field(default=None, gt=0)
    carbohydrate_g: float | None = Field(default=None, gt=0)
    fat_g: float | None = Field(default=None, gt=0)
    fiber_g: float | None = Field(default=None, gt=0)

class ProfileInput(BaseModel):
    display_name: str | None = Field(default=None, max_length=120)
    retain_images: bool | None = None
    training_consent: bool | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # All environments, including SQLite development, require Alembic upgrade head.
    # Creating tables here would preempt versioned migrations on a fresh database.
    yield

app = FastAPI(title="MyOwnCal", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173").split(","), allow_credentials=True, allow_methods=["GET", "POST", "PATCH", "DELETE", "PUT"], allow_headers=["Authorization", "Content-Type"])

@app.get("/health")
def health():
    return {"status": "alive"}

@app.get("/ready")
def ready(db: Session = Depends(session)):
    try:
        version = db.execute(text("SELECT version_num FROM alembic_version")).scalar_one_or_none()
        if version != "0002_auth_rate_events":
            raise HTTPException(503, "Database migration required")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(503, "Database unavailable or migration required") from exc
    return {"database": "ready", "schema_revision": version, "recognition": "unavailable_until_verified_model"}

@app.post("/api/v1/auth/register", status_code=201)
def register(data: Credentials, request: Request, db: Session = Depends(session)):
    rate_limit(db, request, "register")
    email = data.email.strip().lower()
    if "@" not in email or len(email.split("@")[-1]) < 3:
        raise HTTPException(422, "Invalid email")
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(409, "Email already registered")
    user = User(email=email, password_hash=password_hasher.hash(data.password))
    db.add(user)
    db.flush()
    db.add(UserProfile(user_id=user.id))
    db.commit()
    return token_pair(db, user)

@app.post("/api/v1/auth/login")
def login(data: Credentials, request: Request, db: Session = Depends(session)):
    email = data.email.strip().lower()
    rate_limit(db, request, "login", email)
    user = db.scalar(select(User).where(User.email == email))
    if not user or not password_hasher.verify(data.password, user.password_hash):
        raise HTTPException(401, "Invalid credentials")
    return token_pair(db, user)

@app.post("/api/v1/auth/refresh")
def refresh(data: RefreshRequest, request: Request, db: Session = Depends(session)):
    rate_limit(db, request, "refresh")
    payload = decode(data.refresh_token, "refresh")
    claimed = db.execute(update(RefreshToken).where(
        RefreshToken.jti == payload["jti"],
        RefreshToken.user_id == int(payload["sub"]),
        RefreshToken.revoked.is_(False),
    ).values(revoked=True))
    if claimed.rowcount != 1:
        db.rollback()
        raise HTTPException(401, "Refresh token revoked")
    user = db.get(User, int(payload["sub"]))
    if user is None:
        db.rollback()
        raise HTTPException(401, "Unknown user")
    # token_pair commits both the conditional old-token claim and new token.
    return token_pair(db, user)

@app.post("/api/v1/auth/logout")
def logout(data: RefreshRequest, user: User = Depends(current_user), db: Session = Depends(session)):
    payload = decode(data.refresh_token, "refresh")
    if int(payload["sub"]) != user.id:
        raise HTTPException(403, "Forbidden")
    row = db.scalar(select(RefreshToken).where(RefreshToken.jti == payload["jti"]))
    if row:
        row.revoked = True
        db.commit()
    return {"status": "logged_out"}

def food_out(db: Session, food: Food):
    servings = db.scalars(select(ServingSize).where(ServingSize.food_id == food.id)).all()
    return {"id": food.id, "name": food.name, "category": food.category_id, "status": food.status, "servings": [{"unit": s.unit, "grams": s.grams, "source": s.source} for s in servings]}

@app.get("/api/v1/foods")
def foods(db: Session = Depends(session), user: User = Depends(current_user), limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0)):
    return [food_out(db, f) for f in db.scalars(select(Food).order_by(Food.name).limit(limit).offset(offset))]

@app.get("/api/v1/foods/search")
def search(q: str = Query(min_length=1, max_length=100), db: Session = Depends(session), user: User = Depends(current_user)):
    term = q.replace("%", "\\%").replace("_", "\\_")
    matches = db.scalars(select(Food).where(Food.name.ilike(f"%{term}%", escape="\\")).order_by(Food.name).limit(30)).all()
    aliases = db.scalars(select(FoodAlias).where(FoodAlias.alias.ilike(f"%{term}%", escape="\\")).limit(30)).all()
    found = {f.id: f for f in matches}
    for alias in aliases:
        food = db.get(Food, alias.food_id)
        if food:
            found[food.id] = food
    return [food_out(db, food) for food in list(found.values())[:30]]


@app.get("/api/v1/foods/match")
def match_food(q: str = Query(min_length=1, max_length=120), db: Session = Depends(session), user: User = Depends(current_user)):
    from nutrition.matching import match_food_candidates

    all_foods = [{"id": f.id, "name": f.name} for f in db.scalars(select(Food)).all()]
    return match_food_candidates(q, all_foods)

@app.get("/api/v1/foods/{food_id}")
def food_detail(food_id: str, db: Session = Depends(session), user: User = Depends(current_user)):
    food = db.get(Food, food_id)
    if not food:
        raise HTTPException(404, "Food not found")
    return food_out(db, food)

@app.get("/api/v1/foods/{food_id}/servings")
def servings(food_id: str, db: Session = Depends(session), user: User = Depends(current_user)):
    return food_detail(food_id, db, user)["servings"]

@app.post("/api/v1/nutrition/calculate")
@app.post("/api/v1/nutrition/recalculate")
def nutrition(data: MealInput, db: Session = Depends(session), user: User = Depends(current_user)):
    return calculate(db, data.items, data.preparation)

@app.post("/api/v1/nutrition/explain")
def explain_new_meal(data: MealInput, db: Session = Depends(session), user: User = Depends(current_user)):
    result = calculate(db, data.items, data.preparation)
    return explain_meal(result["items"], result["totals"])


@app.get("/api/v1/nutrition/foods/{food_id}")
def food_nutrition(food_id: str, preparation: str = "homemade", db: Session = Depends(session), user: User = Depends(current_user)):
    return calculate_item(db, food_id, 100, "grams", preparation)

def meal_out(db: Session, meal: Meal):
    snapshot = db.scalar(select(NutritionSnapshot).where(NutritionSnapshot.meal_id == meal.id).order_by(NutritionSnapshot.revision.desc()))
    return {"id": meal.id, "preparation": meal.preparation, "eaten_at": meal.eaten_at.isoformat(), "revision": meal.revision, "items": snapshot.item_snapshot if snapshot else [], "totals": snapshot.totals if snapshot else {}}

def save_snapshot(db: Session, meal: Meal, data: MealInput):
    result = calculate(db, data.items, data.preparation)
    meal.preparation = data.preparation
    meal.items.clear()
    db.flush()
    for item in result["items"]:
        meal.items.append(MealItem(food_id=item["food_id"], quantity=item["quantity"], unit=item["unit"], estimated_grams=item["estimated_grams"], recipe_version=item["recipe_version"], model_version=None, nutrients=item["nutrients"]))
    db.add(NutritionSnapshot(meal_id=meal.id, revision=meal.revision, totals=result["totals"], item_snapshot=result["items"]))
    db.commit()
    db.refresh(meal)
    return meal_out(db, meal)

@app.post("/api/v1/meals", status_code=201)
def create_meal(data: MealInput, db: Session = Depends(session), user: User = Depends(current_user)):
    # Validate nutritional provenance before creating a meal.
    calculate(db, data.items, data.preparation)
    meal = Meal(user_id=user.id, preparation=data.preparation, eaten_at=data.eaten_at or datetime.now(timezone.utc))
    db.add(meal)
    db.flush()
    return save_snapshot(db, meal, data)

@app.get("/api/v1/meals")
def list_meals(db: Session = Depends(session), user: User = Depends(current_user), limit: int = Query(50, ge=1, le=100)):
    return [meal_out(db, m) for m in db.scalars(select(Meal).where(Meal.user_id == user.id).order_by(Meal.eaten_at.desc()).limit(limit))]

def owned_meal(db: Session, meal_id: int, user: User):
    meal = db.get(Meal, meal_id)
    if not meal or meal.user_id != user.id:
        raise HTTPException(404, "Meal not found")
    return meal

@app.get("/api/v1/meals/{meal_id}")
def get_meal(meal_id: int, db: Session = Depends(session), user: User = Depends(current_user)):
    return meal_out(db, owned_meal(db, meal_id, user))

@app.get("/api/v1/meals/{meal_id}/explanation")
def saved_meal_explanation(meal_id: int, db: Session = Depends(session), user: User = Depends(current_user)):
    meal = owned_meal(db, meal_id, user)
    snapshot = db.scalar(select(NutritionSnapshot).where(NutritionSnapshot.meal_id == meal.id).order_by(NutritionSnapshot.revision.desc()))
    if not snapshot:
        raise HTTPException(404, "Nutrition snapshot not found")
    # Historical explanation uses the stored snapshot, never silently recomputes.
    return explain_meal(snapshot.item_snapshot, snapshot.totals)


@app.patch("/api/v1/meals/{meal_id}")
def update_meal(meal_id: int, data: MealInput, db: Session = Depends(session), user: User = Depends(current_user)):
    meal = owned_meal(db, meal_id, user)
    calculate(db, data.items, data.preparation)
    meal.revision += 1
    if data.eaten_at:
        meal.eaten_at = data.eaten_at
    return save_snapshot(db, meal, data)

@app.delete("/api/v1/meals/{meal_id}", status_code=204)
def delete_meal(meal_id: int, db: Session = Depends(session), user: User = Depends(current_user)):
    meal = owned_meal(db, meal_id, user)
    db.delete(meal)
    db.commit()

async def validated_food_image(image: UploadFile) -> Image.Image:
    formats = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}
    if image.content_type not in formats:
        raise HTTPException(415, "Only JPEG, PNG, and WebP accepted")
    content = await image.read(8 * 1024 * 1024 + 1)
    if len(content) > 8 * 1024 * 1024:
        raise HTTPException(413, "Image exceeds 8 MB")
    try:
        with Image.open(io.BytesIO(content)) as photo:
            if photo.format != formats[image.content_type]:
                raise HTTPException(415, "Image content does not match its declared format")
            if photo.width * photo.height > 24_000_000 or min(photo.size) < 64:
                raise HTTPException(422, "Invalid image dimensions")
            photo.verify()
        with Image.open(io.BytesIO(content)) as photo:
            photo.load()
            return ImageOps.exif_transpose(photo).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "Invalid or damaged image") from exc


@app.post("/api/v1/recognition/analyze")
async def analyze(image: UploadFile = File(...), user: User = Depends(current_user)):
    await validated_food_image(image)
    # Never claim a classifier on a full plate is instance segmentation.
    raise HTTPException(503, "No evaluated multi-food segmentation model is deployed. Use manual food search; image was not retained.")


@lru_cache(maxsize=1)
def _food_gate_runtime():
    """Load promoted/candidate ONNX food-vs-nonfood gate once for CPU inference."""
    from ml.validation.food_gate import load_onnx_food_classifier
    gate_dir = Path(__file__).resolve().parents[2] / "models" / "candidates" / "food_nonfood_gate"
    onnx_p = gate_dir / "food_nonfood_gate.onnx"
    meta_p = gate_dir / "food_nonfood_gate.json"
    sess = load_onnx_food_classifier(onnx_p)
    thr, low_thr = 0.68, 0.48
    if meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        thr = float(meta.get("recommended_food_threshold", thr))
        low_thr = float(meta.get("ambiguous_low_threshold", low_thr))
    return sess, thr, low_thr


@app.post("/api/v1/recognition/reject-check")
async def recognition_reject_check(image: UploadFile = File(...), user: User = Depends(current_user)):
    """Pre-recognition image clarity and ML food-relevance gate (EfficientNet-B0 ONNX)."""
    from ml.validation.food_gate import evaluate_food_image

    pil_img = await validated_food_image(image)
    sess, thr, low_thr = _food_gate_runtime()
    return evaluate_food_image(
        pil_img,
        onnx_session=sess,
        food_threshold=thr,
        ambiguous_low_threshold=low_thr,
    ).to_dict()


@app.post("/api/v1/recognition/preview")
async def recognition_preview(
    image: UploadFile = File(...),
    opt_in: bool = Query(False),
    plate_diameter_cm: float | None = Query(default=None, gt=5.0, le=60.0),
    user: User = Depends(current_user),
):
    """Explicitly labeled opt-in research preview; never represents unverified predictions as validated."""
    if not opt_in:
        raise HTTPException(400, "Opt-in preview requires opt_in=true acknowledgement")
    from ml.validation.food_gate import evaluate_food_image
    from ml.food_segmentation.segmenter import segment_food_regions

    pil_img = await validated_food_image(image)
    sess, thr, low_thr = _food_gate_runtime()
    gate = evaluate_food_image(
        pil_img,
        onnx_session=sess,
        food_threshold=thr,
        ambiguous_low_threshold=low_thr,
    )
    if not gate.accepted:
        return {
            "mode": "opt_in_experimental_preview",
            "production_approved": False,
            "requires_user_confirmation": True,
            "nutrients_unknown": True,
            "image_retained": False,
            "gate": gate.to_dict(),
            "segmentation": None,
            "candidates": [],
            "warning": gate.user_message,
        }
    seg = segment_food_regions(pil_img)
    return {
        "mode": "opt_in_experimental_preview",
        "production_approved": False,
        "requires_user_confirmation": True,
        "nutrients_unknown": True,
        "image_retained": False,
        "gate": gate.to_dict(),
        "plate_diameter_cm": plate_diameter_cm,
        "segmentation": seg.to_summary_dict(),
        "candidates": [],
        "warning": (
            "Experimental segmentation preview only. Food identities, quantities, and nutrients "
            "are NOT validated; confirm or select verified catalog foods manually."
        ),
    }


@lru_cache(maxsize=1)
def research_classifier():
    """Load one candidate once, only behind explicit local opt-in and admin auth."""
    from ml.inference import Classifier
    registry = Path(__file__).resolve().parents[2] / "models" / "registry" / "registry.json"
    run_id = os.getenv("RESEARCH_RUN_ID", "")
    if not run_id:
        raise ValueError("Research run ID is not configured")
    return Classifier.from_registry(registry, run_id=run_id, development=True, device="cpu")


@app.post("/api/v1/research/classify-single")
async def research_classify_single(image: UploadFile = File(...), user: User = Depends(current_user)):
    if not user.is_admin or os.getenv("ENABLE_RESEARCH_INFERENCE") != "1":
        raise HTTPException(403, "Research inference is disabled")
    picture = await validated_food_image(image)
    try:
        classifier = research_classifier()
        candidates = await asyncio.wait_for(run_in_threadpool(classifier.predict, picture, 3), timeout=10)
    except asyncio.TimeoutError as exc:
        raise HTTPException(504, "Research model exceeded CPU timeout") from exc
    except (ImportError, ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(503, "Research model unavailable or corrupt") from exc
    return {"mode": "research_only_single_food", "model_version": classifier.manifest["run_id"],
            "candidates": candidates, "calibrated": False,
            "warning": "Provisional 3-class candidate; scores are not confidence probabilities. No multi-food detection, portion or nutritional inference.",
            "image_retained": False}


@app.get("/api/v1/recognition/jobs/{job_id}")
def job(job_id: str, user: User = Depends(current_user)):
    raise HTTPException(404, "Job not found")

@app.get("/api/v1/recognition/results/{result_id}")
def result(result_id: str, user: User = Depends(current_user)):
    raise HTTPException(404, "Result not found")

@app.post("/api/v1/recognition/correct")
@app.post("/api/v1/feedback")
def correction(data: CorrectionInput, db: Session = Depends(session), user: User = Depends(current_user)):
    if data.corrected_food_id and not db.get(Food, data.corrected_food_id):
        raise HTTPException(404, "Corrected food not found")
    if data.prediction_id:
        prediction = db.get(FoodPrediction, data.prediction_id)
        if not prediction or prediction.user_id != user.id:
            raise HTTPException(404, "Prediction not found")
    record = UserCorrection(user_id=user.id, prediction_id=data.prediction_id, corrected_food_id=data.corrected_food_id, detail=data.detail)
    db.add(record)
    db.commit()
    return {"id": record.id, "review_status": record.review_status}

@app.get("/api/v1/preferences")
def preferences(db: Session = Depends(session), user: User = Depends(current_user)):
    counts = db.execute(select(MealItem.food_id, func.count(MealItem.id)).join(Meal, Meal.id == MealItem.meal_id).where(Meal.user_id == user.id).group_by(MealItem.food_id).order_by(func.count(MealItem.id).desc()).limit(10)).all()
    return [{"food_id": food_id, "count": count} for food_id, count in counts]

@app.get("/api/v1/profile")
def profile(db: Session = Depends(session), user: User = Depends(current_user)):
    p = db.scalar(select(UserProfile).where(UserProfile.user_id == user.id))
    return {"email": user.email, "display_name": p.display_name, "retain_images": p.retain_images, "training_consent": p.training_consent}

@app.put("/api/v1/profile")
def update_profile(data: ProfileInput, db: Session = Depends(session), user: User = Depends(current_user)):
    p = db.scalar(select(UserProfile).where(UserProfile.user_id == user.id))
    for key, value in data.model_dump(exclude_unset=True).items():
        setattr(p, key, value)
    db.commit()
    return profile(db, user)

@app.get("/api/v1/analytics/goals")
def goals(db: Session = Depends(session), user: User = Depends(current_user)):
    row = db.scalar(select(NutritionGoal).where(NutritionGoal.user_id == user.id))
    return row.targets if row else {}

@app.put("/api/v1/analytics/goals")
def update_goals(data: GoalsInput, db: Session = Depends(session), user: User = Depends(current_user)):
    row = db.scalar(select(NutritionGoal).where(NutritionGoal.user_id == user.id))
    if row is None:
        row = NutritionGoal(user_id=user.id)
        db.add(row)
    row.targets = data.model_dump(exclude_none=True)
    db.commit()
    return row.targets

def summarize(db: Session, user: User, resolution: str):
    meals = db.scalars(select(Meal).where(Meal.user_id == user.id).order_by(Meal.eaten_at)).all()
    buckets: dict[str, list] = defaultdict(list)
    for meal in meals:
        day = meal.eaten_at.date()
        key = day.isoformat() if resolution == "daily" else f"{day.isocalendar().year}-W{day.isocalendar().week:02d}" if resolution == "weekly" else day.strftime("%Y-%m")
        snap = db.scalar(select(NutritionSnapshot).where(NutritionSnapshot.meal_id == meal.id).order_by(NutritionSnapshot.revision.desc()))
        if snap:
            buckets[key].append(snap.totals)
    def aggregate(values):
        return {n: round(sum(v[n] for v in values), 3) if values and all(v.get(n) is not None for v in values) else None for n in NUTRIENTS}
    periods = [{"date": date, "totals": aggregate(values)} for date, values in buckets.items()]
    today = datetime.now(timezone.utc).date()
    current_key = today.isoformat() if resolution == "daily" else f"{today.isocalendar().year}-W{today.isocalendar().week:02d}" if resolution == "weekly" else today.strftime("%Y-%m")
    return {"periods": periods, "totals": aggregate(buckets.get(current_key, []))}

@app.get("/api/v1/analytics/daily")
def daily_analytics(db: Session = Depends(session), user: User = Depends(current_user)):
    return summarize(db, user, "daily")

@app.get("/api/v1/analytics/weekly")
def weekly_analytics(db: Session = Depends(session), user: User = Depends(current_user)):
    return summarize(db, user, "weekly")

@app.get("/api/v1/analytics/monthly")
def monthly_analytics(db: Session = Depends(session), user: User = Depends(current_user)):
    return summarize(db, user, "monthly")

@app.get("/api/v1/analytics/nutrient-trends")
def nutrient_trends(resolution: str = Query("daily", pattern="^(daily|weekly|monthly)$"), db: Session = Depends(session), user: User = Depends(current_user)):
    return summarize(db, user, resolution)

@app.get("/api/v1/analytics/suggestions")
def suggestions(db: Session = Depends(session), user: User = Depends(current_user)):
    from nutrition.recommendations import generate_food_recommendations

    row = db.scalar(select(NutritionGoal).where(NutritionGoal.user_id == user.id))
    daily = summarize(db, user, "daily")
    ctx = goal_context(daily["periods"], row.targets if row else {})
    allergies: list[str] = []
    excluded: list[str] = []
    days = [p for p in daily["periods"] if p.get("totals")]
    avgs: dict[str, float | None] = {}
    for k in ("protein_g", "fiber_g", "calcium_mg", "iron_mg"):
        vals = [d["totals"].get(k) for d in days]
        avgs[k] = (sum(vals) / len(vals)) if vals and all(v is not None for v in vals) else None
    from .models import IngredientNutrient, Recipe, RecipeIngredient
    foods_list = []
    for f in db.scalars(select(Food).limit(60)).all():
        rec_row = db.scalar(select(Recipe).where(Recipe.food_id == f.id).order_by(Recipe.id.desc()))
        nutr_summary: dict[str, float] = {}
        if rec_row and rec_row.cooked_yield_g > 0:
            r_ings = db.scalars(select(RecipeIngredient).where(RecipeIngredient.recipe_id == rec_row.id)).all()
            for nk in ("protein_g", "fiber_g", "calcium_mg", "iron_mg"):
                total_v = 0.0
                ok = bool(r_ings)
                for ri in r_ings:
                    in_row = db.scalar(
                        select(IngredientNutrient).where(
                            IngredientNutrient.ingredient_id == ri.ingredient_id,
                            IngredientNutrient.nutrient_id == nk,
                        )
                    )
                    if in_row is None or in_row.amount_per_100g is None:
                        ok = False
                        break
                    total_v += ri.weight_g * in_row.amount_per_100g / 100.0
                if ok:
                    nutr_summary[nk] = round(total_v * 100.0 / rec_row.cooked_yield_g, 2)
        else:
            for nk in ("protein_g", "fiber_g", "calcium_mg", "iron_mg"):
                in_row = db.scalar(
                    select(IngredientNutrient).where(
                        IngredientNutrient.ingredient_id == f.id,
                        IngredientNutrient.nutrient_id == nk,
                    )
                )
                if in_row is not None and in_row.amount_per_100g is not None:
                    nutr_summary[nk] = round(float(in_row.amount_per_100g), 2)
        foods_list.append({"id": f.id, "name": f.name, "nutrients": nutr_summary, "default_serving": "100 g"})
    rec = generate_food_recommendations(
        daily_averages=avgs,
        goals=row.targets if row else {},
        logged_days=len(days),
        catalog_items=foods_list,
        allergies=allergies,
        excluded_foods=excluded,
    )
    ctx["food_recommendations"] = rec.get("recommendations", [])
    return ctx


@app.get("/api/v1/models/status")
def model_status(db: Session = Depends(session), user: User = Depends(current_user)):
    versions = db.scalars(select(ModelVersion).order_by(ModelVersion.id.desc())).all()
    return {"recognition_available": False, "versions": [{"version": v.version, "status": v.status} for v in versions]}

from .vlm_research import router as research_vlm_router
from .logging_router import router as logging_router
app.include_router(research_vlm_router)
app.include_router(logging_router)
