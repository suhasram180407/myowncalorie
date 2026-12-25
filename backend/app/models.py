"""Relational domain model; snapshots and provenance are immutable until explicit edits."""
from datetime import datetime, timezone
from sqlalchemy import Boolean, CheckConstraint, DateTime, Float, ForeignKey, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship
from .db import Base

def now():
    return datetime.now(timezone.utc)

class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(512))
    is_admin: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)

class UserProfile(Base):
    __tablename__ = "user_profiles"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), unique=True)
    display_name: Mapped[str | None] = mapped_column(String(120))
    retain_images: Mapped[bool] = mapped_column(Boolean, default=False)
    training_consent: Mapped[bool] = mapped_column(Boolean, default=False)

class NutritionGoal(Base):
    __tablename__ = "nutrition_goals"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), unique=True)
    targets: Mapped[dict] = mapped_column(JSON, default=dict)

class FoodCategory(Base):
    __tablename__ = "food_categories"
    id: Mapped[str] = mapped_column(String(100), primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    parent_id: Mapped[str | None] = mapped_column(ForeignKey("food_categories.id"))

class Food(Base):
    __tablename__ = "foods"
    id: Mapped[str] = mapped_column(String(100), primary_key=True)
    name: Mapped[str] = mapped_column(String(120), index=True)
    category_id: Mapped[str | None] = mapped_column(ForeignKey("food_categories.id"))
    status: Mapped[str] = mapped_column(String(40), default="manual_logging_only")

class FoodAlias(Base):
    __tablename__ = "food_aliases"
    id: Mapped[int] = mapped_column(primary_key=True)
    food_id: Mapped[str] = mapped_column(ForeignKey("foods.id"))
    alias: Mapped[str] = mapped_column(String(150), index=True)
    language: Mapped[str] = mapped_column(String(40))

class Ingredient(Base):
    __tablename__ = "ingredients"
    id: Mapped[str] = mapped_column(String(100), primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    source: Mapped[str] = mapped_column(String(500))

class NutrientDefinition(Base):
    __tablename__ = "nutrient_definitions"
    id: Mapped[str] = mapped_column(String(100), primary_key=True)
    unit: Mapped[str] = mapped_column(String(40))

class IngredientNutrient(Base):
    __tablename__ = "ingredient_nutrients"
    id: Mapped[int] = mapped_column(primary_key=True)
    ingredient_id: Mapped[str] = mapped_column(ForeignKey("ingredients.id"))
    nutrient_id: Mapped[str] = mapped_column(ForeignKey("nutrient_definitions.id"))
    amount_per_100g: Mapped[float | None] = mapped_column(Float)
    __table_args__ = (UniqueConstraint("ingredient_id", "nutrient_id"),)

class Recipe(Base):
    __tablename__ = "recipes"
    id: Mapped[int] = mapped_column(primary_key=True)
    food_id: Mapped[str] = mapped_column(ForeignKey("foods.id"), index=True)
    preparation: Mapped[str] = mapped_column(String(20))
    version: Mapped[str] = mapped_column(String(40))
    cooked_yield_g: Mapped[float] = mapped_column(Float)
    method: Mapped[str | None] = mapped_column(Text)
    source: Mapped[str] = mapped_column(String(500))
    uncertainty: Mapped[dict] = mapped_column(JSON, default=dict)
    __table_args__ = (UniqueConstraint("food_id", "preparation", "version"), CheckConstraint("cooked_yield_g > 0"))

class RecipeIngredient(Base):
    __tablename__ = "recipe_ingredients"
    id: Mapped[int] = mapped_column(primary_key=True)
    recipe_id: Mapped[int] = mapped_column(ForeignKey("recipes.id"))
    ingredient_id: Mapped[str] = mapped_column(ForeignKey("ingredients.id"))
    weight_g: Mapped[float] = mapped_column(Float)
    retention: Mapped[dict] = mapped_column(JSON, default=dict)
    __table_args__ = (CheckConstraint("weight_g > 0"),)

class ServingSize(Base):
    __tablename__ = "serving_sizes"
    id: Mapped[int] = mapped_column(primary_key=True)
    food_id: Mapped[str] = mapped_column(ForeignKey("foods.id"), index=True)
    unit: Mapped[str] = mapped_column(String(40))
    grams: Mapped[float] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(500))
    __table_args__ = (UniqueConstraint("food_id", "unit"), CheckConstraint("grams > 0"))

class Meal(Base):
    __tablename__ = "meals"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    preparation: Mapped[str] = mapped_column(String(20))
    eaten_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)
    revision: Mapped[int] = mapped_column(Integer, default=1)
    items: Mapped[list["MealItem"]] = relationship(cascade="all, delete-orphan", lazy="selectin")

class MealItem(Base):
    __tablename__ = "meal_items"
    id: Mapped[int] = mapped_column(primary_key=True)
    meal_id: Mapped[int] = mapped_column(ForeignKey("meals.id", ondelete="CASCADE"), index=True)
    food_id: Mapped[str] = mapped_column(ForeignKey("foods.id"))
    quantity: Mapped[float] = mapped_column(Float)
    unit: Mapped[str] = mapped_column(String(40))
    estimated_grams: Mapped[float] = mapped_column(Float)
    recipe_version: Mapped[str] = mapped_column(String(40))
    model_version: Mapped[str | None] = mapped_column(String(100))
    nutrients: Mapped[dict] = mapped_column(JSON)

class MealImage(Base):
    __tablename__ = "meal_images"
    id: Mapped[int] = mapped_column(primary_key=True)
    meal_id: Mapped[int] = mapped_column(ForeignKey("meals.id", ondelete="CASCADE"))
    private_path: Mapped[str] = mapped_column(String(500))
    user_consent: Mapped[bool] = mapped_column(Boolean, default=False)

class NutritionSnapshot(Base):
    __tablename__ = "nutrition_snapshots"
    id: Mapped[int] = mapped_column(primary_key=True)
    meal_id: Mapped[int] = mapped_column(ForeignKey("meals.id", ondelete="CASCADE"), index=True)
    revision: Mapped[int] = mapped_column(Integer)
    totals: Mapped[dict] = mapped_column(JSON)
    item_snapshot: Mapped[list] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    __table_args__ = (UniqueConstraint("meal_id", "revision"),)

class FoodPrediction(Base):
    __tablename__ = "food_predictions"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    food_id: Mapped[str | None] = mapped_column(ForeignKey("foods.id"))
    model_version: Mapped[str] = mapped_column(String(100))
    confidence: Mapped[float | None] = mapped_column(Float)
    data: Mapped[dict] = mapped_column(JSON, default=dict)

class UserCorrection(Base):
    __tablename__ = "user_corrections"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    prediction_id: Mapped[int | None] = mapped_column(ForeignKey("food_predictions.id"))
    corrected_food_id: Mapped[str | None] = mapped_column(ForeignKey("foods.id"))
    detail: Mapped[dict] = mapped_column(JSON, default=dict)
    review_status: Mapped[str] = mapped_column(String(30), default="pending")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)

class UserFoodPreference(Base):
    __tablename__ = "user_food_preferences"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    food_id: Mapped[str] = mapped_column(ForeignKey("foods.id"))
    quantity: Mapped[float] = mapped_column(Float)
    unit: Mapped[str] = mapped_column(String(40))
    __table_args__ = (UniqueConstraint("user_id", "food_id"),)

class DatasetVersion(Base):
    __tablename__ = "dataset_versions"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    version: Mapped[str] = mapped_column(String(100))
    manifest: Mapped[dict] = mapped_column(JSON)

class ModelVersion(Base):
    __tablename__ = "model_versions"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    version: Mapped[str] = mapped_column(String(100), unique=True)
    status: Mapped[str] = mapped_column(String(30))
    metadata_json: Mapped[dict] = mapped_column(JSON)

class TrainingRun(Base):
    __tablename__ = "training_runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    model_version_id: Mapped[int | None] = mapped_column(ForeignKey("model_versions.id"))
    dataset_version_id: Mapped[int | None] = mapped_column(ForeignKey("dataset_versions.id"))
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)

class ModelEvaluation(Base):
    __tablename__ = "model_evaluations"
    id: Mapped[int] = mapped_column(primary_key=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"))
    metrics: Mapped[dict] = mapped_column(JSON)

class RetrainingJob(Base):
    __tablename__ = "retraining_jobs"
    id: Mapped[int] = mapped_column(primary_key=True)
    requested_by: Mapped[int] = mapped_column(ForeignKey("users.id"))
    status: Mapped[str] = mapped_column(String(30))
    detail: Mapped[dict] = mapped_column(JSON, default=dict)

class RefreshToken(Base):
    __tablename__ = "refresh_tokens"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    jti: Mapped[str] = mapped_column(String(100), unique=True)
    revoked: Mapped[bool] = mapped_column(Boolean, default=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

class AuthRateEvent(Base):
    """HMAC-derived identity/IP keys; no plaintext IP or email in the rate table."""
    __tablename__ = "auth_rate_events"
    id: Mapped[int] = mapped_column(primary_key=True)
    key_hash: Mapped[str] = mapped_column(String(64), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)
