"""Synthetic fixture tests assert arithmetic only; no fixture value is a food-composition claim."""
import os
os.environ["DATABASE_URL"] = "sqlite://"
os.environ["JWT_SECRET"] = "test-key-do-not-use-in-production" * 3
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool
from backend.app.db import Base, session
from backend.app.main import app
from backend.app.models import (Food, FoodCategory, Ingredient, IngredientNutrient, NutrientDefinition, Recipe, RecipeIngredient, ServingSize, Meal, NutritionSnapshot, User, FoodPrediction)

engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
@event.listens_for(engine, "connect")
def enforce_foreign_keys(dbapi_connection, connection_record):
    dbapi_connection.execute("PRAGMA foreign_keys=ON")
Base.metadata.create_all(engine)

def db_override():
    with Session(engine) as db:
        yield db

app.dependency_overrides[session] = db_override
client = TestClient(app)

def auth(email):
    response = client.post("/api/v1/auth/register", json={"email": email, "password": "long-enough-password"})
    assert response.status_code == 201, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}

def seed():
    with Session(engine) as db:
        if db.get(Food, "test-food"):
            return
        db.add(FoodCategory(id="test", name="Test"))
        db.flush()
        db.add(Food(id="test-food", name="Synthetic test food", category_id="test"))
        db.add(Ingredient(id="synthetic", name="Test only", source="unit test: not real food data"))
        db.add(NutrientDefinition(id="energy_kcal", unit="kcal"))
        db.flush()
        db.add(IngredientNutrient(ingredient_id="synthetic", nutrient_id="energy_kcal", amount_per_100g=200))
        db.add(Recipe(food_id="test-food", preparation="homemade", version="test-v1", cooked_yield_g=200, source="synthetic test only"))
        db.flush()
        recipe = db.scalar(select(Recipe).where(Recipe.food_id == "test-food"))
        db.add(RecipeIngredient(recipe_id=recipe.id, ingredient_id="synthetic", weight_g=100, retention={"energy_kcal": 1.0}))
        db.add(ServingSize(food_id="test-food", unit="piece", grams=50, source="synthetic test only"))
        db.commit()

def test_cooked_recipe_missing_retention_is_unknown_not_full_retention():
    seed()
    user = auth("cooking@example.test")
    with Session(engine) as db:
        db.add(Food(id="synthetic-cooked", name="Synthetic cooked dish", category_id="test"))
        db.add(Recipe(food_id="synthetic-cooked", preparation="homemade", version="test-1", cooked_yield_g=200,
                      method="cooked", source="synthetic test only"))
        db.flush()
        recipe = db.scalar(select(Recipe).where(Recipe.food_id == "synthetic-cooked"))
        ingredient = RecipeIngredient(recipe_id=recipe.id, ingredient_id="synthetic", weight_g=100, retention={})
        db.add(ingredient)
        db.add(ServingSize(food_id="synthetic-cooked", unit="piece", grams=50, source="synthetic test only"))
        db.commit()
        ingredient_id = ingredient.id
    payload = {"preparation": "homemade", "items": [{"food_id": "synthetic-cooked", "unit": "piece", "quantity": 1}]}
    unknown = client.post("/api/v1/nutrition/calculate", json=payload, headers=user)
    assert unknown.status_code == 200, unknown.text
    assert unknown.json()["totals"]["energy_kcal"] is None
    with Session(engine) as db:
        record = db.get(RecipeIngredient, ingredient_id)
        record.retention = {"energy_kcal": 0.8}
        db.commit()
    complete = client.post("/api/v1/nutrition/calculate", json=payload, headers=user)
    assert complete.json()["totals"]["energy_kcal"] == 40.0


def test_ready_requires_versioned_migration():
    # Test fixture intentionally uses metadata.create_all without an Alembic revision.
    assert client.get("/ready").status_code == 503


def test_auth_scope_nutrition_snapshot_and_edits():
    seed()
    a = auth("alpha@example.test")
    b = auth("bravo@example.test")
    assert client.get("/api/v1/meals").status_code == 401
    assert "test-food" in {food["id"] for food in client.get("/api/v1/foods/search?q=Synthetic", headers=a).json()}
    request = {"preparation": "homemade", "items": [{"food_id": "test-food", "unit": "piece", "quantity": 2}]}
    response = client.post("/api/v1/nutrition/calculate", json=request, headers=a)
    assert response.status_code == 200, response.text
    assert response.json()["totals"]["energy_kcal"] == 100
    assert response.json()["totals"]["protein_g"] is None
    narrative = client.post("/api/v1/nutrition/explain", json=request, headers=a)
    assert narrative.status_code == 200
    assert "protein" in narrative.json()["missing_nutrients"]
    created = client.post("/api/v1/meals", json=request, headers=a)
    assert created.status_code == 201, created.text
    meal_id = created.json()["id"]
    assert client.get(f"/api/v1/meals/{meal_id}", headers=b).status_code == 404
    assert client.delete(f"/api/v1/meals/{meal_id}", headers=b).status_code == 404
    request["items"][0]["quantity"] = 3
    edited = client.patch(f"/api/v1/meals/{meal_id}", json=request, headers=a)
    assert edited.status_code == 200, edited.text
    assert edited.json()["totals"]["energy_kcal"] == 150
    assert edited.json()["revision"] == 2
    own_explanation = client.get(f"/api/v1/meals/{meal_id}/explanation", headers=a)
    assert own_explanation.status_code == 200
    assert next(x for x in own_explanation.json()["highlights"] if x["nutrient"] == "energy_kcal")["total"] == 150
    assert client.get(f"/api/v1/meals/{meal_id}/explanation", headers=b).status_code == 404
    with Session(engine) as db:
        snaps = db.scalars(select(NutritionSnapshot).where(NutritionSnapshot.meal_id == meal_id).order_by(NutritionSnapshot.revision)).all()
        assert [s.totals["energy_kcal"] for s in snaps] == [100, 150]
    assert client.get("/api/v1/analytics/daily", headers=a).json()["totals"]["energy_kcal"] == 150
    assert client.get("/api/v1/analytics/daily", headers=b).json()["totals"]["energy_kcal"] is None
    assert client.delete(f"/api/v1/meals/{meal_id}", headers=a).status_code == 204
    assert client.get(f"/api/v1/meals/{meal_id}", headers=a).status_code == 404
    with Session(engine) as db:
        assert db.scalars(select(NutritionSnapshot).where(NutritionSnapshot.meal_id == meal_id)).all() == []
    assert client.get("/api/v1/analytics/daily", headers=a).json()["totals"]["energy_kcal"] is None

def test_missing_recipe_and_model_fail_explicitly():
    a = auth("charlie@example.test")
    seed()
    request = {"preparation": "restaurant", "items": [{"food_id": "test-food", "unit": "piece", "quantity": 1}]}
    assert client.post("/api/v1/meals", json=request, headers=a).status_code == 422
    result = client.post("/api/v1/recognition/analyze", files={"image": ("image.png", b"not an image", "image/png")}, headers=a)
    assert result.status_code == 422
    assert client.get("/api/v1/models/status", headers=a).json()["recognition_available"] is False

def test_daily_totals_exclude_previous_meals():
    from datetime import datetime, timedelta, timezone
    seed()
    user = auth("period@example.test")
    past = (datetime.now(timezone.utc) - timedelta(days=40)).isoformat()
    old = {"preparation": "homemade", "eaten_at": past, "items": [{"food_id": "test-food", "unit": "piece", "quantity": 2}]}
    new = {"preparation": "homemade", "items": [{"food_id": "test-food", "unit": "piece", "quantity": 1}]}
    assert client.post("/api/v1/meals", json=old, headers=user).status_code == 201
    assert client.post("/api/v1/meals", json=new, headers=user).status_code == 201
    result = client.get("/api/v1/analytics/daily", headers=user).json()
    assert len(result["periods"]) == 2
    assert result["totals"]["energy_kcal"] == 50
    weekly = client.get("/api/v1/analytics/weekly", headers=user).json()
    monthly = client.get("/api/v1/analytics/monthly", headers=user).json()
    assert len(weekly["periods"]) == len(monthly["periods"]) == 2
    assert weekly["totals"]["energy_kcal"] == monthly["totals"]["energy_kcal"] == 50
    assert weekly["periods"][-1]["date"] != result["periods"][-1]["date"]
    suggestions = client.get("/api/v1/analytics/suggestions", headers=user)
    assert suggestions.status_code == 200
    assert suggestions.json()["status"] == "insufficient_history"


def test_correction_ownership_and_feedback_size():
    seed()
    owner = auth("feedback-owner@example.test")
    stranger = auth("feedback-other@example.test")
    with Session(engine) as db:
        user = db.scalar(select(User).where(User.email == "feedback-owner@example.test"))
        prediction = FoodPrediction(user_id=user.id, food_id="test-food", model_version="synthetic-test-only", confidence=0.5, data={})
        db.add(prediction)
        db.commit()
        prediction_id = prediction.id
    payload = {"prediction_id": prediction_id, "corrected_food_id": "test-food", "detail": {"note": "synthetic test correction"}}
    assert client.post("/api/v1/recognition/correct", json=payload, headers=stranger).status_code == 404
    own = client.post("/api/v1/recognition/correct", json=payload, headers=owner)
    assert own.status_code == 200, own.text
    assert own.json()["review_status"] == "pending"
    assert client.post("/api/v1/feedback", json={"detail": {"note": "x" * 5000}}, headers=owner).status_code == 422
    assert client.post("/api/v1/feedback", json={}, headers=owner).status_code == 422


def test_profile_partial_update_preserves_existing_consents():
    user = auth("profile@example.test")
    initial = client.put("/api/v1/profile", json={"display_name": "Test", "retain_images": True, "training_consent": False}, headers=user)
    assert initial.status_code == 200, initial.text
    updated = client.put("/api/v1/profile", json={"display_name": "Renamed"}, headers=user)
    assert updated.status_code == 200, updated.text
    assert updated.json()["display_name"] == "Renamed"
    assert updated.json()["retain_images"] is True
    assert updated.json()["training_consent"] is False


def test_auth_throttle_rejects_repeated_guesses_and_untrusted_forwarded_ip():
    user = auth("throttle@example.test")
    for attempt in range(6):
        result = client.post("/api/v1/auth/login", json={"email": "throttle@example.test", "password": "incorrect-password-123"}, headers={"X-Real-IP": f"198.51.100.{attempt + 1}"})
        assert result.status_code == 401, result.text
    blocked = client.post("/api/v1/auth/login", json={"email": "throttle@example.test", "password": "long-enough-password"}, headers={"X-Real-IP": "203.0.113.1"})
    assert blocked.status_code == 429
    assert blocked.headers["Retry-After"] == "900"
    assert client.get("/api/v1/meals", headers=user).status_code == 200


def test_refresh_rotation_and_logout():
    a = auth("delta@example.test")
    tokens = client.post("/api/v1/auth/login", json={"email":"delta@example.test", "password":"long-enough-password"}).json()
    rotated = client.post("/api/v1/auth/refresh", json={"refresh_token":tokens["refresh_token"]})
    assert rotated.status_code == 200
    assert client.post("/api/v1/auth/refresh", json={"refresh_token":tokens["refresh_token"]}).status_code == 401
    assert client.post("/api/v1/auth/logout", json={"refresh_token":rotated.json()["refresh_token"]}, headers=a).status_code == 200
    assert client.post("/api/v1/auth/refresh", json={"refresh_token":rotated.json()["refresh_token"]}).status_code == 401
