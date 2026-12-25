"""Deterministic, allergy-safe personalized food recommendations."""
from __future__ import annotations

from typing import Any


def generate_food_recommendations(
    *,
    daily_averages: dict[str, float | None],
    goals: dict[str, float | None],
    logged_days: int,
    catalog_items: list[dict[str, Any]],
    allergies: list[str] | None = None,
    excluded_foods: list[str] | None = None,
    max_suggestions: int = 3,
) -> dict[str, Any]:
    """Recommend verified catalog foods when >=3 days are logged, filtering allergens."""
    if logged_days < 3:
        return {
            "status": "insufficient_history",
            "logged_days": logged_days,
            "recommendations": [],
            "note": "Log at least 3 separate days before personalized food suggestions are generated.",
        }

    blocked_terms = {a.strip().lower() for a in (allergies or []) + (excluded_foods or []) if a and a.strip()}

    def _is_safe(item: dict[str, Any]) -> bool:
        text = " ".join([
            str(item.get("name", "")),
            str(item.get("category", "")),
            " ".join(str(x) for x in item.get("ingredients", [])),
        ]).lower()
        return not any(term in text for term in blocked_terms)

    safe_catalog = [c for c in catalog_items if _is_safe(c)]

    # Identify nutrients where complete logged average is below user's goal
    gaps: list[tuple[str, float, float]] = []
    for nutrient in ("protein_g", "fiber_g", "calcium_mg", "iron_mg"):
        avg = daily_averages.get(nutrient)
        goal = goals.get(nutrient)
        if avg is not None and goal is not None and goal > 0 and avg < goal * 0.9:
            gaps.append((nutrient, avg, goal))

    if not gaps:
        return {
            "status": "informational_only",
            "logged_days": logged_days,
            "recommendations": [],
            "note": "Logged nutrients are near your targets or lack complete goal/intake data.",
        }

    recs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for nutrient, avg, goal in gaps:
        ranked = sorted(
            [c for c in safe_catalog if (c.get("nutrients") or {}).get(nutrient) is not None and c["id"] not in seen_ids],
            key=lambda c: float(c["nutrients"][nutrient]),
            reverse=True,
        )
        if not ranked:
            continue
        top = ranked[0]
        seen_ids.add(top["id"])
        val = float(top["nutrients"][nutrient])
        recs.append({
            "food_id": top["id"],
            "food_name": top["name"],
            "target_nutrient": nutrient,
            "estimated_contribution": round(val, 2),
            "serving": top.get("default_serving", "1 serving"),
            "reason": (
                f"Your {logged_days}-day average {nutrient.replace('_', ' ')} is {avg:.1f} vs. your {goal:g} goal; "
                f"{top['name']} contributes ~{val:g} per {top.get('default_serving', 'serving')}."
            ),
        })
        if len(recs) >= max_suggestions:
            break

    return {
        "status": "informational_only",
        "logged_days": logged_days,
        "recommendations": recs,
        "note": "Informational suggestions filtered by your declared allergies and exclusions; not medical advice.",
    }
