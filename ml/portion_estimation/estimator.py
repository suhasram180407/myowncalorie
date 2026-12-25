"""Portion and weight estimation from piece counts, plate geometry, and serving priors.

Never claims monocular relative depth is physical metric depth. Communicates
explicit uncertainty ranges whenever physical scale is unavailable.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any


# Documented standard serving / piece weights (grams) and uncertainty (±fraction).
STANDARD_PIECE_WEIGHTS_G: dict[str, tuple[float, float]] = {
    "idli": (55.0, 0.20),
    "rava_idli": (65.0, 0.20),
    "medu_vada": (45.0, 0.25),
    "masala_vada": (40.0, 0.25),
    "bonda": (45.0, 0.25),
    "poori": (35.0, 0.25),
    "chapati": (40.0, 0.20),
    "parotta": (70.0, 0.25),
    "plain_dosa": (95.0, 0.25),
    "masala_dosa": (165.0, 0.25),
    "rava_dosa": (105.0, 0.25),
    "uttapam": (130.0, 0.25),
    "onion_uttapam": (145.0, 0.25),
    "samosa": (65.0, 0.25),
    "boiled_egg": (50.0, 0.12),  # USDA FDC 173424: 1 large egg = 50 g
    "egg": (50.0, 0.12),
    "appalam": (12.0, 0.30),
}

# Continuous food standard serving (grams) and approximate areal density (g / cm^2)
# at typical plated depth (~1.2–2.0 cm) when plate diameter is known.
CONTINUOUS_FOOD_PRIORS: dict[str, tuple[float, float, float]] = {
    # food_name: (default_serving_g, typical_g_per_cm2, uncertainty_fraction)
    "plain_white_rice": (158.0, 0.72, 0.35),  # USDA FDC 169757: 1 cup = 158 g
    "rice": (158.0, 0.72, 0.35),
    "sambar": (150.0, 0.85, 0.35),
    "rasam": (150.0, 0.85, 0.35),
    "vegetable_kootu": (130.0, 0.80, 0.35),
    "vegetable_kurma": (140.0, 0.80, 0.35),
    "carrot_poriyal": (85.0, 0.55, 0.35),
    "beans_poriyal": (85.0, 0.55, 0.35),
    "cabbage_poriyal": (80.0, 0.50, 0.35),
    "beetroot_poriyal": (85.0, 0.58, 0.35),
    "potato_poriyal": (95.0, 0.65, 0.35),
    "mixed_vegetable_poriyal": (85.0, 0.55, 0.35),
    "coconut_chutney": (45.0, 0.75, 0.40),
    "tomato_chutney": (45.0, 0.75, 0.40),
    "ven_pongal": (180.0, 0.80, 0.35),
    "rava_upma": (160.0, 0.70, 0.35),
    "curd_rice": (180.0, 0.85, 0.35),
}


@dataclass(frozen=True)
class PortionEstimate:
    food_name: str
    estimated_grams: float
    uncertainty_low_g: float
    uncertainty_high_g: float
    suggested_unit: str
    suggested_quantity: float
    estimation_method: str
    scale_calibrated: bool
    note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_portion(
    food_name: str,
    *,
    piece_count: int | None = None,
    plate_area_fraction: float | None = None,
    plate_diameter_cm: float | None = None,
) -> PortionEstimate:
    """Estimate food mass in grams with explicit uncertainty bounds."""
    key = food_name.strip().lower().replace(" ", "_")

    # 1. Countable foods with explicit piece count
    if key in STANDARD_PIECE_WEIGHTS_G:
        unit_g, unc = STANDARD_PIECE_WEIGHTS_G[key]
        count = max(1, piece_count) if piece_count is not None and piece_count > 0 else 1
        est = round(count * unit_g, 1)
        method = "piece_count_standard" if piece_count else "standard_single_piece_prior"
        note = (
            f"Estimated from {count} piece(s) × {unit_g:g} g standard piece weight."
            if piece_count
            else f"Piece count not confirmed; defaulted to 1 piece ({unit_g:g} g). Please verify count."
        )
        return PortionEstimate(
            food_name=key,
            estimated_grams=est,
            uncertainty_low_g=round(est * (1.0 - unc), 1),
            uncertainty_high_g=round(est * (1.0 + unc), 1),
            suggested_unit="piece",
            suggested_quantity=float(count),
            estimation_method=method,
            scale_calibrated=False,
            note=note,
        )

    # 2. Continuous foods with plate geometry + segmentation area
    default_g, areal_g_cm2, unc = CONTINUOUS_FOOD_PRIORS.get(key, (120.0, 0.70, 0.45))
    if plate_area_fraction is not None and plate_area_fraction > 0 and plate_diameter_cm is not None and plate_diameter_cm > 5:
        plate_area_cm2 = math.pi * ((plate_diameter_cm / 2.0) ** 2)
        food_area_cm2 = plate_area_cm2 * min(1.0, plate_area_fraction)
        est = round(max(15.0, min(800.0, food_area_cm2 * areal_g_cm2)), 1)
        return PortionEstimate(
            food_name=key,
            estimated_grams=est,
            uncertainty_low_g=round(est * (1.0 - unc), 1),
            uncertainty_high_g=round(est * (1.0 + unc), 1),
            suggested_unit="grams",
            suggested_quantity=est,
            estimation_method="segmentation_plate_geometry",
            scale_calibrated=True,
            note=(
                f"Estimated from segmented plate area ({plate_area_fraction:.1%}) on "
                f"{plate_diameter_cm:g} cm plate; depth/density remains approximate."
            ),
        )

    # 3. Continuous foods with uncalibrated area fraction (relative to standard serving)
    if plate_area_fraction is not None and plate_area_fraction > 0:
        # Typical single-dish plate occupancy ~0.22 of plate area
        ratio = max(0.35, min(2.5, plate_area_fraction / 0.22))
        est = round(default_g * ratio, 1)
        return PortionEstimate(
            food_name=key,
            estimated_grams=est,
            uncertainty_low_g=round(est * (1.0 - unc), 1),
            uncertainty_high_g=round(est * (1.0 + unc), 1),
            suggested_unit="grams",
            suggested_quantity=est,
            estimation_method="uncalibrated_area_scaling",
            scale_calibrated=False,
            note="No physical plate diameter or reference object; scaled from relative image area with wide uncertainty.",
        )

    # 4. Fallback standard serving prior
    return PortionEstimate(
        food_name=key,
        estimated_grams=default_g,
        uncertainty_low_g=round(default_g * (1.0 - unc), 1),
        uncertainty_high_g=round(default_g * (1.0 + unc), 1),
        suggested_unit="grams",
        suggested_quantity=default_g,
        estimation_method="standard_serving_prior",
        scale_calibrated=False,
        note="Standard serving prior used; adjust quantity in pieces, cups, bowls, or grams.",
    )


def evaluate_portion_predictions(preds_g: list[float], actuals_g: list[float]) -> dict[str, float]:
    """Compute MAE, RMSE, and mean relative error on measured weights."""
    if not preds_g or len(preds_g) != len(actuals_g):
        raise ValueError("Predictions and actuals must be non-empty lists of equal length")
    errors = [abs(p - a) for p, a in zip(preds_g, actuals_g)]
    sq_errors = [(p - a) ** 2 for p, a in zip(preds_g, actuals_g)]
    rel_errors = [abs(p - a) / a for p, a in zip(preds_g, actuals_g) if a > 0]
    return {
        "count": len(preds_g),
        "mae_g": round(sum(errors) / len(errors), 2),
        "rmse_g": round(math.sqrt(sum(sq_errors) / len(sq_errors)), 2),
        "mean_relative_error": round(sum(rel_errors) / len(rel_errors), 4) if rel_errors else 0.0,
    }
