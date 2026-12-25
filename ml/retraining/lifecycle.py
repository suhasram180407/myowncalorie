"""Controlled feedback collection, candidate comparison, promotion, and rollback."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


def promote_or_rollback_candidate(
    registry_path: Path,
    *,
    candidate_version: str,
    candidate_metrics: dict[str, float],
    baseline_metrics: dict[str, float],
    min_improvement: float = 0.01,
) -> dict[str, Any]:
    """Promote candidate only if it beats baseline on primary metric without regression."""
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    history = registry.setdefault("version_history", [])
    previous_prod = registry.get("production_version")

    cand_f1 = float(candidate_metrics.get("macro_f1", 0.0))
    base_f1 = float(baseline_metrics.get("macro_f1", 0.0))
    approved = cand_f1 >= base_f1 + min_improvement

    event = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_version": candidate_version,
        "previous_production_version": previous_prod,
        "candidate_metrics": candidate_metrics,
        "baseline_metrics": baseline_metrics,
        "decision": "promoted" if approved else "rejected",
    }
    history.append(event)
    if approved:
        registry["previous_production_version"] = previous_prod
        registry["production_version"] = candidate_version
    registry_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    return event


def rollback_production_model(registry_path: Path, *, reason: str) -> dict[str, Any]:
    """Roll back production_version to previous_production_version cleanly."""
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    current = registry.get("production_version")
    previous = registry.get("previous_production_version")
    if not previous:
        raise ValueError("No previous_production_version available for rollback")
    registry["production_version"] = previous
    registry["previous_production_version"] = current
    event = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "action": "rollback",
        "from_version": current,
        "to_version": previous,
        "reason": reason,
    }
    registry.setdefault("version_history", []).append(event)
    registry_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    return event
