"""Tests for model promotion and rollback lifecycle."""
from __future__ import annotations

import json
from pathlib import Path

from ml.retraining.lifecycle import promote_or_rollback_candidate, rollback_production_model


def test_promotion_rejection_and_rollback(tmp_path: Path):
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"production_version": "v1.0.0", "candidates": []}), encoding="utf-8")

    # Weak candidate is rejected
    rej = promote_or_rollback_candidate(
        reg,
        candidate_version="v1.1.0-weak",
        candidate_metrics={"macro_f1": 0.55},
        baseline_metrics={"macro_f1": 0.60},
    )
    assert rej["decision"] == "rejected"
    assert json.loads(reg.read_text(encoding="utf-8"))["production_version"] == "v1.0.0"

    # Stronger candidate is promoted
    pro = promote_or_rollback_candidate(
        reg,
        candidate_version="v1.2.0",
        candidate_metrics={"macro_f1": 0.72},
        baseline_metrics={"macro_f1": 0.60},
    )
    assert pro["decision"] == "promoted"
    assert json.loads(reg.read_text(encoding="utf-8"))["production_version"] == "v1.2.0"

    # Rollback restores v1.0.0
    rb = rollback_production_model(reg, reason="Regression on South Indian test")
    assert rb["to_version"] == "v1.0.0"
    assert json.loads(reg.read_text(encoding="utf-8"))["production_version"] == "v1.0.0"
