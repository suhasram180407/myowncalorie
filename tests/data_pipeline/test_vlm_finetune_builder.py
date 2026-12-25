"""Tests for VLM instruction fine-tuning dataset builder."""
from __future__ import annotations

import json
from pathlib import Path

from data_pipeline.annotation.vlm_finetune_builder import build_assistant_json, build_finetune_datasets


def test_build_assistant_json_strips_hidden_additions():
    raw = build_assistant_json([
        {"name": "carrot poriyal", "visible_ingredients": ["carrot", "oil", "salt", "mustard seeds"]}
    ])
    parsed = json.loads(raw)
    assert parsed["foods"][0]["visible_ingredients"] == ["carrot", "mustard seeds"]


def test_build_finetune_datasets_on_repo():
    summary = build_finetune_datasets(Path("D:/myowncalorie"))
    assert summary["total_examples"] >= 10
    assert summary["train_count"] >= 1
    assert Path(summary["train_path"]).exists()
    assert Path(summary["val_path"]).exists()
