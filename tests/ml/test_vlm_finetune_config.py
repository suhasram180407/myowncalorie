"""Tests for Qwen3-VL-2B LoRA config and prerequisite checker."""
from __future__ import annotations

from pathlib import Path

from ml.vlm.finetune_qwen_lora import check_training_prerequisites, load_finetune_config


def test_lora_config_and_dataset_prerequisites():
    cfg = load_finetune_config(Path("D:/myowncalorie/configs/vlm_lora_rtx3050.yaml"))
    assert cfg["model"]["base_model_id"] == "Qwen/Qwen3-VL-2B-Instruct"
    assert cfg["lora"]["use_4bit_qlora"] is True
    status = check_training_prerequisites(cfg)
    assert status["train_examples"] >= 1
    assert status["val_examples"] >= 1
