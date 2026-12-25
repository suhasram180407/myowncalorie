"""Reproducible native PyTorch LoRA fine-tuning runner for Qwen3-VL-2B-Instruct.

Trains LoRA adapters on language-model attention projections (q_proj, v_proj)
with frozen vision/base weights and gradient checkpointing for 6 GiB RTX 3050.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import json
import math
from pathlib import Path
import sys
import time

from PIL import Image, ImageOps
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.vlm.native_lora import inject_lora, save_lora_adapter


def load_finetune_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def check_training_prerequisites(cfg: dict) -> dict:
    missing = [pkg for pkg in ("transformers", "torch") if importlib.util.find_spec(pkg) is None]
    train_path = ROOT / cfg["dataset"]["train_jsonl"]
    val_path = ROOT / cfg["dataset"]["val_jsonl"]
    train_n = len([l for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]) if train_path.exists() else 0
    val_n = len([l for l in val_path.read_text(encoding="utf-8").splitlines() if l.strip()]) if val_path.exists() else 0
    return {
        "missing_packages": missing,
        "train_examples": train_n,
        "val_examples": val_n,
        "cuda_available": torch.cuda.is_available(),
        "ready": len(missing) == 0 and train_n > 0 and val_n > 0,
    }


def _load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def _prepare_sample(processor, row: dict) -> dict[str, torch.Tensor]:
    img_path = ROOT / row["image_path"]
    with Image.open(img_path) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")
    if max(img.size) > 1024:
        img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)

    user_msg = row["messages"][0]
    asst_msg = row["messages"][1]
    user_text = user_msg["content"][1]["text"]
    asst_text = asst_msg["content"][0]["text"]

    prompt_msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": user_text}]}]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": [{"type": "text", "text": asst_text}]}]

    prompt_inputs = processor.apply_chat_template(
        prompt_msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    )
    full_inputs = processor.apply_chat_template(
        full_msgs, tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt"
    )
    prompt_len = prompt_inputs["input_ids"].shape[1]
    labels = full_inputs["input_ids"].clone()
    labels[:, :prompt_len] = -100
    full_inputs["labels"] = labels
    return full_inputs


def run_training(cfg: dict, *, epochs: int | None = None, max_train: int | None = None, max_val: int | None = None) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Qwen3-VL-2B LoRA training")

    torch.manual_seed(int(cfg["training"].get("seed", 20261217)))
    model_dir = ROOT / cfg["model"]["local_dir"] / "prepared"
    if not model_dir.exists():
        model_dir = ROOT / cfg["model"]["local_dir"]

    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    max_px = int(cfg["dataset"].get("max_image_pixels", 128 * 28 * 28))
    processor.image_processor.size = {"shortest_edge": 32 * 28 * 28, "longest_edge": min(max_px, 160 * 28 * 28)}

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(model_dir),
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.float16,
        device_map="cuda",
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    lora_cfg = cfg["lora"]
    lora_info = inject_lora(
        model,
        target_names=tuple(lora_cfg.get("target_modules", ["q_proj", "v_proj"])),
        last_n_layers=int(lora_cfg.get("last_n_layers", 8)),
        r=int(lora_cfg.get("r", 8)),
        lora_alpha=int(lora_cfg.get("lora_alpha", 16)),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
    )
    if cfg["training"].get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    train_rows = _load_jsonl(ROOT / cfg["dataset"]["train_jsonl"], limit=max_train)
    val_rows = _load_jsonl(ROOT / cfg["dataset"]["val_jsonl"], limit=max_val)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    lr = float(cfg["training"].get("learning_rate", 1e-4))
    grad_accum = int(cfg["training"].get("gradient_accumulation_steps", 8))
    n_epochs = epochs or int(cfg["training"].get("epochs", 2))
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    total_steps = max(1, (len(train_rows) * n_epochs) // max(1, grad_accum))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.1)

    out_dir = ROOT / cfg["training"]["output_dir"]
    best_val_loss = float("inf")
    history: list[dict] = []
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()

    for epoch in range(1, n_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss_sum = 0.0
        train_steps = 0
        for step_idx, row in enumerate(train_rows, 1):
            batch = {k: v.to("cuda") for k, v in _prepare_sample(processor, row).items()}
            outputs = model(**batch)
            loss = outputs.loss / grad_accum
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch} step {step_idx}")
            loss.backward()
            train_loss_sum += float(outputs.loss.detach().cpu())
            train_steps += 1
            if step_idx % grad_accum == 0 or step_idx == len(train_rows):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        model.eval()
        val_loss_sum = 0.0
        with torch.inference_mode():
            for row in val_rows:
                batch = {k: v.to("cuda") for k, v in _prepare_sample(processor, row).items()}
                val_loss_sum += float(model(**batch).loss.detach().cpu())

        avg_train = round(train_loss_sum / max(1, train_steps), 4)
        avg_val = round(val_loss_sum / max(1, len(val_rows)), 4)
        peak_vram = round(torch.cuda.max_memory_allocated() / 2**20, 2)
        ep_rec = {
            "epoch": epoch,
            "train_loss": avg_train,
            "val_loss": avg_val,
            "peak_vram_mib": peak_vram,
            "elapsed_s": round(time.perf_counter() - started, 2),
        }
        history.append(ep_rec)
        print("EPOCH", json.dumps(ep_rec), flush=True)

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            save_lora_adapter(
                model,
                out_dir,
                {
                    "base_model_id": cfg["model"]["base_model_id"],
                    "pinned_revision": cfg["model"]["pinned_revision"],
                    "target_names": lora_cfg.get("target_modules", ["q_proj", "v_proj"]),
                    "last_n_layers": int(lora_cfg.get("last_n_layers", 8)),
                    "r": int(lora_cfg.get("r", 8)),
                    "lora_alpha": int(lora_cfg.get("lora_alpha", 16)),
                    "lora_dropout": float(lora_cfg.get("lora_dropout", 0.05)),
                    "best_val_loss": best_val_loss,
                    "trained_utc": datetime.now(timezone.utc).isoformat(),
                },
            )

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "lora_info": {k: v for k, v in lora_info.items() if k != "replaced_modules"},
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "epochs": history,
        "best_val_loss": best_val_loss,
        "adapter_dir": str(out_dir),
    }
    (out_dir / "training_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen3-VL-2B with native PyTorch LoRA.")
    parser.add_argument("--config", default="configs/vlm_lora_rtx3050.yaml")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    args = parser.parse_args()

    cfg = load_finetune_config(ROOT / args.config)
    status = check_training_prerequisites(cfg)
    print(json.dumps(status, indent=2))
    if args.check_only:
        return 0
    if not status["ready"] or not status["cuda_available"]:
        print("Training prerequisites not met.", file=sys.stderr)
        return 2
    summary = run_training(cfg, epochs=args.epochs, max_train=args.max_train, max_val=args.max_val)
    print("TRAINING_COMPLETE", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
