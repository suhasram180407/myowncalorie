"""Dependency-free PyTorch LoRA adapters for Qwen3-VL-2B fine-tuning and inference."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping a frozen nn.Linear layer."""

    def __init__(
        self,
        base: nn.Linear,
        *,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError("LoRA rank r must be positive")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False

        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / float(r)
        self.dropout = nn.Dropout(lora_dropout) if lora_dropout > 0 else nn.Identity()

        device = base.weight.device
        # Keep adapter parameters in float32 for numerical stability with AdamW + AMP/FP16 base weights
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        x_f = self.dropout(x.float())
        delta = F.linear(F.linear(x_f, self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)


def inject_lora(
    model: nn.Module,
    *,
    target_names: tuple[str, ...] = ("q_proj", "v_proj"),
    last_n_layers: int = 8,
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
) -> dict[str, Any]:
    """Freeze base model and inject LoRALinear into selected language-model layers."""
    for p in model.parameters():
        p.requires_grad = False

    lm = getattr(getattr(model, "model", model), "language_model", None)
    layers = getattr(lm, "layers", None) if lm is not None else None
    if layers is None:
        # Fallback: search all modules
        parent_modules = list(model.named_modules())
        prefix_filter = ""
    else:
        total_layers = len(layers)
        start_idx = max(0, total_layers - last_n_layers) if last_n_layers > 0 else 0
        allowed_prefixes = {f"layers.{i}" for i in range(start_idx, total_layers)}
        parent_modules = list(lm.named_modules())
        prefix_filter = allowed_prefixes

    replaced: list[str] = []
    for mod_name, mod in parent_modules:
        if prefix_filter and not any(mod_name == p or mod_name.startswith(p + ".") for p in prefix_filter):
            continue
        for child_name, child in list(mod.named_children()):
            if child_name in target_names and isinstance(child, nn.Linear):
                setattr(
                    mod,
                    child_name,
                    LoRALinear(child, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout),
                )
                replaced.append(f"{mod_name}.{child_name}")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {
        "replaced_count": len(replaced),
        "replaced_modules": replaced,
        "trainable_params": trainable,
        "total_params": total,
        "trainable_percent": round(100.0 * trainable / total, 4) if total else 0.0,
    }


def extract_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if k.endswith(".lora_A") or k.endswith(".lora_B")
    }


def save_lora_adapter(model: nn.Module, out_dir: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "adapter_weights.pt"
    state = extract_lora_state_dict(model)
    torch.save(state, weights_path)
    sha256 = hashlib.sha256(weights_path.read_bytes()).hexdigest()

    cfg = {
        **metadata,
        "weights_file": "adapter_weights.pt",
        "weights_sha256": sha256,
        "tensor_count": len(state),
    }
    cfg_path = out_dir / "adapter_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg


def load_lora_adapter(model: nn.Module, adapter_dir: Path) -> dict[str, Any]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    weights_path = adapter_dir / cfg["weights_file"]
    actual_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    if actual_sha != cfg["weights_sha256"]:
        raise ValueError("LoRA adapter weights checksum mismatch")
    inject_lora(
        model,
        target_names=tuple(cfg.get("target_names", ("q_proj", "v_proj"))),
        last_n_layers=int(cfg.get("last_n_layers", 8)),
        r=int(cfg.get("r", 8)),
        lora_alpha=int(cfg.get("lora_alpha", 16)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
    )
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise ValueError(f"Unexpected LoRA keys: {unexpected[:5]}")
    return cfg
