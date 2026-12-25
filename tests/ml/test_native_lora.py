"""Tests for dependency-free PyTorch LoRA injection, save, and checksum-verified load."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from ml.vlm.native_lora import LoRALinear, inject_lora, load_lora_adapter, save_lora_adapter


class _DummyBlock(nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.mlp = nn.Linear(dim, dim)


class _DummyLM(nn.Module):
    def __init__(self, n_layers: int = 4, dim: int = 16):
        super().__init__()
        self.layers = nn.ModuleList([_DummyBlock(dim) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer.q_proj(x) + layer.v_proj(x) + layer.mlp(x)
        return x


class _DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = _DummyLM()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.language_model(x)


def test_lora_inject_backward_save_and_reload(tmp_path: Path):
    model = _DummyModel()
    info = inject_lora(model, target_names=("q_proj", "v_proj"), last_n_layers=2, r=4, lora_alpha=8)
    assert info["replaced_count"] == 4
    assert 0 < info["trainable_params"] < info["total_params"]
    assert isinstance(model.language_model.layers[2].q_proj, LoRALinear)
    assert not isinstance(model.language_model.layers[0].q_proj, LoRALinear)

    x = torch.randn(2, 16)
    out = model(x)
    loss = out.pow(2).mean()
    loss.backward()

    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in grads)
    # lora_B starts at 0, so lora_A grad is initially 0 and lora_B grad is nonzero on step 1
    assert any(g.abs().sum().item() > 0 for g in grads)

    cfg = save_lora_adapter(
        model,
        tmp_path / "adapter",
        {"target_names": ["q_proj", "v_proj"], "last_n_layers": 2, "r": 4, "lora_alpha": 8, "lora_dropout": 0.05},
    )
    assert (tmp_path / "adapter/adapter_weights.pt").exists()
    assert cfg["tensor_count"] == 8

    fresh = _DummyModel()
    loaded = load_lora_adapter(fresh, tmp_path / "adapter")
    assert loaded["r"] == 4
