"""SegFormer-B0 FoodSeg103 semantic ingredient segmentation wrapper.

IMPORTANT: FoodSeg103 masks are semantic *ingredient* masks (104 classes: background + 103
ingredient categories), NOT individual dish instance masks. Never label these outputs as
single-dish instance segmentation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps


@dataclass(frozen=True)
class IngredientMaskRegion:
    class_id: int
    label: str
    pixel_fraction: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SegFormerResult:
    mask_type: str
    img_size: int
    foreground_fraction: float
    detected_ingredients: list[IngredientMaskRegion]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mask_type": self.mask_type,
            "img_size": self.img_size,
            "foreground_fraction": self.foreground_fraction,
            "detected_ingredients": [r.to_dict() for r in self.detected_ingredients],
        }


def _load_category_map(cat_file: Path) -> dict[int, str]:
    mapping: dict[int, str] = {0: "background"}
    if not cat_file.exists():
        return mapping
    for line in cat_file.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2 and parts[0].isdigit():
            mapping[int(parts[0])] = parts[1].strip()
    return mapping


class SegFormerIngredientSegmenter:
    """Lazy PyTorch/Transformers wrapper for trained SegFormer-B0 FoodSeg103 checkpoints."""

    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, model_dir: Path, img_size: int = 384, device: str = "cpu") -> None:
        import torch
        from transformers import SegformerForSemanticSegmentation

        self.model_dir = Path(model_dir)
        self.img_size = img_size
        self.device = torch.device(device)
        self.categories = _load_category_map(self.model_dir / "category_id.txt")
        self.model = SegformerForSemanticSegmentation.from_pretrained(str(self.model_dir)).to(self.device)
        self.model.eval()

    def predict(self, image: Image.Image, *, min_pixel_fraction: float = 0.01) -> SegFormerResult:
        import torch
        import torch.nn.functional as F

        im = ImageOps.exif_transpose(image).convert("RGB").resize(
            (self.img_size, self.img_size), Image.Resampling.BILINEAR
        )
        arr = (np.asarray(im, dtype=np.float32) / 255.0 - self.MEAN) / self.STD
        px = torch.from_numpy(arr.transpose(2, 0, 1)[None, ...]).to(self.device)
        with torch.inference_mode():
            logits = F.interpolate(
                self.model(pixel_values=px).logits,
                size=(self.img_size, self.img_size),
                mode="bilinear",
                align_corners=False,
            )
            pred = logits.argmax(1)[0].cpu().numpy()

        total = float(pred.size)
        fg_frac = float((pred != 0).sum() / max(1.0, total))
        items: list[IngredientMaskRegion] = []
        vals, counts = np.unique(pred, return_counts=True)
        for cid, cnt in sorted(zip(vals.tolist(), counts.tolist()), key=lambda x: -x[1]):
            if cid == 0:
                continue
            frac = cnt / max(1.0, total)
            if frac < min_pixel_fraction:
                continue
            items.append(
                IngredientMaskRegion(
                    class_id=int(cid),
                    label=self.categories.get(int(cid), f"ingredient_{cid}"),
                    pixel_fraction=round(float(frac), 4),
                )
            )
        return SegFormerResult(
            mask_type="semantic_ingredient_104class_NOT_dish_instances",
            img_size=self.img_size,
            foreground_fraction=round(fg_frac, 4),
            detected_ingredients=items,
        )
