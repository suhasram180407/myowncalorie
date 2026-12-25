"""Evaluate fine-tuned Qwen3-VL-2B + native LoRA adapter on the 24-image benchmark."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from PIL import Image, ImageOps

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml.vlm.native_lora import load_lora_adapter
from ml.vlm.qwen_runner import QwenVLMResearch
from scripts.benchmark_vlm_representative import (
    DIRECT_SHORT_PROMPT,
    REGIONAL_SOUTH_INDIAN_PROMPT,
    TWO_PASS_CAPTION_PROMPT,
    load_eval_items,
    score_prediction,
    summarize_strategy,
)


def main() -> int:
    adapter_dir = ROOT / "models/candidates/qwen3_vl_2b_lora"
    if not (adapter_dir / "adapter_config.json").exists():
        print("LoRA adapter not found at", adapter_dir)
        return 1

    items = load_eval_items()
    runner = QwenVLMResearch(device="cuda")
    lora_cfg = load_lora_adapter(runner.model, adapter_dir)
    runner.model.eval()
    print("Loaded LoRA adapter:", lora_cfg["weights_sha256"][:16], flush=True)

    strategies = {
        "lora_direct_short_json": [],
        "lora_two_pass_caption_json": [],
        "lora_regional_south_indian_json": [],
    }

    for idx, item in enumerate(items, 1):
        img_path = ROOT / item["image_path"]
        with Image.open(img_path) as raw_im:
            pil_img = ImageOps.exif_transpose(raw_im).convert("RGB")
        if max(pil_img.size) > 1024:
            pil_img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        print(f"[{idx}/{len(items)}] {item['id']} ({item['target_category']})", flush=True)

        r1 = runner.generate(pil_img, DIRECT_SHORT_PROMPT, max_new_tokens=128)
        strategies["lora_direct_short_json"].append({
            **item,
            "raw_text": r1["raw_text"],
            "structured_output": r1.get("structured_output"),
            "latency_seconds": r1["latency_seconds"],
            "peak_vram_mib": r1.get("peak_gpu_allocated_mib"),
            "score": score_prediction(item, r1.get("structured_output")),
        })

        cap = runner.generate(pil_img, TWO_PASS_CAPTION_PROMPT, max_new_tokens=72)
        st = runner.structure_caption(cap["raw_text"], max_new_tokens=112) if cap["raw_text"].strip() else {
            "structured_valid": False, "structured_output": None, "latency_seconds": 0.0, "raw_text": ""
        }
        strategies["lora_two_pass_caption_json"].append({
            **item,
            "caption_raw": cap["raw_text"],
            "raw_text": st["raw_text"],
            "structured_output": st.get("structured_output"),
            "latency_seconds": round(cap["latency_seconds"] + st["latency_seconds"], 3),
            "peak_vram_mib": cap.get("peak_gpu_allocated_mib"),
            "score": score_prediction(item, st.get("structured_output")),
        })

        r3 = runner.generate(pil_img, REGIONAL_SOUTH_INDIAN_PROMPT, max_new_tokens=160)
        strategies["lora_regional_south_indian_json"].append({
            **item,
            "raw_text": r3["raw_text"],
            "structured_output": r3.get("structured_output"),
            "latency_seconds": r3["latency_seconds"],
            "peak_vram_mib": r3.get("peak_gpu_allocated_mib"),
            "score": score_prediction(item, r3.get("structured_output")),
        })

    summary = {k: summarize_strategy(v) for k, v in strategies.items()}
    out = ROOT / "reports/vlm_lora_comparison.json"
    out.write_text(
        json.dumps(
            {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "adapter_sha256": lora_cfg["weights_sha256"],
                "summary": summary,
                "results": strategies,
            },
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )
    print("LORA_SUMMARY:", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
