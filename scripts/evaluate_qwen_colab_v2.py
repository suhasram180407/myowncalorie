"""Evaluate completed Colab Qwen3-VL-2B QLoRA adapter locally vs pretrained base on independent_eval."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time
import zipfile

import torch
from PIL import Image, ImageOps

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

EXPECTED_SHA256 = "c5290fce3adbdaba76df9e42a86afc22fb8951d4927828b2b98de392318ca864"
ZIP_PATH = ROOT / "models/candidates/qwen3_vl_2b_lora_colab_v2.zip"
ADAPTER_DIR = ROOT / "models/candidates/qwen3_vl_2b_lora_colab_v2"
BASE_MODEL_DIR = ROOT / "models/pretrained/qwen3_vl_2b/prepared"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_extracted() -> dict:
    if ZIP_PATH.exists():
        actual = sha256_file(ZIP_PATH)
        if actual != EXPECTED_SHA256:
            raise ValueError(f"Model 2 ZIP SHA-256 mismatch: {actual} != {EXPECTED_SHA256}")
        if not (ADAPTER_DIR / "adapter_config.json").exists():
            ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(ZIP_PATH) as zf:
                zf.extractall(ADAPTER_DIR)
        return {"zip_sha256_verified": True, "sha256": actual}
    if (ADAPTER_DIR / "adapter_config.json").exists():
        return {"zip_sha256_verified": False, "note": "Extracted dir present without zip"}
    raise FileNotFoundError(f"Place qwen3_vl_2b_lora_colab_v2.zip at {ZIP_PATH}")


def eval_model(model, processor, items: list[dict], label: str) -> dict:
    model.eval()
    ok_json = 0
    ok_food_flag = 0
    dish_hits = 0
    dish_tot = 0
    latencies = []
    details = []

    prompt = (
        "Identify the visible Indian or South Indian food in this photograph. "
        "Return JSON with keys: is_food (bool), foods (list of {name, status, visible_ingredients}), uncertainty_note. "
        "Do not invent calories, exact weights, oil, or salt quantities."
    )

    for it in items:
        p = ROOT / it["image_path"]
        if not p.exists():
            continue
        is_food_gt = it["kind"] == "food"
        gt_label = str(it.get("label") or "").lower().replace("_", " ")
        with Image.open(p) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
        im.thumbnail((768, 768), Image.Resampling.LANCZOS)

        pm = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}]
        inp = processor.apply_chat_template(pm, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            gen = model.generate(**inp, max_new_tokens=160, do_sample=False)
        dt = time.perf_counter() - t0
        latencies.append(dt)
        txt = processor.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

        valid = False
        pred_is_food = None
        pred_names = ""
        try:
            js = json.loads(txt[txt.find("{"):txt.rfind("}") + 1])
            valid = True
            ok_json += 1
            pred_is_food = bool(js.get("is_food"))
            if pred_is_food == is_food_gt:
                ok_food_flag += 1
            pred_names = " ".join(str(x.get("name", "")).lower() for x in (js.get("foods") or []))
            if is_food_gt and gt_label:
                dish_tot += 1
                if gt_label in pred_names or any(tok in pred_names for tok in gt_label.split() if len(tok) >= 4):
                    dish_hits += 1
        except Exception:
            if is_food_gt and gt_label:
                dish_tot += 1

        details.append({
            "id": it["id"],
            "kind": it["kind"],
            "gt_label": gt_label,
            "valid_json": valid,
            "pred_is_food": pred_is_food,
            "pred_names": pred_names[:120],
            "sec": round(dt, 3),
        })

    n = max(1, len(details))
    return {
        "mode": label,
        "n": len(details),
        "schema_valid_rate": round(ok_json / n, 4),
        "food_flag_acc": round(ok_food_flag / n, 4),
        "dish_hit_rate": round(dish_hits / max(1, dish_tot), 4),
        "dish_total": dish_tot,
        "median_sec": round(sorted(latencies)[len(latencies) // 2], 3) if latencies else None,
        "samples": details,
    }


def main() -> int:
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    extract_info = ensure_extracted()
    indep = json.loads((ROOT / "datasets/processed/independent_eval/manifest.json").read_text(encoding="utf-8"))
    # Balanced independent eval subset: ALL 14+ food items + 16 diverse non-food negatives
    foods = [s for s in indep["samples"] if s["kind"] == "food"]
    negs = [s for s in indep["samples"] if s["kind"] == "non_food"]
    commons_negs = [s for s in negs if s.get("source") == "commons_negatives"]
    other_negs = [s for s in negs if s.get("source") != "commons_negatives"][:12]
    eval_items = foods + commons_negs + other_negs
    print(f"Evaluating on {len(eval_items)} untouched independent_eval items (foods={len(foods)}, negs={len(commons_negs)+len(other_negs)})...", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    base_src = str(BASE_MODEL_DIR) if BASE_MODEL_DIR.exists() else "Qwen/Qwen3-VL-2B-Instruct"

    processor = AutoProcessor.from_pretrained(str(ADAPTER_DIR) if (ADAPTER_DIR / "preprocessor_config.json").exists() else base_src, trust_remote_code=False)
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(base_src, torch_dtype=dtype, device_map="auto" if device == "cuda" else None, trust_remote_code=False)
    peft_model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))

    ft_res = eval_model(peft_model, processor, eval_items, "finetuned_colab_lora_v2")
    with peft_model.disable_adapter():
        pt_res = eval_model(peft_model, processor, eval_items, "pretrained_base")

    report = {
        "extraction": extract_info,
        "device": device,
        "base_source": base_src,
        "pretrained": {k: v for k, v in pt_res.items() if k != "samples"},
        "finetuned": {k: v for k, v in ft_res.items() if k != "samples"},
        "pretrained_samples": pt_res["samples"],
        "finetuned_samples": ft_res["samples"],
    }
    out_p = ROOT / "reports/02_qwen_local_independent_eval.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"pretrained": report["pretrained"], "finetuned": report["finetuned"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
