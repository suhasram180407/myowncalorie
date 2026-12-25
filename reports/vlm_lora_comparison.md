# Qwen3-VL-2B Pretrained vs. Native PyTorch LoRA Comparison — 2026-12-17

**Base model:** `Qwen/Qwen3-VL-2B-Instruct` (`89644892e4d85e24eaac8bacfd4f463576704203`)  
**LoRA adapter:** `models/candidates/qwen3_vl_2b_lora/` (`weights_sha256: 94f38fbf3988ea2f...`, `r=8`, `lora_alpha=16`, 32 modules `q_proj/k_proj/v_proj/o_proj` on last 8 layers, 917,504 trainable params = 0.0431%)  
**Training:** 3 epochs on 108 train / 19 val multimodal examples (`train_loss`: 2.9383 → 1.4331; `val_loss`: 2.3457 → 1.3274; peak VRAM 4,501.75 MiB on RTX 3050 6 GiB)  
**Raw artifacts:** [vlm_representative_benchmark.json](file:///d:/myowncalorie/reports/vlm_representative_benchmark.json), [vlm_lora_comparison.json](file:///d:/myowncalorie/reports/vlm_lora_comparison.json)

| Variant & Strategy | Schema Valid | Food Category Recall | Missed Food Rate | Non-Food Rejection | Median Latency (GPU) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Pretrained `direct_short_json` | 5 / 24 (20.83%) | 3 / 23 (13.04%) | 18 / 23 (78.26%) | 0 / 1 (0.0%) | 7.796 s | 4,155.19 |
| **LoRA `direct_short_json`** | **12 / 24 (50.00%)** | **5 / 23 (21.74%)** | **12 / 23 (52.17%)** | **1 / 1 (100.0%)** | **6.303 s** | 4,158.69 |
| Pretrained `two_pass_caption_json` | 24 / 24 (100.0%) | 12 / 23 (52.17%) | 0 / 23 (0.0%) | 1 / 1 (100.0%) | **2.744 s** | 4,147.79 |
| **LoRA `two_pass_caption_json`** | **24 / 24 (100.0%)** | **13 / 23 (56.52%)** | **0 / 23 (0.0%)** | **1 / 1 (100.0%)** | 4.440 s | 4,151.29 |
| Pretrained `regional_south_indian_json` | 12 / 24 (50.00%) | 8 / 23 (34.78%) | 12 / 23 (52.17%) | 1 / 1 (100.0%) | 6.893 s | 4,203.61 |
| LoRA `regional_south_indian_json` | 10 / 24 (41.67%) | 7 / 23 (30.43%) | 14 / 23 (60.87%) | 1 / 1 (100.0%) | 12.489 s | 4,208.03 |

## Key Findings
- Native PyTorch LoRA improved `direct_short_json` schema validity from **20.83% → 50.00%**, category recall from **13.04% → 21.74%**, and empty-plate rejection from **0% → 100%**, while improving `two_pass_caption_json` recall from **52.17% → 56.52%**.
- Because the current fine-tuning pool (108 train examples) is still dominated by `idli`/`dosa`/`samosa` and has limited `medu_vada`/`sambar`/`rasam`/`poriyal` coverage (0–4 images each), the LoRA candidate remains **unpromoted (`research_candidate_only`)** until 300–1,000 original images per difficult class and 30–50 weighed real meals are collected and evaluated.
