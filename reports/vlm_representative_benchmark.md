# Representative Pretrained Qwen3-VL-2B Benchmark — 2026-12-17

**Model:** `Qwen/Qwen3-VL-2B-Instruct` (revision `89644892e4d85e24eaac8bacfd4f463576704203`, FP16 CUDA on RTX 3050 6 GiB)  
**Command:** `.venv\Scripts\python.exe -I scripts/benchmark_vlm_representative.py`  
**Raw results:** [vlm_representative_benchmark.json](file:///d:/myowncalorie/reports/vlm_representative_benchmark.json)  
**Evaluation set:** 24 licensed Wikimedia Commons images (23 food photos across South Indian dishes, multi-food thalis, and general foods + 1 empty-plate non-food negative).  
**Caveat:** Ground-truth category matching uses Commons file titles/categories as provisional evaluation labels, not weighed human-annotated ground truth.

---

## 1. Quantitative Comparison Across Prompt Strategies

| Strategy | Schema Valid | Food Category Recall | Missed Food Rate | Non-Food Rejection | Median Latency (GPU) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| `direct_short_json` | 5 / 24 (20.83%) | 3 / 23 (13.04%) | 18 / 23 (78.26%) | 0 / 1 (0.0%) | 7.796 s | 4,155.19 |
| `two_pass_caption_json` | **24 / 24 (100.0%)** | **12 / 23 (52.17%)** | **0 / 23 (0.0%)** | **1 / 1 (100.0%)** | **2.744 s** | 4,147.79 |
| `regional_south_indian_json` | 12 / 24 (50.0%) | 8 / 23 (34.78%) | 12 / 23 (52.17%) | 1 / 1 (100.0%) | 6.893 s | 4,203.61 |

---

## 2. Observed Failure Analysis (Two-Pass Baseline)

While `two_pass_caption_json` achieved 100% schema validity and 100% empty-plate rejection, fine-grained South Indian recognition failed on **11 / 23** food images due to Western/generic visual priors:

1. **Medu vada → "fried doughnuts"** (`commons-si-39783609`): Counted 3 pieces accurately, but misidentified the ring shape as Western doughnuts.
2. **Idli → "ice cream"** (`commons-cfr-41432080`): Single white steamed idli on a wooden plate misclassified as a scoop of ice cream.
3. **Carrot poriyal → "mixed vegetables"** (`commons-si-40915156`, `commons-si-40962850`): Failed to recognize the regional *poriyal* preparation.
4. **Sambar → "colorful vegetable curry" / "red curry"** (`commons-si-40917664`, `commons-si-103573155`): Generic curry labels instead of *sambar*.
5. **Rasam → "black-eyed peas soup" / "curry"** (`commons-si-40974526`, `commons-si-62051279`): Generic soup/curry instead of *rasam*.
6. **Masala dosa → "fried flatbreads"** (`commons-si-62206858`): Missed *masala dosa* on a griddle.
7. **Samosa cross-section → "stuffed pastry"** (`commons-cfr-29708807`): Described visible peas/potato filling without naming *samosa*.

---

## 3. Prioritized Fine-Tuning Dataset Requirements

Based on these measured failures, targeted LoRA/QLoRA fine-tuning data (`300–1,000` original images per difficult class where feasible) is prioritized in this order:

1. **Tier 1 (High confusion with Western foods):** `medu_vada`, `idli` (isolated & plated), `bonda`, `poori`.
2. **Tier 2 (Poriyal & regional vegetable sides):** `carrot_poriyal`, `beans_poriyal`, `cabbage_poriyal`, `beetroot_poriyal`, `potato_poriyal`, `mixed_vegetable_poriyal`.
3. **Tier 3 (South Indian gravies & chutneys):** `sambar`, `rasam`, `vegetable_kootu`, `vegetable_kurma`, `coconut_chutney`, `tomato_chutney`.
4. **Tier 4 (Dosa/rice varieties & multi-food thalis):** `plain_dosa`, `masala_dosa`, `rava_dosa`, `uttapam`, `ven_pongal`, `curd_rice`, `lemon_rice`, plus empty/non-food negatives.
