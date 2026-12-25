# Image Quality Audit & Quarantine Report — Updated 2026-12-19

- **Total RGB images audited:** **30,533** (excludes `7,118` FoodSeg103 mask PNGs, `3,474` `depth_raw.png`, and duplicate `RAW-Indian-Sweets` copy)
- **Unique SHA-256 checksums:** **29,855** (**29,478** non-Roboflow unique SHA-256 + **127** Sohl unique base plates = **29,605** unique originals; **3,854** non-food negatives)
- **Corrupt / undecodable images:** **0**
- **Hard-excluded via non-destructive quarantine manifest (`datasets/manifests/quarantine_manifest.json`):** **690**
- **Policy:** Original raw dataset files remain untouched on disk.

## Flagged Reason Breakdown

| Reason | Count | Action |
|---|---:|---|
| `exact_duplicate` | 678 | Hard-excluded from training/eval (includes 482 cross-file dups inside `indian_food_yolo_si_mit`!) |
| `near_duplicate_dhash` | 541 | Flagged via 64-bit perceptual difference hash for manual review |
| `roboflow_augmented_variant` | 377 | Grouped strictly by base plate ID (`127` unique plates); never counted as originals |
| `blur_review_candidate` | 8 | Flagged (`Laplacian var < 25.0`) |
| `extreme_aspect_banner` | 6 | Hard-excluded (`aspect > 3.5`) |
| `tiny_resolution` | 3 | Hard-excluded (`min(w, h) < 100`) |
| `visual_review_empty_utensil_not_food` | 2 | Manually caught in `commons_regional_v2/puttu/` & hard-excluded |
| `visual_review_near_duplicate_of_69579533` | 1 | Manually caught in `commons_regional_v2/kadala_curry/` & hard-excluded |
