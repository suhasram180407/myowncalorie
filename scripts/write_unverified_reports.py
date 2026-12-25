"""Write explicit unverified report stubs, without overwriting observed evidence."""
from pathlib import Path

root = Path(__file__).resolve().parent.parent / "reports"
statuses = {
    "dataset_quality_report": "24 Nutrition5k RGB plates match metadata IDs, but the lexicographically selected subset is not representative; full quality/deduplication analysis has not been executed.",
    "annotation_coverage_report": "Zero verified single-class food images and zero reviewed Indian instance masks; supervised annotation coverage is insufficient.",
    "segmentation_training_report": "No authorized labeled Indian food instance-mask cohort or model training execution; mAP and IoU not measured.",
    "ingredient_recognition_report": "No validated ingredient image masks/model; precision, recall and impact on dish classification not measured.",
    "portion_estimation_report": "No representative dish-weight regression validation. Three USDA cited single-food household weights are reference serving conversions, not visual portion estimates.",
    "confidence_calibration_report": "No classifier validation logits or OOD dataset; ECE, thresholds and unknown-food rejection not evaluated.",
    "model_comparison_report": "No comparable trained classifier/segmenter or independent test set; cannot compare baselines.",
    "retraining_report": "No reviewed feedback training cohort or promoted baseline; candidate retraining and rollback not executed.",
    "real_meal_evaluation_report": "No independent 30–50-meal South Indian pilot dataset; no recognition, portion or calorie-error metrics are available.",
    "deployment_report": "Local FastAPI+Vite HTTP smoke succeeded using SQLite; Docker and PostgreSQL CLI unavailable and production compose deployment not tested.",
    "security_review_report": "Automated /security-review requires a Git repository and could not run because this directory is not a Git repository. Authentication and access-control unit tests passed; comprehensive security review, rate limiting, browser security and dependency advisory remediation remain incomplete.",
}
for stem, explanation in statuses.items():
    dest = root / f"{stem}.md"
    if dest.exists():
        continue
    dest.write_text(f"# {stem.replace('_',' ').title()} — 2026-12-14\n\nStatus: **NOT IMPLEMENTED / BLOCKED** (see description). No metrics are inferred from source code.\n\n{explanation}\n\nNext gate: acquire required authorized data and prerequisites, execute commands and attach inspected artifacts before changing status.\n", encoding="utf-8")
    print("Created", dest.name)
