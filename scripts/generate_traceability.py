"""Generate machine-readable milestone/scenario audit from recorded executions.

No PASS is inferred from source presence; statuses are curated from observed runs.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# id, requirement, status, files, evidence, missing/limitation, gate
MILESTONES = [
('M00','Audit existing implementation','PARTIALLY_IMPLEMENTED',['MASTER.md','CLAUDE.md','PROJECT_STATUS.md','reports/FINAL_ACCEPTANCE_REPORT.md'],'Read source/registry/reports; this matrix and prioritized backlog generated','Original long prompt is available in conversation, but MASTER.md stores only a summary','M'),
('M01','Execute CUDA training and CPU diagnostics','PASS',['scripts/diagnostics.py','reports/environment_report.md'],'PyTorch 2.6.0+cu124 CUDA matrix product 1024x1024 succeeded on RTX 3050 6143MB; CPU candidate export measured','Mixed-precision production trainer not accepted without data/model evaluation','A'),
('M02','Acquire and audit accessible relevant datasets','PARTIALLY_IMPLEMENTED',['datasets/manifests/dataset_manifest.json','datasets/manifests/commons_food_research.csv'],'24 Nutrition5k plates, 32 individually licensed Commons originals, 3 USDA food references','Most proposed image/annotation sources not rights-cleared; no Indian plate instance masks','A'),
('M03','Acquire multiple independent photos for 10-15 fine-grained classes','FAIL',['reports/commons_research_dataset.md','configs/food_taxonomy.yaml'],'Only 5 idli/9 dosa/10 samosa provisional cropped photos; 90 taxonomy IDs are not trained','At least 10-15 classes and independent human annotation review missing','A'),
('M04','Validate/de-duplicate/group/inspect all supervised datasets','PARTIALLY_IMPLEMENTED',['data_pipeline/validation/images.py','ml/pipeline.py','datasets/splits/commons_3class_provisional_v3.csv'],'24 Commons candidate crops decoded, creator-grouped 16/3/5 split, dHash cross-split leakage check passed','Provisional AI-only labels; cross-source duplicates and detection-mask validation missing','A'),
('M05','Train and evaluate transfer-learning food classifier','FAIL',['ml/train.py','reports/classification_training_report.md'],'Two random-init CUDA runs (5-image test 2/5, macro F1 .1905) plus one authorized official pretrained transfer run (best validation 2/3, macro F1 .5556; no new final test)','Only 3 provisional classes and 3 validation images; no independent human annotation review or accepted production classifier','B,C'),
('M06','Error analysis and targeted retraining','PARTIALLY_IMPLEMENTED',['models/registry/runs/20261215T161717Z-b31937cd/manifest.json','reports/classification_training_report.md'],'Corrected random-init learning-rate bug; separate authorized pretrained validation-only candidate 2/3, macro F1 .5556, misclassified a samosa as dosa','No new human-reviewed training data or statistically meaningful candidate comparison','J'),
('M07','Train multi-food object detector','NOT_IMPLEMENTED',['backend/app/main.py'],'No labeled multi-food detection cohort; API returns 503','Verified annotated Indian plate boxes and trained detector missing','D'),
('M08','Train and evaluate individual food masks','NOT_IMPLEMENTED',['backend/app/main.py'],'No reviewed masks/overlay model','Licensed plate segmentation annotations missing','D'),
('M09','Train visible ingredient multilabel and segmentation','NOT_IMPLEMENTED',['datasets/manifests/dataset_manifest.json'],'No ingredient-image ground truth/model','Licensed visible ingredient labels/masks required','E'),
('M10','Learn measured-weight portions and count pieces','NOT_IMPLEMENTED',['nutrition/seed_data.json'],'Three source-backed fixed serving conversions exist; no visual portion model','Measured portions, independent count/weight tests required','F'),
('M11','Create sourced South Indian nutrition and recipe catalogue','PARTIALLY_IMPLEMENTED',['nutrition/seed_data_v2.json','scripts/import_reference_micros.py'],'Three USDA SR Legacy ready-to-eat foods imported with sourced calcium/iron/potassium/magnesium/zinc/mg vitamins; six historical snapshots unchanged','No sourced multi-ingredient South Indian recipes, IFCT product rights or category-wide nutrition coverage','G'),
('M12','Calibrate classifier confidence/uncertainty and reject unknowns','NOT_IMPLEMENTED',['ml/inference.py'],'Candidate returns uncalibrated score, production loader refuses candidate','Validation/OOD data and calibrated thresholds required','H'),
('M13','Integrate actual detector/classifier/ingredient/portion pipeline','NOT_IMPLEMENTED',['backend/app/main.py','tests/ml/test_research_api.py'],'Admin-only opt-in research endpoint runs actual candidate CPU classification on real crop with uncalibrated scores; public multi-food upload still returns 503','No promoted/evaluated multi-food model or full pipeline','H,I'),
('M14','Export and optimize verified production models','PARTIALLY_IMPLEMENTED',['models/registry/runs/20261215T161717Z-b31937cd/export.json'],'Pretrained research candidate ONNX max logit diff 1.62e-6 over 5 inputs; ORT CPU 2.179ms preprocessed','Unpromoted classifier; no end-to-end CPU food/nutrition run','H'),
('M15','Complete functional frontend including photo recognition','PARTIALLY_IMPLEMENTED',['frontend/src/App.tsx','frontend/tests/e2e.cjs'],'Chrome manual USDA meal flow, theme and mobile passed; null values not rendered as zero','Recognition overlays/alternatives and physical camera unverified','I,K'),
('M16','Personalization, consent and reviewed corrections','PARTIALLY_IMPLEMENTED',['backend/app/main.py','backend/tests/test_api.py'],'Preferences counts and pending correction ownership tests passed','No reviewed feedback dataset or retained image consent/delete workflow','J'),
('M17','Execute controlled retraining and rollback','BLOCKED',['models/registry/registry.json','scripts/retrain_models.ps1'],'Two rejected research candidates, no production model','Verified training set, quality gates and production baseline required','J'),
('M18','Verify PostgreSQL migrations, Docker and backups','BLOCKED',['docker-compose.yml','backend/migrations/versions/0002_auth_rate_events.py'],'Fresh/existing SQLite migrations pass; Compose schema parses, source-only seed service configured','Docker/psql binaries absent; deployment not executed','K'),
('M19','Verify security, privacy and dependencies','PARTIALLY_IMPLEMENTED',['reports/security_review_report.md'],'JWT isolation/rotation, rate limits tests; production npm audit zero','Dev-only advisories; npm upgrade denied; no full security review or production proxy test','K'),
('M20','Execute Python, browser and real-model integration tests','PARTIALLY_IMPLEMENTED',['scripts/run_tests.ps1','frontend/tests/e2e.cjs','tests/ml/test_research_api.py'],'Python 31 passed/1 skipped; frontend 8 tests/build, Chrome manual flow and actual candidate admin API integration passed','No multi-food model-to-browser test or independent nutritional evaluation; micronutrient UI not browser-retested after memory reaper','K'),
('M21','Demonstrate 35 real-meal acceptance scenarios','FAIL',['reports/FINAL_ACCEPTANCE_REPORT.md'],'Manual USDA flow and corrupt upload exercised','No idli/dosa/poriyal real-photo recognition, masks, portion, feedback retrain','I,L'),
('M22','Quantify independently measured 30-50 real meals','NOT_IMPLEMENTED',['reports/real_meal_evaluation_report.md'],'No independent measured-real-meal cohort','Consented meal photos, measured weights and recipe ground truth required','L'),
]

SCENARIOS = [
('01','Unseen idli image recognition','BLOCKED','No production model; no real prediction'),('02','Unseen dosa variety recognition','BLOCKED','No evaluated fine-grained model'),
('03','Idli+sambar+chutney plate','BLOCKED','No multi-food detector'),('04','Detect components/quantities','BLOCKED','No detector or portion estimator'),
('05','Poriyal varieties','BLOCKED','No trained poriyal class'),('06','Rice+gravy+vegetable plate','BLOCKED','No plate model'),('07','Real segmentation overlays','NOT_IMPLEMENTED','No mask model'),
('08','Visible ingredient recognition','NOT_IMPLEMENTED','No ingredient model'),('09','Nutrition for recognized dishes','PARTIALLY_IMPLEMENTED','Three USDA foods only; no recognized meal'),
('10','Correct wrong recognition','BLOCKED','Synthetic correction API tested; no real prediction'),('11','Change detected-food quantity','PARTIALLY_IMPLEMENTED','Chrome changed manually added eggs, not model detection'),
('12','Recalculate detected meal','PARTIALLY_IMPLEMENTED','Chrome recalculated manual USDA foods'),('13','Add model-missed item','PARTIALLY_IMPLEMENTED','Manual add exercised, no model detection'),
('14','Remove false detection','PARTIALLY_IMPLEMENTED','UI remove button exists, no detected item to test'),('15','Home/restaurant supported recipe','PARTIALLY_IMPLEMENTED','Selector works, same generic USDA reference; no distinct recipe evidence'),
('16','Save meal','PASS','Chrome saved sourced manual USDA meal'),('17','Persist saved meal','PASS','SQLite meal persisted and history retrieved; restart scenario separate'),
('18','Meal history','PASS','Chrome history shows saved meal'),('19','Daily nutrition totals','PASS','Chrome dashboard shows calculated 360kcal'),
('20','Weekly totals','PASS','Backend grouped test and Chrome weekly chart labels'),('21','Monthly totals','PASS','Backend grouped test and Chrome monthly chart labels'),
('22','Restart and preserve snapshots','PARTIALLY_IMPLEMENTED','Snapshot revision unit test; explicit restart scenario not executed'),('23','Unknown food image','BLOCKED','No calibrated classifier'),
('24','Non-food image rejection','BLOCKED','No OOD model; format checks only'),('25','Corrupted photograph','PASS','Backend test returns HTTP 422 for invalid PNG'),
('26','Poor light/odd angle','BLOCKED','No model/evaluation cohort'),('27','Repeated pieces','BLOCKED','No instance detector'),('28','Overlapping food regions','BLOCKED','No masks'),
('29','Feedback persistence','PARTIALLY_IMPLEMENTED','Pending correction created; no reviewed training usage'),('30','Reviewed-data retraining','BLOCKED','Only provisional AI labels; no promoted baseline'),
('31','Candidate-model comparison','PARTIALLY_IMPLEMENTED','Two tiny validation runs unchanged macro F1, no production baseline'),('32','Model rollback','BLOCKED','No approved production model'),
('33','CPU inference','PARTIALLY_IMPLEMENTED','Rejected candidate ONNX parity/timing on real crops; no meal pipeline'),('34','Mobile browser','PASS','Chrome 390px dark layout visually inspected'),
('35','Cross-user data isolation','PASS','Backend tests deny other user meal and prediction access'),
]

def command_for(requirement_id, status):
    if requirement_id == 'M01':
        return '.venv/Scripts/python.exe scripts/diagnostics.py; nvidia-smi; PyTorch CUDA matmul command in reports/environment_report.md'
    if requirement_id == 'M02':
        return '.venv/Scripts/python.exe -I data_pipeline/download/acquire.py report; check Commons SHA-256 per reports/commons_research_dataset.md'
    if requirement_id in ('M03','M04'):
        return '.venv/Scripts/python.exe -I -c "from ml.pipeline import collect,split_rows; ..." (exact command in reports/commons_research_dataset.md)'
    if requirement_id in ('M05','M06'):
        return '.venv/Scripts/python.exe -I ml/train.py --config configs/commons_smoke.yaml --data-root datasets/interim --metadata datasets/splits/commons_3class_provisional_v3.csv --registry models/registry --validation-only'
    if requirement_id == 'M14':
        return '.venv/Scripts/python.exe -I ml/export.py --manifest models/registry/runs/20261215T153246Z-30719fbf/manifest.json --max-samples 5'
    if requirement_id in ('M11','M12','M16','M19'):
        return '.venv/Scripts/python.exe -m pytest -q backend/tests nutrition/tests tests/data_pipeline tests/ml'
    if requirement_id in ('M15','M20'):
        return 'powershell.exe -NoProfile -File scripts/run_tests.ps1; MYOWNCAL_E2E_URL=http://127.0.0.1:<frontend-port>/ npm run test:e2e'
    if requirement_id == 'M18':
        return '.venv/Scripts/python.exe -m alembic upgrade head (SQLite only); docker compose up --build awaits Docker/PostgreSQL'
    if status in ('BLOCKED','NOT_IMPLEMENTED','FAIL'):
        return 'Not executable to acceptance: obtain required dataset/model and run scenario-specific test described in original directive'
    return '.venv/Scripts/python.exe -m pytest -q backend/tests nutrition/tests tests/data_pipeline tests/ml'


def main():
    rows = []
    for ident, requirement, status, files, evidence, missing, gate in MILESTONES:
        rows.append({'requirement_id': ident, 'original_requirement': requirement, 'implementation_files': files,
                     'existing_implementation_status': status, 'missing_functionality': missing,
                     'required_datasets': ('reviewed licensed Indian plate and food images' if gate in ('A','B,C','D','E','F','H','I','L') else 'as specified in dataset manifest'),
                     'required_dependencies': 'Python 3.11; PyTorch/CUDA for ML; PostgreSQL/Docker for deployment',
                     'test_procedure': command_for(ident,status), 'acceptance_criteria': 'Pass original milestone gate '+gate+' on executed evidence',
                     'actual_evidence': evidence, 'exit_code': 0 if status in ('PASS','PARTIALLY_IMPLEMENTED') else None,
                     'dataset_version': 'Commons provisional v3 + Nutrition5k 24-image subset; see dataset_manifest.json',
                     'model_version': 'No production; pretrained research candidate 20261215T161717Z-b31937cd where applicable',
                     'artifacts': files})
    for ident, requirement, status, evidence in SCENARIOS:
        rows.append({'requirement_id': 'S'+ident, 'original_requirement': requirement,
                     'implementation_files': ['reports/integration_test_report.md','frontend/tests/e2e.cjs'],
                     'existing_implementation_status': status, 'missing_functionality': None if status=='PASS' else evidence,
                     'required_datasets': 'Independent real meal photo and recipe reference where applicable',
                     'required_dependencies': 'Promoted classifier+detector+segmenter for photo scenarios',
                     'test_procedure': ('npm run test:e2e against live FastAPI+Vite' if status=='PASS' else 'Run a relevant real-image authenticated browser/API scenario after its required models and data exist; do not substitute manual food entry'),
                     'acceptance_criteria': requirement+' actually exercised against relevant running application',
                     'actual_evidence': evidence, 'exit_code': 0 if status=='PASS' else None,
                     'dataset_version': None, 'model_version': None, 'artifacts': []})
    report = {'schema_version': 1, 'generated_utc': datetime.now(timezone.utc).isoformat(),
              'overall_status': 'FAIL', 'source_specification': 'latest user-supplied 29-section MyOwnCal directive plus MASTER.md and CLAUDE.md',
              'limits': 'Milestones aggregate subrequirements; PASS covers only the actual scenario evidence stated, not global product acceptance.',
              'requirements': rows}
    target = ROOT / 'reports' / 'requirement_traceability_matrix_v3.json'
    if target.exists():
        raise FileExistsError('Inspect existing traceability matrix before regenerating')
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('Generated',len(rows),'requirement rows',target)

if __name__ == '__main__':
    main()
