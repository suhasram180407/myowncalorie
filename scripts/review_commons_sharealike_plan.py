"""Prune clearly non-dish Commons title matches before bounded download."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
original = ROOT / 'datasets/manifests/commons_sharealike_plan.json'
reviewed = ROOT / 'datasets/manifests/commons_sharealike_plan_reviewed.json'
if reviewed.exists():
    raise FileExistsError('Review existing plan before replacing it')
plan = json.loads(original.read_text(encoding='utf-8'))
reject = re.compile(r'\bsilicon moulds\b|\bmanchurian\b|\b(?:idli|idly) fry\b|\bfried (?:idli|idly)\b|\b(?:samosas?|dosa) (?:bread|chaat)\b|\bbefore being fried\b|\bbeing fried\b|\bdeep frying\b|\bvendor on the streets\b', re.I)
kept, excluded = [], []
for image in plan['images']:
    if reject.search(image['file_title']):
        excluded.append({'page_id': image['commons_page_id'], 'title': image['file_title'], 'reason': 'not ready-to-eat or not a visually isolated target dish'})
    else:
        kept.append(image)
plan.update(planned_objects=len(kept), planned_bytes=sum(x['expected_bytes'] for x in kept),
            images=kept, title_review_exclusions=excluded,
            annotation_status='provisional until individual images/crops are visually reviewed; not production ground truth')
reviewed.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
print('Reviewed',len(kept),'photos, rejected',len(excluded),'estimated bytes',plan['planned_bytes'],
      'class counts',{label:sum(x['class_candidate']==label for x in kept) for label in ('idli','dosa','samosa')})
