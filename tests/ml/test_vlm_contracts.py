"""Synthetic parser examples only; no pretrained VLM inference is claimed here."""
import pytest
from pydantic import ValidationError
from ml.vlm.contracts import parse_visual_json


def test_visual_json_accepts_visible_multiple_foods_without_nutrient_numbers():
    text = '''```json
{"foods":[{"name":"Idli","category":"breakfast","visible_ingredients":[],"pieces_visible":3,"status":"observed","alternatives":[]},{"name":"Sambar","category":"gravy","visible_ingredients":["carrot"],"status":"uncertain","alternatives":["Rasam"]}],"unknown_food":false}
```'''
    output = parse_visual_json(text)
    assert len(output.foods) == 2
    assert output.foods[0].pieces_visible == 3
    assert output.foods[1].visible_ingredients == ['carrot']


@pytest.mark.parametrize('text', [
    '{"foods":[],"unknown_food":false}',
    '{"foods":[{"name":"Idli","calories":75}],"unknown_food":false}',
    '{"foods":[{"name":"Idli","visible_ingredients":["salt"]}],"unknown_food":false}',
    '{"foods":[{"name":"Idli","visible_ingredients":["oil"]}],"unknown_food":false}',
    '{"foods":[{"name":"Idli","visible_ingredients":["olive oil"]}],"unknown_food":false}',
    '{"foods":[{"name":"plate"}],"unknown_food":false}',
    '{"foods":[{"name":"idli"}],"unknown_food":true}',
    '{"foods":[{"name":"Idli","pieces_visible":-1}],"unknown_food":false}',
    '{"foods":[],"unknown_food":true} extra instructions',
    'not-json',
])
def test_visual_contract_rejects_unverified_claims_and_malformed_response(text):
    with pytest.raises((ValueError, ValidationError)):
        parse_visual_json(text)


def test_unknown_food_is_explicit_and_no_nutrition_is_inferred():
    output = parse_visual_json('{"foods": [], "unknown_food": true}')
    assert output.unknown_food and not output.foods
    assert 'energy_kcal' not in output.model_dump()
