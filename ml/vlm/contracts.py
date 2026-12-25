"""Strict visual-observation contract; nutritional numbers come from the DB only."""
import json
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

class VisualFood(BaseModel):
    model_config = ConfigDict(extra='forbid')
    name: str = Field(min_length=2, max_length=100)
    category: str | None = Field(default=None, max_length=80)
    visible_ingredients: list[str] = Field(default_factory=list, max_length=12)
    pieces_visible: int | None = Field(default=None, ge=0, le=100)
    alternatives: list[str] = Field(default_factory=list, max_length=3)
    visual_evidence: str | None = Field(default=None, max_length=240)
    status: Literal['observed', 'uncertain'] = 'uncertain'

    @field_validator('name', 'category', 'visual_evidence')
    @classmethod
    def strip_text(cls, value):
        return value.strip() if isinstance(value, str) else value

    @field_validator('visible_ingredients', 'alternatives')
    @classmethod
    def clean_lists(cls, values):
        result = [value.strip() for value in values]
        if any(not value or len(value) > 80 for value in result) or len({value.casefold() for value in result}) != len(result):
            raise ValueError('Visual terms must be unique, nonempty and <=80 characters')
        return result

    @model_validator(mode='after')
    def no_hidden_ingredient_claims(self):
        # Visual appearance cannot establish these additions as exact ingredients.
        hidden = {'oil', 'ghee', 'salt', 'sugar', 'cooking oil', 'olive oil'}
        if any(value.casefold() in hidden for value in self.visible_ingredients):
            raise ValueError('Invisible cooking additions are not visually verified ingredients')
        if self.name.casefold() in {'plate', 'bowl', 'spoon', 'fork', 'cutlery', 'table', 'food', 'dish'}:
            raise ValueError('Non-food objects cannot be logged as edible dishes')
        return self

class VisualObservation(BaseModel):
    model_config = ConfigDict(extra='forbid')
    foods: list[VisualFood] = Field(max_length=20)
    unknown_food: bool = False
    image_quality_warning: str | None = Field(default=None, max_length=240)

    @model_validator(mode='after')
    def require_food_or_unknown(self):
        if self.foods and self.unknown_food:
            raise ValueError('Food and unknown-food flags cannot contradict each other')
        if not self.foods and not self.unknown_food and not self.image_quality_warning:
            raise ValueError('No observation or explicit unknown/quality result')
        return self


def parse_visual_json(text: str) -> VisualObservation:
    """Extract one JSON object from bounded VLM output; never eval model text."""
    if not isinstance(text, str) or len(text) > 20_000:
        raise ValueError('VLM output is missing or oversized')
    start = text.find('{')
    if start < 0:
        raise ValueError('VLM returned no JSON object')
    try:
        payload, end = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as exc:
        raise ValueError('VLM output is not valid JSON') from exc
    if not isinstance(payload, dict):
        raise ValueError('VLM response must be a JSON object')
    suffix = text[start + end:].strip()
    if suffix not in ('', '```'):
        raise ValueError('Unexpected content after visual JSON response')
    return VisualObservation.model_validate(payload)
