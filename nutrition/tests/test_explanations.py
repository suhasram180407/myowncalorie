"""Synthetic explanation fixtures; no values represent a real food claim."""
from nutrition.explanations.engine import explain_meal, goal_context


def sample_items():
    return [
        {'food_id':'synthetic-a','name':'Synthetic A','source':'fixture only','recipe_version':'test-1',
         'nutrients':{'energy_kcal':100.0,'protein_g':5.0,'carbohydrate_g':None,'fat_g':0.0,'fiber_g':0.0}},
        {'food_id':'synthetic-b','name':'Synthetic B','source':'fixture only','recipe_version':'test-1',
         'nutrients':{'energy_kcal':200.0,'protein_g':10.0,'carbohydrate_g':20.0,'fat_g':0.0,'fiber_g':1.0}},
    ]


def test_explanations_use_only_known_complete_values():
    totals={'energy_kcal':300.0,'protein_g':15.0,'carbohydrate_g':None,'fat_g':0.0,'fiber_g':1.0}
    result=explain_meal(sample_items(),totals)
    protein=next(item for item in result['highlights'] if item['nutrient']=='protein_g')
    assert protein['top_food']=='Synthetic B'
    assert protein['top_food_amount']==10.0
    assert protein['share_of_known_total_percent']==66.7
    assert 'carbohydrates' in result['missing_nutrients']
    assert result['contributions'][0]['known_nutrients']['carbohydrate_g'] is None
    fat=next(item for item in result['highlights'] if item['nutrient']=='fat_g')
    assert fat['total']==0.0 and fat['top_food'] is None
    assert 'deficiency' not in result['medical_notice'].lower()


def test_goals_need_three_days_and_skip_missing_nutrients():
    periods=[{'totals':{'energy_kcal':1000,'protein_g':None}},
             {'totals':{'energy_kcal':1200,'protein_g':None}}]
    goals={'energy_kcal':1800,'protein_g':60}
    assert goal_context(periods,goals)['status']=='insufficient_history'
    periods.append({'totals':{'energy_kcal':1100,'protein_g':None}})
    result=goal_context(periods,goals)
    assert result['status']=='informational_only'
    assert [item['nutrient'] for item in result['suggestions']]==['energy_kcal']
    assert result['suggestions'][0]['observed_daily_average']==1100
    assert 'no dietary restriction' in result['suggestions'][0]['message']
