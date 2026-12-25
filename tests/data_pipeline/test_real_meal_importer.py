"""Tests for incremental real-meal data importer and validation."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw
import pytest

from data_pipeline.annotation.real_meal_importer import import_real_meals


def _make_sample_image(path: Path, color: tuple[int, int, int], shape_offset: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (160, 160), color)
    draw = ImageDraw.Draw(img)
    draw.ellipse((20 + shape_offset, 20, 120 + shape_offset, 120), fill=(255, 255, 255))
    draw.rectangle((40, 40 + shape_offset, 80, 90 + shape_offset), fill=(10, 10, 10))
    img.save(path, format="JPEG")


def test_import_json_and_incremental_dedup(tmp_path: Path):
    img1 = tmp_path / "meal1.jpg"
    img2 = tmp_path / "meal2.jpg"
    _make_sample_image(img1, (200, 120, 80), 0)
    _make_sample_image(img2, (50, 180, 90), 25)

    ann_file = tmp_path / "meals.json"
    ann_file.write_text(
        json.dumps(
            {
                "meals": [
                    {
                        "meal_id": "m1",
                        "image_path": str(img1),
                        "split_designation": "independent_eval",
                        "group_id": "grp_1",
                        "preparation_type": "homemade",
                        "camera_angle": "oblique_45",
                        "lighting": "daylight",
                        "plate_diameter_cm": 25.0,
                        "license_or_source": "user_original",
                        "consent_for_evaluation": True,
                        "consent_for_training": False,
                        "items": [
                            {
                                "food_name": "idli",
                                "visible_ingredients": ["steamed rice-lentil batter cake"],
                                "known_recipe_ingredients": ["rice", "urad dal", "salt"],
                                "piece_count": 2,
                                "measured_weight_g": 110.0,
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    manifest = tmp_path / "manifest.json"
    res1 = import_real_meals(ann_file, repo_root=tmp_path, manifest_path=manifest)
    assert res1["added_count"] == 1
    assert res1["error_count"] == 0

    # Incremental re-import skips exact duplicate meal_id and exact sha256
    ann_file2 = tmp_path / "meals2.json"
    ann_file2.write_text(
        json.dumps(
            {
                "meals": [
                    {
                        "meal_id": "m1_dup",
                        "image_path": str(img1),
                        "split_designation": "independent_eval",
                        "group_id": "grp_1",
                        "license_or_source": "user_original",
                        "consent_for_evaluation": True,
                        "items": [{"food_name": "idli", "piece_count": 2}],
                    },
                    {
                        "meal_id": "m2",
                        "image_path": str(img2),
                        "split_designation": "train",
                        "group_id": "grp_2",
                        "license_or_source": "user_original",
                        "consent_for_training": True,
                        "items": [{"food_name": "sambar", "measured_weight_g": 150.0}],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    res2 = import_real_meals(ann_file2, repo_root=tmp_path, manifest_path=manifest)
    assert res2["skipped_duplicates_count"] == 1
    assert res2["added_count"] == 1
    assert res2["error_count"] == 0


def test_rejects_hidden_visible_ingredients_and_split_leakage(tmp_path: Path):
    img1 = tmp_path / "m1.jpg"
    img2 = tmp_path / "m2.jpg"
    _make_sample_image(img1, (220, 100, 50), 0)
    _make_sample_image(img2, (100, 220, 50), 20)

    bad_hidden = tmp_path / "bad.json"
    bad_hidden.write_text(
        json.dumps(
            {
                "meals": [
                    {
                        "meal_id": "bad1",
                        "image_path": str(img1),
                        "split_designation": "independent_eval",
                        "group_id": "g1",
                        "license_or_source": "user",
                        "consent_for_evaluation": True,
                        "items": [{"food_name": "dosa", "visible_ingredients": ["ghee"]}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Hidden cooking addition"):
        import_real_meals(bad_hidden, repo_root=tmp_path, manifest_path=tmp_path / "m.json")

    # Test group_id split leakage prevention
    manifest = tmp_path / "m.json"
    ok_eval = tmp_path / "ok.json"
    ok_eval.write_text(
        json.dumps(
            {
                "meals": [
                    {
                        "meal_id": "eval_1",
                        "image_path": str(img1),
                        "split_designation": "independent_eval",
                        "group_id": "shared_grp",
                        "license_or_source": "user",
                        "consent_for_evaluation": True,
                        "items": [{"food_name": "dosa"}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    import_real_meals(ok_eval, repo_root=tmp_path, manifest_path=manifest)

    leak_train = tmp_path / "leak.json"
    leak_train.write_text(
        json.dumps(
            {
                "meals": [
                    {
                        "meal_id": "train_1",
                        "image_path": str(img2),
                        "split_designation": "train",
                        "group_id": "shared_grp",
                        "license_or_source": "user",
                        "consent_for_training": True,
                        "items": [{"food_name": "dosa"}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    res_leak = import_real_meals(leak_train, repo_root=tmp_path, manifest_path=manifest)
    assert res_leak["error_count"] == 1
    assert "Split leakage" in res_leak["errors"][0]["error"]


def test_import_csv_format(tmp_path: Path):
    img = tmp_path / "csv_meal.jpg"
    _make_sample_image(img, (180, 180, 120), 10)
    csv_file = tmp_path / "meals.csv"
    csv_file.write_text(
        "meal_id,image_path,split_designation,group_id,preparation_type,camera_angle,lighting,plate_diameter_cm,license_or_source,consent_for_evaluation,consent_for_training,food_name,visible_ingredients,known_recipe_ingredients,piece_count,measured_weight_g,notes\n"
        f"csv_01,{img},independent_eval,g_csv,homemade,top_down,daylight,24,user_original,true,false,idli,steamed batter cake,rice|urad dal,3,165.0,Breakfast\n"
        f"csv_01,{img},independent_eval,g_csv,homemade,top_down,daylight,24,user_original,true,false,sambar,orange lentil gravy|carrot,toor dal|tamarind|oil,,120.0,Side\n",
        encoding="utf-8",
    )
    res = import_real_meals(csv_file, repo_root=tmp_path, manifest_path=tmp_path / "manifest.json")
    assert res["added_count"] == 1
    assert res["error_count"] == 0
