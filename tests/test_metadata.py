import csv

import pytest

from nutrition5k.metadata import read_dish_metadata, read_ingredient_metadata


def test_actual_six_plus_seven_layout_and_quoted_food_name(tmp_path):
    path = tmp_path / "dishes.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerow([
            "dish_1", 30, 20, 1, 2, 3,
            "ingr_0000000001", "rice, cooked", 12, 20, 0.5, 1, 2,
            "ingr_0000000002", "vegetables", 8, 10, 0.5, 1, 1,
        ])
    dish = read_dish_metadata(path)["dish_1"]
    assert dish.targets == (30, 20, 1, 2, 3)
    assert dish.ingredients[0].name == "rice, cooked"
    assert [item.grams for item in dish.ingredients] == [12, 8]


@pytest.mark.parametrize("tail", [["1"], ["nan", "20", "1", "2", "3"]])
def test_invalid_columns_or_nonfinite_target_rejected(tmp_path, tail):
    path = tmp_path / "dishes.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerow(["dish_1", *tail])
    with pytest.raises(ValueError):
        read_dish_metadata(path)


def test_ingredient_numeric_ids_are_joinable_with_dish_ids(tmp_path):
    path = tmp_path / "ingredients_metadata.csv"
    path.write_text(
        "ingr,id,cal/g,fat(g),carb(g),protein(g)\n"
        "rice,9,1.3,0.01,0.28,0.03\n",
        encoding="utf-8",
    )
    vocabulary = read_ingredient_metadata(path)
    assert vocabulary[0]["ingredient_id"] == "ingr_0000000009"
    assert vocabulary[0]["nutrition_per_g"] == [1.3, 0.01, 0.28, 0.03]
