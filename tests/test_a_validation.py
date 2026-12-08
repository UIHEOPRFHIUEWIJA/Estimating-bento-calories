"""Guards for the frozen validation cohort and common scorer."""

from pathlib import Path

import pandas as pd
import pytest

from nutrition5k.evaluation import evaluate_validation


ROOT = Path(__file__).resolve().parents[1]


def test_frozen_cohort_keeps_day_groups_in_one_fold():
    cohort = pd.read_csv(ROOT / "docs" / "provenance" / "week1" / "cohort.csv")
    train = cohort.loc[cohort["split"] == "train"]
    test = cohort.loc[cohort["split"] == "test"]
    assert len(train) == 2753
    assert len(test) == 506
    assert set(train["validation_fold"].dropna().astype(int)) == set(range(5))
    assert train.groupby("group_id")["validation_fold"].nunique().max() == 1
    assert test["validation_fold"].isna().all()
    assert "dish_1560974769" not in set(cohort["dish_id"])


def test_common_scorer_aligns_ids_and_rejects_missing_predictions():
    truth = pd.DataFrame({"dish_id": ["a", "b"], "validation_fold": [0, 1],
                          "calories": [100, 200],
                          "fat_g": [2, 4], "carb_g": [10, 20], "protein_g": [5, 7]})
    pred = pd.DataFrame({"dish_id": ["b", "a"], "validation_fold": [1, 0],
                         "model": ["x", "x"],
                         "pred_calories": [190, 120], "pred_fat_g": [4, 2],
                         "pred_carb_g": [20, 10], "pred_protein_g": [7, 5]})
    metrics = evaluate_validation(pred, truth)
    calorie = metrics.loc[metrics["target"] == "calories"].iloc[0]
    assert calorie["mae"] == 15
    assert calorie["n_dishes"] == 2
    with pytest.raises(ValueError, match="exactly match"):
        evaluate_validation(pred.iloc[:1], truth)
