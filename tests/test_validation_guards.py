"""Regression checks for feature snapshots and the frozen fold contract."""
import numpy as np
import pandas as pd
import pytest

from nutrition5k.a_validation import load_cohort_and_training_features
from nutrition5k.evaluation import evaluate_validation
from nutrition5k.project_paths import ProjectPaths


@pytest.fixture
def feature_snapshot(tmp_path):
    paths = ProjectPaths(tmp_path)
    paths.features.mkdir(parents=True)
    ids = [f"dish_{i:010d}" for i in range(2753)]
    cohort = pd.DataFrame({
        "dish_id": ids, "split": "train",
        "group_id": [f"train_day_{i % 5}" for i in range(2753)],
        "validation_fold": np.arange(2753) % 5,
    })
    cohort_path = tmp_path / "cohort.csv"
    cohort.to_csv(cohort_path, index=False)

    def save(*, legacy=False, unexpected=False, missing=False):
        source_ids = list(reversed(ids))
        if missing:
            source_ids.remove(ids[0])
        if legacy:
            source_ids.append("dish_1560974769")
        if unexpected:
            source_ids.append("dish_unexpected")
        features = np.zeros((len(source_ids), 512), dtype=np.float32)
        targets = np.ones((len(source_ids), 5), dtype=np.float32)
        for i, identifier in enumerate(source_ids):
            value = ids.index(identifier) + 1 if identifier in ids else -1
            features[i, 0] = value
            targets[i, 0] = value
        np.savez_compressed(
            paths.features / "train_resnet18.npz",
            dish_ids=np.asarray(source_ids), features=features, targets=targets,
            target_names=np.asarray(
                ["calories", "mass_g", "fat_g", "carb_g", "protein_g"]
            ),
        )
    return paths, cohort_path, ids, save


@pytest.mark.parametrize("legacy", [False, True])
def test_both_feature_versions_align_to_frozen_cohort(feature_snapshot, legacy):
    paths, cohort_path, ids, save = feature_snapshot
    save(legacy=legacy)
    train, x, y, _ = load_cohort_and_training_features(paths, cohort_path)
    assert train["dish_id"].tolist() == ids
    assert x.shape == (2753, 512)
    assert y.shape == (2753, 5)
    np.testing.assert_array_equal(x[:, 0], np.arange(1, 2754))
    np.testing.assert_array_equal(y[:, 0], np.arange(1, 2754))


@pytest.mark.parametrize("legacy", [False, True])
def test_other_extra_feature_ids_remain_rejected(feature_snapshot, legacy):
    paths, cohort_path, _, save = feature_snapshot
    save(legacy=legacy, unexpected=True)
    with pytest.raises(ValueError, match="Unexpected feature/cohort difference"):
        load_cohort_and_training_features(paths, cohort_path)


def test_missing_cohort_feature_is_rejected(feature_snapshot):
    paths, cohort_path, _, save = feature_snapshot
    save(missing=True)
    with pytest.raises(ValueError, match="absent from feature array"):
        load_cohort_and_training_features(paths, cohort_path)


@pytest.fixture
def scoring_frames():
    truth = pd.DataFrame({
        "dish_id": ["a", "b"], "validation_fold": [0, 1],
        "calories": [100, 200], "fat_g": [2, 4],
        "carb_g": [10, 20], "protein_g": [5, 7],
    })
    predictions = pd.DataFrame({
        "dish_id": ["b", "a"], "model": ["chain", "chain"],
        "validation_fold": [1, 0],
        "pred_calories": [200, 100], "pred_fat_g": [4, 2],
        "pred_carb_g": [20, 10], "pred_protein_g": [7, 5],
    })
    return predictions, truth


def test_correct_folds_are_checked_by_id_not_row_order(scoring_frames):
    predictions, truth = scoring_frames
    result = evaluate_validation(predictions, truth)
    np.testing.assert_array_equal(result["mae"], np.zeros(4))


@pytest.mark.parametrize("folds", [[99, 99], [0, 1]])
def test_valid_ids_with_wrong_folds_are_rejected(scoring_frames, folds):
    predictions, truth = scoring_frames
    predictions["validation_fold"] = folds
    with pytest.raises(ValueError, match="validation fold mismatch"):
        evaluate_validation(predictions, truth)


@pytest.mark.parametrize("bad", [np.nan, -1, 1.5, "unknown"])
def test_invalid_prediction_folds_are_rejected(scoring_frames, bad):
    predictions, truth = scoring_frames
    predictions["validation_fold"] = [bad, 0]
    with pytest.raises(ValueError, match="validation_fold"):
        evaluate_validation(predictions, truth)


@pytest.mark.parametrize("side", ["prediction", "truth"])
def test_fold_column_is_required_on_both_sides(scoring_frames, side):
    predictions, truth = scoring_frames
    if side == "prediction":
        predictions = predictions.drop(columns="validation_fold")
    else:
        truth = truth.drop(columns="validation_fold")
    with pytest.raises(ValueError, match="validation_fold"):
        evaluate_validation(predictions, truth)
