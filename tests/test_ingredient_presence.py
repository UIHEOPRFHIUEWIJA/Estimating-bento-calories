"""Alignment, training-only fitting and unseen-ingredient behavior."""
import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from nutrition5k.ingredient_presence import (
    IngredientPresenceModel, ingredient_metrics, load_training_presence,
)


def save_supervision(tmp_path, ids, splits, presence, ingredient_ids=None):
    source = tmp_path / "supervision.npz"
    np.savez(source, dish_ids=np.asarray(ids), splits=np.asarray(splits),
             ingredient_presence=np.asarray(presence),
             ingredient_ids=np.asarray(ingredient_ids or ["ingr_a", "ingr_b"]))
    return source


def test_presence_alignment_ignores_test_rows_and_preserves_ingredient_order(tmp_path):
    source = save_supervision(tmp_path, ["b", "test", "a"], ["train", "test", "train"],
                              [[0, 1], [99, 99], [1, 0]])
    labels, ingredients = load_training_presence(source, ["a", "b"])
    np.testing.assert_array_equal(labels, [[1, 0], [0, 1]])
    assert ingredients.tolist() == ["ingr_a", "ingr_b"]


@pytest.mark.parametrize("problem", ["duplicate_dish", "missing_dish", "test_dish",
                                     "duplicate_ingredient", "nonbinary_label"])
def test_invalid_supervision_is_rejected(tmp_path, problem):
    ids, splits, y, ingredients = ["a", "b"], ["train", "train"], [[1, 0], [0, 1]], None
    if problem == "duplicate_dish":
        ids = ["a", "a"]
    elif problem == "missing_dish":
        ids = ["a", "other"]
    elif problem == "test_dish":
        splits = ["train", "test"]
    elif problem == "duplicate_ingredient":
        ingredients = ["ingr_a", "ingr_a"]
    else:
        y[0][0] = 2
    source = save_supervision(tmp_path, ids, splits, y, ingredients)
    with pytest.raises(ValueError):
        load_training_presence(source, ["a", "b"])


def test_scaler_and_constant_fallbacks_use_fitting_rows_only():
    x = np.array([[-3.0], [-2.0], [2.0], [3.0]])
    y = np.array([[0, 0, 1], [0, 0, 1], [1, 0, 1], [1, 0, 1]])
    model = IngredientPresenceModel().fit(x, y)
    before = model.scaler_.mean_.copy()
    p = model.predict_proba([[100.0], [-100.0]])
    np.testing.assert_array_equal(model.scaler_.mean_, before)
    np.testing.assert_array_equal(before, [0.0])
    assert model.scaler_.n_samples_seen_ == 4
    assert p[0, 0] > 0.99 and p[1, 0] < 0.01
    np.testing.assert_array_equal(p[:, 1:], [[0, 1], [0, 1]])
    assert model.status_ == ["logistic", "constant_absent", "constant_present"]


def test_nonconverged_classifier_does_not_silently_publish(monkeypatch):
    import warnings
    from sklearn.linear_model import LogisticRegression

    def fail_to_converge(*args, **kwargs):
        warnings.warn("did not converge", ConvergenceWarning)
    monkeypatch.setattr(LogisticRegression, "fit", fail_to_converge)
    with pytest.raises(RuntimeError, match="did not converge"):
        IngredientPresenceModel().fit([[0], [1]], [[0], [1]])


def test_metrics_account_for_ingredients_unseen_during_fitting():
    labels = np.array([[1, 1, 0], [0, 0, 0]])
    probabilities = np.array([[0.8, 0, 0], [0.2, 0, 0]])
    rows, metrics = ingredient_metrics(
        labels, probabilities, ["a", "b", "c"], ["A", "B", "C"],
        ["logistic", "constant_absent", "constant_absent"], np.array([2, 0, 0]))
    assert metrics["micro_precision_at_0_5"] == 1
    assert metrics["micro_recall_at_0_5"] == 0.5
    assert metrics["micro_f1_at_0_5"] == pytest.approx(2 / 3)
    assert metrics["validation_positive_ingredient_count"] == 2
    assert metrics["validation_positive_ingredients_unseen_in_training"] == 1
    assert rows.loc[2, "validation_positive_count"] == 0
    assert np.isnan(rows.loc[2, "average_precision"])


def test_single_fold_runner_saves_aligned_held_out_probabilities(tmp_path, monkeypatch):
    import json
    import joblib
    import pandas as pd
    import nutrition5k.ingredient_presence as module
    from nutrition5k.project_paths import ProjectPaths

    paths = ProjectPaths(tmp_path)
    paths.processed.mkdir(parents=True)
    paths.features.mkdir(parents=True)
    ids = np.asarray(["a", "b", "c", "d", "e"])
    cohort = pd.DataFrame({"dish_id": ids, "split": "train",
                           "group_id": [f"day_{i}" for i in range(5)],
                           "validation_fold": np.arange(5)})
    cohort_path = tmp_path / "cohort.csv"
    cohort.to_csv(cohort_path, index=False)
    feature_source = paths.features / "train_resnet18.npz"
    feature_source.write_bytes(b"stubbed feature loader; no test feature file")
    x = np.array([[100.0], [-2.0], [-1.0], [1.0], [2.0]])
    # The second ingredient appears only in held-out row a. Its fallback must stay 0.
    labels = np.array([[1, 1], [0, 0], [0, 0], [1, 0], [1, 0]])
    save_supervision(paths.processed, ids[::-1], ["train"] * 5, labels[::-1])
    vocabulary = [{"ingredient_id": key, "index": i, "name": key}
                  for i, key in enumerate(["ingr_a", "ingr_b"])]
    (paths.processed / "ingredient_vocabulary.json").write_text(
        json.dumps(vocabulary), encoding="utf-8")
    monkeypatch.setattr(module, "load_cohort_and_training_features",
                        lambda *args: (cohort, x, None, feature_source))
    report = module.run_ingredient_presence(paths, cohort_path, fold=0)
    with np.load(tmp_path / report["paths"]["probabilities"], allow_pickle=False) as saved:
        assert saved["dish_ids"].tolist() == ["a"]
        assert saved["fit_dish_ids"].tolist() == ["b", "c", "d", "e"]
        assert saved["validation_fold"].tolist() == [0]
        assert saved["ingredient_ids"].tolist() == ["ingr_a", "ingr_b"]
        assert saved["probabilities"].shape == (1, 2)
        assert saved["probabilities"][0, 1] == 0
    model = joblib.load(tmp_path / report["paths"]["model"])["model"]
    np.testing.assert_array_equal(model.scaler_.mean_, [0.0])
    assert report["training_count"] == 4 and report["validation_count"] == 1
    assert report["official_test_rows_used"] is False
    assert report["group_overlap_count"] == 0
