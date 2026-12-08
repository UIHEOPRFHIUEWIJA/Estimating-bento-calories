"""Checks for cross-fitting, probability conditioning, and ingredient mass errors."""
import json

import numpy as np
import pandas as pd
import pytest

from nutrition5k.ingredient_mass import (
    IngredientMassModel, cross_fit_presence, load_training_mass, mass_metrics,
)
from nutrition5k.ingredient_presence import load_presence_fold
from nutrition5k.project_paths import ProjectPaths, sha256_file


def test_mass_alignment_and_test_row_exclusion(tmp_path):
    source = tmp_path / "supervision.npz"
    np.savez(source, dish_ids=["b", "test", "a"], splits=["train", "test", "train"],
             ingredient_ids=["one", "two"], ingredient_presence=[[0, 1], [1, 1], [1, 0]],
             ingredient_mass_g=[[0, 20], [-99, -99], [10, 0]])
    masses, presence, ingredients = load_training_mass(source, ["a", "b"])
    np.testing.assert_array_equal(masses, [[10, 0], [0, 20]])
    np.testing.assert_array_equal(presence, [[1, 0], [0, 1]])
    assert ingredients.tolist() == ["one", "two"]


@pytest.mark.parametrize("bad_mass", [-1, np.nan, 0])
def test_invalid_or_inconsistent_mass_supervision_is_rejected(tmp_path, bad_mass):
    source = tmp_path / "supervision.npz"
    np.savez(source, dish_ids=["a"], splits=["train"], ingredient_ids=["one"],
             ingredient_presence=[[1]], ingredient_mass_g=[[bad_mass]])
    with pytest.raises(ValueError):
        load_training_mass(source, ["a"])


def test_inner_predictions_never_use_rows_or_groups_the_classifier_saw(monkeypatch):
    import nutrition5k.ingredient_mass as module

    groups = np.repeat(np.arange(4), 2)
    x = np.arange(8).reshape(-1, 1)
    labels = np.column_stack((np.arange(8) % 2, np.arange(8) < 3)).astype(int)

    class SpyClassifier:
        def __init__(self, *args, **kwargs):
            pass

        def fit(self, features, y):
            self.fit_ids = features[:, 0].astype(int)
            self.prevalence = y.mean(axis=0)
            return self

        def predict_proba(self, features):
            val_ids = features[:, 0].astype(int)
            assert not set(self.fit_ids) & set(val_ids)
            assert not set(groups[self.fit_ids]) & set(groups[val_ids])
            return np.tile(self.prevalence, (len(features), 1))

    monkeypatch.setattr(module, "IngredientPresenceModel", SpyClassifier)
    p, folds, audit = cross_fit_presence(x, labels, groups, n_splits=2)
    for fold in range(2):
        expected = np.tile(labels[folds != fold].mean(axis=0), ((folds == fold).sum(), 1))
        np.testing.assert_allclose(p[folds == fold], expected)
    assert all(item["group_overlap_count"] == 0 for item in audit)
    assert pd.DataFrame({"group": groups, "fold": folds}).groupby("group").fold.nunique().max() == 1


def test_weight_predictions_use_probabilities_and_preserve_zero_ingredients():
    x = np.zeros((4, 1))
    p = np.column_stack((np.linspace(0, 1, 4), np.zeros(4)))
    mass = np.column_stack((20 * p[:, 0], np.zeros(4)))
    chain = IngredientMassModel(alpha=0.001).fit(x, mass, p)
    direct = IngredientMassModel(alpha=0.001, use_probabilities=False).fit(x, mass)
    p_val = [[0.1, 0], [0.9, 0]]
    pred = chain.predict([[0], [0]], p_val)
    assert pred[1, 0] - pred[0, 0] > 15
    assert (pred >= 0).all()
    np.testing.assert_array_equal(pred[:, 1], [0, 0])
    np.testing.assert_allclose(direct.predict([[0], [0]])[:, 0], [10, 10])
    assert chain.model_.named_steps["standardscaler"].n_samples_seen_ == 4


def test_mass_metrics_expose_false_positive_weight_and_per_dish_errors():
    metrics = mass_metrics(np.array([[10, 0], [0, 20]]),
                           np.array([[8, 3], [4, 15]]), np.array([10, 20]))
    assert metrics["ingredient_l1_error_g_per_dish"] == 7
    assert metrics["positive_ingredient_mae_g"] == 3.5
    assert metrics["false_positive_mass_g_per_dish"] == 3.5
    assert metrics["total_mass_mae_g"] == 1
    assert metrics["total_mass_bias_g"] == 0


@pytest.mark.parametrize("problem", [None, "hash", "fit_ids", "fold", "ingredient_ids", "input_hash"])
def test_cached_fold_requires_hashes_and_correct_training_membership(tmp_path, problem):
    paths = ProjectPaths(tmp_path)
    output = paths.features / "ingredient_presence/fold_0.npz"
    output.parent.mkdir(parents=True)
    ingredient_ids = np.asarray(["one", "two"])
    np.savez(output, probabilities=[[0.2, 0.3]], dish_ids=["a"],
             fit_dish_ids=["a" if problem == "fit_ids" else "b"],
             ingredient_ids=ingredient_ids[::-1] if problem == "ingredient_ids" else ingredient_ids,
             validation_fold=[1 if problem == "fold" else 0])
    hashes = {"cohort": "frozen"}
    report = {"validation_fold": 0, "model": {"C": 1, "max_iter": 2000},
              "sha256": {"cohort": "changed" if problem == "input_hash" else "frozen",
                         "probabilities": "bad" if problem == "hash" else sha256_file(output)}}
    summary = tmp_path / "result/ingredient_presence/fold_0/summary.json"
    summary.parent.mkdir(parents=True)
    summary.write_text(json.dumps(report), encoding="utf-8")
    cohort = pd.DataFrame({"dish_id": ["a", "b"], "validation_fold": [0, 1]})
    if problem is not None:
        with pytest.raises(ValueError):
            load_presence_fold(paths, cohort, ingredient_ids, 0, c=1, max_iter=2000, hashes=hashes)
    else:
        probabilities, _ = load_presence_fold(
            paths, cohort, ingredient_ids, 0, c=1, max_iter=2000, hashes=hashes)
        np.testing.assert_allclose(probabilities, [[0.2, 0.3]])


@pytest.mark.parametrize("mass_discrepancy", [0.0, 2.0])
def test_chain_runner_isolates_outer_rows_and_writes_full_nutrition_predictions(
        tmp_path, monkeypatch, mass_discrepancy):
    import nutrition5k.ingredient_mass as module
    paths = ProjectPaths(tmp_path)
    paths.processed.mkdir(parents=True)
    paths.features.mkdir(parents=True)
    ids = np.asarray([f"dish_{i}" for i in range(10)])
    folds = np.arange(10) % 5
    cohort = pd.DataFrame({"dish_id": ids, "split": "train", "validation_fold": folds,
                           "group_id": [f"day_{i}" for i in range(10)]})
    cohort_path = tmp_path / "cohort.csv"
    cohort.to_csv(cohort_path, index=False)
    x = np.arange(10, dtype=float).reshape(-1, 1)
    presence = np.column_stack((np.arange(10) % 2 == 0, np.arange(10) % 2 == 1)).astype(int)
    masses = presence * [10, 20]
    ingredients = np.asarray(["one", "two"])
    nutrition = np.asarray([[1, 0.1, 0.2, 0.3], [2, 0.2, 0.3, 0.4]])
    nutritional_truth = masses @ nutrition
    targets = np.column_stack((nutritional_truth[:, 0], masses.sum(axis=1), nutritional_truth[:, 1:]))
    targets[0, 1] += mass_discrepancy
    feature_source = paths.features / "train_resnet18.npz"
    feature_source.write_bytes(b"stubbed training loader")
    np.savez(paths.processed / "supervision.npz", dish_ids=ids, splits=["train"] * 10,
             ingredient_ids=ingredients, ingredient_presence=presence, ingredient_mass_g=masses)
    (paths.processed / "ingredient_vocabulary.json").write_text(json.dumps([
        {"ingredient_id": ingredient, "nutrition_per_g": row.tolist()}
        for ingredient, row in zip(ingredients, nutrition)]), encoding="utf-8")
    outer_output = paths.features / "ingredient_presence/oof.npz"
    outer_output.parent.mkdir(parents=True)
    np.savez(outer_output, probabilities=np.full((10, 2), .99), dish_ids=ids, ingredient_ids=ingredients)
    monkeypatch.setattr(module, "run_all_ingredient_presence", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "load_cohort_and_training_features",
                        lambda *args: (cohort, x, targets, feature_source))
    actual_cross_fit = module.cross_fit_presence
    visited = []

    def guarded_cross_fit(features, labels, groups, **kwargs):
        outer = len(visited)
        np.testing.assert_array_equal(features[:, 0], x[folds != outer, 0])
        np.testing.assert_array_equal(labels, presence[folds != outer])
        visited.append(outer)
        return actual_cross_fit(features, labels, groups, **kwargs)

    monkeypatch.setattr(module, "cross_fit_presence", guarded_cross_fit)
    report = module.run_ingredient_chain(paths, cohort_path, inner_folds=2)
    assert visited == list(range(5))
    assert report["cohort_count"] == 10 and report["official_test_rows_used"] is False
    assert len(report["outer_folds"]) == 5
    assert max(report["oracle_dictionary_label_mae_not_a_model"].values()) == 0
    assert report["mass_label_consistency"]["max_absolute_difference_g"] == mass_discrepancy
    assert report["mass_label_consistency"]["count_with_sum_difference_above_0_01_g"] == int(mass_discrepancy > 0)
    for name in ["chain", "ingredient_mass_direct"]:
        saved = pd.read_csv(tmp_path / "result" / name / "validation_predictions.csv")
        assert saved.dish_id.tolist() == ids.tolist()
        assert saved.validation_fold.tolist() == folds.tolist()
        assert (saved.filter(like="pred_").to_numpy() >= 0).all()
